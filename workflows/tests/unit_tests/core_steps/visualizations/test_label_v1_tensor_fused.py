"""Tests for the fused (single Triton kernel) label paste.

The fused paste has a host half (``_pack_label_rectangles``: the table the
kernel reads) and a device half (one staged upload, one concatenation of
cached color tensors, one kernel launch). The kernel itself only runs with
CUDA and Triton, so:

* on every host, a NumPy model of the kernel (``_emulate_label_row_kernel``,
  one loop iteration per kernel program) is run over the host half's table
  and must reproduce the torch paste byte for byte — this pins the table
  layout, the color buffer layout, the overlap bits and the launch grid;
* with CUDA and Triton, the real kernel must reproduce the torch paste byte
  for byte (skipped elsewhere).
"""

import logging

import numpy as np
import pytest
import torch
from roboflow_workflows.core_steps.visualizations.common import label_sprites
from roboflow_workflows.core_steps.visualizations.common.device_staging import (
    PinnedSlabRing,
)
from roboflow_workflows.core_steps.visualizations.common.label_sprites import (
    _FUSED_MAX_LABELS,
    _LABEL_BLOCK,
    _is_solid_rectangle,
    _LabelSprite,
    _pack_label_rectangles,
    _paste_label_sprites_fused,
    _paste_label_sprites_torch,
    _SpriteColorAtlas,
    gpu_paste_label_sprites,
)
from roboflow_workflows.core_steps.visualizations.common.label_sprites import (
    measure_label as _measure_label,
)
from roboflow_workflows.core_steps.visualizations.common.label_sprites import (
    render_label_sprite as _render_label_sprite,
)
from roboflow_workflows.core_steps.visualizations.label import v1_tensor
from roboflow_workflows.core_steps.visualizations.label.v1_tensor import (
    LabelVisualizationBlockV1,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from torch.utils._python_dispatch import TorchDispatchMode

from inference_models.models.base.object_detection import Detections

requires_fused_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or label_sprites._LABEL_ROW_LAUNCHER is None,
    reason="requires CUDA and Triton",
)

SCENE_H, SCENE_W = 480, 640

_RUN_KWARGS = dict(
    copy_image=True,
    color_palette="DEFAULT",
    palette_size=10,
    custom_colors=None,
    color_axis="CLASS",
    text="Class",
    text_position="TOP_LEFT",
    text_color="WHITE",
    text_scale=1.0,
    text_thickness=1,
    text_padding=10,
    border_radius=0,
)


def _emulate_label_row_kernel(
    scene_chw: np.ndarray,
    colors: np.ndarray,
    table: np.ndarray,
    grid: tuple,
    scalars: tuple,
) -> None:
    """NumPy model of ``_paste_label_rows_kernel``: the same arithmetic, one
    loop iteration per kernel program. The kernel's shortcut (stopping once a
    later label hides the whole segment) never changes which pixels are
    stored, so the model leaves it out."""
    n, height, width, words, color_bytes = scalars
    planes = scene_chw.reshape(3, -1)
    color_bytes_flat = colors.reshape(-1)
    steps = np.arange(_LABEL_BLOCK)

    def field(index: int, label: int) -> int:
        return int(table[index * n + label])

    for label in range(grid[0]):
        top, left, rows, cols, source = (field(index, label) for index in range(5))
        if top < 0 or left < 0 or top + rows > height or left + cols > width:
            continue
        later_labels = []
        for word_index in range((label + 1) // 64, words):
            word = int(table[5 * n + label * words + word_index])
            for bit in range(64):
                later = word_index * 64 + bit
                if (word >> bit) & 1 and label < later < n:
                    later_labels.append(later)
        for row in range(grid[1]):
            for chunk in range(grid[2]):
                start = chunk * _LABEL_BLOCK
                if row >= rows or start >= cols:
                    continue
                within = start + steps
                visible = within < cols
                scene_row = top + row
                scene_cols = left + within
                for later in later_labels:
                    o_top, o_left = field(0, later), field(1, later)
                    o_rows, o_cols = field(2, later), field(3, later)
                    if o_top <= scene_row < o_top + o_rows:
                        visible &= (scene_cols < o_left) | (
                            scene_cols > o_left + o_cols - 1
                        )
                color_index = source + (row * cols + within) * 3
                visible &= (color_index >= 0) & (color_index + 2 < color_bytes)
                pixel = (scene_row * width + scene_cols)[visible]
                for channel in range(3):
                    planes[channel, pixel] = color_bytes_flat[
                        color_index[visible] + channel
                    ]


class _EmulatingLauncher:
    """Stands in for the Triton launcher: runs the NumPy kernel model on the
    (CPU) tensors it is handed and records what it was asked to launch."""

    def __init__(self):
        self.usable = True
        self.failure = None
        self.launches = []

    def launch(self, grid, pointers, scalars) -> None:
        scene, colors, table = pointers
        self.launches.append((tuple(grid), tuple(scalars)))
        assert all(type(value) is int for value in (*grid, *scalars))
        assert colors.dtype == torch.uint8 and colors.is_contiguous()
        _emulate_label_row_kernel(
            scene.numpy(), colors.numpy(), table.numpy(), grid, scalars
        )

    def disable(self, reason: str) -> None:
        self.usable = False
        self.failure = reason


class _FailingLauncher(_EmulatingLauncher):
    def launch(self, grid, pointers, scalars) -> None:
        self.launches.append((tuple(grid), tuple(scalars)))
        raise RuntimeError("simulated kernel compile failure")


@pytest.fixture
def emulated_fused_paste(monkeypatch) -> _EmulatingLauncher:
    """Route CPU pastes of solid sprites through the fused paste's host and
    device halves, with the NumPy kernel model in place of Triton."""
    launcher = _EmulatingLauncher()
    monkeypatch.setattr(label_sprites, "_LABEL_ROW_LAUNCHER", launcher)
    monkeypatch.setattr(label_sprites, "frame_fits_fused_kernel", lambda scene: True)
    return launcher


@pytest.fixture
def torch_paste_only(monkeypatch) -> None:
    monkeypatch.setattr(label_sprites, "_LABEL_ROW_LAUNCHER", None)


def _sprite(label: str = "ab", background_bgr=(0, 0, 255), border_radius: int = 0):
    measurement = _measure_label(label, 1.0, 1, 10)
    margin = measurement.margin
    return _render_label_sprite(
        measurement=measurement,
        text_color_bgr=(255, 255, 255),
        background_color_bgr=background_bgr,
        text_scale=1.0,
        text_thickness=1,
        text_padding=10,
        border_radius=border_radius,
        device=torch.device("cpu"),
        box_in_canvas=(
            margin,
            margin,
            margin + measurement.width_padded,
            margin + measurement.height_padded,
        ),
        canvas_hw=(
            measurement.height_padded + 1 + 2 * margin,
            measurement.width_padded + 1 + 2 * margin,
        ),
        frame_edge_sides=(False, False, False, False),
    )


def _random_scene(height: int = 200, width: int = 300, device: str = "cpu"):
    rng = np.random.default_rng(height + width)
    scene = rng.integers(0, 256, (3, height, width)).astype(np.uint8)
    return torch.from_numpy(scene).to(device)


def _placed(sprites, origins) -> list:
    return [(sprite, x, y) for sprite, (x, y) in zip(sprites, origins)]


def _detections(boxes: np.ndarray, class_id: np.ndarray, device: str = "cpu"):
    return Detections(
        xyxy=torch.tensor(boxes, dtype=torch.float32, device=device),
        class_id=torch.tensor(class_id, dtype=torch.int32, device=device),
        confidence=torch.linspace(0.42, 0.99, len(boxes), device=device),
        image_metadata={"class_names": {0: "goggles", 1: "cat", 2: "dog"}},
    )


def _image(seed: int = 5, device: str = "cpu") -> WorkflowImageData:
    rng = np.random.default_rng(seed)
    scene = rng.integers(0, 256, (3, SCENE_H, SCENE_W)).astype(np.uint8)
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="p"),
        tensor_image=torch.from_numpy(scene).to(device),
    )


def _run_block(detections, device: str = "cpu", **overrides) -> torch.Tensor:
    block = LabelVisualizationBlockV1()
    kwargs = {**_RUN_KWARGS, **overrides}
    output = block.run(image=_image(device=device), predictions=detections, **kwargs)
    assert output["image"]._numpy_image is None, "the sv path must not be taken"
    return output["image"].tensor_image


def _block_scenario(name: str) -> tuple:
    """(boxes, class ids, run overrides) for a whole-block comparison."""
    if name == "apart":
        boxes = [[40, 60, 200, 200], [250, 90, 420, 260], [90, 260, 300, 430]]
        return np.array(boxes), np.array([0, 1, 2]), {}
    if name == "overlapping_later_wins":
        boxes = [
            [100, 100, 300, 300],
            [130, 115, 330, 300],
            [160, 130, 360, 300],
            [160, 130, 360, 300],  # same box: the labels coincide entirely
        ]
        return np.array(boxes), np.array([0, 1, 2, 1]), {}
    if name == "clipped_at_every_frame_edge":
        boxes = [
            [-30, -20, 80, 60],
            [SCENE_W - 40, 5, SCENE_W + 50, 90],
            [10, SCENE_H - 8, 120, SCENE_H + 40],
            [SCENE_W - 25, SCENE_H - 12, SCENE_W + 9, SCENE_H + 9],
            [200, 200, 300, 300],
        ]
        return np.array(boxes), np.array([0, 1, 2, 0, 1]), {}
    if name == "anchored_at_the_center":
        boxes = [[40, 60, 200, 200], [150, 90, 420, 260], [-60, 200, 70, 300]]
        return np.array(boxes), np.array([0, 1, 2]), {"text_position": "CENTER"}
    if name == "wider_than_one_kernel_block":
        boxes = [[20, 200, 400, 400], [60, 215, 500, 400]]
        return np.array(boxes), np.array([0, 2]), {"text": "Class and Confidence"}
    if name == "more_than_one_overlap_word":
        # 70 labels: the overlap bits of a label span two 64-bit words
        rng = np.random.default_rng(11)
        x1 = rng.integers(0, SCENE_W - 120, 70)
        y1 = rng.integers(30, SCENE_H - 60, 70)
        boxes = np.stack([x1, y1, x1 + 100, y1 + 50], axis=1)
        return boxes, rng.integers(0, 3, 70), {}
    raise ValueError(name)


BLOCK_SCENARIOS = [
    "apart",
    "overlapping_later_wins",
    "clipped_at_every_frame_edge",
    "anchored_at_the_center",
    "wider_than_one_kernel_block",
    "more_than_one_overlap_word",
]


# --------------------------------------------------------------------------- #
# host half + kernel model == torch paste
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("scenario", BLOCK_SCENARIOS)
def test_fused_paste_reproduces_the_torch_paste_for_a_whole_block_run(
    monkeypatch, scenario: str
) -> None:
    # given
    boxes, class_id, overrides = _block_scenario(scenario)
    detections = _detections(boxes, class_id)
    monkeypatch.setattr(label_sprites, "_LABEL_ROW_LAUNCHER", None)
    expected = _run_block(detections, **overrides)
    launcher = _EmulatingLauncher()
    monkeypatch.setattr(label_sprites, "_LABEL_ROW_LAUNCHER", launcher)
    monkeypatch.setattr(label_sprites, "frame_fits_fused_kernel", lambda scene: True)

    # when
    annotated = _run_block(detections, **overrides)

    # then - same bytes, through exactly one launch
    assert torch.equal(annotated, expected)
    assert len(launcher.launches) == 1
    assert not torch.equal(annotated, _image().tensor_image)
    if scenario == "wider_than_one_kernel_block":
        assert launcher.launches[0][0][2] > 1
    if scenario == "more_than_one_overlap_word":
        assert launcher.launches[0][1][3] == 2


def test_fused_paste_matches_for_labels_sharing_and_covering_sprites(
    emulated_fused_paste,
) -> None:
    # given - three sprites, one of them pasted three times, with a label
    # exactly on top of an earlier one and partial overlaps
    red, green, blue = _sprite("ab"), _sprite("cdef", (0, 255, 0)), _sprite("g")
    sprites = [red, green, red, blue, red, green]
    origins = [(5, 5), (20, 15), (5, 5), (40, 30), (150, 100), (160, 110)]
    expected = _paste_label_sprites_torch(_random_scene(), _placed(sprites, origins))
    scene = _random_scene()

    # when
    annotated = gpu_paste_label_sprites(
        scene, sprites, origins, table_ring=PinnedSlabRing()
    )

    # then
    assert annotated is scene
    assert torch.equal(annotated, expected)
    assert len(emulated_fused_paste.launches) == 1


def test_fused_launch_grid_scalars_and_color_buffer(emulated_fused_paste) -> None:
    small, wide = _sprite("ab"), _sprite("a much wider label than one block")
    small_rows = small.row_max - small.row_min + 1
    wide_cols = wide.col_max - wide.col_min + 1
    assert wide_cols > _LABEL_BLOCK
    scene = _random_scene(200, 700)

    gpu_paste_label_sprites(scene, [small, wide, small], [(5, 5), (5, 80), (300, 5)])

    grid, scalars = emulated_fused_paste.launches[0]
    chunks = (wide_cols + _LABEL_BLOCK - 1) // _LABEL_BLOCK
    assert grid == (3, max(small_rows, wide.row_max - wide.row_min + 1), chunks)
    # labels, height, width, overlap words (none overlap), color bytes of the
    # two distinct sprites
    color_bytes = 3 * (small.pixel_count + wide.pixel_count)
    assert scalars == (3, 200, 700, 0, color_bytes)


def test_fused_paste_dispatches_one_upload_once_the_atlas_holds_the_sprites(
    emulated_fused_paste,
) -> None:
    # The per-frame device work is one staged table upload and the kernel
    # launch, plus one concatenation of cached color tensors on a frame that
    # brings a sprite the atlas lacks: no other torch op, so nothing that
    # could read back from the device.
    class _Trace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            non_blocking = args[2] if len(args) > 2 else kwargs.get("non_blocking")
            self.ops.append((str(func), bool(non_blocking)))
            return func(*args, **kwargs)

    def traced(sprites, origins, atlas) -> list:
        trace = _Trace()
        with trace:
            gpu_paste_label_sprites(
                scene, sprites, origins, table_ring=ring, color_atlas=atlas
            )
        return trace.ops

    first, second, third = _sprite("ab"), _sprite("cdef", (0, 255, 0)), _sprite("g")
    sprites = [first, second, first]
    origins = [(5, 5), (20, 15), (150, 100)]
    ring = PinnedSlabRing()
    atlas = _SpriteColorAtlas()
    scene = _random_scene()
    gpu_paste_label_sprites(scene, [first], [(5, 5)], table_ring=ring)  # sizes ring
    emulated_fused_paste.launch = lambda grid, pointers, scalars: None
    upload = ("aten.copy_.default", True)
    concatenation = ("aten.cat.default", False)

    # the first frame builds the atlas; the next frames find their sprites in it
    assert traced(sprites, origins, atlas) == [concatenation, upload]
    assert traced(sprites, origins, atlas) == [upload]
    assert traced(sprites[::-1], origins, atlas) == [upload]
    assert traced([second], [(20, 15)], atlas) == [upload]
    # a new sprite joins the atlas with one concatenation, then stays
    assert traced(sprites + [third], origins + [(60, 60)], atlas) == [
        concatenation,
        upload,
    ]
    assert traced(sprites + [third], origins + [(60, 60)], atlas) == [upload]
    # a frame with one sprite and no atlas hands the kernel the cached tensor
    assert traced([first], [(5, 5)], None) == [upload]
    # without an atlas every multi-sprite call concatenates
    assert traced(sprites, origins, None) == [concatenation, upload]


def test_fused_paste_through_the_atlas_matches_frame_after_frame(
    emulated_fused_paste,
) -> None:
    # The atlas grows and is rebuilt while frames keep changing their
    # sprites: every frame must still be the torch paste's bytes.
    kinds = [
        _sprite(text, (40 * index, 255 - 40 * index, 90))
        for index, text in enumerate(["ab", "cdef", "g", "hi", "jklm"])
    ]
    atlas = _SpriteColorAtlas()
    ring = PinnedSlabRing()
    rng = np.random.default_rng(4)

    for frame in range(12):
        count = int(rng.integers(1, 7))
        sprites = [kinds[int(kind)] for kind in rng.integers(0, 1 + frame % 5, count)]
        origins = [
            (int(x), int(y))
            for x, y in zip(rng.integers(0, 150, count), rng.integers(0, 120, count))
        ]
        expected = _paste_label_sprites_torch(
            _random_scene(), _placed(sprites, origins)
        )

        annotated = gpu_paste_label_sprites(
            _random_scene(), sprites, origins, table_ring=ring, color_atlas=atlas
        )

        assert torch.equal(annotated, expected), f"frame {frame}"
    assert len(emulated_fused_paste.launches) == 12


def test_atlas_keeps_earlier_sprites_until_it_is_full(monkeypatch) -> None:
    first, second, third = _sprite("ab"), _sprite("cdef"), _sprite("g")
    device = torch.device("cpu")
    atlas = _SpriteColorAtlas()

    buffer, offsets, total = atlas.locate([first], device)
    assert buffer is first.colors_dev  # one sprite: no copy at all
    assert offsets == {id(first): 0} and total == 3 * first.pixel_count

    buffer, offsets, total = atlas.locate([second], device)
    assert offsets == {id(first): 0, id(second): 3 * first.pixel_count}
    assert total == 3 * (first.pixel_count + second.pixel_count)
    assert torch.equal(buffer, torch.cat([first.colors_dev, second.colors_dev]))

    # over the bound: the atlas restarts from the frame's sprites alone
    monkeypatch.setattr(label_sprites, "_COLOR_ATLAS_MAX_SPRITES", 2)
    buffer, offsets, total = atlas.locate([third, second], device)
    assert offsets == {id(third): 0, id(second): 3 * third.pixel_count}
    assert torch.equal(buffer, torch.cat([third.colors_dev, second.colors_dev]))

    monkeypatch.setattr(label_sprites, "_COLOR_ATLAS_MAX_SPRITES", 64)
    monkeypatch.setattr(label_sprites, "_COLOR_ATLAS_MAX_BYTES", 1)
    buffer, offsets, total = atlas.locate([first], device)
    assert buffer is first.colors_dev and offsets == {id(first): 0}


def test_atlas_declines_a_sprite_on_another_device() -> None:
    sprite = _sprite("ab")
    atlas = _SpriteColorAtlas()
    atlas.locate([sprite], torch.device("cpu"))

    # the frame moved to another device: nothing held is reused
    assert atlas.locate([sprite], torch.device("meta")) is None


def test_block_hands_its_ring_and_atlas_to_the_paste(monkeypatch) -> None:
    seen = {}

    def _spy(scene, sprites, origins, table_ring=None, color_atlas=None):
        seen.update(ring=table_ring, atlas=color_atlas)
        return scene

    monkeypatch.setattr(v1_tensor, "gpu_paste_label_sprites", _spy)
    block = LabelVisualizationBlockV1()
    boxes, class_id, _ = _block_scenario("apart")

    block.run(image=_image(), predictions=_detections(boxes, class_id), **_RUN_KWARGS)

    assert seen["ring"] is block._table_ring
    assert isinstance(seen["atlas"], _SpriteColorAtlas)
    assert seen["atlas"] is block._color_atlas


# --------------------------------------------------------------------------- #
# host half
# --------------------------------------------------------------------------- #


def test_pack_layout_without_overlap() -> None:
    table, words = _pack_label_rectangles(
        tops=[10, 50],
        lefts=[20, 60],
        row_counts=[5, 6],
        col_counts=[7, 8],
        sources=[0, 105],
    )

    assert words == 0
    assert table.dtype == np.int64
    assert table.tolist() == [10, 50, 20, 60, 5, 6, 7, 8, 0, 105]


def test_pack_sets_overlap_bits_for_intersecting_labels_only() -> None:
    # labels 0 and 2 intersect; label 1 only touches label 0's right edge
    table, words = _pack_label_rectangles(
        tops=[10, 10, 12],
        lefts=[20, 27, 22],
        row_counts=[5, 5, 5],
        col_counts=[7, 7, 3],
        sources=[0, 0, 0],
    )

    assert words == 1
    assert [int(word) for word in table[15:]] == [0b101, 0b010, 0b101]


def test_pack_overlap_bits_use_one_more_word_past_64_labels() -> None:
    n = 65
    table, words = _pack_label_rectangles(
        tops=[10] * n,
        lefts=[20] * n,
        row_counts=[5] * n,
        col_counts=[7] * n,
        sources=[0] * n,
    )

    assert words == 2
    bits = table[5 * n :].reshape(n, 2)
    assert (bits[:, 0] == -1).all()  # labels 0..63: all 64 bits set
    assert (bits[:, 1] == 1).all()  # label 64, and nothing in the padding


def test_square_cornered_sprite_is_a_solid_rectangle() -> None:
    sprite = _sprite("ab")

    assert sprite.solid is True
    rows = sprite.row_max - sprite.row_min + 1
    cols = sprite.col_max - sprite.col_min + 1
    assert sprite.pixel_count == rows * cols


def test_rounded_sprite_is_not_a_solid_rectangle() -> None:
    assert _sprite("ab", border_radius=8).solid is False


def test_solid_rectangle_needs_row_major_pixels_and_packed_colors() -> None:
    rows = np.repeat(np.arange(3), 4).astype(np.int32) + 7
    cols = np.tile(np.arange(4), 3).astype(np.int32) + 2
    colors = torch.zeros((12, 3), dtype=torch.uint8)

    assert _is_solid_rectangle(rows, cols, colors) is True
    # a pixel missing, pixels out of row-major order, no pixels at all
    assert _is_solid_rectangle(rows[:-1], cols[:-1], colors[:-1]) is False
    assert _is_solid_rectangle(rows[::-1].copy(), cols[::-1].copy(), colors) is False
    empty = np.zeros(0, dtype=np.int32)
    assert _is_solid_rectangle(empty, empty, colors[:0]) is False
    # colors the kernel could not read as packed RGB bytes
    assert _is_solid_rectangle(rows, cols, colors.to(torch.int32)) is False
    assert (
        _is_solid_rectangle(rows, cols, torch.zeros((12, 4), dtype=torch.uint8))
        is False
    )
    strided = torch.zeros((12, 6), dtype=torch.uint8)[:, ::2]
    assert _is_solid_rectangle(rows, cols, strided) is False


# --------------------------------------------------------------------------- #
# when the fused paste applies, and what happens when it fails
# --------------------------------------------------------------------------- #


def test_rounded_sprites_keep_the_torch_paste(emulated_fused_paste) -> None:
    sprites = [_sprite("ab"), _sprite("cd", border_radius=8)]
    origins = [(5, 5), (20, 15)]
    expected = _paste_label_sprites_torch(_random_scene(), _placed(sprites, origins))

    annotated = gpu_paste_label_sprites(_random_scene(), sprites, origins)

    assert torch.equal(annotated, expected)
    assert emulated_fused_paste.launches == []


def test_cpu_scene_never_reaches_the_fused_paste(monkeypatch) -> None:
    launcher = _FailingLauncher()
    monkeypatch.setattr(label_sprites, "_LABEL_ROW_LAUNCHER", launcher)
    sprites, origins = [_sprite("ab")], [(5, 5)]
    expected = _paste_label_sprites_torch(_random_scene(), _placed(sprites, origins))

    annotated = gpu_paste_label_sprites(_random_scene(), sprites, origins)

    assert torch.equal(annotated, expected)
    assert launcher.launches == [] and launcher.usable


def test_too_many_labels_keep_the_torch_paste(emulated_fused_paste) -> None:
    sprite = _sprite("ab")
    count = _FUSED_MAX_LABELS + 1
    origins = [(5 + index % 200, 5 + index % 150) for index in range(count)]
    scene = _random_scene(400, 600)

    gpu_paste_label_sprites(scene, [sprite] * count, origins)

    assert emulated_fused_paste.launches == []


def test_out_of_frame_sprite_raises_before_anything_is_pasted(
    emulated_fused_paste,
) -> None:
    scene = _random_scene()
    untouched = scene.clone()

    with pytest.raises(ValueError, match="outside the frame"):
        gpu_paste_label_sprites(
            scene, [_sprite("ab"), _sprite("ab")], [(5, 5), (290, 190)]
        )

    assert torch.equal(scene, untouched)
    assert emulated_fused_paste.launches == []


def test_sprite_on_another_device_is_left_to_the_torch_paste() -> None:
    sprite = _sprite("ab")
    elsewhere = _LabelSprite(
        offset_x=sprite.offset_x,
        offset_y=sprite.offset_y,
        rows=sprite.rows,
        cols=sprite.cols,
        colors_dev=torch.empty(
            (sprite.pixel_count, 3), dtype=torch.uint8, device="meta"
        ),
    )
    assert elsewhere.solid
    launcher = _EmulatingLauncher()
    scene = _random_scene()
    untouched = scene.clone()

    pasted = _paste_label_sprites_fused(
        scene, [(sprite, 5, 5), (elsewhere, 60, 60)], None, None, launcher
    )

    assert pasted is False
    assert launcher.launches == [] and torch.equal(scene, untouched)


def test_failed_launch_falls_back_to_the_torch_paste_and_stays_off(
    monkeypatch, caplog
) -> None:
    # given - a launcher whose kernel cannot be compiled
    launcher = _FailingLauncher()
    monkeypatch.setattr(label_sprites, "_LABEL_ROW_LAUNCHER", launcher)
    monkeypatch.setattr(label_sprites, "frame_fits_fused_kernel", lambda scene: True)
    sprites = [_sprite("ab"), _sprite("cdef", (0, 255, 0))]
    origins = [(5, 5), (20, 15)]
    expected = _paste_label_sprites_torch(_random_scene(), _placed(sprites, origins))
    monkeypatch.setattr(label_sprites.logger, "propagate", False)
    label_sprites.logger.addHandler(caplog.handler)

    # when - two frames
    try:
        with caplog.at_level(logging.WARNING, logger=label_sprites.logger.name):
            first = gpu_paste_label_sprites(_random_scene(), sprites, origins)
            second = gpu_paste_label_sprites(_random_scene(), sprites, origins)
    finally:
        label_sprites.logger.removeHandler(caplog.handler)

    # then - both frames are pasted by the torch paste, the kernel was tried
    # once, and the failure is logged once
    assert torch.equal(first, expected) and torch.equal(second, expected)
    assert len(launcher.launches) == 1
    assert launcher.usable is False
    assert "simulated kernel compile failure" in launcher.failure
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "fused Triton label paste failed" in warnings[0].getMessage()


# --------------------------------------------------------------------------- #
# the real kernel (CUDA + Triton only)
# --------------------------------------------------------------------------- #


def _count_launches(launcher) -> list:
    launched = []
    original_launch = launcher.launch
    launcher.launch = lambda *args: (launched.append(args[0]), original_launch(*args))
    return launched


@requires_fused_kernel
@pytest.mark.parametrize("scenario", BLOCK_SCENARIOS)
def test_fused_kernel_matches_the_torch_paste_on_cuda(
    monkeypatch, scenario: str
) -> None:
    # given
    boxes, class_id, overrides = _block_scenario(scenario)
    detections = _detections(boxes, class_id, device="cuda")
    launcher = label_sprites._LABEL_ROW_LAUNCHER
    with monkeypatch.context() as torch_only:
        torch_only.setattr(label_sprites, "_LABEL_ROW_LAUNCHER", None)
        expected = _run_block(detections, device="cuda", **overrides)
    launched = _count_launches(launcher)

    # when
    try:
        annotated = _run_block(detections, device="cuda", **overrides)
    finally:
        del launcher.launch

    # then
    assert launcher.usable, launcher.failure
    assert len(launched) == 1, "the fused kernel must have pasted this frame"
    assert torch.equal(annotated, expected)


@requires_fused_kernel
@pytest.mark.parametrize("labels", [1, 2, 64, 65, 300, _FUSED_MAX_LABELS])
def test_fused_kernel_matches_the_torch_paste_for_many_overlapping_labels(
    labels: int,
) -> None:
    rng = np.random.default_rng(labels)
    kinds = [
        _sprite("ab"),
        _sprite("cdef", (0, 255, 0)),
        _sprite("a much wider label than one block", (255, 0, 0)),
    ]
    for sprite in kinds:
        sprite.colors_dev = sprite.colors_dev.cuda()
    sprites = [kinds[int(kind)] for kind in rng.integers(0, 3, labels)]
    origins = [
        (int(x), int(y))
        for x, y in zip(rng.integers(0, 1200, labels), rng.integers(0, 1000, labels))
    ]
    expected = _paste_label_sprites_torch(
        _random_scene(1080, 1920, "cuda"), _placed(sprites, origins)
    )
    launched = _count_launches(label_sprites._LABEL_ROW_LAUNCHER)

    try:
        annotated = gpu_paste_label_sprites(
            _random_scene(1080, 1920, "cuda"),
            sprites,
            origins,
            table_ring=PinnedSlabRing(),
        )
    finally:
        del label_sprites._LABEL_ROW_LAUNCHER.launch

    assert len(launched) == 1
    assert torch.equal(annotated, expected)


@requires_fused_kernel
def test_fused_kernel_result_is_stable_across_frames_and_ring_slots() -> None:
    # Overlaps are resolved inside the kernel, so the result must not depend
    # on the order its programs run in; the ring is cycled more than once.
    boxes, class_id, overrides = _block_scenario("more_than_one_overlap_word")
    detections = _detections(boxes, class_id, device="cuda")
    block = LabelVisualizationBlockV1()
    kwargs = {**_RUN_KWARGS, **overrides}
    first = None

    for _ in range(40):
        annotated = block.run(
            image=_image(device="cuda"), predictions=detections, **kwargs
        )["image"].tensor_image
        if first is None:
            first = annotated
        assert torch.equal(annotated, first)
