"""Tests for the fused (single Triton kernel) box painter.

The painter has a host half (``_pack_box_bands``: the table the kernel reads)
and a device half (one staged upload + one kernel launch). The kernel itself
only runs with CUDA and Triton, so:

* on every host, a NumPy model of the kernel (``_emulate_box_band_kernel``,
  one loop iteration per kernel program) is run over the host half's table
  and must reproduce the torch painter byte for byte — this pins the table
  layout, the band geometry, the overlap bits and the launch grid;
* with CUDA and Triton, the real kernel must reproduce the torch painter
  byte for byte (skipped elsewhere).
"""

import logging

import numpy as np
import pytest
import torch
from roboflow_workflows.core_steps.visualizations.bounding_box import (
    v1_tensor as bounding_box_v1_tensor,
)
from roboflow_workflows.core_steps.visualizations.bounding_box.v1_tensor import (
    _BAND_BLOCK,
    _FUSED_MAX_BOXES,
    _FUSED_MAX_THICKNESS,
    _NOTHING_TO_PAINT,
    BoundingBoxVisualizationBlockV1,
    _draw_boxes_torch,
    _fused_box_draw_applies,
    _pack_box_bands,
    gpu_draw_boxes,
)
from roboflow_workflows.core_steps.visualizations.common.device_staging import (
    PinnedSlabRing,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from torch.utils._python_dispatch import TorchDispatchMode

from inference_models.models.base.object_detection import Detections

requires_fused_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or bounding_box_v1_tensor._BOX_BAND_LAUNCHER is None,
    reason="requires CUDA and Triton",
)

FRAMES = [(240, 320), (97, 211), (64, 300)]
THICKNESSES = [1, 2, 3, 4, 5, 6, 7, 8]


def _colors(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n, 3)).astype(np.uint8)


def _scenario(name: str, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(len(name) * 7919 + height)
    if name == "disjoint":
        return np.array(
            [
                [10 + 60 * column, 8 + 28 * row, 50 + 60 * column, 26 + 28 * row]
                for row in range(2)
                for column in range(3)
            ]
        )
    if name == "overlapping":
        x1 = rng.integers(0, width - 20, 40)
        y1 = rng.integers(0, height - 20, 40)
        return np.stack(
            [
                x1,
                y1,
                x1 + rng.integers(5, width // 2, 40),
                y1 + rng.integers(5, height // 2, 40),
            ],
            axis=1,
        )
    if name == "more_than_one_overlap_word":
        # 70 boxes: the overlap bits of a box span two 64-bit words.
        x1 = rng.integers(0, width - 30, 70)
        y1 = rng.integers(0, height - 30, 70)
        boxes = np.stack([x1, y1, x1 + 25, y1 + 25], axis=1)
        boxes[60:] = boxes[:10]  # exact duplicates across the word boundary
        return boxes
    if name == "identical":
        return np.tile(np.array([[30, 20, 150, 90]]), (9, 1))
    if name == "clipped_at_the_edges":
        return np.array(
            [
                [0, 0, width - 1, height - 1],
                [-3, -3, width + 2, height + 2],
                [-20, 10, 40, 50],
                [width - 30, -10, width + 30, 30],
                [20, height - 12, 90, height + 40],
                [0, 5, 0, height - 5],
                [5, height - 1, width - 5, height - 1],
            ]
        )
    if name == "wholly_outside":
        return np.array(
            [
                [-200, -200, -100, -100],
                [width + 20, 10, width + 90, 60],
                [10, height + 9, 90, height + 60],
                [20, 20, 80, 60],  # the only visible one
            ]
        )
    if name == "degenerate_and_inverted":
        return np.array(
            [
                [40, 40, 40, 40],  # point
                [60, 20, 60, 80],  # zero width
                [20, 70, 120, 70],  # zero height
                [150, 90, 90, 30],  # inverted on both axes
                [10, 10, 12, 12],  # smaller than the border
                [-(10**7), -(10**7), 10**7, 10**7],  # encloses the frame
            ]
        )
    raise ValueError(name)


SCENARIOS = [
    "disjoint",
    "overlapping",
    "more_than_one_overlap_word",
    "identical",
    "clipped_at_the_edges",
    "wholly_outside",
    "degenerate_and_inverted",
]


def _emulate_box_band_kernel(
    scene_chw: np.ndarray, table: np.ndarray, grid: tuple, scalars: tuple
) -> None:
    """NumPy model of ``_draw_box_bands_kernel``: the same arithmetic, one
    loop iteration per kernel program. The kernel's two shortcuts (skipping a
    later box whose outer rectangle misses the segment, and stopping once the
    segment is hidden) never change which pixels are stored, so the model
    leaves them out."""
    n, height, width, words = scalars
    planes = scene_chw.reshape(3, -1)
    steps = np.arange(_BAND_BLOCK)

    def band_rect(kind: int, box: int) -> tuple:
        return tuple(int(table[(kind * 4 + c) * n + box]) for c in range(4))

    for band in range(grid[0]):
        kind, box = divmod(band, n)
        top, left, bottom, right = band_rect(kind, box)
        top, left = max(top, 0), max(left, 0)
        bottom, right = min(bottom, height - 1), min(right, width - 1)
        along_x = int(kind < 2)
        along_y = 1 - along_x
        for chunk in range(grid[1]):
            start = chunk * _BAND_BLOCK
            for line in range(grid[2]):
                seg_top = top + line * along_x + start * along_y
                seg_left = left + start * along_x + line * along_y
                seg_bottom = min(bottom, seg_top + (_BAND_BLOCK - 1) * along_y)
                seg_right = min(right, seg_left + (_BAND_BLOCK - 1) * along_x)
                if seg_top > seg_bottom or seg_left > seg_right:
                    continue
                rows = seg_top + steps * along_y
                cols = seg_left + steps * along_x
                visible = (rows <= seg_bottom) & (cols <= seg_right)
                for word_index in range((box + 1) // 64, words):
                    word = int(table[19 * n + box * words + word_index])
                    for bit in range(64):
                        later = word_index * 64 + bit
                        if (word >> bit) & 1 and box < later < n:
                            for other_kind in range(4):
                                b_top, b_left, b_bottom, b_right = band_rect(
                                    other_kind, later
                                )
                                visible &= (
                                    (rows < b_top)
                                    | (rows > b_bottom)
                                    | (cols < b_left)
                                    | (cols > b_right)
                                )
                pixel = (rows * width + cols)[visible]
                for channel in range(3):
                    planes[channel, pixel] = int(table[(16 + channel) * n + box]) & 0xFF


class _EmulatingLauncher:
    """Stands in for the Triton launcher: runs the NumPy kernel model on the
    (CPU) tensors it is handed and records what it was asked to launch."""

    def __init__(self):
        self.usable = True
        self.failure = None
        self.launches = []

    def launch(self, grid, pointers, scalars) -> None:
        scene, table = pointers
        self.launches.append((tuple(grid), tuple(scalars)))
        assert all(type(value) is int for value in (*grid, *scalars))
        _emulate_box_band_kernel(scene.numpy(), table.numpy(), grid, scalars)

    def disable(self, reason: str) -> None:
        self.usable = False
        self.failure = reason


class _FailingLauncher(_EmulatingLauncher):
    def launch(self, grid, pointers, scalars) -> None:
        self.launches.append((tuple(grid), tuple(scalars)))
        raise RuntimeError("simulated kernel compile failure")


@pytest.fixture
def emulated_fused_path(monkeypatch) -> _EmulatingLauncher:
    """Route square-cornered CPU calls through the fused painter's host and
    device halves, with the NumPy kernel model in place of Triton."""
    launcher = _EmulatingLauncher()
    monkeypatch.setattr(bounding_box_v1_tensor, "_BOX_BAND_LAUNCHER", launcher)
    monkeypatch.setattr(
        bounding_box_v1_tensor,
        "_fused_box_draw_applies",
        lambda scene, boxes, thickness, roundness: (
            launcher.usable and not roundness > 0 and boxes >= 1
        ),
    )
    return launcher


def _random_scene(height: int, width: int, seed: int = 3) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.integers(0, 256, (3, height, width)).astype(np.uint8))


# --------------------------------------------------------------------------- #
# host half + kernel model == torch painter
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("thickness", THICKNESSES)
def test_fused_table_and_grid_reproduce_the_torch_painter(
    emulated_fused_path, frame: tuple, scenario: str, thickness: int
) -> None:
    # given
    height, width = frame
    xyxy = _scenario(scenario, height, width)
    colors = _colors(len(xyxy))
    expected = _draw_boxes_torch(_random_scene(height, width), xyxy, colors, thickness)
    scene = _random_scene(height, width)

    # when
    annotated = gpu_draw_boxes(
        scene, xyxy, colors, thickness, staging_ring=PinnedSlabRing()
    )

    # then - same bytes, painted in place, through exactly one launch
    assert annotated is scene
    assert torch.equal(annotated, expected)
    assert len(emulated_fused_path.launches) == 1


def test_fused_path_without_a_staging_ring_matches_too(emulated_fused_path) -> None:
    xyxy = _scenario("overlapping", 240, 320)
    colors = _colors(len(xyxy))
    expected = _draw_boxes_torch(_random_scene(240, 320), xyxy, colors, 2)

    annotated = gpu_draw_boxes(_random_scene(240, 320), xyxy, colors, 2)

    assert torch.equal(annotated, expected)


def test_fused_launch_grid_and_scalars(emulated_fused_path) -> None:
    # 300 px wide box, thickness 3, on a 240x320 frame: the longest band is
    # 302 pixels (the border extends one pixel outward on each side), which
    # takes 2 chunks; the second box lies inside the first one's rectangle.
    xyxy = np.array([[10, 20, 309, 120], [15, 30, 60, 90]])

    gpu_draw_boxes(_random_scene(240, 320), xyxy, _colors(2), 3)

    grid, scalars = emulated_fused_path.launches[0]
    assert grid == (8, 2, 3)  # 4 bands x 2 boxes, 2 chunks of 256, 3 lines
    assert scalars == (2, 240, 320, 1)  # boxes, height, width, overlap words


def test_fused_path_dispatches_one_non_blocking_upload_and_nothing_else(
    emulated_fused_path,
) -> None:
    # The per-frame device work is one staged table upload plus the kernel
    # launch: no other torch op, so nothing that could read back from the
    # device.
    class _Trace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            non_blocking = args[2] if len(args) > 2 else kwargs.get("non_blocking")
            self.ops.append((str(func), bool(non_blocking)))
            return func(*args, **kwargs)

    xyxy = _scenario("overlapping", 240, 320)
    colors = _colors(len(xyxy))
    ring = PinnedSlabRing()
    scene = _random_scene(240, 320)
    gpu_draw_boxes(scene, xyxy, colors, 2, staging_ring=ring)  # sizes the ring
    original_launch = emulated_fused_path.launch
    emulated_fused_path.launch = lambda grid, pointers, scalars: None

    trace = _Trace()
    with trace:
        gpu_draw_boxes(scene, xyxy, colors, 2, staging_ring=ring)
    emulated_fused_path.launch = original_launch

    assert trace.ops == [("aten.copy_.default", True)]


# --------------------------------------------------------------------------- #
# host half
# --------------------------------------------------------------------------- #


def test_pack_layout_for_one_box() -> None:
    # thickness 3 -> the border covers [edge - 1, edge + 1]
    table, words, longest = _pack_box_bands(
        np.array([[50, 60, 150, 140]]), np.array([[1, 2, 3]], np.uint8), 3, 240, 320
    )

    assert words == 0 and longest == 103
    assert table.dtype == np.int64 and table.shape == (19,)
    bands = table[:16].reshape(4, 4)  # first row, first col, last row, last col
    assert bands.tolist() == [
        [59, 49, 61, 151],  # top
        [139, 49, 141, 151],  # bottom
        [60, 49, 140, 51],  # left
        [60, 149, 140, 151],  # right
    ]
    assert table[16:].tolist() == [1, 2, 3]


def test_pack_has_no_overlap_bits_for_disjoint_boxes() -> None:
    xyxy = _scenario("disjoint", 240, 320)

    table, words, _ = _pack_box_bands(xyxy, _colors(len(xyxy)), 2, 240, 320)

    assert words == 0
    assert table.shape == (19 * len(xyxy),)


def test_pack_sets_overlap_bits_for_intersecting_boxes_only() -> None:
    # boxes 0 and 2 intersect, box 1 is apart, box 3 is off the frame
    xyxy = np.array(
        [[10, 10, 100, 100], [200, 10, 260, 60], [90, 90, 150, 150], [400, 10, 500, 60]]
    )

    table, words, _ = _pack_box_bands(xyxy, _colors(4), 2, 240, 320)

    assert words == 1
    rows = [int(word) for word in table[19 * 4 :]]
    assert rows == [0b0101, 0b0010, 0b0101, 0b0000]


def test_pack_overlap_bits_use_one_more_word_past_64_boxes() -> None:
    boxes = np.tile(np.array([[30, 20, 150, 90]]), (65, 1))

    table, words, _ = _pack_box_bands(boxes, _colors(65), 2, 240, 320)

    assert words == 2
    bits = table[19 * 65 :].reshape(65, 2)
    assert (bits[:, 0] == -1).all()  # boxes 0..63: all 64 bits set
    assert (bits[:, 1] == 1).all()  # box 64, and nothing in the padding


def test_pack_reports_nothing_to_paint_when_every_box_is_off_frame() -> None:
    xyxy = np.array([[-90, -90, -10, -10], [400, 300, 500, 400]])

    assert _pack_box_bands(xyxy, _colors(2), 2, 240, 320) is _NOTHING_TO_PAINT


def test_fused_path_does_not_launch_when_nothing_is_paintable(
    emulated_fused_path,
) -> None:
    scene = _random_scene(240, 320)
    untouched = scene.clone()

    annotated = gpu_draw_boxes(scene, np.array([[-90, -90, -10, -10]]), _colors(1), 2)

    assert annotated is scene and torch.equal(scene, untouched)
    assert emulated_fused_path.launches == []


def test_pack_raises_when_a_band_escapes_the_frame(monkeypatch) -> None:
    # given - clip bounds computed for a larger frame than the one painted
    correct_constants = bounding_box_v1_tensor._band_constants
    monkeypatch.setattr(
        bounding_box_v1_tensor,
        "_band_constants",
        lambda thickness, height, width: correct_constants(
            thickness, height + 50, width + 50
        ),
    )

    # when / then - the frame-size check catches what the clip let through
    with pytest.raises(ValueError, match="escaped the frame"):
        _pack_box_bands(np.array([[10, 10, 400, 300]]), _colors(1), 2, 240, 320)


def test_pack_rejects_a_color_table_of_the_wrong_size() -> None:
    with pytest.raises(ValueError):
        _pack_box_bands(np.array([[10, 10, 50, 50]]), _colors(2), 2, 240, 320)


# --------------------------------------------------------------------------- #
# when the fused painter applies, and what happens when it fails
# --------------------------------------------------------------------------- #


class _CudaSceneStub:
    """Just the tensor surface ``_fused_box_draw_applies`` reads."""

    def __init__(self, shape=(3, 240, 320), dtype=torch.uint8, contiguous=True):
        self.shape = shape
        self.dtype = dtype
        self.is_cuda = True
        self.device = torch.device("cuda", 0)
        self._contiguous = contiguous

    def dim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return self._contiguous


def test_fused_painter_applies_only_to_what_the_kernel_covers(monkeypatch) -> None:
    monkeypatch.setattr(
        bounding_box_v1_tensor, "_BOX_BAND_LAUNCHER", _EmulatingLauncher()
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    scene = _CudaSceneStub()

    assert _fused_box_draw_applies(scene, 10, 2, 0.0) is True
    assert _fused_box_draw_applies(scene, _FUSED_MAX_BOXES, _FUSED_MAX_THICKNESS, 0.0)
    assert not _fused_box_draw_applies(scene, 10, 2, 0.3)  # rounded corners
    assert not _fused_box_draw_applies(scene, 0, 2, 0.0)
    assert not _fused_box_draw_applies(scene, _FUSED_MAX_BOXES + 1, 2, 0.0)
    assert not _fused_box_draw_applies(scene, 10, 0, 0.0)
    assert not _fused_box_draw_applies(scene, 10, _FUSED_MAX_THICKNESS + 1, 0.0)
    assert not _fused_box_draw_applies(scene, 10, 2.0, 0.0)  # non-int thickness
    assert not _fused_box_draw_applies(_CudaSceneStub(dtype=torch.float32), 10, 2, 0.0)
    assert not _fused_box_draw_applies(_CudaSceneStub(shape=(4, 240, 320)), 10, 2, 0.0)
    assert not _fused_box_draw_applies(_CudaSceneStub(shape=(240, 320)), 10, 2, 0.0)
    assert not _fused_box_draw_applies(_CudaSceneStub(contiguous=False), 10, 2, 0.0)
    # all three planes must be addressable with int32
    assert not _fused_box_draw_applies(
        _CudaSceneStub(shape=(3, 30000, 30000)), 10, 2, 0.0
    )
    # a frame on another device than the current one
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert not _fused_box_draw_applies(scene, 10, 2, 0.0)


def test_fused_painter_does_not_apply_without_a_usable_launcher(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    scene = _CudaSceneStub()

    monkeypatch.setattr(bounding_box_v1_tensor, "_BOX_BAND_LAUNCHER", None)
    assert not _fused_box_draw_applies(scene, 10, 2, 0.0)  # no Triton

    disabled = _EmulatingLauncher()
    disabled.disable("simulated failure")
    monkeypatch.setattr(bounding_box_v1_tensor, "_BOX_BAND_LAUNCHER", disabled)
    assert not _fused_box_draw_applies(scene, 10, 2, 0.0)


def test_cpu_scene_never_reaches_the_fused_painter(monkeypatch) -> None:
    launcher = _FailingLauncher()
    monkeypatch.setattr(bounding_box_v1_tensor, "_BOX_BAND_LAUNCHER", launcher)
    xyxy = _scenario("overlapping", 240, 320)
    colors = _colors(len(xyxy))
    expected = _draw_boxes_torch(_random_scene(240, 320), xyxy, colors, 2)

    annotated = gpu_draw_boxes(_random_scene(240, 320), xyxy, colors, 2)

    assert torch.equal(annotated, expected)
    assert launcher.launches == [] and launcher.usable


def test_rounded_corners_keep_the_torch_painter(emulated_fused_path) -> None:
    xyxy = _scenario("disjoint", 240, 320)
    colors = _colors(len(xyxy))
    expected = _draw_boxes_torch(_random_scene(240, 320), xyxy, colors, 3, 0.5)

    annotated = gpu_draw_boxes(_random_scene(240, 320), xyxy, colors, 3, 0.5)

    assert torch.equal(annotated, expected)
    assert emulated_fused_path.launches == []


def test_failed_launch_falls_back_to_the_torch_painter_and_stays_off(
    monkeypatch, caplog
) -> None:
    # given - a launcher whose kernel cannot be compiled
    launcher = _FailingLauncher()
    monkeypatch.setattr(bounding_box_v1_tensor, "_BOX_BAND_LAUNCHER", launcher)
    monkeypatch.setattr(
        bounding_box_v1_tensor,
        "_fused_box_draw_applies",
        lambda scene, boxes, thickness, roundness: launcher.usable,
    )
    xyxy = _scenario("overlapping", 240, 320)
    colors = _colors(len(xyxy))
    expected = _draw_boxes_torch(_random_scene(240, 320), xyxy, colors, 2)
    monkeypatch.setattr(bounding_box_v1_tensor.logger, "propagate", False)
    bounding_box_v1_tensor.logger.addHandler(caplog.handler)

    # when - two frames
    try:
        with caplog.at_level(
            logging.WARNING, logger=bounding_box_v1_tensor.logger.name
        ):
            first = gpu_draw_boxes(_random_scene(240, 320), xyxy, colors, 2)
            second = gpu_draw_boxes(_random_scene(240, 320), xyxy, colors, 2)
    finally:
        bounding_box_v1_tensor.logger.removeHandler(caplog.handler)

    # then - both frames are painted by the torch painter, the kernel was
    # tried once, and the failure is logged once
    assert torch.equal(first, expected) and torch.equal(second, expected)
    assert len(launcher.launches) == 1
    assert launcher.usable is False
    assert "simulated kernel compile failure" in launcher.failure
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "fused Triton box painter failed" in warnings[0].getMessage()


def test_block_hands_its_staging_ring_to_the_painter(monkeypatch) -> None:
    seen = {}

    def _spy(scene, xyxy, colors, thickness, roundness, staging_ring=None):
        seen["ring"] = staging_ring
        return scene

    monkeypatch.setattr(bounding_box_v1_tensor, "gpu_draw_boxes", _spy)
    block = BoundingBoxVisualizationBlockV1()
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="p"),
        tensor_image=torch.zeros((3, 64, 64), dtype=torch.uint8),
    )
    detections = Detections(
        xyxy=torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
        class_id=torch.tensor([1], dtype=torch.int32),
        confidence=torch.tensor([0.9]),
        image_metadata={"class_names": {1: "c1"}},
    )

    block.run(
        image=image,
        predictions=detections,
        copy_image=True,
        color_palette="DEFAULT",
        palette_size=10,
        custom_colors=None,
        color_axis="CLASS",
        thickness=2,
        roundness=0.0,
    )

    assert isinstance(seen["ring"], PinnedSlabRing)
    assert seen["ring"] is block._table_ring


# --------------------------------------------------------------------------- #
# the real kernel (CUDA + Triton only)
# --------------------------------------------------------------------------- #


def _cuda_scene(height: int, width: int) -> torch.Tensor:
    return _random_scene(height, width).cuda()


@requires_fused_kernel
@pytest.mark.parametrize("frame", FRAMES + [(1080, 1920)])
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("thickness", THICKNESSES)
def test_fused_kernel_matches_the_torch_painter_on_cuda(
    frame: tuple, scenario: str, thickness: int
) -> None:
    # given
    height, width = frame
    xyxy = _scenario(scenario, height, width)
    colors = _colors(len(xyxy))
    expected = _draw_boxes_torch(_cuda_scene(height, width), xyxy, colors, thickness)
    launcher = bounding_box_v1_tensor._BOX_BAND_LAUNCHER
    launched = []
    original_launch = launcher.launch
    launcher.launch = lambda *args: (launched.append(args[0]), original_launch(*args))

    # when
    try:
        annotated = gpu_draw_boxes(
            _cuda_scene(height, width),
            xyxy,
            colors,
            thickness,
            staging_ring=PinnedSlabRing(),
        )
    finally:
        del launcher.launch

    # then
    assert launcher.usable, launcher.failure
    assert len(launched) == 1, "the fused kernel must have painted this frame"
    assert torch.equal(annotated, expected)


@requires_fused_kernel
@pytest.mark.parametrize("boxes", [1, 64, 65, 300, _FUSED_MAX_BOXES])
def test_fused_kernel_matches_the_torch_painter_for_many_overlapping_boxes(
    boxes: int,
) -> None:
    rng = np.random.default_rng(boxes)
    x1 = rng.integers(-50, 1800, boxes)
    y1 = rng.integers(-50, 1000, boxes)
    xyxy = np.stack(
        [x1, y1, x1 + rng.integers(1, 700, boxes), y1 + rng.integers(1, 500, boxes)],
        axis=1,
    )
    colors = _colors(boxes)
    expected = _draw_boxes_torch(_cuda_scene(1080, 1920), xyxy, colors, 2)

    annotated = gpu_draw_boxes(_cuda_scene(1080, 1920), xyxy, colors, 2)

    assert bounding_box_v1_tensor._BOX_BAND_LAUNCHER.usable
    assert torch.equal(annotated, expected)


@requires_fused_kernel
def test_fused_kernel_result_is_stable_across_frames_and_ring_slots() -> None:
    # Overlaps are resolved inside the kernel, so the result must not depend
    # on the order its programs run in; the ring is cycled more than once.
    xyxy = _scenario("overlapping", 240, 320)
    colors = _colors(len(xyxy))
    expected = _draw_boxes_torch(_cuda_scene(240, 320), xyxy, colors, 3)
    ring = PinnedSlabRing()

    for _ in range(40):
        annotated = gpu_draw_boxes(
            _cuda_scene(240, 320), xyxy, colors, 3, staging_ring=ring
        )
        assert torch.equal(annotated, expected)


@requires_fused_kernel
def test_fused_kernel_paints_a_frame_that_is_a_slice_of_a_batch() -> None:
    # A batch element is a view at a storage offset, possibly not 16-byte
    # aligned: Triton specializes on pointer alignment.
    xyxy = _scenario("overlapping", 97, 211)
    colors = _colors(len(xyxy))
    batch = torch.stack([_cuda_scene(97, 211), _cuda_scene(97, 211)])
    expected = _draw_boxes_torch(batch[1].clone(), xyxy, colors, 2)
    first_frame = batch[0].clone()

    annotated = gpu_draw_boxes(batch[1], xyxy, colors, 2)

    assert torch.equal(annotated, expected)
    assert torch.equal(batch[1], expected)  # painted in the batch's storage
    assert torch.equal(batch[0], first_frame)  # the neighbour is untouched


@requires_fused_kernel
def test_direct_launch_and_normal_entry_paint_the_same_pixels() -> None:
    launcher = bounding_box_v1_tensor._BOX_BAND_LAUNCHER
    xyxy = _scenario("overlapping", 240, 320)
    colors = _colors(len(xyxy))
    gpu_draw_boxes(_cuda_scene(240, 320), xyxy, colors, 2)  # resolves the kernel
    direct_enabled = launcher._direct_enabled

    through_launcher = gpu_draw_boxes(_cuda_scene(240, 320), xyxy, colors, 2)
    launcher._direct_enabled = False
    try:
        through_normal_entry = gpu_draw_boxes(_cuda_scene(240, 320), xyxy, colors, 2)
    finally:
        launcher._direct_enabled = direct_enabled

    assert torch.equal(through_launcher, through_normal_entry)
