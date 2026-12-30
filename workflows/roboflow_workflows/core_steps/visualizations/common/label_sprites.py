"""Tensor drawing primitives shared by Workflows V1 and V2."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    resolve_overlap_winners,
)
from roboflow_workflows.core_steps.visualizations.common.device_staging import (
    PinnedSlabRing,
    staged_upload,
)
from roboflow_workflows.core_steps.visualizations.common.triton_launch import (
    TRITON_AVAILABLE,
    FusedKernelLauncher,
    frame_fits_fused_kernel,
    overlap_bit_words,
    tl,
    triton,
)
from supervision.annotators.utils import wrap_text

logger = get_logger(__name__)

#: The font every supervision label draw call uses
#: (``supervision/annotators/core.py`` ``CV2_FONT``).
_CV2_FONT = cv2.FONT_HERSHEY_SIMPLEX

#: Pixels one kernel program covers along a label row.
_LABEL_BLOCK = 128

#: Most labels the fused kernel takes in one frame; larger frames keep the
#: torch paste. Bounds the overlap bit matrix (labels x labels / 64 table
#: entries) and the loop a kernel program runs over it.
_FUSED_MAX_LABELS = 1024

#: Table entries per label ahead of the overlap bits: first row, first
#: column, rows, columns, and where the label's colors start.
_LABEL_TABLE_ENTRIES = 5

#: Bounds on what a block's color atlas carries over from earlier frames.
_COLOR_ATLAS_MAX_SPRITES = 64
_COLOR_ATLAS_MAX_BYTES = 4 * 1024 * 1024

_LABEL_ROW_LAUNCHER: Optional[FusedKernelLauncher] = None

if TRITON_AVAILABLE:
    try:

        @triton.jit(
            do_not_specialize=[
                "num_labels",
                "height",
                "width",
                "overlap_words",
                "color_bytes",
            ]
        )
        def _paste_label_rows_kernel(
            scene_ptr,
            colors_ptr,
            table_ptr,
            num_labels,
            height,
            width,
            overlap_words,
            color_bytes,
            BLOCK: tl.constexpr,
        ):
            # One program pastes up to BLOCK pixels of one row of one label.
            # grid = (num_labels, rows of the tallest label, chunks along the
            # widest label).
            label = tl.program_id(0)
            row = tl.program_id(1)
            chunk = tl.program_id(2)
            entry = table_ptr + label
            top = tl.load(entry).to(tl.int32)
            left = tl.load(entry + num_labels).to(tl.int32)
            rows = tl.load(entry + 2 * num_labels).to(tl.int32)
            cols = tl.load(entry + 3 * num_labels).to(tl.int32)
            start = chunk * BLOCK
            # The host validated the rectangle; checking again means a label
            # that does not lie inside the frame is not pasted, whatever the
            # table holds.
            inside = (
                (top >= 0)
                & (left >= 0)
                & (top + rows <= height)
                & (left + cols <= width)
            )
            if inside & (row < rows) & (start < cols):
                source = tl.load(entry + 4 * num_labels)
                within = start + tl.arange(0, BLOCK)  # column inside the label
                visible = within < cols
                scene_row = top + row
                scene_cols = left + within
                seg_left = left + start
                seg_right = tl.minimum(left + cols, seg_left + BLOCK) - 1
                # Later label wins: drop every pixel a later, overlapping
                # label covers. That label pastes it, so no two programs ever
                # store different values to one pixel and the result does not
                # depend on the order the programs run in.
                overlap_row = table_ptr + 5 * num_labels + label * overlap_words
                # Set once one later label hides the whole segment; the rest
                # of the scan is then skipped (nothing is left to drop).
                hidden = row * 0
                for word_index in range((label + 1) // 64, overlap_words):
                    word = tl.load(overlap_row + word_index)
                    if word != 0:
                        for bit in range(64):
                            later = word_index * 64 + bit
                            overlaps = ((word >> bit) & 1) != 0
                            if (
                                overlaps
                                & (later > label)
                                & (later < num_labels)
                                & (hidden == 0)
                            ):
                                other = table_ptr + later
                                o_top = tl.load(other).to(tl.int32)
                                o_rows = tl.load(other + 2 * num_labels).to(tl.int32)
                                if (o_top <= scene_row) & (scene_row < o_top + o_rows):
                                    o_left = tl.load(other + num_labels).to(tl.int32)
                                    o_cols = tl.load(other + 3 * num_labels).to(
                                        tl.int32
                                    )
                                    o_right = o_left + o_cols - 1
                                    visible = visible & (
                                        (scene_cols < o_left) | (scene_cols > o_right)
                                    )
                                    hides_segment = (o_left <= seg_left) & (
                                        o_right >= seg_right
                                    )
                                    hidden = hidden | hides_segment.to(tl.int32)
                # Colors are RGB triples in row-major order from ``source``.
                color_index = source + (row * cols + within) * 3
                visible = visible & (color_index >= 0) & (color_index + 2 < color_bytes)
                pixel = scene_row * width + scene_cols
                plane = height * width
                for channel in tl.static_range(3):
                    value = tl.load(
                        colors_ptr + color_index + channel, mask=visible, other=0
                    )
                    tl.store(scene_ptr + channel * plane + pixel, value, mask=visible)

        _LABEL_ROW_LAUNCHER = FusedKernelLauncher(
            _paste_label_rows_kernel, {"BLOCK": _LABEL_BLOCK, "num_warps": 1}
        )
    except Exception as kernel_error:  # pragma: no cover - needs Triton
        logger.warning(
            "Label Visualization: the fused Triton label kernel could not be "
            "defined (%s); the torch paste is used instead.",
            kernel_error,
        )


class SceneDependentLabelError(ValueError):
    """Raised when a label patch cannot be pre-rendered scene-independently.

    ``sv.LabelAnnotator`` draws the anti-aliased text directly on the scene, so
    any text ink that escapes the opaque label background (descenders when
    ``text_padding`` is smaller than the font's baseline extent, glyphs leaking
    into a rounded-off corner when ``border_radius`` is large relative to the
    padding) is blended with the *scene* pixels underneath. A cached sprite
    cannot reproduce that blend, so such configurations are refused here and
    the block falls back to the bit-identical sv path instead of approximating.
    """


class _LabelMeasurement:
    """The size math of ``LabelAnnotator._get_label_properties`` (supervision
    0.29.0, ``annotators/core.py:1301``) for one label: sv's own ``wrap_text``
    (v1 exposes no ``max_line_length``, so ``None`` — newline splitting only),
    per-line ``cv2.getTextSize`` with ``CV2_FONT``, ``max_width`` /
    ``total_height`` aggregation and ``2 * text_padding`` padding on both
    axes. ``margin`` bounds how far any ink (descenders below the last
    baseline, stroke thickness, the 1-px AA fringe) can reach beyond the
    background box, so a canvas with a ``margin`` border provably captures
    every touched pixel."""

    __slots__ = ("lines", "width_padded", "height_padded", "margin")

    def __init__(self, lines, width_padded, height_padded, margin):
        self.lines = lines
        self.width_padded = width_padded
        self.height_padded = height_padded
        self.margin = margin


def measure_label(
    label, text_scale: float, text_thickness: int, text_padding: int
) -> _LabelMeasurement:
    lines = wrap_text(label, None)
    line_heights: List[int] = []
    line_widths: List[int] = []
    baselines: List[int] = []
    for line in lines:
        (line_w, line_h), baseline = cv2.getTextSize(
            line, _CV2_FONT, text_scale, text_thickness
        )
        line_widths.append(line_w)
        line_heights.append(line_h)
        baselines.append(baseline)
    max_width = max(line_widths) if line_widths else 0
    total_height = sum(line_heights) + (len(line_heights) - 1) * text_padding
    width_padded = max_width + 2 * text_padding
    height_padded = total_height + 2 * text_padding
    tg_baseline = cv2.getTextSize("Tg", _CV2_FONT, text_scale, text_thickness)[1]
    margin = max(baselines + [tg_baseline]) + int(text_thickness) + 3
    return _LabelMeasurement(lines, width_padded, height_padded, margin)


class _LabelSprite:
    """A single label patch pre-rendered with sv's exact draw calls.

    The patch is rendered once on CPU (see ``render_label_sprite``) and kept
    as a sparse pixel list: host-side ``(rows, cols)`` canvas coordinates of
    the opaque (scene-independent) pixels plus their RGB values as a device
    tensor. Per frame the only work is offsetting cached flat-index templates
    — no re-render, no per-frame H2D of pixel payloads.

    ``(offset_x, offset_y)`` is where the sv background-box origin sits inside
    the sprite canvas, so pasting the canvas origin at ``(box_x1 - offset_x,
    box_y1 - offset_y)`` reproduces sv's drawing at ``box_xyxy`` exactly. For
    an interior sprite the offsets both equal the measurement margin; for a
    frame-clipped variant the canvas edges coincide with the frame edges on
    the clipped sides (cv2's anti-aliased rasterisation treats strokes cut by
    the canvas border differently from uncut ones, so the border must sit
    exactly where sv's frame border sits).
    """

    __slots__ = (
        "offset_x",
        "offset_y",
        "rows",
        "cols",
        "row_min",
        "row_max",
        "col_min",
        "col_max",
        "colors_dev",
        "solid",
        "_flat_by_width",
        "_pending",
    )

    def __init__(
        self,
        offset_x: int,
        offset_y: int,
        rows: np.ndarray,
        cols: np.ndarray,
        colors_dev: torch.Tensor,
    ):
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.rows = rows  # (K,) int32, canvas-relative
        self.cols = cols  # (K,) int32, canvas-relative
        self.row_min = int(rows.min()) if rows.size else 0
        self.row_max = int(rows.max()) if rows.size else -1
        self.col_min = int(cols.min()) if cols.size else 0
        self.col_max = int(cols.max()) if cols.size else -1
        self.colors_dev = colors_dev  # (K, 3) uint8 RGB on the pipeline device
        # True when the opaque pixels are exactly their bounding rectangle,
        # listed in row-major order (sv's square-cornered background): pixel
        # ``k`` then sits at ``(row_min + k // columns, col_min + k %
        # columns)`` with its color at ``colors_dev[k]`` — the layout the
        # fused paste kernel reads. Rounded backgrounds are not solid.
        self.solid = _is_solid_rectangle(rows, cols, colors_dev)
        self._flat_by_width: dict = {}
        # (pinned staging tensor, recorded event) pairs for this sprite's
        # in-flight non-blocking uploads: the pinned source provably outlives
        # the async copy — dropped only once the event has fired.
        self._pending: List = []

    @property
    def pixel_count(self) -> int:
        return int(self.rows.shape[0])

    def _release_completed_staging(self) -> None:
        """Drop pinned staging buffers whose uploads provably executed (their
        recorded events query True). Never blocks; events recorded on one
        stream fire in order, so popping from the front suffices."""
        while self._pending and self._pending[0][1].query():
            self._pending.pop(0)

    def flat_template(self, frame_width: int) -> torch.Tensor:
        """Device-resident ``rows * frame_width + cols`` template, cached per
        frame width (streams keep a constant width, so this is a one-time
        staged non-blocking upload — a pageable ``.to(device)`` here would
        drain the queued viz kernels). Callers must add the paste offset out
        of place — the cached tensor is shared across frames."""
        self._release_completed_staging()
        flat = self._flat_by_width.get(frame_width)
        if flat is None:
            flat_np = self.rows.astype(np.int64) * frame_width + self.cols.astype(
                np.int64
            )
            flat = staged_upload(flat_np, self.colors_dev.device, self._pending)
            self._flat_by_width[frame_width] = flat
        return flat


def _is_solid_rectangle(
    rows: np.ndarray, cols: np.ndarray, colors_dev: torch.Tensor
) -> bool:
    count = int(rows.shape[0])
    if count == 0:
        return False
    first_row, first_col = int(rows.min()), int(cols.min())
    row_count = int(rows.max()) - first_row + 1
    col_count = int(cols.max()) - first_col + 1
    if row_count * col_count != count:
        return False
    position = (rows.astype(np.int64) - first_row) * col_count + (
        cols.astype(np.int64) - first_col
    )
    if not np.array_equal(position, np.arange(count, dtype=np.int64)):
        return False
    return (
        colors_dev.dtype == torch.uint8
        and tuple(colors_dev.shape) == (count, 3)
        and colors_dev.is_contiguous()
    )


def _draw_label_patch(
    canvas: np.ndarray,
    box_xyxy: Tuple[int, int, int, int],
    lines: List[str],
    text_color_bgr: Tuple[int, int, int],
    background_color_bgr: Tuple[int, int, int],
    text_scale: float,
    text_thickness: int,
    text_padding: int,
    border_radius: int,
) -> None:
    """The exact per-label draw sequence of ``sv.LabelAnnotator`` (supervision
    0.29.0, ``annotators/core.py``): ``draw_rounded_rectangle`` (line 1437 —
    two filled rectangles + four filled circles, radius clipped to
    ``min(width, height) // 2``) followed by the multiline ``cv2.putText``
    loop of ``_draw_labels`` (line 1355 — empty lines advance by the height of
    ``"Tg"`` without drawing). cv2 rasterisation is invariant under integer
    translation, so drawing at the canvas-local box and pasting equals drawing
    at the scene-global box."""
    x1, y1, x2, y2 = box_xyxy
    width = x2 - x1
    height = y2 - y1
    radius = min(border_radius, min(width, height) // 2)
    cv2.rectangle(
        canvas, (x1 + radius, y1), (x2 - radius, y2), background_color_bgr, -1
    )
    cv2.rectangle(
        canvas, (x1, y1 + radius), (x2, y2 - radius), background_color_bgr, -1
    )
    for center in (
        (x1 + radius, y1 + radius),
        (x2 - radius, y1 + radius),
        (x1 + radius, y2 - radius),
        (x2 - radius, y2 - radius),
    ):
        cv2.circle(canvas, center, radius, background_color_bgr, -1)
    current_y = y1 + text_padding
    for line in lines:
        # sv measures "Tg" (a string with ascender + descender) to advance
        # over empty lines, and the line itself otherwise.
        text_h = cv2.getTextSize(
            line if line else "Tg", _CV2_FONT, text_scale, text_thickness
        )[0][1]
        if line:
            cv2.putText(
                img=canvas,
                text=line,
                org=(x1 + text_padding, current_y + text_h),
                fontFace=_CV2_FONT,
                fontScale=text_scale,
                color=text_color_bgr,
                thickness=text_thickness,
                lineType=cv2.LINE_AA,
            )
        current_y += text_h + text_padding


def render_label_sprite(
    measurement: _LabelMeasurement,
    text_color_bgr: Tuple[int, int, int],
    background_color_bgr: Tuple[int, int, int],
    text_scale: float,
    text_thickness: int,
    text_padding: int,
    border_radius: int,
    device: torch.device,
    box_in_canvas: Tuple[int, int, int, int],
    canvas_hw: Tuple[int, int],
    frame_edge_sides: Tuple[bool, bool, bool, bool],
) -> _LabelSprite:
    """Render one label patch with sv's exact draw calls and extract its
    scene-independent pixels.

    The patch is drawn twice with identical calls — once over a black canvas,
    once over a white one. Pixels where the two renders agree are fully
    determined by the drawing (opaque); pixels where they differ depend on
    what is underneath: either never touched (transparent — sv leaves the
    scene) or touched by anti-aliased text ink *outside* the opaque background
    (sv blends that ink with the scene — not representable by a cached sprite,
    so ``SceneDependentLabelError`` sends the block to the sv path).

    ``box_in_canvas`` places the sv background box inside the canvas. On sides
    marked in ``frame_edge_sides`` (left, top, right, bottom) the caller
    aligned the canvas edge with the *frame* edge, so cv2 clips exactly where
    sv would — cv2's AA rasterisation of a stroke cut by the canvas border
    differs from an uncut stroke, so an edge-crossing label must be rendered
    against the identical border. The remaining sides carry a ``margin``-wide
    border that provably contains all reachable ink; if ink still lands on
    such a border ring the sprite is refused rather than silently clipped
    where sv would have drawn.
    """
    canvas_h, canvas_w = canvas_hw
    on_black = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    on_white = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    for canvas in (on_black, on_white):
        _draw_label_patch(
            canvas=canvas,
            box_xyxy=box_in_canvas,
            lines=measurement.lines,
            text_color_bgr=text_color_bgr,
            background_color_bgr=background_color_bgr,
            text_scale=text_scale,
            text_thickness=text_thickness,
            text_padding=text_padding,
            border_radius=border_radius,
        )
    opaque = (on_black == on_white).all(axis=2)
    touched = opaque | (on_black != 0).any(axis=2) | (on_white != 255).any(axis=2)
    left_edge, top_edge, right_edge, bottom_edge = frame_edge_sides
    if (
        (not top_edge and touched[0].any())
        or (not bottom_edge and touched[-1].any())
        or (not left_edge and touched[:, 0].any())
        or (not right_edge and touched[:, -1].any())
    ):
        raise SceneDependentLabelError(
            "label ink reaches the sprite canvas border on a side that is not "
            "a frame edge"
        )
    if (touched & ~opaque).any():
        raise SceneDependentLabelError(
            "anti-aliased label text escapes the opaque background patch "
            "(text_padding too small for the font extent, or border_radius "
            "cutting under the text); sv blends such ink with the scene, "
            "which a cached sprite cannot reproduce"
        )
    rows, cols = np.nonzero(opaque)
    colors_rgb = np.ascontiguousarray(on_black[rows, cols][:, ::-1])  # BGR -> RGB
    # Cache-miss pixel payload: staged through pinned memory + a non-blocking
    # copy (a pageable upload would synchronize the stream and drain queued
    # viz kernels — measured 55-62 ms per miss on Jetson under load); the
    # staging buffer is parked on the sprite until its event fires.
    pending: List = []
    colors_dev = staged_upload(colors_rgb, device, pending)
    sprite = _LabelSprite(
        offset_x=int(box_in_canvas[0]),
        offset_y=int(box_in_canvas[1]),
        rows=rows.astype(np.int32),
        cols=cols.astype(np.int32),
        colors_dev=colors_dev,
    )
    sprite._pending.extend(pending)
    return sprite


class _SpriteColorAtlas:
    """Sprite colors of recent frames in one device buffer, for the fused
    paste.

    The fused kernel reads every label's colors from one buffer. Building it
    per frame (one concatenation of the cached color tensors) costs a kernel
    launch; the atlas keeps the buffer between frames, so a frame whose
    sprites are all in it costs none. A frame with a sprite the atlas lacks
    rebuilds it with one concatenation: of the sprites it holds plus the new
    ones while that stays within the bounds above, otherwise of that frame's
    sprites alone. A label vocabulary that is stable settles after a few
    frames; one that changes every frame costs the one concatenation per
    frame it always did.

    A buffer is never written after it is built, so a kernel already queued
    keeps reading the bytes it was launched with, and the whole state is
    swapped in one assignment. The atlas holds its sprites, so the ``id`` of
    a sprite in it cannot be reused by another object.
    """

    __slots__ = ("_state",)

    def __init__(self):
        # (buffer, offset of each sprite's first byte by id(sprite), sprites,
        #  bytes in the buffer)
        self._state: Optional[
            Tuple[torch.Tensor, Dict[int, int], List["_LabelSprite"], int]
        ] = None

    def locate(
        self, wanted: List["_LabelSprite"], device: torch.device
    ) -> Optional[Tuple[torch.Tensor, Dict[int, int], int]]:
        """``(buffer, offsets by id(sprite), bytes in the buffer)`` covering
        the frame's distinct sprites ``wanted``, or None when one of them
        lives on another device than the frame."""
        state = self._state
        if state is not None and state[0].device != device:
            state = None
        held = state[1] if state is not None else {}
        missing = [sprite for sprite in wanted if id(sprite) not in held]
        if state is not None and not missing:
            return state[0], state[1], state[3]
        for sprite in missing:
            if sprite.colors_dev.device != device:
                return None
        sprites = (state[2] if state is not None else []) + missing
        if (
            len(sprites) > _COLOR_ATLAS_MAX_SPRITES
            or sum(3 * sprite.pixel_count for sprite in sprites)
            > _COLOR_ATLAS_MAX_BYTES
        ):
            sprites = list(wanted)
        offsets: Dict[int, int] = {}
        total = 0
        for sprite in sprites:
            offsets[id(sprite)] = total
            total += 3 * sprite.pixel_count
        parts = [sprite.colors_dev for sprite in sprites]
        buffer = torch.cat(parts) if len(parts) > 1 else parts[0]
        self._state = (buffer, offsets, sprites, total)
        return buffer, offsets, total


def gpu_paste_label_sprites(
    scene_chw: torch.Tensor,
    sprites: List[_LabelSprite],
    canvas_origins: List[Tuple[int, int]],
    table_ring: Optional[PinnedSlabRing] = None,
    color_atlas: Optional[_SpriteColorAtlas] = None,
) -> torch.Tensor:
    """Composite pre-rendered label sprites into a CHW RGB uint8 tensor, in
    place, with a device-op budget that is flat in the label count.

    A per-label paste loop is dispatch-bound on Jetson (the bbox painter in
    this package measured 43 ms @ 50 boxes for a per-box loop), so all labels
    land in ONE indexed store:

    1. Host: per label, the cached flat-index template (device-resident, see
       ``_LabelSprite.flat_template``) is selected and its scalar paste offset
       computed from the sprite's canvas origin — the cached color tensor is
       reused untouched, so a cache-hit frame does no per-pixel host work and
       no pixel-payload H2D at all.
    2. One packed upload of the per-label (offset, length) table, staged
       through ``table_ring`` (the block's pinned slab ring) as a single
       NON-BLOCKING copy — a pageable upload here follows cudaMemcpy
       semantics and drains every queued kernel first (measured 62-65 ms per
       first label of a batch on Jetson behind the mask compositor). Then one
       ``repeat_interleave`` expansion, one ``cat`` + offset add — flat pixel
       indices for every sprite pixel of every label. Ring-less direct calls
       stage through a one-shot pinned buffer instead
       (``staged_upload``).
    3. sv draws labels sequentially, so a later label's patch overwrites an
       earlier one. When the pasted rectangles overlap, that order is
       reproduced deterministically with a ``scatter_reduce_(amax)`` of the
       global pixel position (ascending in label order) followed by a winner
       gather — the same later-wins resolution the bbox painter uses.
       Disjoint labels (the common case) skip it.
    4. One final indexed store. This is the ONLY write to ``scene_chw``: any
       failure before it leaves the scene untouched, so the block's sv
       fallback can never double-draw a partially annotated frame (and the
       paste is an opaque overwrite, hence idempotent, unlike a blend).

    No ``.contiguous()`` is taken: ``.view`` raises on a non-contiguous scene
    (routing to the sv fallback) rather than silently writing into a copy —
    ``copy_image=False`` must mutate the caller's storage.

    Every sprite pixel must land inside the frame at its origin (the caller
    picked an interior sprite whose pixel bounds fit, or a frame-clipped
    variant whose canvas lies inside the frame); a violation raises before
    anything is written.

    The steps above are the torch paste (``_paste_label_sprites_torch``). On
    a CUDA frame with Triton installed, a frame whose sprites are all solid
    rectangles (square-cornered backgrounds, the default) is pasted by the
    fused paste instead (``_paste_label_sprites_fused``): one small table
    upload and one kernel launch, with the same bytes as the torch paste.
    The kernel reads the colors from ``color_atlas`` (the block's
    ``_SpriteColorAtlas``), which costs one more launch only on a frame that
    brings a sprite the atlas lacks; without an atlas every call builds its
    own. Every kernel launch costs host CPU (most of all in a sandboxed
    runtime), so one launch instead of about ten is the saving. Any failure
    to compile or launch the kernel is logged once and leaves the fused
    paste off.
    """
    height, width = int(scene_chw.shape[1]), int(scene_chw.shape[2])
    pieces: List[Tuple[_LabelSprite, int, int]] = []
    all_solid = True
    for sprite, (origin_x, origin_y) in zip(sprites, canvas_origins):
        if sprite.pixel_count == 0:
            continue
        if (
            origin_x + sprite.col_min < 0
            or origin_y + sprite.row_min < 0
            or origin_x + sprite.col_max >= width
            or origin_y + sprite.row_max >= height
        ):
            raise ValueError("label sprite pixels fall outside the frame")
        pieces.append((sprite, origin_x, origin_y))
        all_solid = all_solid and sprite.solid
    if not pieces:
        return scene_chw
    launcher = _LABEL_ROW_LAUNCHER
    if (
        all_solid
        and launcher is not None
        and launcher.usable
        and len(pieces) <= _FUSED_MAX_LABELS
        and frame_fits_fused_kernel(scene_chw)
    ):
        try:
            if _paste_label_sprites_fused(
                scene_chw, pieces, table_ring, color_atlas, launcher
            ):
                return scene_chw
        except Exception as fused_error:
            # Either nothing was pasted or the torch paste stores the same
            # opaque pixels again: falling back is always safe.
            launcher.disable(f"{type(fused_error).__name__}: {fused_error}")
            logger.warning(
                "Label Visualization: the fused Triton label paste failed "
                "(%s); the torch paste is used from now on.",
                fused_error,
            )
    return _paste_label_sprites_torch(scene_chw, pieces, table_ring)


def _pack_label_rectangles(
    tops: List[int],
    lefts: List[int],
    row_counts: List[int],
    col_counts: List[int],
    sources: List[int],
) -> Tuple[np.ndarray, int]:
    """Host half of the fused label paste: the int64 table the kernel reads.

    Layout, ``n`` labels:

    * ``[0, 5n)`` as ``[field, label]``: first row and first column in the
      frame, rows, columns, and the offset of the label's first color byte
      in the colors buffer;
    * ``[5n, 5n + n * words)`` overlap bits, present only when two labels
      overlap: bit ``j`` of label ``i``'s ``words`` 64-bit words is set when
      the rectangles of labels ``i`` and ``j`` intersect.

    Returns ``(table, words)``.
    """
    rectangles = np.array(
        [tops, lefts, row_counts, col_counts, sources], dtype=np.int64
    )
    n = int(rectangles.shape[1])
    words = 0
    if n > 1:
        # int32 halves the cost of the n x n comparison.
        firsts = rectangles[:2].astype(np.int32)
        ends = firsts + rectangles[2:4].astype(np.int32)
        begins_before = firsts[:, :, None] < ends[:, None, :]
        touching = begins_before[0] & begins_before[1]
        overlapping = touching & touching.T
        if np.count_nonzero(overlapping) > n:  # the diagonal is always set
            words = (n + 63) // 64
    first_bits = _LABEL_TABLE_ENTRIES * n
    table = np.empty(first_bits + n * words, dtype=np.int64)
    table[:first_bits] = rectangles.reshape(-1)
    if words:
        table[first_bits:] = overlap_bit_words(overlapping)
    return table, words


def _paste_label_sprites_fused(
    scene_chw: torch.Tensor,
    pieces: List[Tuple[_LabelSprite, int, int]],
    table_ring: Optional[PinnedSlabRing],
    color_atlas: Optional[_SpriteColorAtlas],
    launcher: FusedKernelLauncher,
) -> bool:
    """Paste solid-rectangle sprites with one kernel launch.

    Labels sharing a sprite share its bytes in the atlas buffer. Returns
    False, before anything is written, when the frame is left to the torch
    paste after all.
    """
    device = scene_chw.device
    distinct: Dict[int, _LabelSprite] = {}
    for sprite, _, _ in pieces:
        distinct[id(sprite)] = sprite
    if color_atlas is None:
        color_atlas = _SpriteColorAtlas()
    located = color_atlas.locate(list(distinct.values()), device)
    if located is None:
        return False
    colors, source_of, color_bytes = located
    if color_bytes >= 2**31:
        return False  # the kernel is handed the buffer size as an int32
    tops: List[int] = []
    lefts: List[int] = []
    row_counts: List[int] = []
    col_counts: List[int] = []
    sources: List[int] = []
    most_rows = most_cols = 0
    for sprite, origin_x, origin_y in pieces:
        row_count = sprite.row_max - sprite.row_min + 1
        col_count = sprite.col_max - sprite.col_min + 1
        tops.append(origin_y + sprite.row_min)
        lefts.append(origin_x + sprite.col_min)
        row_counts.append(row_count)
        col_counts.append(col_count)
        sources.append(source_of[id(sprite)])
        if row_count > most_rows:
            most_rows = row_count
        if col_count > most_cols:
            most_cols = col_count
    table, words = _pack_label_rectangles(tops, lefts, row_counts, col_counts, sources)
    if table_ring is not None:
        table_dev = table_ring.upload_int64(table, device)
    else:
        table_dev = staged_upload(table, device)
    grid = (
        len(pieces),
        most_rows,
        (most_cols + _LABEL_BLOCK - 1) // _LABEL_BLOCK,
    )
    launcher.launch(
        grid,
        (scene_chw, colors, table_dev),
        (
            len(pieces),
            int(scene_chw.shape[1]),
            int(scene_chw.shape[2]),
            words,
            color_bytes,
        ),
    )
    return True


def _paste_label_sprites_torch(
    scene_chw: torch.Tensor,
    placed: List[Tuple[_LabelSprite, int, int]],
    table_ring: Optional[PinnedSlabRing] = None,
) -> torch.Tensor:
    """The torch paste behind ``gpu_paste_label_sprites`` (steps 1-4 of its
    docstring): every device and every sprite shape, and the reference the
    fused kernel must match byte for byte. ``placed`` are the non-empty
    sprites with their canvas origins, already checked to lie in the frame."""
    device = scene_chw.device
    height, width = int(scene_chw.shape[1]), int(scene_chw.shape[2])
    flat_parts: List[torch.Tensor] = []
    color_parts: List[torch.Tensor] = []
    piece_offsets: List[int] = []
    piece_lengths: List[int] = []
    piece_rects: List[Tuple[int, int, int, int]] = []
    for sprite, origin_x, origin_y in placed:
        flat_parts.append(sprite.flat_template(width))
        color_parts.append(sprite.colors_dev)
        piece_offsets.append(origin_y * width + origin_x)
        piece_lengths.append(sprite.pixel_count)
        piece_rects.append(
            (
                origin_x + sprite.col_min,
                origin_y + sprite.row_min,
                origin_x + sprite.col_max + 1,
                origin_y + sprite.row_max + 1,
            )
        )
    pieces = len(flat_parts)
    total = int(sum(piece_lengths))
    packed_host = np.empty(2 * pieces, dtype=np.int64)
    packed_host[:pieces] = piece_offsets
    packed_host[pieces:] = piece_lengths
    if table_ring is not None:
        packed = table_ring.upload_int64(packed_host, device)
    else:
        packed = staged_upload(packed_host, device)
    offsets_t, lengths_t = packed[:pieces], packed[pieces : 2 * pieces]
    piece_of_px = torch.repeat_interleave(
        torch.arange(pieces, device=device), lengths_t, output_size=total
    )
    flat = torch.cat(flat_parts) if pieces > 1 else flat_parts[0]
    flat = flat + offsets_t[piece_of_px]
    colors = torch.cat(color_parts) if pieces > 1 else color_parts[0]
    # Pairwise overlap test of the pasted (frame-clipped) canvas rectangles:
    # disjoint labels make every pixel its own winner, so owner resolution is
    # skipped. Conservative (canvas margins are mostly transparent), which
    # only costs the extra pass, never correctness.
    rect = np.asarray(piece_rects, dtype=np.int64)
    inter_x = np.maximum(rect[:, 0][:, None], rect[:, 0][None, :]) < np.minimum(
        rect[:, 2][:, None], rect[:, 2][None, :]
    )
    inter_y = np.maximum(rect[:, 1][:, None], rect[:, 1][None, :]) < np.minimum(
        rect[:, 3][:, None], rect[:, 3][None, :]
    )
    labels_overlap = int((inter_x & inter_y).sum()) > pieces  # diagonal always True
    if labels_overlap:
        # Later-label-wins ownership, provably in [0, total) for any
        # duplication pattern (see resolve_overlap_winners for why the
        # previous empty + include_self=False formulation was retired).
        order = torch.arange(total, device=device, dtype=torch.int32)
        winners = resolve_overlap_winners(
            flat, order, num_cells=height * width, num_candidates=total
        )
        colors = colors[winners]
    scene_chw.view(3, -1)[:, flat] = colors.t()
    return scene_chw
