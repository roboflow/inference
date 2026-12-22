"""Tensor drawing primitives shared by Workflows V1 and V2."""

from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from supervision.annotators.utils import wrap_text
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    resolve_overlap_winners,
)

_CV2_FONT = cv2.FONT_HERSHEY_SIMPLEX


#: Slots in the per-block pinned staging ring for the per-frame paste tables.
#: Must be >= 2x the pipeline batch size: on slot reuse the previous copy from
#: that slot was enqueued a whole batch (one model step) earlier, so its event
#: has fired long before the slot comes around again — the reuse-wait below is
#: a pathological-backpressure guard, never the steady state.
_TABLE_RING_DEPTH = 8

#: Initial per-slot slab capacity (int64 elements). Covers 32 labels per frame
#: (2 table entries per label); grown geometrically on capacity misses.
_TABLE_SLAB_MIN_CAPACITY = 64


def _staged_upload(
    host_values: np.ndarray,
    device: torch.device,
    pending: Optional[List[Tuple[torch.Tensor, "torch.cuda.Event"]]] = None,
) -> torch.Tensor:
    """One-shot host→device upload that never drains the device queue.

    A pageable ``torch.from_numpy(...).to(device)`` follows cudaMemcpy
    semantics: the driver first waits for every kernel already queued on the
    stream before the bytes move (measured 55-65 ms per first label upload of
    a batch on Jetson, queued behind the mask-composite kernels). Staging
    through pinned memory with ``copy_(non_blocking=True)`` enqueues the
    transfer asynchronously instead.

    On CUDA the pinned staging tensor plus a recorded event is appended to
    ``pending`` so the caller provably keeps the host memory intact until the
    copy has executed (entries may be dropped only once ``event.query()`` is
    True). Callers that pass no ``pending`` (the ring-less direct-call path of
    ``gpu_paste_label_sprites``) fall back on torch's caching host allocator,
    which event-guards a freed pinned block internally before reusing it —
    safe, just not explicit.

    On CPU devices there is nothing to pin and the copy is a plain memcpy,
    but the identical ``copy_(..., non_blocking=True)`` is still dispatched
    (a same-device ``.to`` would short-circuit without dispatching) so the op
    trace carries the flag on every platform — the viz-phase transfer audit
    asserts it on the CPU test host too.
    """
    source = torch.from_numpy(np.ascontiguousarray(host_values))
    if device.type == "cuda":
        source = source.pin_memory()
    staged = torch.empty(tuple(source.shape), dtype=source.dtype, device=device)
    staged.copy_(source, non_blocking=True)
    if device.type == "cuda" and pending is not None:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        pending.append((source, event))
    return staged


class _TableRingSlot:
    __slots__ = ("host_slab", "host_view", "device_slab", "event", "capacity")

    def __init__(self):
        self.host_slab: Optional[torch.Tensor] = None
        self.host_view: Optional[np.ndarray] = None
        self.device_slab: Optional[torch.Tensor] = None
        self.event = None
        self.capacity = 0


class PinnedSlabRing:
    """Reusable pinned staging ring for the per-frame packed paste tables.

    Every warm-path ``gpu_paste_label_sprites`` call uploads one small int64
    table (the per-label paste offsets + lengths). Uploading it as a pageable
    copy would synchronize the stream (see ``_staged_upload``); allocating and
    pinning a fresh buffer per frame would thrash the pinned allocator. This
    ring keeps ``depth`` pre-pinned host slabs, each paired with a same-size
    device slab and a reuse event. ``upload_int64``:

    1. takes the next slot round-robin;
    2. waits on the slot's recorded event ONLY when the copy issued on the
       slot's previous use has not executed yet (``event.query()`` False) —
       with ``depth`` >= 2x the pipeline batch size that copy ran during an
       earlier model step, so the wait is a pathological-backpressure guard,
       never the steady state;
    3. grows the slab geometrically on a capacity miss (rare realloc, then
       re-pin — safe because step 2 just proved no copy is in flight from the
       old slab);
    4. writes the table into the pinned host slab (a plain numpy write, no
       torch dispatch) and enqueues ONE full-slab ``copy_(non_blocking=True)``
       into the device slab, then records the slot's event behind it.

    The returned device slab is safe for consumers enqueued later on the same
    stream (stream order puts the copy before them); the recorded event only
    guards the HOST slab against being overwritten while its copy is pending.
    On CPU devices pinning and events are skipped entirely — plain tensors and
    the same single ``copy_`` (still flagged ``non_blocking=True``), so the
    code runs identically on the CPU test host.
    """

    __slots__ = ("_depth", "_min_capacity", "_slots", "_cursor", "_initialised")

    def __init__(
        self,
        depth: int = _TABLE_RING_DEPTH,
        min_capacity: int = _TABLE_SLAB_MIN_CAPACITY,
    ):
        self._depth = int(depth)
        self._min_capacity = int(min_capacity)
        self._slots = [_TableRingSlot() for _ in range(self._depth)]
        self._cursor = 0
        self._initialised = False

    def _ensure_slot(
        self, slot: _TableRingSlot, needed: int, device: torch.device
    ) -> None:
        if (
            slot.device_slab is not None
            and slot.capacity >= needed
            and slot.device_slab.device == device
        ):
            return
        capacity = max(self._min_capacity, slot.capacity)
        while capacity < needed:
            capacity *= 2
        pin = device.type == "cuda"
        slot.host_slab = torch.empty(capacity, dtype=torch.int64, pin_memory=pin)
        slot.host_view = slot.host_slab.numpy()
        slot.device_slab = torch.empty(capacity, dtype=torch.int64, device=device)
        slot.capacity = capacity
        slot.event = None

    def upload_int64(self, values: np.ndarray, device: torch.device) -> torch.Tensor:
        """Stage 1-D int64 ``values`` and return the slot's device slab (its
        first ``len(values)`` elements hold the table; callers slice it)."""
        slot = self._slots[self._cursor]
        self._cursor = (self._cursor + 1) % self._depth
        if slot.event is not None and not slot.event.query():
            # Pathological backpressure only (the device is more than a whole
            # ring — >= 2 batches — behind the host); steady state never waits.
            slot.event.synchronize()
        needed = int(values.shape[0])
        if not self._initialised:
            # First touch sizes EVERY slot so steady-state frames (any ring
            # phase) never dispatch an allocation.
            for other in self._slots:
                self._ensure_slot(other, needed, device)
            self._initialised = True
        else:
            self._ensure_slot(slot, needed, device)
        slot.host_view[:needed] = values
        slot.device_slab.copy_(slot.host_slab, non_blocking=True)
        if device.type == "cuda":
            if slot.event is None:
                slot.event = torch.cuda.Event()
            slot.event.record(torch.cuda.current_stream(device))
        return slot.device_slab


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
            flat = _staged_upload(flat_np, self.colors_dev.device, self._pending)
            self._flat_by_width[frame_width] = flat
        return flat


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
    colors_dev = _staged_upload(colors_rgb, device, pending)
    sprite = _LabelSprite(
        offset_x=int(box_in_canvas[0]),
        offset_y=int(box_in_canvas[1]),
        rows=rows.astype(np.int32),
        cols=cols.astype(np.int32),
        colors_dev=colors_dev,
    )
    sprite._pending.extend(pending)
    return sprite


def gpu_paste_label_sprites(
    scene_chw: torch.Tensor,
    sprites: List[_LabelSprite],
    canvas_origins: List[Tuple[int, int]],
    table_ring: Optional[PinnedSlabRing] = None,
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
       (``_staged_upload``).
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
    """
    device = scene_chw.device
    height, width = int(scene_chw.shape[1]), int(scene_chw.shape[2])
    flat_parts: List[torch.Tensor] = []
    color_parts: List[torch.Tensor] = []
    piece_offsets: List[int] = []
    piece_lengths: List[int] = []
    piece_rects: List[Tuple[int, int, int, int]] = []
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
    if not flat_parts:
        return scene_chw
    pieces = len(flat_parts)
    total = int(sum(piece_lengths))
    packed_host = np.empty(2 * pieces, dtype=np.int64)
    packed_host[:pieces] = piece_offsets
    packed_host[pieces:] = piece_lengths
    if table_ring is not None:
        packed = table_ring.upload_int64(packed_host, device)
    else:
        packed = _staged_upload(packed_host, device)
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
