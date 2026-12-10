import logging
from functools import lru_cache
from typing import Dict, List, Literal, Optional, Tuple, Type, Union

import numpy as np
import supervision as sv
import torch
from pydantic import ConfigDict, Field
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
    read_host_mirror,
    split_key_point_prediction,
)
from roboflow_workflows.core_steps.visualizations.common.base_colorable_tensor import (
    ColorableVisualizationBlock,
    ColorableVisualizationManifest,
)
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    OUTPUT_IMAGE_KEY,
    empty_predictions_passthrough,
    resolve_overlap_winners,
    to_supervision_for_annotation,
)
from roboflow_workflows.core_steps.visualizations.common.device_staging import (
    PinnedSlabRing,
    staged_upload,
)
from roboflow_workflows.core_steps.visualizations.common.triton_launch import (
    TRITON_AVAILABLE,
    FusedKernelLauncher,
    tl,
    triton,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    INTEGER_KIND,
    FloatZeroToOne,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlockManifest,
)

logger = get_logger(__name__)

_EMPTY_I64 = np.zeros(0, dtype=np.int64)

TYPE: str = "roboflow_core/bounding_box_visualization@v1"
SHORT_DESCRIPTION = "Draw a box around detected objects in an image."
LONG_DESCRIPTION = """
Draw bounding boxes around detected objects in an image, with customizable colors, thickness, and corner roundness.

## How This Block Works

This block takes an image and detection predictions (from object detection, instance segmentation, or keypoint detection models) and draws rectangular bounding boxes around each detected object. The block:

1. Takes an image and predictions as input
2. Applies color styling based on the selected color palette, with colors assigned by class, index, or track ID
3. Draws bounding boxes using Supervision's BoxAnnotator (for square corners) or RoundBoxAnnotator (for rounded corners) based on the roundness setting
4. Applies the specified box thickness to control the line width of the bounding boxes
5. Returns an annotated image with bounding boxes overlaid on the original image

The block supports various color palettes (default, Roboflow, Matplotlib palettes, or custom colors) and can color boxes based on detection class, index, or tracker ID. When roundness is set to 0, square corners are used; when roundness is greater than 0, rounded corners are applied for a softer visual appearance. You can choose whether to modify the original image or create a copy for visualization, which is useful when stacking multiple visualization blocks.

## Common Use Cases

- **Model Validation and Debugging**: Visualize detection results to verify model performance, check bounding box accuracy, identify false positives or false negatives, and debug model outputs
- **Results Presentation**: Create annotated images for reports, dashboards, or presentations showing what objects were detected in images or video frames
- **Quality Control**: Overlay bounding boxes on production line images to visualize detected defects, products, or components for quality assurance workflows
- **Monitoring and Alerting**: Generate visual outputs showing detected objects for security monitoring, surveillance systems, or compliance tracking with annotated evidence
- **Training Data Review**: Review and validate training datasets by visualizing annotations and bounding boxes to ensure labeling accuracy and consistency
- **Interactive Applications**: Create user interfaces that display real-time detection results with bounding boxes for object tracking, counting, or identification applications

## Connecting to Other Blocks

The annotated image from this block can be connected to:

- **Other visualization blocks** (e.g., Label Visualization, Polygon Visualization, Mask Visualization) to stack multiple annotations on the same image for comprehensive visualization
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload) to save annotated images for documentation, archiving, or training data preparation
- **Webhook blocks** to send visualized results to external systems, APIs, or web applications for display in dashboards or monitoring tools
- **Notification blocks** (e.g., Email Notification, Slack Notification) to send annotated images as visual evidence in alerts or reports
- **Video output blocks** to create annotated video streams or recordings with bounding boxes for live monitoring or post-processing analysis
"""


@lru_cache(maxsize=256)
def _quarter_arc_offsets(radius: int, thickness: int) -> Tuple[np.ndarray, np.ndarray]:
    """(dy, dx) pixel offsets of a top-left quarter ring around an arc
    center — a `thickness`-wide annulus at `radius`. Mirrored by sign for
    the other three corners. Cached per (radius, thickness) across frames."""
    outer = thickness // 2
    span = radius + outer
    yy, xx = np.mgrid[-span:1, -span:1]
    dist = np.sqrt(yy**2 + xx**2)
    ring = (dist >= radius - (thickness - 1 - outer) - 0.5) & (
        dist <= radius + outer + 0.5
    )
    return yy[ring].astype(np.int64), xx[ring].astype(np.int64)


#: Pixels one kernel program covers along a band's long side.
_BAND_BLOCK = 256

#: Thickest border the fused kernel draws (one grid layer per border line);
#: thicker borders keep the torch painter.
_FUSED_MAX_THICKNESS = 64

#: Most boxes the fused kernel takes in one frame; larger frames keep the
#: torch painter. Bounds the overlap bit matrix (boxes x boxes / 64 table
#: entries) and the loop a kernel program runs over it.
_FUSED_MAX_BOXES = 1024

#: Table entries per box ahead of the overlap bits: 4 bands x 4 coordinates
#: and 3 color channels.
_BOX_TABLE_ENTRIES = 19

#: Initial slab capacity (int64 elements) of the block's staging ring: 53
#: boxes (overlapping or not) before the first regrow.
_BOX_TABLE_MIN_CAPACITY = 1024

#: For each band (top, bottom, left, right) and each of its coordinates
#: (first row, first column, last row, last column): the box corner
#: coordinate it is measured from, as an index into (x1, y1, x2, y2).
_BAND_CORNER = np.array([[1, 0, 1, 2], [3, 0, 3, 2], [1, 0, 3, 0], [1, 2, 3, 2]])

_NOTHING_TO_PAINT = object()

_BOX_BAND_LAUNCHER: Optional[FusedKernelLauncher] = None

if TRITON_AVAILABLE:
    try:

        @triton.jit(do_not_specialize=["num_boxes", "height", "width", "overlap_words"])
        def _draw_box_bands_kernel(
            scene_ptr,
            table_ptr,
            num_boxes,
            height,
            width,
            overlap_words,
            BLOCK: tl.constexpr,
        ):
            # One program paints up to BLOCK pixels of one line of one band.
            # grid = (4 * num_boxes, chunks along the band, thickness).
            band = tl.program_id(0)
            chunk = tl.program_id(1)
            line = tl.program_id(2)
            kind = band // num_boxes  # 0 top, 1 bottom, 2 left, 3 right
            box = band - kind * num_boxes
            rect = table_ptr + kind * 4 * num_boxes + box
            # The host validated these; clamping again keeps every store
            # inside the frame whatever the table holds.
            top = tl.maximum(tl.load(rect).to(tl.int32), 0)
            left = tl.maximum(tl.load(rect + num_boxes).to(tl.int32), 0)
            bottom = tl.minimum(tl.load(rect + 2 * num_boxes).to(tl.int32), height - 1)
            right = tl.minimum(tl.load(rect + 3 * num_boxes).to(tl.int32), width - 1)
            # The segment of the band this program paints: one pixel wide
            # across the band, up to BLOCK pixels along it.
            along_x = (kind < 2).to(tl.int32)
            along_y = 1 - along_x
            start = chunk * BLOCK
            seg_top = top + line * along_x + start * along_y
            seg_left = left + start * along_x + line * along_y
            seg_bottom = tl.minimum(bottom, seg_top + (BLOCK - 1) * along_y)
            seg_right = tl.minimum(right, seg_left + (BLOCK - 1) * along_x)
            if (seg_top <= seg_bottom) & (seg_left <= seg_right):
                steps = tl.arange(0, BLOCK)
                rows = seg_top + steps * along_y
                cols = seg_left + steps * along_x
                visible = (rows <= seg_bottom) & (cols <= seg_right)
                # Later box wins: drop every pixel that a band of a later,
                # overlapping box covers. That box paints it, so no two
                # programs ever store different values to one pixel and the
                # result does not depend on the order the programs run in.
                overlap_row = table_ptr + 19 * num_boxes + box * overlap_words
                # Set once one later band hides the whole segment; the rest
                # of the scan is then skipped (nothing is left to drop).
                hidden = line * 0
                for word_index in range((box + 1) // 64, overlap_words):
                    word = tl.load(overlap_row + word_index)
                    if word != 0:
                        for bit in range(64):
                            later = word_index * 64 + bit
                            overlaps = ((word >> bit) & 1) != 0
                            if (
                                overlaps
                                & (later > box)
                                & (later < num_boxes)
                                & (hidden == 0)
                            ):
                                # The later box's outer rectangle: top and
                                # left of its top band, bottom and right of
                                # its bottom band.
                                other = table_ptr + later
                                o_top = tl.load(other).to(tl.int32)
                                o_left = tl.load(other + num_boxes).to(tl.int32)
                                o_bottom = tl.load(other + 6 * num_boxes).to(tl.int32)
                                o_right = tl.load(other + 7 * num_boxes).to(tl.int32)
                                if (
                                    (o_top <= seg_bottom)
                                    & (o_bottom >= seg_top)
                                    & (o_left <= seg_right)
                                    & (o_right >= seg_left)
                                ):
                                    for other_kind in tl.static_range(4):
                                        o_rect = other + other_kind * 4 * num_boxes
                                        b_top = tl.load(o_rect).to(tl.int32)
                                        b_left = tl.load(o_rect + num_boxes).to(
                                            tl.int32
                                        )
                                        b_bottom = tl.load(o_rect + 2 * num_boxes).to(
                                            tl.int32
                                        )
                                        b_right = tl.load(o_rect + 3 * num_boxes).to(
                                            tl.int32
                                        )
                                        visible = visible & (
                                            (rows < b_top)
                                            | (rows > b_bottom)
                                            | (cols < b_left)
                                            | (cols > b_right)
                                        )
                                        hides_segment = (
                                            (b_top <= seg_top)
                                            & (b_bottom >= seg_bottom)
                                            & (b_left <= seg_left)
                                            & (b_right >= seg_right)
                                        )
                                        hidden = hidden | hides_segment.to(tl.int32)
                pixel = rows * width + cols
                plane = height * width
                color = table_ptr + 16 * num_boxes + box
                zeros = tl.zeros([BLOCK], dtype=tl.uint8)
                for channel in tl.static_range(3):
                    value = tl.load(color + channel * num_boxes).to(tl.uint8)
                    tl.store(
                        scene_ptr + channel * plane + pixel,
                        zeros + value,
                        mask=visible,
                    )

        _BOX_BAND_LAUNCHER = FusedKernelLauncher(
            _draw_box_bands_kernel, {"BLOCK": _BAND_BLOCK, "num_warps": 1}
        )
    except Exception as kernel_error:  # pragma: no cover - needs Triton
        logger.warning(
            "Bounding Box Visualization: the fused Triton box kernel could not "
            "be defined (%s); the torch painter is used instead.",
            kernel_error,
        )


@lru_cache(maxsize=64)
def _band_constants(
    thickness: int, height: int, width: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per (thickness, frame size): the offset of every band coordinate from
    its box corner, and the bounds every band coordinate is clipped to.

    A band extends ``thickness // 2`` outward from the box edge and the rest
    inward — the geometry of ``_draw_boxes_torch`` with square corners. First
    rows / columns are clipped to ``[0, size]`` and last rows / columns to
    ``[-1, size - 1]``: a band with any pixel in the frame is clipped exactly
    as the torch painter clips it, and a band without one stays empty (first
    past last) with every coordinate small enough for the device table.
    """
    outer = thickness // 2
    inner = thickness - 1 - outer
    offsets = np.array(
        [
            [-outer, -outer, inner, outer],  # top
            [-inner, -outer, outer, outer],  # bottom
            [0, -outer, 0, inner],  # left
            [0, -inner, 0, outer],  # right
        ],
        dtype=np.int64,
    ).reshape(4, 4, 1)
    lowest = np.array([0, 0, -1, -1], dtype=np.int64).reshape(4, 1)
    highest = np.array([height, width, height - 1, width - 1], dtype=np.int64).reshape(
        4, 1
    )
    for constant in (offsets, lowest, highest):
        constant.setflags(write=False)
    return offsets, lowest, highest


def _pack_box_bands(
    xyxy: np.ndarray,
    colors_rgb: np.ndarray,
    thickness: int,
    height: int,
    width: int,
):
    """Host half of the fused box painter: the int64 table the kernel reads.

    Layout, ``n`` boxes:

    * ``[0, 16n)`` band rectangles as ``[band, coordinate, box]``: bands are
      top, bottom, left, right; coordinates are first row, first column, last
      row, last column, inclusive and clipped to the frame;
    * ``[16n, 19n)`` colors as ``[channel, box]``;
    * ``[19n, 19n + n * words)`` overlap bits, present only when two boxes
      overlap: bit ``j`` of box ``i``'s ``words`` 64-bit words is set when
      the clipped outer rectangles of boxes ``i`` and ``j`` intersect.

    Returns ``(table, words, longest band side in pixels)``, or
    ``_NOTHING_TO_PAINT`` when no band has a pixel in the frame. Needs at
    least one box.
    """
    n = int(xyxy.shape[0])
    offsets, lowest, highest = _band_constants(thickness, height, width)
    given = np.asarray(xyxy, dtype=np.int64).T
    corners = np.empty((4, n), dtype=np.int64)  # x1, y1, x2, y2 with 1 <= 2
    np.minimum(given[:2], given[2:4], out=corners[:2])
    np.maximum(given[:2], given[2:4], out=corners[2:])
    rects = corners[_BAND_CORNER]
    rects += offsets
    np.maximum(rects, lowest, out=rects)
    np.minimum(rects, highest, out=rects)
    longest = int((rects[:, 2:] - rects[:, :2]).max()) + 1
    if longest <= 0:
        return _NOTHING_TO_PAINT
    # Every band that contributes pixels must lie inside the frame — the
    # clips above guarantee it for any input geometry (negative, inverted,
    # off-frame, degenerate), so a violation here means broken host-side
    # geometry that would become an out-of-range device store. Checked
    # against the frame size itself, not the clip bounds; raising routes the
    # frame to the block's sv fallback.
    if (
        int(rects[:, :2].min()) < 0
        or int(rects[:, 2].max()) >= height
        or int(rects[:, 3].max()) >= width
    ):
        raise ValueError("bounding-box band escaped the frame after clipping")

    # Pairwise test on the clipped outer rectangles (the top band's first
    # row / column, the bottom band's last row / column): every pixel a box
    # paints lies inside its own, so boxes that do not intersect here never
    # contest a pixel. int32 halves the cost of the n x n comparison.
    words = 0
    if n > 1:
        firsts = rects[0, :2].astype(np.int32)
        lasts = rects[1, 2:].astype(np.int32)
        begins_before = firsts[:, :, None] <= lasts[:, None, :]
        touching = begins_before[0] & begins_before[1]
        overlapping = touching & touching.T
        if np.count_nonzero(overlapping) > np.count_nonzero(overlapping.diagonal()):
            words = (n + 63) // 64

    first_bits = _BOX_TABLE_ENTRIES * n
    table = np.empty(first_bits + n * words, dtype=np.int64)
    table[: 16 * n] = rects.reshape(-1)
    table[16 * n : first_bits].reshape(3, n)[:] = np.asarray(colors_rgb).reshape(n, 3).T
    if words:
        table[first_bits:] = 0
        bits = np.packbits(overlapping, axis=1, bitorder="little")
        table[first_bits:].view(np.uint8).reshape(n, 8 * words)[
            :, : bits.shape[1]
        ] = bits
    return table, words, longest


def _fused_box_draw_applies(
    scene_chw: torch.Tensor, boxes: int, thickness: int, roundness: float
) -> bool:
    """True when the fused kernel covers this call: square corners on a
    contiguous CHW uint8 frame on the current CUDA device."""
    launcher = _BOX_BAND_LAUNCHER
    if launcher is None or not launcher.usable:
        return False
    if roundness > 0 or not 1 <= boxes <= _FUSED_MAX_BOXES:
        return False
    if not isinstance(thickness, int) or not 1 <= thickness <= _FUSED_MAX_THICKNESS:
        return False
    if not scene_chw.is_cuda or scene_chw.dtype != torch.uint8:
        return False
    if scene_chw.dim() != 3 or int(scene_chw.shape[0]) != 3:
        return False
    if 3 * int(scene_chw.shape[1]) * int(scene_chw.shape[2]) >= 2**31:
        return False  # the kernel indexes all three planes with int32
    if not scene_chw.is_contiguous():
        return False  # the torch painter raises on these, as before
    return scene_chw.device.index == torch.cuda.current_device()


def _draw_boxes_fused(
    scene_chw: torch.Tensor,
    table: np.ndarray,
    words: int,
    longest: int,
    boxes: int,
    thickness: int,
    staging_ring: Optional[PinnedSlabRing],
    launcher: FusedKernelLauncher,
) -> None:
    """Device half of the fused box painter: one staged non-blocking table
    upload and one kernel launch, both on the current stream."""
    if staging_ring is not None:
        table_dev = staging_ring.upload_int64(table, scene_chw.device)
    else:
        table_dev = staged_upload(table, scene_chw.device)
    grid = (4 * boxes, (longest + _BAND_BLOCK - 1) // _BAND_BLOCK, thickness)
    launcher.launch(
        grid,
        (scene_chw, table_dev),
        (boxes, int(scene_chw.shape[1]), int(scene_chw.shape[2]), words),
    )


def gpu_draw_boxes(
    scene_chw: torch.Tensor,
    xyxy: np.ndarray,
    colors_rgb: np.ndarray,
    thickness: int,
    roundness: float = 0.0,
    staging_ring: Optional[PinnedSlabRing] = None,
) -> torch.Tensor:
    """Draw box borders on a CHW RGB uint8 device tensor, in place.

    Approximate rendering: each border is a plain ``thickness``-wide band
    centered on the box edge. ``roundness > 0`` rounds the corners with
    analytic quarter-ring arcs at sv's corner radius
    (``int(min_side // 2 * roundness)``). cv2 (the sv path) rasterises
    joins/caps/arcs slightly differently, so output is visually equivalent,
    not bit-identical.

    Two painters produce the same bytes:

    * The fused painter — square corners on a CUDA frame when Triton is
      installed. The host packs the clipped band rectangles, the colors and
      a bit matrix of the overlapping boxes into one small table
      (``_pack_box_bands``); one staged non-blocking upload and one kernel
      launch paint every band, with no GPU->CPU sync. Every kernel launch
      costs host CPU (most of all in a sandboxed runtime), so one launch
      instead of about 25 is most of the saving. ``staging_ring`` is the
      caller's pinned upload ring; without it each call pins a one-shot
      staging buffer.
    * The torch painter (``_draw_boxes_torch``) — everything else: no Triton,
      CPU or other devices, rounded corners, borders thicker than
      ``_FUSED_MAX_THICKNESS``, more than ``_FUSED_MAX_BOXES`` boxes, and any
      failure to compile or launch the kernel (logged once; the fused
      painter is then left off).
    """
    height, width = int(scene_chw.shape[1]), int(scene_chw.shape[2])
    if height * width >= 2**31:
        raise ValueError("frame too large for int32 pixel indexing")
    boxes = int(xyxy.shape[0])
    if _fused_box_draw_applies(scene_chw, boxes, thickness, roundness):
        packed = _pack_box_bands(xyxy, colors_rgb, thickness, height, width)
        if packed is _NOTHING_TO_PAINT:
            return scene_chw
        table, words, longest = packed
        launcher = _BOX_BAND_LAUNCHER
        try:
            _draw_boxes_fused(
                scene_chw,
                table,
                words,
                longest,
                boxes,
                thickness,
                staging_ring,
                launcher,
            )
            return scene_chw
        except Exception as fused_error:
            # Either nothing was painted or the torch painter stores the same
            # opaque pixels again: falling back is always safe.
            launcher.disable(f"{type(fused_error).__name__}: {fused_error}")
            logger.warning(
                "Bounding Box Visualization: the fused Triton box painter "
                "failed (%s); the torch painter is used from now on.",
                fused_error,
            )
    return _draw_boxes_torch(scene_chw, xyxy, colors_rgb, thickness, roundness)


def _draw_boxes_torch(
    scene_chw: torch.Tensor,
    xyxy: np.ndarray,
    colors_rgb: np.ndarray,
    thickness: int,
    roundness: float = 0.0,
) -> torch.Tensor:
    """The torch painter behind ``gpu_draw_boxes``: every device, rounded
    corners, and the reference the fused kernel must match byte for byte.

    Painted with a fixed number of torch ops regardless of box count — a
    per-box loop is dispatch-bound on Jetson (measured 43 ms @ 50 boxes):

    1. Host: 4 band rectangles per box, clamped to the frame.
    2. One packed int32 H2D upload (per-transfer fixed cost is ~0.36 ms on
       AGX Orin), then two-level ragged expansion to flat pixel indices via
       ``repeat_interleave`` with host-computed ``output_size`` — no
       GPU->CPU syncs.
    3. One indexed store. When boxes overlap, sv's later-box-wins paint
       order is reproduced with a deterministic ``scatter_reduce_(amax)``
       of box indices; disjoint boxes (the common case) skip it.
    """
    device = scene_chw.device
    height, width = int(scene_chw.shape[1]), int(scene_chw.shape[2])
    if height * width >= 2**31:
        raise ValueError("frame too large for int32 pixel indexing")
    n = int(xyxy.shape[0])
    outer = thickness // 2  # band extends `outer` outward, rest inward

    xy = np.asarray(xyxy, dtype=np.int64)
    bx1 = np.minimum(xy[:, 0], xy[:, 2])
    bx2 = np.maximum(xy[:, 0], xy[:, 2])
    by1 = np.minimum(xy[:, 1], xy[:, 3])
    by2 = np.maximum(xy[:, 1], xy[:, 3])
    if roundness > 0:
        # sv.RoundBoxAnnotator's corner radius, from the smaller box side.
        radii = (np.minimum(bx2 - bx1, by2 - by1) // 2 * roundness).astype(np.int64)
    else:
        radii = np.zeros(n, dtype=np.int64)
    x1, x2, y1, y2 = bx1 - outer, bx2 + outer, by1 - outer, by2 + outer

    # 4 bands per box (inclusive coords). Square corners: top/bottom span
    # the full width, left/right fill between them. Rounded: every band is
    # inset by the corner radius; quarter-ring arcs (below) fill the joins.
    # Degenerate boxes just overlap bands of the same color — harmless.
    t = thickness
    inset = radii - outer  # 0 boxes: -outer == square full-width bands
    rect_r1 = np.concatenate([y1, y2 - t + 1, by1 + radii, by1 + radii])
    rect_r2 = np.concatenate([y1 + t - 1, y2, by2 - radii, by2 - radii])
    rect_c1 = np.concatenate([x1 + inset + outer, x1 + inset + outer, x1, x2 - t + 1])
    rect_c2 = np.concatenate([x2 - inset - outer, x2 - inset - outer, x1 + t - 1, x2])
    rect_box = np.tile(np.arange(n), 4)
    np.clip(rect_r1, 0, None, out=rect_r1)
    np.clip(rect_c1, 0, None, out=rect_c1)
    np.clip(rect_r2, None, height - 1, out=rect_r2)
    np.clip(rect_c2, None, width - 1, out=rect_c2)
    heights = np.maximum(rect_r2 - rect_r1 + 1, 0)
    widths = np.maximum(rect_c2 - rect_c1 + 1, 0)
    total_rows = int(heights.sum())
    total_px = int((heights * widths).sum())
    if total_px == 0:
        return scene_chw
    # Every band that contributes pixels must lie inside the frame — the
    # clips above guarantee it for any input geometry (negative, inverted,
    # off-frame, degenerate), so a violation here means broken host-side
    # geometry that would become an out-of-range device scatter. O(n) on
    # host, and raising routes the frame to the block's sv fallback.
    active = (heights > 0) & (widths > 0)
    if (
        int(rect_r1[active].min(initial=0)) < 0
        or int(rect_r2[active].max(initial=0)) >= height
        or int(rect_c1[active].min(initial=0)) < 0
        or int(rect_c2[active].max(initial=0)) >= width
    ):
        raise ValueError("bounding-box band escaped the frame after clipping")

    # Pairwise overlap test on the expanded bounds: disjoint borders make
    # every pixel's winner its own box, so owner resolution can be skipped.
    inter_x = np.maximum(x1[:, None], x1[None, :]) <= np.minimum(
        x2[:, None], x2[None, :]
    )
    inter_y = np.maximum(y1[:, None], y1[None, :]) <= np.minimum(
        y2[:, None], y2[None, :]
    )
    boxes_overlap = int((inter_x & inter_y).sum()) > n  # diagonal always True

    # Rounded corners: quarter-ring arc pixels per box, grouped by radius so
    # the ring offsets are computed (and lru-cached) once per radius. Coords
    # are pre-resolved to flat indices on host and ride the packed upload.
    arc_flat = arc_box = _EMPTY_I64
    if roundness > 0:
        flat_parts, box_parts = [], []
        for radius in np.unique(radii):
            idx = np.nonzero(radii == radius)[0]
            dy, dx = _quarter_arc_offsets(int(radius), thickness)
            centers_y = (
                by1[idx] + radius,
                by1[idx] + radius,
                by2[idx] - radius,
                by2[idx] - radius,
            )
            centers_x = (
                bx1[idx] + radius,
                bx2[idx] - radius,
                bx1[idx] + radius,
                bx2[idx] - radius,
            )
            signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
            for cy, cx, (sy, sx) in zip(centers_y, centers_x, signs):
                rows = (cy[:, None] + sy * dy[None, :]).ravel()
                cols = (cx[:, None] + sx * dx[None, :]).ravel()
                keep = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
                flat_parts.append(rows[keep] * width + cols[keep])
                box_parts.append(np.repeat(idx, len(dy))[keep])
        arc_flat = np.concatenate(flat_parts)
        arc_box = np.concatenate(box_parts)

    # Single packed upload; int32 halves the transfer and every device-side
    # memory pass (torch index ops demand int64 — `flat` is cast once).
    segments = [
        rect_r1,
        heights,
        rect_c1,
        widths,
        rect_box,
        arc_flat,
        arc_box,
        colors_rgb.astype(np.int64).ravel(),
    ]
    packed = torch.from_numpy(np.concatenate(segments).astype(np.int32)).to(device)
    views = []
    offset = 0
    for segment in segments:
        views.append(packed[offset : offset + len(segment)])
        offset += len(segment)
    r1_t, heights_t, c1_t, widths_t, box_t, arc_flat_t, arc_box_t, colors_flat_t = views

    # Two-level ragged expansion: rect -> row -> pixel.
    rect_of_row = torch.repeat_interleave(
        torch.arange(4 * n, device=device), heights_t.long(), output_size=total_rows
    )
    row_starts = heights_t.cumsum(0) - heights_t
    row_intra = (
        torch.arange(total_rows, device=device, dtype=torch.int32)
        - row_starts[rect_of_row]
    )
    row_base = (r1_t[rect_of_row] + row_intra) * width + c1_t[rect_of_row]
    row_width = widths_t[rect_of_row]
    row_box = box_t[rect_of_row]
    px_of_row = torch.repeat_interleave(
        torch.arange(total_rows, device=device), row_width.long(), output_size=total_px
    )
    col_starts = row_width.cumsum(0) - row_width
    px_intra = (
        torch.arange(total_px, device=device, dtype=torch.int32) - col_starts[px_of_row]
    )
    flat = row_base[px_of_row] + px_intra
    pixel_box = row_box[px_of_row]
    if len(arc_flat):
        flat = torch.cat([flat, arc_flat_t])
        pixel_box = torch.cat([pixel_box, arc_box_t])
    flat = flat.long()

    colors_dev = colors_flat_t.view(n, 3).to(torch.uint8)
    if boxes_overlap:
        # Later-box-wins ownership, provably in [0, n) for any duplication
        # pattern (see resolve_overlap_winners for why the previous
        # empty + include_self=False formulation was retired).
        winners = resolve_overlap_winners(
            flat, pixel_box, num_cells=height * width, num_candidates=n
        )
        winner_colors = colors_dev[winners]  # (P, 3) uint8
    else:
        winner_colors = colors_dev[pixel_box.long()]
    # .view (not .reshape): guarantees the write lands in the caller's storage
    # (raises on a non-contiguous scene -> caught by the block's sv fallback).
    scene_chw.view(3, -1)[:, flat] = winner_colors.t()
    return scene_chw


def _gpu_box_draw_eligible(
    detections, color_axis: str, image: WorkflowImageData
) -> bool:
    """True when the torch painter can replace the sv path."""
    if color_axis not in ("CLASS", "INDEX", "TRACK"):
        return False
    if not image.is_tensor_materialised():
        # Forcing tensor_image on a numpy-sourced image is a costly host-side
        # conversion — the sv path is faster there.
        return False
    xyxy = getattr(detections, "xyxy", None)
    if not isinstance(xyxy, torch.Tensor) or int(xyxy.shape[0]) == 0:
        # Nothing to paint; the sv path is a trivial no-op.
        return False
    return True


class BoundingBoxManifest(ColorableVisualizationManifest):
    type: Literal[f"{TYPE}", "BoundingBoxVisualization"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Bounding Box Visualization",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-object-group",
                "blockPriority": 0,
                "supervision": True,
                "popular": True,
                "warnings": [
                    {
                        "property": "copy_image",
                        "value": False,
                        "message": "This setting will mutate its input image. If the input is used by other blocks, it may cause unexpected behavior.",
                    }
                ],
            },
        }
    )

    thickness: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Thickness of the bounding box edges in pixels. Higher values create thicker, more visible box outlines.",
        default=2,
        examples=[2, "$inputs.thickness"],
    )

    roundness: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = Field(  # type: ignore
        description="Roundness of the bounding box corners, ranging from 0.0 (square corners) to 1.0 (fully rounded corners). When set to 0.0, square-cornered boxes are used; higher values create progressively more rounded corners.",
        default=0.0,
        examples=[0.0, "$inputs.roundness"],
    )

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.VISUALIZATION]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class BoundingBoxVisualizationBlockV1(ColorableVisualizationBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}
        # Pinned staging ring for the fused painter's per-frame table: the
        # steady-state path pins nothing per frame and its single upload
        # never blocks the stream (see PinnedSlabRing).
        self._table_ring = PinnedSlabRing(min_capacity=_BOX_TABLE_MIN_CAPACITY)
        # One-shot latch so a permanently broken GPU fast path is visible in
        # production logs (WARNING) without emitting one record per frame.
        # Deliberately unsynchronised: a benign race can only cost a duplicate
        # warning, which is cheaper than a lock on the annotate path.
        self._gpu_fallback_warned = False

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BoundingBoxManifest

    def getAnnotator(
        self,
        color_palette: str,
        palette_size: int,
        custom_colors: List[str],
        color_axis: str,
        thickness: int,
        roundness: float,
    ) -> sv.annotators.base.BaseAnnotator:
        key = "_".join(
            map(str, [color_palette, palette_size, color_axis, thickness, roundness])
        )

        if key not in self.annotatorCache:
            palette = self.getPalette(color_palette, palette_size, custom_colors)

            if roundness == 0:
                self.annotatorCache[key] = sv.BoxAnnotator(
                    color=palette,
                    color_lookup=getattr(sv.ColorLookup, color_axis),
                    thickness=thickness,
                )
            else:
                self.annotatorCache[key] = sv.RoundBoxAnnotator(
                    color=palette,
                    color_lookup=getattr(sv.ColorLookup, color_axis),
                    thickness=thickness,
                    roundness=roundness,
                )
        return self.annotatorCache[key]

    def run(
        self,
        image: WorkflowImageData,
        predictions: Union[TensorNativePrediction, TensorNativeDetections],
        copy_image: bool,
        color_palette: Optional[str],
        palette_size: Optional[int],
        custom_colors: Optional[List[str]],
        color_axis: Optional[str],
        thickness: Optional[int],
        roundness: Optional[float],
    ) -> BlockResult:
        detections = (
            split_key_point_prediction(predictions)[1]
            if isinstance(predictions, tuple)
            else predictions
        )
        passthrough = empty_predictions_passthrough(
            image=image, detections=detections, copy_image=copy_image
        )
        if passthrough is not None:
            return passthrough
        if _gpu_box_draw_eligible(detections, color_axis, image):
            try:
                palette = self.getPalette(color_palette, palette_size, custom_colors)
                if not isinstance(palette, sv.ColorPalette):
                    raise TypeError("expected sv.ColorPalette")
                # The per-box host mirror (attach_native_detection_metadata)
                # serves class ids and box coordinates without a device read —
                # a `.cpu()` here queues behind unrelated kernels on the
                # default CUDA stream. Mirror-less predictions keep the
                # tensor-read path; both produce bit-identical arrays.
                host_mirror = read_host_mirror(
                    detections.bboxes_metadata, int(detections.xyxy.shape[0])
                )
                # Same colors sv's resolve_color would pick: CLASS ->
                # by_idx(class_id), INDEX -> by_idx(det index), TRACK ->
                # by_idx(tracker_id) with sv's gray for pending tracks (-1).
                # Missing tracker ids raise here -> the sv path raises the
                # same ValueError sv.resolve_color would.
                if color_axis == "CLASS":
                    ids = (
                        host_mirror[1]
                        if host_mirror is not None
                        else detections.class_id.detach().cpu().numpy().astype(int)
                    )
                elif color_axis == "TRACK":
                    ids = np.asarray(
                        [
                            int(per_box["tracker_id"])
                            for per_box in detections.bboxes_metadata
                        ]
                    )
                else:
                    ids = np.arange(int(detections.xyxy.shape[0]))
                pending_gray = (128, 128, 128)  # sv PENDING_TRACK_COLOR
                colors_rgb = np.asarray(
                    [
                        (
                            pending_gray
                            if color_axis == "TRACK" and idx == -1
                            else palette.by_idx(int(idx)).as_rgb()
                        )
                        for idx in ids
                    ],
                    dtype=np.uint8,
                )
                # Same int conversion as the sv annotator loop (truncation
                # toward zero, incl. negative coords). The mirror is float32
                # exactly like the tensor read, so the truncation matches.
                xyxy = (
                    host_mirror[0].astype(int)
                    if host_mirror is not None
                    else detections.xyxy.detach().cpu().numpy().astype(int)
                )
                # Tensor pipeline contract: the image is a CHW RGB device
                # tensor — zero-copy in, tensor out (downstream materialises
                # numpy lazily only if something asks for it).
                scene_t = image.tensor_image
                if int(scene_t.shape[0]) != 3:
                    raise ValueError("GPU box painter requires a 3-channel image")
                if copy_image:
                    scene_t = scene_t.clone()
                annotated_tensor = gpu_draw_boxes(
                    scene_t,
                    xyxy,
                    colors_rgb,
                    int(thickness),
                    float(roundness),
                    staging_ring=self._table_ring,
                )
                if not copy_image:
                    # The painter mutated `image.tensor_image` storage in
                    # place (the sv-path contract for copy_image=False);
                    # invalidate the derived numpy/base64 caches.
                    image.declare_tensor_image_mutated()
                return {
                    OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                        origin_image_data=image, tensor_image=annotated_tensor
                    )
                }
            except Exception as gpu_error:
                if not self._gpu_fallback_warned:
                    self._gpu_fallback_warned = True
                    logger.warning(
                        "Bounding Box Visualization: GPU box painter failed "
                        "(%s); falling back to the slower sv.BoxAnnotator path "
                        "(this materialises the frame on the host, paying a "
                        "device-to-host transfer per frame). Only the first "
                        "occurrence is logged at warning level; subsequent "
                        "fallbacks are logged at debug level.",
                        gpu_error,
                    )
                else:
                    logger.debug(
                        "GPU box painter failed (%s); falling back to "
                        "sv.BoxAnnotator path.",
                        gpu_error,
                    )
        # sv.BoxAnnotator / sv.RoundBoxAnnotator draw from `xyxy` only and never
        # read `.mask`; skip the device->host dense-mask materialisation.
        predictions = to_supervision_for_annotation(
            predictions, materialise_masks=False
        )
        annotator = self.getAnnotator(
            color_palette,
            palette_size,
            custom_colors,
            color_axis,
            thickness,
            roundness,
        )
        scene = image.numpy_image
        if copy_image:
            scene = scene.copy()
        else:
            image.declare_numpy_image_mutated()
        annotated_image = annotator.annotate(
            scene=scene,
            detections=predictions,
        )
        return {
            OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated_image
            )
        }
