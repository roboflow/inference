"""Tensor drawing primitives shared by Workflows V1 and V2."""

from functools import lru_cache
from typing import Tuple

import numpy as np
import torch
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    resolve_overlap_winners,
)

_EMPTY_I64 = np.zeros(0, dtype=np.int64)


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


def gpu_draw_boxes(
    scene_chw: torch.Tensor,
    xyxy: np.ndarray,
    colors_rgb: np.ndarray,
    thickness: int,
    roundness: float = 0.0,
) -> torch.Tensor:
    """Draw box borders on a CHW RGB uint8 device tensor, in place.

    Approximate rendering: each border is a plain ``thickness``-wide band
    centered on the box edge. ``roundness > 0`` rounds the corners with
    analytic quarter-ring arcs at sv's corner radius
    (``int(min_side // 2 * roundness)``). cv2 (the sv path) rasterises
    joins/caps/arcs slightly differently, so output is visually equivalent,
    not bit-identical.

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
