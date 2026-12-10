# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Decoder of the instance maps a Gemini image model answers with.

The functions below are Google LLC's, under the license above. Their code is
unchanged; only their formatting follows this repository's style.
"""

import math
import warnings
from typing import Any

import numpy as np
from PIL import Image

RGB = tuple[int, int, int]


def _to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Normalize a PIL Image or NumPy array into an (H, W, 3) array."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] > 3:
        return arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 2D or 3D RGB image array, got shape {arr.shape}.")
    return arr


def _is_empty_mask(
    rgb: np.ndarray,
    bg_color: RGB = (0, 0, 0),
    tol: int = 10,
) -> bool:
    """Return True when the image is entirely solid background."""
    diff = np.abs(rgb.astype(np.int32) - np.array(bg_color, dtype=np.int32))
    return bool(np.all(diff < tol))


def _align_and_resize_mask(
    mask_img: Image.Image | np.ndarray,
    target_size: tuple[int, int],
    *,
    mode: str = "palette",
) -> np.ndarray:
    """Resize mask image to target (H, W) with task-safe interpolation."""
    arr = _to_rgb_array(mask_img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if arr.shape[0] == target_h and arr.shape[1] == target_w:
        return arr

    if mode == "binary":
        resample = Image.Resampling.BILINEAR
    elif mode == "instance":
        shrinking = (target_h * target_w) < (arr.shape[0] * arr.shape[1])
        resample = Image.Resampling.BOX if shrinking else Image.Resampling.BILINEAR
    elif mode == "palette":
        resample = Image.Resampling.NEAREST
    else:
        raise ValueError(f"Unknown mode: {mode!r}.")

    return np.asarray(
        Image.fromarray(arr).resize((target_w, target_h), resample=resample),
        dtype=np.uint8,
    )


def _dilate_ellipse_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pure-NumPy elliptical dilation matching MORPH_ELLIPSE."""
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy in range(-radius, radius + 1):
        dx_max = int(
            math.floor(radius * math.sqrt(max(0.0, 1.0 - (dy / radius) ** 2)) + 0.5)
        )
        row_slice = slice(radius + dy, radius + dy + h)
        for dx in range(-dx_max, dx_max + 1):
            out |= padded[row_slice, radius + dx : radius + dx + w]
    return out


def decode_instance_masks(
    mask_img: Image.Image | np.ndarray,
    *,
    bg_color: RGB = (0, 0, 0),
    color_tol: float = 36.0,
    merge_tol: float = 22.0,
    merge_bbox_factor: float = 5.0,
    min_area_frac: float = 1e-4,
    band_diag_pct: float = 0.15,
    max_components: int = 1500,
    max_working_side: int | None = 512,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Decode multi-instance masks via 3-step core-BFS + Union-Find."""
    rgb_src = _to_rgb_array(mask_img)
    if rgb_src.dtype != np.uint8:
        rgb_src = np.clip(rgb_src, 0, 255).astype(np.uint8)
    src_h, src_w = rgb_src.shape[:2]
    if target_size is not None:
        orig_h, orig_w = int(target_size[0]), int(target_size[1])
    else:
        orig_h, orig_w = src_h, src_w

    if orig_h < 3 or orig_w < 3 or _is_empty_mask(rgb_src, bg_color=bg_color):
        return np.zeros((orig_h, orig_w), dtype=np.int32), []

    if max_working_side is not None and max(orig_h, orig_w) > max_working_side:
        scale = max_working_side / float(max(orig_h, orig_w))
        wh = max(3, int(round(orig_h * scale)))
        ww = max(3, int(round(orig_w * scale)))
        work = _align_and_resize_mask(rgb_src, (wh, ww), mode="instance")
    else:
        work = _align_and_resize_mask(rgb_src, (orig_h, orig_w), mode="instance")
        wh, ww = orig_h, orig_w

    tol_sq_f = float(color_tol * color_tol)
    tol_sq_int = int(tol_sq_f)
    band = max(
        1,
        int(round((band_diag_pct / 100.0) * math.hypot(wh, ww))),
    )
    min_area = int(min_area_frac * wh * ww)
    min_px = min(max(20, min_area // 5), max(1, min_area))

    # Step 1: Vectorized BG mask + 3x3 core detection + 8-BFS.
    w_i32 = work.astype(np.int32)
    bg_arr = np.array(bg_color, dtype=np.int32)
    is_bg = np.sum((w_i32 - bg_arr) ** 2, axis=-1) <= tol_sq_int

    center = w_i32[1:-1, 1:-1]
    core = ~is_bg[1:-1, 1:-1]
    n8_rc = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for dy, dx in n8_rc:
        nb = (
            slice(1 + dy, wh - 1 + dy),
            slice(1 + dx, ww - 1 + dx),
        )
        core &= ~is_bg[nb]
        core &= np.sum((w_i32[nb] - center) ** 2, axis=-1) <= tol_sq_f

    pw, ph = ww + 2, wh + 2
    labels_pad = np.full((ph, pw), -1, dtype=np.int32)
    labels_pad[0, :] = 0
    labels_pad[-1, :] = 0
    labels_pad[:, 0] = 0
    labels_pad[:, -1] = 0
    labels_pad[1:-1, 1:-1][is_bg] = 0
    lbl_list = labels_pad.ravel().tolist()

    img_pad = np.zeros((ph, pw, 3), dtype=np.int32)
    img_pad[1:-1, 1:-1] = w_i32
    r_list = img_pad[:, :, 0].ravel().tolist()
    g_list = img_pad[:, :, 1].ravel().tolist()
    b_list = img_pad[:, :, 2].ravel().tolist()

    core_rc = np.argwhere(core)
    core_flat = ((core_rc[:, 0] + 2) * pw + (core_rc[:, 1] + 2)).tolist()
    nb_offs = (-pw - 1, -pw, -pw + 1, -1, 1, pw - 1, pw, pw + 1)

    cnt_list: list[int] = []
    rgb_sums: list[list[float]] = []
    boxes: list[list[int]] = []
    cur = 0

    for seed_idx in core_flat:
        if lbl_list[seed_idx] != -1:
            continue
        if (
            lbl_list[seed_idx - pw - 1] == 0
            or lbl_list[seed_idx - pw] == 0
            or lbl_list[seed_idx - pw + 1] == 0
            or lbl_list[seed_idx - 1] == 0
            or lbl_list[seed_idx + 1] == 0
            or lbl_list[seed_idx + pw - 1] == 0
            or lbl_list[seed_idx + pw] == 0
            or lbl_list[seed_idx + pw + 1] == 0
        ):
            continue

        sr = r_list[seed_idx]
        sg = g_list[seed_idx]
        sb = b_list[seed_idx]
        lbl = cur + 1
        lbl_list[seed_idx] = lbl
        queue = [seed_idx]
        head = 0
        r_sum = g_sum = b_sum = 0
        y0 = y1 = seed_idx // pw
        x0 = x1 = seed_idx - y0 * pw

        while head < len(queue):
            idx = queue[head]
            head += 1
            r_sum += r_list[idx]
            g_sum += g_list[idx]
            b_sum += b_list[idx]
            cr = idx // pw
            cc = idx - cr * pw
            if cr < y0:
                y0 = cr
            if cr > y1:
                y1 = cr
            if cc < x0:
                x0 = cc
            if cc > x1:
                x1 = cc
            for off in nb_offs:
                nidx = idx + off
                if lbl_list[nidx] == -1:
                    dr = r_list[nidx] - sr
                    dg = g_list[nidx] - sg
                    db = b_list[nidx] - sb
                    if dr * dr + dg * dg + db * db <= tol_sq_f:
                        lbl_list[nidx] = lbl
                        queue.append(nidx)

        n_px = len(queue)
        if n_px < min_px:
            for qidx in queue:
                lbl_list[qidx] = 0
        else:
            cnt_list.append(n_px)
            rgb_sums.append([float(r_sum), float(g_sum), float(b_sum)])
            boxes.append([y0 - 1, y1, x0 - 1, x1])
            cur += 1
            if cur > max_components:
                warnings.warn(
                    f"Exceeded max_components={max_components}; "
                    "returning empty instance list.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return np.zeros((orig_h, orig_w), dtype=np.int32), []

    m = len(cnt_list)
    if m == 0:
        return np.zeros((orig_h, orig_w), dtype=np.int32), []

    labels_w = np.array(lbl_list, dtype=np.int32).reshape(ph, pw)[1:-1, 1:-1]
    labels_w[labels_w < 0] = 0

    # Step 2: Union-Find color/box merging + area/solidity filter.
    cnt = np.array(cnt_list, dtype=np.int64)
    rgb_arr = np.array(rgb_sums, dtype=np.float64)
    box = np.array(boxes, dtype=np.int32)
    means = rgb_arr / cnt[:, None]
    b_area = (box[:, 1] - box[:, 0]).astype(np.float64) * (
        box[:, 3] - box[:, 2]
    ).astype(np.float64)

    parent = list(range(m))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    d2 = np.sum((means[:, None, :] - means[None, :, :]) ** 2, axis=-1)
    merge_tol_sq = merge_tol * merge_tol
    for i, j in zip(*np.nonzero(np.triu(d2 <= merge_tol_sq, 1))):
        comb = float(max(box[i, 1], box[j, 1]) - min(box[i, 0], box[j, 0])) * float(
            max(box[i, 3], box[j, 3]) - min(box[i, 2], box[j, 2])
        )
        if comb <= merge_bbox_factor * (b_area[i] + b_area[j]):
            ri, rj = _find(int(i)), _find(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

    _, g_idx = np.unique([_find(i) for i in range(m)], return_inverse=True)
    g_idx = g_idx.ravel()
    ng = int(g_idx.max()) + 1
    g_cnt = np.bincount(g_idx, weights=cnt).astype(np.int64)
    g_means = (
        np.stack(
            [np.bincount(g_idx, weights=rgb_arr[:, c]) for c in range(3)],
            axis=-1,
        )
        / g_cnt[:, None]
    ).astype(np.float32)
    g_box = np.stack(
        [
            np.full(ng, wh, np.int32),
            np.zeros(ng, np.int32),
            np.full(ng, ww, np.int32),
            np.zeros(ng, np.int32),
        ],
        axis=-1,
    )
    np.minimum.at(g_box[:, 0], g_idx, box[:, 0])
    np.maximum.at(g_box[:, 1], g_idx, box[:, 1])
    np.minimum.at(g_box[:, 2], g_idx, box[:, 2])
    np.maximum.at(g_box[:, 3], g_idx, box[:, 3])

    valid = g_cnt >= min_area
    if not valid.any():
        valid = g_cnt * 4 >= (g_box[:, 1] - g_box[:, 0]) * (g_box[:, 3] - g_box[:, 2])
    if not valid.any():
        return np.zeros((orig_h, orig_w), dtype=np.int32), []

    nf = int(valid.sum())
    remap = np.zeros(ng, dtype=np.int32)
    remap[valid] = np.arange(1, nf + 1, dtype=np.int32)
    labels_w = np.concatenate([[0], remap[g_idx]]).astype(np.int32)[labels_w]
    bboxes = np.clip(
        g_box[valid] + np.array([-band, band, -band, band]),
        0,
        [wh, wh, ww, ww],
    )
    f_means = g_means[valid]

    # Step 3: Local nearest-color refinement within elliptical band.
    img_f = work.astype(np.float32)
    bg_f = np.array(bg_color, dtype=np.float32)
    best = np.sum((img_f - bg_f) ** 2, axis=-1)
    arg = np.zeros((wh, ww), dtype=np.int32)
    for idx_k, (by0, by1, bx0, bx1) in enumerate(bboxes):
        k = idx_k + 1
        mc = labels_w[by0:by1, bx0:bx1] == k
        dilated = _dilate_ellipse_bool(mc, band)
        d = np.sum(
            (img_f[by0:by1, bx0:bx1] - f_means[idx_k]) ** 2,
            axis=-1,
        )
        bsub = best[by0:by1, bx0:bx1]
        upd = dilated & (d < bsub)
        bsub[upd] = d[upd]
        arg[by0:by1, bx0:bx1][upd] = k

    if (wh, ww) != (orig_h, orig_w):
        arg = np.asarray(
            Image.fromarray(arg.astype(np.int32)).resize(
                (orig_w, orig_h), Image.Resampling.NEAREST
            ),
            dtype=np.int32,
        )

    instances: list[dict[str, Any]] = []
    for idx_k in range(nf):
        mask = arg == (idx_k + 1)
        area = int(mask.sum())
        if area == 0:
            continue
        instances.append(
            {
                "label": "",
                "color": (
                    int(round(float(f_means[idx_k, 0]))),
                    int(round(float(f_means[idx_k, 1]))),
                    int(round(float(f_means[idx_k, 2]))),
                ),
                "mask": mask,
                "area_px": area,
            }
        )
    instances.sort(key=lambda x: x["area_px"], reverse=True)
    final_map = np.zeros((orig_h, orig_w), dtype=np.int32)
    for new_id, inst in enumerate(instances, start=1):
        inst["id"] = new_id
        inst["label"] = f"instance_{new_id}"
        final_map[inst["mask"]] = new_id
    return final_map, instances
