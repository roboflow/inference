"""Keep Stitch v1 overlap filtering stable across the Supervision 0.33 upgrade.

0.30 used exact integer ratios for compact masks, float32 ratios for dense
masks, and included zero-overlap pairs in NMM at threshold zero. The tensor
implementation also follows that contract. Keep those decisions here while
using 0.33's bounded compact unions. Private Supervision helpers are covered
by the 0.33 minor-version cap and the frozen pre-upgrade parity fixtures.
"""

from typing import List

import numpy as np
import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import _merge_detection_group
from supervision.detection.overlap.iou import _compact_mask_intersections
from supervision.detection.overlap.nms import _update_mask_candidate


def _mask_ious(
    masks: sv.CompactMask,
    candidate: sv.CompactMask,
    *,
    dense_precision: bool,
) -> np.ndarray:
    """Count crop intersections without constructing full-frame mask stacks."""
    areas = masks.area
    candidate_area = candidate.area[0]
    result = np.zeros(len(masks), dtype=float)
    pixels = masks.image_shape[0] * masks.image_shape[1]
    count_dtype = np.float32 if pixels <= 2**24 else np.float64
    for row, _, intersection in _compact_mask_intersections(masks, candidate):
        if dense_precision:
            intersection = count_dtype(intersection)
            union = count_dtype(areas[row]) + count_dtype(candidate_area) - intersection
        else:
            intersection = int(intersection)
            union = int(areas[row]) + int(candidate_area) - intersection
        if union > 0:
            result[row] = intersection / union
    return result


def _compact_masks(detections: sv.Detections) -> sv.CompactMask:
    if isinstance(detections.mask, sv.CompactMask):
        return detections.mask

    # Used only by the tensor path's CPU fallback. Derive tight bounds from the
    # pixels: detection boxes need not contain all foreground mask pixels.
    return sv.CompactMask.from_dense(
        masks=detections.mask,
        xyxy=sv.mask_to_xyxy(detections.mask),
        image_shape=detections.mask.shape[1:],
    )


def with_nms(detections: sv.Detections, *, threshold: float) -> sv.Detections:
    """Apply Stitch v1 suppression, retaining exact compact-mask thresholds.

    Args:
        detections: Predictions in original-image coordinates.
        threshold: Maximum allowed mask IoU, between zero and one.

    Returns:
        Surviving predictions in their original order and mask representation.

    Raises:
        ValueError: If confidence, classes or the threshold are invalid.
    """
    if detections.mask is None or len(detections) == 0:
        return detections.with_nms(threshold=threshold)

    _validate(detections=detections, threshold=threshold, operation="NMS")
    masks = _compact_masks(detections=detections)
    dense_precision = not isinstance(detections.mask, sv.CompactMask)
    order = detections.confidence.argsort()[::-1]
    keep = np.ones(len(detections), dtype=bool)
    for position, index in enumerate(order):
        if not keep[index]:
            continue

        remaining = order[position + 1 :]
        overlaps = _mask_ious(
            masks[remaining], masks[[index]], dense_precision=dense_precision
        )
        suppressed = (overlaps > threshold) & (
            detections.class_id[remaining] == detections.class_id[index]
        )
        keep[remaining[suppressed]] = False
    return detections[keep]


def with_nmm(detections: sv.Detections, *, threshold: float) -> sv.Detections:
    """Apply legacy grouping while retaining Supervision's compact unions.

    Args:
        detections: Predictions in original-image coordinates.
        threshold: Minimum mask IoU to merge, between zero and one.

    Returns:
        Merged predictions with the caller's mask representation.

    Raises:
        ValueError: If confidence, classes or the threshold are invalid.
    """
    if len(detections) == 0 or (
        detections.mask is None and ORIENTED_BOX_COORDINATES in detections.data
    ):
        return detections.with_nmm(threshold=threshold)

    _validate(detections=detections, threshold=threshold, operation="NMM")
    masks = (
        _compact_masks(detections=detections) if detections.mask is not None else None
    )
    dense_precision = detections.mask is not None and not isinstance(
        detections.mask, sv.CompactMask
    )
    groups: List[List[int]] = []
    for class_id in np.unique(detections.class_id):
        indices = np.flatnonzero(detections.class_id == class_id)
        order = indices[detections.confidence[indices].argsort()]
        while len(order):
            index = int(order[-1])
            order = order[:-1]
            group = [index]
            candidate = masks[[index]] if masks is not None else None
            while len(order):
                overlaps = (
                    _mask_ious(masks[order], candidate, dense_precision=dense_precision)
                    if masks is not None
                    else sv.box_iou_batch(
                        detections.xyxy[order], detections.xyxy[[index]]
                    ).ravel()
                )
                matches = overlaps >= threshold
                if not matches.any():
                    break

                matched = order[matches]
                group.extend(matched[::-1].tolist())
                order = order[~matches]
                if masks is None:
                    # Legacy box NMM compares only with the seed box; unlike
                    # mask NMM it does not grow the candidate and iterate again.
                    break

                candidate = _update_mask_candidate(masks, candidate, matched)
            groups.append(group)

    # Always union compact buffers, including the dense CPU fallback. Convert
    # only the final output back to the representation supplied by the caller.
    compact_detections = detections[:]
    compact_detections.mask = masks
    merged = []
    for group in groups:
        result = _merge_detection_group([compact_detections[i] for i in group])
        if len(group) > 1:
            # 0.33 widens box arithmetic and retains input coordinate dtype;
            # v1 historically subtracts in input dtype and emits float32 AABBs.
            boxes = detections.xyxy[group]
            areas = (boxes[:, 2] - boxes[:, 0]).astype(np.float64) * (
                boxes[:, 3] - boxes[:, 1]
            ).astype(np.float64)
            if areas.sum() > 0:
                result.confidence = np.array(
                    [np.dot(areas, detections.confidence[group]) / areas.sum()],
                    dtype=np.float32,
                )
            else:
                winner = group[int(np.argmax(detections.confidence[group]))]
                result.confidence = detections.confidence[[winner]]
            if ORIENTED_BOX_COORDINATES not in detections.data:
                result.xyxy = result.xyxy.astype(np.float32)
        merged.append(result)
    output = sv.Detections.merge(merged)
    if dense_precision:
        output.mask = output.mask.to_dense()
    return output


def _validate(detections: sv.Detections, threshold: float, operation: str) -> None:
    if detections.confidence is None:
        raise ValueError(
            f"Detections confidence must be given for {operation} to be executed."
        )
    if detections.class_id is None:
        raise ValueError(
            f"Detections class_id must be given for {operation} to be executed. "
            f"If you intended to perform class agnostic {operation} "
            "set class_agnostic=True."
        )
    if not 0 <= threshold <= 1:
        raise ValueError(
            "Value of `iou_threshold` must be in the closed range from 0 to 1, "
            f"{threshold} given."
        )
