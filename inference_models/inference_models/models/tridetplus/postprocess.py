"""Convert feature-grid boundaries to seconds before class-wise Gaussian Soft-NMS."""

from typing import Callable, Tuple

import numpy as np


def feature_times(
    positions: np.ndarray,
    edges: np.ndarray,
    *,
    clip_frames: int,
    stride_frames: int,
) -> np.ndarray:
    """Map fractional grid positions through measured centers, extrapolating at each end.

    Args:
        positions: Positions on the feature grid, one step per encoded clip.
        edges: Frame boundary times in seconds, one more than the frame count.
        clip_frames: Source frames one clip holds.
        stride_frames: Source frames between clip starts.

    Returns:
        The positions in seconds.
    """
    starts = np.arange(0, len(edges) - clip_frames, stride_frames)
    centers = (edges[starts] + edges[starts + clip_frames]) * 0.5
    if len(centers) == 1:
        step = (edges[clip_frames] - edges[0]) * stride_frames / clip_frames
        return (centers[0] + positions * step).astype(np.float32)
    left = np.clip(np.floor(positions).astype(np.int64), 0, len(centers) - 2)
    seconds = centers[left] + (positions - left) * (centers[left + 1] - centers[left])
    return seconds.astype(np.float32)


def soft_nms(
    bounds: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    config: dict,
    *,
    check_cancelled: Callable[[], None],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return surviving candidate indices and their decayed scores, ordered by score."""
    keep = []
    values = scores.copy()
    for label in np.unique(labels):
        active = np.flatnonzero(labels == label)
        selected = 0
        while active.size and selected < config["max_segments"]:
            if selected % 64 == 0:
                check_cancelled()
            at = values[active].argmax()
            best = active[at]
            keep.append(best)
            selected += 1
            active[at] = active[0]
            active = active[1:]
            start, end = bounds[best]
            rest = bounds[active]
            inter = np.maximum(
                0.0, np.minimum(end, rest[:, 1]) - np.maximum(start, rest[:, 0])
            )
            union = ((end - start + 1e-6) + (rest[:, 1] - rest[:, 0] + 1e-6)) - inter
            iou = inter / union
            values[active] *= np.exp(-np.square(iou) / config["sigma"])
            active = active[values[active] >= config["min_score"]]
    keep = np.asarray(keep, dtype=np.int64)
    order = np.argsort(-values[keep], kind="stable")
    keep = keep[order[: config["max_segments"]]]
    return keep, values[keep]
