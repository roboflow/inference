"""Convert feature-grid boundaries to seconds before class-wise Gaussian Soft-NMS."""

import numpy as np
import torch


def feature_times(positions, edges):
    """Map fractional grid positions through measured centers, extrapolating at each end."""
    starts = np.arange(0, len(edges) - 16, 4)
    centers = (edges[starts] + edges[starts + 16]) * 0.5
    if len(centers) == 1:
        return (centers[0] + positions * (edges[16] - edges[0]) / 4).astype(np.float32)
    left = np.clip(np.floor(positions).astype(np.int64), 0, len(centers) - 2)
    seconds = centers[left] + (positions - left) * (centers[left + 1] - centers[left])
    return seconds.astype(np.float32)


def soft_nms(bounds, scores, labels, config, *, check_cancelled):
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
    order = torch.from_numpy(values[keep]).argsort(descending=True).numpy()
    keep = keep[order[: config["max_segments"]]]
    return keep, values[keep]
