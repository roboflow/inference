"""Uniform inputs for variable-size windows in Action Recognition v3."""

from typing import Any, List

import numpy as np


def _pad_frames_to_uniform_size(frames: List[Any]) -> List[Any]:
    """Center-pad variable-sized frames in a window to a uniform even size."""
    if len(frames) <= 1:
        return frames

    shapes = [
        (
            (frame.shape[0], frame.shape[1])
            if isinstance(frame, np.ndarray)
            else (int(frame.shape[1]), int(frame.shape[2]))
        )
        for frame in frames
    ]
    if len(set(shapes)) <= 1:
        return frames

    target_height = max(height for height, _ in shapes)
    target_width = max(width for _, width in shapes)
    target_height += target_height % 2
    target_width += target_width % 2

    padded: List[Any] = []
    for frame, (height, width) in zip(frames, shapes):
        if (height, width) == (target_height, target_width):
            padded.append(frame)
            continue

        top = (target_height - height) // 2
        left = (target_width - width) // 2
        if isinstance(frame, np.ndarray):
            canvas = np.zeros(
                (target_height, target_width, frame.shape[2]),
                dtype=frame.dtype,
            )
            canvas[top : top + height, left : left + width] = frame
        else:
            canvas = frame.new_zeros((frame.shape[0], target_height, target_width))
            canvas[:, top : top + height, left : left + width] = frame
        padded.append(canvas)

    return padded
