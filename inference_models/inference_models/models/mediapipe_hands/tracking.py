"""Hand region reuse across video frames, as MediaPipe's hand landmarker does it.

On video, MediaPipe does not run the palm detector on every frame. The
landmarks found on one frame give the hand regions for the next
(``landmarks_to_hand_rect``), and the detector only runs while fewer hands are
tracked than asked for. New detections join the tracked regions only where
they do not overlap one (``HandAssociationCalculator``, tracked regions
first), and hands the landmark model finds twice are dropped
(``HandLandmarksDeduplicationCalculator``).

These functions hold the policy; the caller keeps the per-video state.
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from inference_models.models.mediapipe_hands.geometry import (
    RotatedRect,
    landmarks_box,
    rect_iou,
)

DEFAULT_MIN_SIMILARITY = 0.5
# MediaPipe Tasks HandLandmarksDeduplicationCalculator.
_MIN_DUPLICATE_IOU = np.float32(0.2)
_LANDMARK_DISTANCE_RATIO = np.float32(0.2)
_MIN_MATCHED_LANDMARKS = 10


@dataclass(frozen=True)
class TrackedHand:
    """A hand region and the detection score that first found it."""

    rect: RotatedRect
    score: float


def needs_detection(tracked: Sequence[TrackedHand], *, max_num_hands: int) -> bool:
    """MediaPipe skips detection only once it already tracks ``max_num_hands`` hands."""
    return len(tracked) < max_num_hands


def merge_tracked_and_detected(
    tracked: Sequence[TrackedHand],
    detected: Sequence[TrackedHand],
    *,
    max_num_hands: int,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> List[TrackedHand]:
    """Tracked regions, then each detection that overlaps none of the kept regions.

    Args:
        tracked: Regions carried over from the previous frame's landmarks.
        detected: Regions from this frame's detector, best first.
        max_num_hands: Most regions returned.
        min_similarity: A detection whose IoU with a kept region is above this
            is the same hand and is dropped.

    Returns:
        At most ``max_num_hands`` regions, tracked ones first.
    """
    merged = list(tracked)
    for candidate in detected:
        if all(
            rect_iou(candidate.rect, kept.rect) <= min_similarity for kept in merged
        ):
            merged.append(candidate)
    return merged[:max_num_hands]


def deduplicate_hands(landmarks: Sequence[np.ndarray]) -> List[int]:
    """Keep the first prediction of each hand in MediaPipe graph order.

    Args:
        landmarks: One (21, 2) or (21, 3) array per present hand, in unrounded
            image pixels. Only corresponding XY coordinates are compared.

    Returns:
        Indices in input order. Only retained hands can suppress later ones.
    """
    if len(landmarks) < 2:
        return list(range(len(landmarks)))

    xy = np.asarray(landmarks, dtype=np.float32)[:, :, :2]
    boxes = [landmarks_box(hand) for hand in xy]
    # Longest side of the triangle joining wrist, index MCP and pinky MCP.
    edges = xy[:, [0, 5, 17]] - xy[:, [5, 17, 0]]
    palm_sizes = np.linalg.norm(edges, axis=2).max(axis=1)

    kept: List[int] = []
    for index, hand in enumerate(xy):
        for other in kept:
            if _box_iou(boxes[index], boxes[other]) <= _MIN_DUPLICATE_IOU:
                continue

            palm_size = max(palm_sizes[index], palm_sizes[other])
            threshold = _LANDMARK_DISTANCE_RATIO * palm_size
            distances = np.linalg.norm(hand - xy[other], axis=1)
            if np.count_nonzero(distances < threshold) >= _MIN_MATCHED_LANDMARKS:
                break
        else:
            kept.append(index)

    return kept


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    x_min, y_min = np.maximum(first[:2], second[:2])
    x_max, y_max = np.minimum(first[2:], second[2:])
    intersection = max(x_max - x_min, 0.0) * max(y_max - y_min, 0.0)
    union = (
        (first[2] - first[0]) * (first[3] - first[1])
        + (second[2] - second[0]) * (second[3] - second[1])
        - intersection
    )
    return float(intersection / union) if union > 0 else 0.0
