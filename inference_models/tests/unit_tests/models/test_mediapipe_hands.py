import math
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from inference_models.models.mediapipe_hands.geometry import (
    LANDMARKS_INPUT_SIZE,
    PalmDetection,
    RotatedRect,
    crop_rect,
    crop_to_image_matrix,
    decode_palm_detections,
    generate_palm_anchors,
    landmarks_to_hand_rect,
    letterbox_matrix,
    palm_to_hand_rect,
    project_landmarks,
    weighted_non_max_suppression,
)
from inference_models.models.mediapipe_hands.tracking import (
    TrackedHand,
    deduplicate_hands,
    merge_tracked_and_detected,
)

try:
    import onnxruntime  # noqa: F401

    _ONNXRUNTIME_AVAILABLE = True
except ImportError:
    _ONNXRUNTIME_AVAILABLE = False

requires_onnxruntime = pytest.mark.skipif(
    not _ONNXRUNTIME_AVAILABLE,
    reason="onnxruntime is not installed (requires the onnx-* extra)",
)


def test_palm_anchors_follow_the_graph_output_layout() -> None:
    anchors = generate_palm_anchors()

    # 24 x 24 cells with 2 anchors (stride 8), then 12 x 12 cells with 6 (stride 16).
    assert anchors.shape == (2016, 2)
    np.testing.assert_allclose(anchors[0], [0.5 / 24, 0.5 / 24])
    np.testing.assert_allclose(anchors[1], anchors[0])
    np.testing.assert_allclose(anchors[2], [1.5 / 24, 0.5 / 24])
    np.testing.assert_allclose(anchors[1152:1158], [[0.5 / 12, 0.5 / 12]] * 6)
    np.testing.assert_allclose(anchors[-1], [11.5 / 12, 11.5 / 12])


def test_palm_decoding_maps_through_the_letterbox_into_image_pixels() -> None:
    # A 400 x 200 image is scaled to 192 x 96 and padded 48 px top and bottom.
    image_to_input = letterbox_matrix(image_width=400, image_height=200)
    anchors = generate_palm_anchors()
    raw_boxes = np.zeros((2016, 18), dtype=np.float32)
    raw_scores = np.full((2016, 1), -10.0, dtype=np.float32)
    anchor_index = 1152 + 6 * (12 * 6 + 6)  # stride-16 cell (6, 6), centre (104, 104)
    raw_boxes[anchor_index, :4] = [-8.0, 4.0, 48.0, 24.0]
    raw_boxes[anchor_index, 4:6] = [0.0, 10.0]
    raw_scores[anchor_index] = 4.0

    palms = decode_palm_detections(
        raw_boxes=raw_boxes,
        raw_scores=raw_scores,
        anchors=anchors,
        image_to_input=image_to_input,
        score_threshold=0.5,
    )

    assert len(palms) == 1
    # Input centre (96, 108) and size 48 x 24 -> image centre (200, 125), size 100 x 50.
    np.testing.assert_allclose(palms[0].xyxy, [150.0, 100.0, 250.0, 150.0], atol=1e-3)
    np.testing.assert_allclose(palms[0].key_points[0], [216.6667, 137.5], atol=1e-3)
    assert palms[0].score == pytest.approx(1 / (1 + math.exp(-4.0)))


def test_weighted_nms_averages_overlapping_palms_and_keeps_the_best_score() -> None:
    boxes = np.asarray(
        [[0.0, 0.0, 10.0, 10.0], [2.0, 0.0, 12.0, 10.0], [50.0, 50.0, 60.0, 60.0]],
        dtype=np.float32,
    )
    key_points = np.stack(
        [np.full((7, 2), value) for value in (0.0, 4.0, 50.0)]
    ).astype(np.float32)
    scores = np.asarray([0.9, 0.3, 0.8], dtype=np.float32)

    kept_boxes, kept_points, kept_scores = weighted_non_max_suppression(
        boxes=boxes, key_points=key_points, scores=scores, iou_threshold=0.3
    )

    np.testing.assert_allclose(kept_scores, [0.9, 0.8])
    np.testing.assert_allclose(kept_boxes[0], [0.5, 0.0, 10.5, 10.0])
    np.testing.assert_allclose(kept_points[0], np.full((7, 2), 1.0))
    np.testing.assert_allclose(kept_boxes[1], boxes[2])


def test_weighted_nms_stops_at_the_maximum_number_of_palms() -> None:
    boxes = np.asarray([[0, 0, 1, 1], [5, 5, 6, 6], [9, 9, 10, 10]], dtype=np.float32)

    kept_boxes, _, kept_scores = weighted_non_max_suppression(
        boxes=boxes,
        key_points=np.zeros((3, 7, 2), dtype=np.float32),
        scores=np.asarray([0.6, 0.9, 0.7], dtype=np.float32),
        iou_threshold=0.3,
        max_detections=2,
    )

    np.testing.assert_allclose(kept_scores, [0.9, 0.7])
    np.testing.assert_allclose(kept_boxes, boxes[[1, 2]])


@pytest.mark.parametrize(
    ("finger_direction", "expected_degrees"),
    [((0.0, -1.0), 0.0), ((1.0, 0.0), 90.0), ((0.0, 1.0), 180.0), ((-1.0, 0.0), -90.0)],
)
def test_palm_region_aligns_the_hand_upright(
    finger_direction, expected_degrees
) -> None:
    direction = np.asarray(finger_direction)
    key_points = np.zeros((7, 2), dtype=np.float32)
    key_points[0] = [100.0, 100.0]
    key_points[2] = key_points[0] + 30.0 * direction
    palm = PalmDetection(
        xyxy=np.asarray([80.0, 80.0, 120.0, 120.0]), key_points=key_points, score=0.9
    )

    rect = palm_to_hand_rect(palm)

    expected = math.radians(expected_degrees)
    np.testing.assert_allclose(
        [math.cos(rect.rotation), math.sin(rect.rotation)],
        [math.cos(expected), math.sin(expected)],
        atol=1e-6,
    )
    # The crop centre moves half a palm height towards the fingers.
    assert rect.width == pytest.approx(104.0)
    np.testing.assert_allclose(
        [rect.center_x, rect.center_y],
        np.array([100.0, 100.0]) + 20.0 * direction,
        atol=1e-4,
    )


def test_landmark_crop_matches_tasks_sampling_at_image_edges() -> None:
    stripes = (32 + 150 * (np.arange(6) % 2) + 12 * np.arange(5)[:, None]).astype(
        np.uint8
    )
    image = np.repeat(stripes[:, :, None], 3, axis=2)
    rect = RotatedRect(1.2535, 1.75, 5.0, 4.0, math.radians(30))

    crop = crop_rect(image, rect=rect, crop_size=4)

    # Reference pixels from the Tasks OpenCV converter for this rotated ROI.
    expected = np.array(
        [[46, 159, 70, 138], [32, 133, 80, 177], [38, 69, 166, 112], [49, 56, 176, 94]],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(crop, np.repeat(expected[:, :, None], 3, axis=2))


def test_crop_and_projection_are_inverse_for_a_rotated_region() -> None:
    rect = RotatedRect(
        center_x=300.0, center_y=200.0, width=112.0, height=112.0, rotation=math.pi / 2
    )
    crop_points = np.asarray(
        [[112.0, 112.0, 0.0], [224.0, 112.0, 10.0], [112.0, 0.0, 0.0]], dtype=np.float32
    )

    projected = project_landmarks(crop_points, rect, LANDMARKS_INPUT_SIZE)

    # Crop "right" is image "down" and crop "up" is image "right" at +90 degrees.
    np.testing.assert_allclose(projected[0, :2], [300.0, 200.0], atol=1e-4)
    np.testing.assert_allclose(projected[1, :2], [300.0, 256.0], atol=1e-4)
    np.testing.assert_allclose(projected[2, :2], [356.0, 200.0], atol=1e-4)
    assert projected[1, 2] == pytest.approx(12.5)
    matrix = crop_to_image_matrix(rect, LANDMARKS_INPUT_SIZE)
    np.testing.assert_allclose(abs(np.linalg.det(matrix[:, :2])), 0.25)


def test_region_from_landmarks_follows_the_hand_orientation() -> None:
    upright = _synthetic_landmarks()
    sideways = upright[:, ::-1] * [-1.0, 1.0] + [400.0, 0.0]  # rotated +90 degrees

    upright_rect = landmarks_to_hand_rect(upright)
    sideways_rect = landmarks_to_hand_rect(sideways)

    assert upright_rect.rotation == pytest.approx(0.0, abs=1e-6)
    assert sideways_rect.rotation == pytest.approx(math.pi / 2, abs=1e-6)
    assert sideways_rect.width == pytest.approx(upright_rect.width)


@requires_onnxruntime
@pytest.mark.parametrize(
    ("image_is_mirrored", "expected"), [(False, "left_hand"), (True, "right_hand")]
)
def test_handedness_is_reported_for_an_unmirrored_camera_by_default(
    image_is_mirrored, expected
) -> None:
    from inference_models.models.mediapipe_hands.hand_landmarks_onnx import (
        HAND_CLASS_NAMES,
        HandPrediction,
        hands_to_results,
    )

    hand = HandPrediction(
        landmarks=np.zeros((21, 3), dtype=np.float32),
        world_landmarks=np.zeros((21, 3), dtype=np.float32),
        presence=0.9,
        right_hand_score=0.8,  # MediaPipe says "Right" assuming a mirrored view
        rect=RotatedRect(0.0, 0.0, 1.0, 1.0, 0.0),
    )

    key_points, detections = hands_to_results(
        hands=[hand],
        scores=[0.9],
        image_is_mirrored=image_is_mirrored,
        device=torch.device("cpu"),
    )

    assert HAND_CLASS_NAMES[int(detections.class_id[0])] == expected
    assert key_points.key_points_metadata[0]["handedness_confidence"] == pytest.approx(
        0.8
    )


@requires_onnxruntime
def test_detector_boxes_get_a_second_landmark_pass_on_the_landmark_region() -> None:
    from inference_models.models.mediapipe_hands.hand_landmarks_onnx import (
        MediaPipeHandLandmarksONNX,
    )
    from inference_models.models.mediapipe_hands.mediapipe_hands_onnx import (
        MediaPipeHandsONNX,
    )

    landmarks_graph = _UprightHandGraph()
    model = MediaPipeHandsONNX(
        landmarks=MediaPipeHandLandmarksONNX(graph=landmarks_graph),
        hand_detector=_OneBoxDetector(),
    )
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    [key_points], [detections] = model(
        image, confidence=0.4, hand_presence_threshold=0.5
    )

    assert landmarks_graph.calls == 2
    assert len(detections.xyxy) == 1
    # Box score 0.8 fused with presence 0.9.
    assert float(detections.confidence[0]) == pytest.approx(0.72)
    assert tuple(key_points.xy.shape) == (1, 21, 2)


def test_tracked_region_wins_over_a_detection_of_the_same_hand() -> None:
    tracked = TrackedHand(rect=RotatedRect(100.0, 100.0, 80.0, 80.0, 0.3), score=0.6)
    same_hand = TrackedHand(rect=RotatedRect(105.0, 100.0, 80.0, 80.0, 0.0), score=0.9)
    other_hand = TrackedHand(rect=RotatedRect(300.0, 100.0, 80.0, 80.0, 0.0), score=0.8)
    third_hand = TrackedHand(rect=RotatedRect(500.0, 100.0, 80.0, 80.0, 0.0), score=0.7)

    merged = merge_tracked_and_detected(
        [tracked], [same_hand, other_hand, third_hand], max_num_hands=2
    )

    assert merged == [tracked, other_hand]


def _hand_with_100px_palm() -> np.ndarray:
    # Wrist, index MCP and pinky MCP form a 60-80-100 triangle.
    hand = np.full((21, 2), 30.0, dtype=np.float32)
    hand[[0, 5, 17]] = [[0, 60], [0, 0], [80, 0]]
    return hand


@pytest.mark.parametrize("matches, expected", [(9, [0, 1]), (10, [0])])
def test_duplicate_hands_require_ten_close_corresponding_landmarks(
    matches, expected
) -> None:
    hand = _hand_with_100px_palm()
    other = hand.copy()
    # The boxes are identical. Points exactly 20 pixels away do not match.
    movable = [i for i in range(21) if i not in (0, 5, 17)]
    other[movable[: 21 - matches]] += [12, 16]

    assert deduplicate_hands([hand, other]) == expected


@pytest.mark.parametrize("right_edge, expected", [(400, [0, 1]), (399, [0])])
def test_duplicate_hands_require_iou_strictly_above_one_fifth(
    right_edge, expected
) -> None:
    hand = _hand_with_100px_palm()
    other = hand.copy()
    other[20, 0] = right_edge  # IoU = 80 / right_edge with 20 coincident points.

    assert deduplicate_hands([hand, other]) == expected


def test_duplicate_distance_uses_the_larger_palm_in_either_order() -> None:
    small = _hand_with_100px_palm()
    large = small + [25, 0]
    large[17] = [175, 0]  # 150 pixels between index and pinky knuckles.

    assert deduplicate_hands([small, large]) == [0]
    assert deduplicate_hands([large, small]) == [0]


def test_only_retained_hands_can_suppress_later_candidates() -> None:
    hand = _hand_with_100px_palm()

    assert deduplicate_hands([hand, hand + [15, 0], hand + [30, 0]]) == [0, 2]


@requires_onnxruntime
def test_composite_filters_presence_then_keeps_first_match_per_image() -> None:
    from inference_models.models.mediapipe_hands.hand_landmarks_onnx import (
        HandPrediction,
    )
    from inference_models.models.mediapipe_hands.mediapipe_hands_onnx import (
        MediaPipeHandsONNX,
    )

    def prediction(presence: float) -> HandPrediction:
        return HandPrediction(
            landmarks=np.column_stack(
                (_synthetic_landmarks(), np.full(21, 100 * presence))
            ),
            world_landmarks=np.full((21, 3), presence),
            presence=presence,
            right_hand_score=0.1 if presence < 0.8 else 0.9,
            rect=RotatedRect(100, 100, 200, 200, 0),
        )

    model = MediaPipeHandsONNX(landmarks=Mock(device=torch.device("cpu")))
    first = (prediction(0.6), 0.8)
    stronger = (prediction(0.95), 0.9)
    keypoints, boxes = model.post_process(
        [[(prediction(0.1), 0.7), first, stronger], [stronger], []],
        pre_processing_meta=[],
    )

    assert [len(points) for points in keypoints] == [1, 1, 0]
    assert boxes[0].confidence.tolist() == pytest.approx([0.48])
    assert boxes[1].confidence.tolist() == pytest.approx([0.855])
    assert keypoints[0].key_points_metadata[0]["hand_presence"] == 0.6
    assert keypoints[0].class_id.tolist() != keypoints[1].class_id.tolist()
    np.testing.assert_allclose(keypoints[0].key_points_metadata[0]["landmarks_z"], 60)
    np.testing.assert_allclose(boxes[0].bboxes_metadata[0]["world_landmarks"], 0.6)


@requires_onnxruntime
def test_landmark_stage_normalizes_relative_depth_only_and_preserves_regions() -> None:
    from inference_models.models.mediapipe_hands.hand_landmarks_onnx import (
        MediaPipeHandLandmarksONNX,
    )

    graph = Mock(device=torch.device("cpu"))
    raw = np.zeros((2, 21, 3), dtype=np.float32)
    raw[:, :, :2] = _synthetic_landmarks()
    raw[:, :3, 2] = [0, -8, 12]
    world = np.zeros_like(raw)
    world[:, :, 2] = -0.02
    graph.run.return_value = [raw, np.ones((2, 1)), np.ones((2, 1)), world]
    model = MediaPipeHandLandmarksONNX(graph=graph)
    rects = [RotatedRect(320.25, 200, side, side, math.pi / 2) for side in (112, 224)]
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    [points], [boxes] = model(image, hand_rects=[rects])
    [unrounded], _ = model(image, hand_rects=[rects], round_keypoints=False)

    # A per-region model must keep rows aligned with the supplied crops.
    assert len(points) == 2
    assert unrounded.xy[0, 0, 0].item() == pytest.approx(296.25)
    torch.testing.assert_close(points.xy, unrounded.xy.round().int())
    for metadata, expected_z in zip(
        points.key_points_metadata, ([0, -10, 15], [0, -20, 30])
    ):
        np.testing.assert_allclose(metadata["landmarks_z"][:3], expected_z)
        np.testing.assert_allclose(np.asarray(metadata["world_landmarks"])[:, 2], -0.02)
    assert boxes.bboxes_metadata == points.key_points_metadata


@requires_onnxruntime
def test_landmark_results_carry_the_region_for_the_next_frame() -> None:
    from inference_models.models.mediapipe_hands.hand_landmarks_onnx import (
        HandPrediction,
        hands_to_results,
    )

    landmarks = np.concatenate([_synthetic_landmarks(), np.zeros((21, 1))], axis=1)
    hand = HandPrediction(
        landmarks=landmarks.astype(np.float32),
        world_landmarks=np.zeros((21, 3), dtype=np.float32),
        presence=0.9,
        right_hand_score=0.2,
        rect=RotatedRect(100.0, 100.0, 200.0, 200.0, 0.4),
    )

    key_points, _ = hands_to_results(
        hands=[hand], scores=[0.9], image_is_mirrored=False, device=torch.device("cpu")
    )

    metadata = key_points.key_points_metadata[0]
    assert metadata["hand_rect"] == pytest.approx([100.0, 100.0, 200.0, 200.0, 0.4])
    expected = landmarks_to_hand_rect(landmarks[:, :2])
    assert metadata["next_hand_rect"] == pytest.approx(
        [expected.center_x, expected.center_y, expected.width, expected.height, 0.0],
        abs=1e-4,
    )


def _synthetic_landmarks() -> np.ndarray:
    """An upright open hand around (100, 100): wrist at the bottom, fingers up."""
    landmarks = np.zeros((21, 2), dtype=np.float64)
    landmarks[0] = [100.0, 160.0]
    for finger, x in enumerate((70.0, 85.0, 100.0, 115.0, 130.0)):
        for joint in range(4):
            landmarks[1 + 4 * finger + joint] = [x, 120.0 - 15.0 * joint]
    return landmarks


class _UprightHandGraph:
    """Landmark graph stub: the same upright hand in every crop."""

    device = torch.device("cpu")

    def __init__(self):
        self.calls = 0
        crop_landmarks = _synthetic_landmarks()
        self._landmarks = (
            np.concatenate(
                [crop_landmarks - [100.0 - 112.0, 100.0 - 112.0], np.zeros((21, 1))],
                axis=1,
            )
            .reshape(1, 63)
            .astype(np.float32)
        )

    def run(self, batch: np.ndarray):
        self.calls += 1
        count = len(batch)
        return [
            np.repeat(self._landmarks, count, axis=0),
            np.full((count, 1), 0.9, dtype=np.float32),
            np.full((count, 1), 0.2, dtype=np.float32),
            np.zeros((count, 63), dtype=np.float32),
        ]


class _OneBoxDetector:
    def infer(self, images, **kwargs):
        from inference_models import Detections

        return [
            Detections(
                xyxy=torch.tensor([[200.0, 100.0, 300.0, 220.0]]),
                class_id=torch.tensor([0]),
                confidence=torch.tensor([0.8]),
            )
            for _ in images
        ]
