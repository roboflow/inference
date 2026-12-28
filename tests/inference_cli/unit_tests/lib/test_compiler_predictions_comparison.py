import numpy as np
import pytest

from inference_cli.lib.enterprise.inference_compiler.core.model_checks.entities import (
    ClassificationTolerance,
    DetectionsTolerance,
    InstanceSegmentationTolerance,
    KeyPointsTolerance,
    MultiLabelClassificationTolerance,
    SemanticSegmentationTolerance,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.predictions_comparison import (
    ImageDetections,
    SegmentationMap,
    compare_classification,
    compare_detections,
    compare_instance_segmentation,
    compare_key_points,
    compare_multi_label_classification,
    compare_semantic_segmentation,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    ModelVerificationError,
)

TOLERANCE = dict(
    confidence_threshold=0.4,
    confidence_margin=0.1,
    min_box_iou=0.9,
    max_confidence_difference=0.05,
    min_matched_fraction=1.0,
)


def detections(boxes, classes, confidences, **extra) -> ImageDetections:
    return ImageDetections(
        xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
        class_id=np.array(classes, dtype=np.int64),
        confidence=np.array(confidences, dtype=np.float32),
        **extra,
    )


def metrics(report) -> dict:
    return {metric.name: metric for metric in report.metrics}


KEY_POINTS_TOLERANCE = dict(
    **TOLERANCE,
    keypoint_confidence_threshold=0.5,
    max_keypoint_distance_px=5.0,
    max_keypoint_confidence_difference=0.05,
)
SEGMENTATION_TOLERANCE = dict(min_pixel_agreement=0.95, min_class_iou=0.5)


def key_points(xy, confidence) -> ImageDetections:
    """One instance with the given key points."""
    return detections(
        [[0, 0, 100, 100]],
        [0],
        [0.9],
        keypoints_xy=np.array([xy], dtype=np.float32),
        keypoints_confidence=np.array([confidence], dtype=np.float32),
    )


def segmentation(class_id: np.ndarray, confidence: float = 0.9) -> SegmentationMap:
    return SegmentationMap(
        class_id=class_id,
        confidence=np.full(class_id.shape, confidence, dtype=np.float32),
    )


def test_identical_detections_pass() -> None:
    prediction = detections(
        [[0, 0, 100, 100], [200, 200, 300, 300]], [0, 1], [0.9, 0.8]
    )

    report = compare_detections(
        [prediction], [prediction], DetectionsTolerance(**TOLERANCE)
    )

    assert report.passed
    assert metrics(report)["matched fraction of confident predictions"].value == 1.0


def test_missing_confident_detection_lowers_matched_fraction() -> None:
    reference = detections([[0, 0, 100, 100], [200, 200, 300, 300]], [0, 1], [0.9, 0.8])
    compiled = detections([[0, 0, 100, 100]], [0], [0.9])

    report = compare_detections(
        [reference], [compiled], DetectionsTolerance(**TOLERANCE)
    )

    # 3 confident predictions in total (2 reference + 1 compiled), 2 have a counterpart
    assert not report.passed
    assert metrics(report)[
        "matched fraction of confident predictions"
    ].value == pytest.approx(2 / 3)


def test_extra_confident_detection_in_compiled_model_is_counted() -> None:
    reference = detections([[0, 0, 100, 100]], [0], [0.9])
    compiled = detections([[0, 0, 100, 100], [200, 200, 300, 300]], [0, 1], [0.9, 0.8])

    report = compare_detections(
        [reference], [compiled], DetectionsTolerance(**TOLERANCE)
    )

    assert not report.passed


def test_detection_inside_confidence_margin_may_disappear() -> None:
    # 0.45 is above the threshold (0.4) but below threshold + margin (0.5)
    reference = detections(
        [[0, 0, 100, 100], [200, 200, 300, 300]], [0, 1], [0.9, 0.45]
    )
    compiled = detections([[0, 0, 100, 100]], [0], [0.9])

    report = compare_detections(
        [reference], [compiled], DetectionsTolerance(**TOLERANCE)
    )

    assert report.passed


def test_same_box_with_another_class_is_not_a_match() -> None:
    reference = detections([[0, 0, 100, 100]], [0], [0.9])
    compiled = detections([[0, 0, 100, 100]], [1], [0.9])

    report = compare_detections(
        [reference], [compiled], DetectionsTolerance(**TOLERANCE)
    )

    assert metrics(report)["matched fraction of confident predictions"].value == 0.0


def test_box_below_min_iou_is_not_a_match() -> None:
    reference = detections([[0, 0, 100, 100]], [0], [0.9])
    compiled = detections([[0, 0, 100, 80]], [0], [0.9])  # IoU 0.8

    report = compare_detections(
        [reference], [compiled], DetectionsTolerance(**TOLERANCE)
    )

    assert not report.passed


def test_confidence_difference_of_matched_detections_is_limited() -> None:
    reference = detections([[0, 0, 100, 100]], [0], [0.9])
    compiled = detections([[0, 0, 100, 100]], [0], [0.8])

    report = compare_detections(
        [reference], [compiled], DetectionsTolerance(**TOLERANCE)
    )

    difference = metrics(report)["largest confidence difference of matched predictions"]
    assert difference.value == pytest.approx(0.1)
    assert not difference.passed


def test_no_confident_prediction_at_all_is_an_error() -> None:
    weak = detections([[0, 0, 100, 100]], [0], [0.45])

    with pytest.raises(ModelVerificationError, match="nothing to compare"):
        compare_detections([weak], [weak], DetectionsTolerance(**TOLERANCE))


def test_mask_iou_of_matched_instances_is_limited() -> None:
    reference_mask = np.zeros((1, 10, 10), dtype=bool)
    reference_mask[0, :, :5] = True
    compiled_mask = np.zeros((1, 10, 10), dtype=bool)
    compiled_mask[0, :, :4] = True
    reference = detections([[0, 0, 5, 10]], [0], [0.9], masks=reference_mask)
    compiled = detections([[0, 0, 5, 10]], [0], [0.9], masks=compiled_mask)

    passing = compare_instance_segmentation(
        [reference],
        [compiled],
        InstanceSegmentationTolerance(**TOLERANCE, min_mask_iou=0.8),
    )
    failing = compare_instance_segmentation(
        [reference],
        [compiled],
        InstanceSegmentationTolerance(**TOLERANCE, min_mask_iou=0.9),
    )

    assert passing.passed
    assert metrics(failing)["lowest mask IoU of matched predictions"].value == 0.8
    assert not failing.passed


def test_key_point_distance_ignores_low_confidence_key_points() -> None:
    reference = detections(
        [[0, 0, 100, 100]],
        [0],
        [0.9],
        keypoints_xy=np.array([[[10.0, 10.0], [50.0, 50.0]]]),
        keypoints_confidence=np.array([[0.9, 0.1]]),
    )
    compiled = detections(
        [[0, 0, 100, 100]],
        [0],
        [0.9],
        keypoints_xy=np.array([[[13.0, 14.0], [90.0, 90.0]]]),
        keypoints_confidence=np.array([[0.9, 0.1]]),
    )

    report = compare_key_points(
        [reference],
        [compiled],
        KeyPointsTolerance(**KEY_POINTS_TOLERANCE),
    )

    distance = metrics(report)["largest key point distance of matched predictions [px]"]
    assert distance.value == pytest.approx(5.0)
    assert report.passed


def test_key_point_confidence_difference_is_compared() -> None:
    # given
    reference = key_points(xy=[[10.0, 10.0]], confidence=[0.95])
    compiled = key_points(xy=[[10.0, 10.0]], confidence=[0.55])

    # when
    report = compare_key_points(
        [reference], [compiled], KeyPointsTolerance(**KEY_POINTS_TOLERANCE)
    )

    # then
    difference = metrics(report)[
        "largest key point confidence difference of matched predictions"
    ]
    assert difference.value == pytest.approx(0.4)
    assert not report.passed


def test_key_point_seen_only_by_the_compiled_model_is_compared() -> None:
    # given
    # The compiled model reports a confident key point far away from the place
    # the reference model put it with low confidence.
    reference = key_points(xy=[[10.0, 10.0], [50.0, 50.0]], confidence=[0.9, 0.1])
    compiled = key_points(xy=[[10.0, 10.0], [90.0, 90.0]], confidence=[0.9, 0.95])

    # when
    report = compare_key_points(
        [reference], [compiled], KeyPointsTolerance(**KEY_POINTS_TOLERANCE)
    )

    # then
    distance = metrics(report)["largest key point distance of matched predictions [px]"]
    assert distance.value == pytest.approx(np.hypot(40.0, 40.0))
    assert not report.passed


def test_key_points_without_any_compared_key_point_is_an_error() -> None:
    # given
    # A compiled model that lost every key point, next to a reference whose key
    # points are all below the threshold: there is nothing to judge.
    reference = key_points(xy=[[10.0, 10.0]], confidence=[0.2])
    compiled = key_points(xy=[[0.0, 0.0]], confidence=[0.0])

    # when / then
    with pytest.raises(ModelVerificationError, match="nothing to compare"):
        compare_key_points(
            [reference], [compiled], KeyPointsTolerance(**KEY_POINTS_TOLERANCE)
        )


def test_key_points_lost_by_the_compiled_model_fail() -> None:
    # given
    reference = key_points(xy=[[10.0, 10.0]], confidence=[0.9])
    compiled = key_points(xy=[[0.0, 0.0]], confidence=[0.0])

    # when
    report = compare_key_points(
        [reference], [compiled], KeyPointsTolerance(**KEY_POINTS_TOLERANCE)
    )

    # then
    assert not report.passed


def test_classification_top_class_agreement_and_confidence_difference() -> None:
    reference = [np.array([0.7, 0.3]), np.array([0.4, 0.6])]
    compiled = [np.array([0.6, 0.4]), np.array([0.55, 0.45])]

    report = compare_classification(
        reference,
        compiled,
        ClassificationTolerance(
            min_top_class_agreement=1.0, max_confidence_difference=0.2
        ),
    )

    assert metrics(report)["fraction of images with the same top class"].value == 0.5
    assert metrics(report)[
        "largest class confidence difference"
    ].value == pytest.approx(0.15)
    assert not report.passed


def test_multi_label_classification_confidence_difference() -> None:
    report = compare_multi_label_classification(
        [np.array([0.9, 0.2])],
        [np.array([0.88, 0.21])],
        MultiLabelClassificationTolerance(max_confidence_difference=0.05),
    )

    assert report.passed


def test_semantic_segmentation_reports_the_worst_image() -> None:
    background = np.zeros((10, 10), dtype=np.int64)
    changed = np.zeros((10, 10), dtype=np.int64)
    changed[0, :] = 1
    reference = [segmentation(background), segmentation(background)]
    compiled = [segmentation(background), segmentation(changed)]

    report = compare_semantic_segmentation(
        reference, compiled, SemanticSegmentationTolerance(**SEGMENTATION_TOLERANCE)
    )

    assert metrics(report)["lowest fraction of pixels with the same class"].value == 0.9
    assert not report.passed


def test_semantic_segmentation_fails_when_the_compiled_model_returns_only_background() -> (
    None
):
    # given
    # 4% of the pixels are foreground. A model that returns only background
    # agrees on 96% of the pixels, above the 0.95 limit.
    reference_map = np.zeros((10, 10), dtype=np.int64)
    reference_map[0, :4] = 1
    compiled_map = np.zeros((10, 10), dtype=np.int64)

    # when
    report = compare_semantic_segmentation(
        [segmentation(reference_map)],
        [segmentation(compiled_map)],
        SemanticSegmentationTolerance(**SEGMENTATION_TOLERANCE),
    )

    # then
    assert metrics(report)["lowest fraction of pixels with the same class"].passed
    class_iou = metrics(report)["lowest class IoU over all images"]
    assert class_iou.value == 0.0
    assert not report.passed


def test_semantic_segmentation_class_iou_is_counted_over_all_images() -> None:
    # given
    first = np.zeros((10, 10), dtype=np.int64)
    first[0, :] = 1
    second = np.zeros((10, 10), dtype=np.int64)
    second[:2, :] = 1
    second_compiled = np.zeros((10, 10), dtype=np.int64)
    second_compiled[0, :] = 1

    # when
    report = compare_semantic_segmentation(
        [segmentation(first), segmentation(second)],
        [segmentation(first), segmentation(second_compiled)],
        SemanticSegmentationTolerance(min_pixel_agreement=0.5, min_class_iou=0.5),
    )

    # then
    # Class 1: 10 + 10 common pixels of 10 + 20 in either map.
    class_iou = metrics(report)["lowest class IoU over all images"]
    assert class_iou.value == pytest.approx(20 / 30)
    assert report.passed


@pytest.mark.parametrize("broken_model", ["reference", "compiled"])
def test_semantic_segmentation_with_non_finite_confidence_is_an_error(
    broken_model: str,
) -> None:
    # given
    # An engine that returns NaN gives every pixel the background class.
    background = np.zeros((10, 10), dtype=np.int64)
    healthy = segmentation(background)
    broken = segmentation(background, confidence=np.nan)
    reference = broken if broken_model == "reference" else healthy
    compiled = broken if broken_model == "compiled" else healthy

    # when / then
    with pytest.raises(ModelVerificationError, match="not finite"):
        compare_semantic_segmentation(
            [reference],
            [compiled],
            SemanticSegmentationTolerance(**SEGMENTATION_TOLERANCE),
        )


def test_different_number_of_images_is_an_error() -> None:
    with pytest.raises(ModelVerificationError, match="different number of images"):
        compare_classification(
            [np.array([1.0])],
            [],
            ClassificationTolerance(
                min_top_class_agreement=1.0, max_confidence_difference=0.0
            ),
        )


def test_pair_matched_only_from_the_compiled_side_reaches_the_confidence_check() -> (
    None
):
    # given - the reference prediction is inside the margin (0.41 < 0.50), so the
    # pair is found only when matching starts from the compiled prediction.
    reference = detections([[0, 0, 100, 100]], [0], [0.41])
    compiled = detections([[0, 0, 100, 100]], [0], [0.99])
    tolerance = DetectionsTolerance(**{**TOLERANCE, "max_confidence_difference": 0.01})

    # when
    report = compare_detections([reference], [compiled], tolerance)

    # then
    difference = metrics(report)["largest confidence difference of matched predictions"]
    assert difference.value == pytest.approx(0.58)
    assert not report.passed


def test_pair_matched_only_from_the_compiled_side_reaches_the_mask_check() -> None:
    # given
    reference_mask = np.zeros((1, 10, 10), dtype=bool)
    reference_mask[0, :5] = True
    compiled_mask = np.zeros((1, 10, 10), dtype=bool)
    compiled_mask[0, 5:] = True
    reference = detections([[0, 0, 100, 100]], [0], [0.41], masks=reference_mask)
    compiled = detections([[0, 0, 100, 100]], [0], [0.99], masks=compiled_mask)
    tolerance = InstanceSegmentationTolerance(
        **{**TOLERANCE, "max_confidence_difference": 1.0}, min_mask_iou=0.9
    )

    # when
    report = compare_instance_segmentation([reference], [compiled], tolerance)

    # then
    assert metrics(report)["lowest mask IoU of matched predictions"].value == 0.0
    assert not report.passed


def test_pair_matched_from_both_sides_is_compared_once() -> None:
    # given
    prediction = detections([[0, 0, 100, 100]], [0], [0.9])

    # when
    report = compare_detections(
        [prediction], [prediction], DetectionsTolerance(**TOLERANCE)
    )

    # then - 2 confident predictions (one per model), both matched
    assert metrics(report)["matched fraction of confident predictions"].value == 1.0
    assert report.passed


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_non_finite_class_confidence_is_an_error(bad_value: float) -> None:
    # given - without the check `max(0.0, nan)` keeps 0.0 and hides the 0.49 error
    reference = [np.array([0.5, 0.5])]
    compiled = [np.array([bad_value, 0.99])]

    # when / then
    with pytest.raises(ModelVerificationError):
        compare_classification(
            reference,
            compiled,
            ClassificationTolerance(
                min_top_class_agreement=0.0, max_confidence_difference=0.01
            ),
        )
    with pytest.raises(ModelVerificationError):
        compare_multi_label_classification(
            reference,
            compiled,
            MultiLabelClassificationTolerance(max_confidence_difference=0.01),
        )


def test_non_finite_detection_confidence_is_an_error() -> None:
    # given
    reference = detections([[0, 0, 100, 100]], [0], [0.9])
    compiled = detections([[0, 0, 100, 100]], [0], [np.nan])

    # when / then
    with pytest.raises(ModelVerificationError):
        compare_detections([reference], [compiled], DetectionsTolerance(**TOLERANCE))


def test_non_finite_key_point_of_a_visible_key_point_is_an_error() -> None:
    # given
    reference = detections(
        [[0, 0, 100, 100]],
        [0],
        [0.9],
        keypoints_xy=np.array([[[10.0, 10.0]]]),
        keypoints_confidence=np.array([[0.9]]),
    )
    compiled = detections(
        [[0, 0, 100, 100]],
        [0],
        [0.9],
        keypoints_xy=np.array([[[np.nan, 10.0]]]),
        keypoints_confidence=np.array([[0.9]]),
    )

    # when / then
    with pytest.raises(ModelVerificationError):
        compare_key_points(
            [reference],
            [compiled],
            KeyPointsTolerance(**KEY_POINTS_TOLERANCE),
        )
