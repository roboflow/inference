"""Comparison of post-processed predictions of two models, per task type.

Everything here works on NumPy copies of the predictions, one entry per image,
so the rules can be tested without a GPU.

Matching rule for detection-like tasks, for one image:

    confident(A) = predictions of A with confidence >= threshold + margin
    for each a in confident(A), best confidence first:
        b = unused prediction of B, same class, highest box IoU with a
        a is matched when IoU(a, b) >= min_box_iou

The rule runs in both directions (reference -> compiled, compiled -> reference),
so missing and extra predictions both lower the matched fraction.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from inference_cli.lib.enterprise.inference_compiler.core.model_checks.entities import (
    ClassificationTolerance,
    DetectionsTolerance,
    InstanceSegmentationTolerance,
    KeyPointsTolerance,
    MultiLabelClassificationTolerance,
    SemanticSegmentationTolerance,
    VerificationReport,
    at_least,
    at_most,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    ModelVerificationError,
)


@dataclass
class ImageDetections:
    """Detection-like predictions for one image.

    Attributes:
        xyxy: Boxes, shape (n, 4).
        class_id: Shape (n,).
        confidence: Shape (n,).
        masks: Boolean masks in image coordinates, shape (n, h, w), for
            instance segmentation.
        keypoints_xy: Shape (n, k, 2), for key points detection.
        keypoints_confidence: Shape (n, k), for key points detection.
    """

    xyxy: np.ndarray
    class_id: np.ndarray
    confidence: np.ndarray
    masks: Optional[np.ndarray] = None
    keypoints_xy: Optional[np.ndarray] = None
    keypoints_confidence: Optional[np.ndarray] = None


@dataclass
class SegmentationMap:
    """Semantic segmentation prediction for one image.

    Attributes:
        class_id: Class of every pixel, shape (h, w).
        confidence: Confidence of every pixel, shape (h, w).
    """

    class_id: np.ndarray
    confidence: np.ndarray


def compare_detections(
    reference: List[ImageDetections],
    compiled: List[ImageDetections],
    tolerance: DetectionsTolerance,
) -> VerificationReport:
    pairs, confident, matched = _match_all_images(reference, compiled, tolerance)
    confidence_difference = max(
        (
            abs(float(ref.confidence[i]) - float(comp.confidence[j]))
            for ref, comp, i, j in pairs
        ),
        default=0.0,
    )
    return VerificationReport(
        metrics=[
            at_least(
                "matched fraction of confident predictions",
                matched / confident,
                tolerance.min_matched_fraction,
            ),
            at_most(
                "largest confidence difference of matched predictions",
                confidence_difference,
                tolerance.max_confidence_difference,
            ),
        ]
    )


def compare_instance_segmentation(
    reference: List[ImageDetections],
    compiled: List[ImageDetections],
    tolerance: InstanceSegmentationTolerance,
) -> VerificationReport:
    report = compare_detections(reference, compiled, tolerance)
    pairs, _, _ = _match_all_images(reference, compiled, tolerance)
    lowest_mask_iou = min(
        (_mask_iou(ref.masks[i], comp.masks[j]) for ref, comp, i, j in pairs),
        default=1.0,
    )
    report.metrics.append(
        at_least(
            "lowest mask IoU of matched predictions",
            lowest_mask_iou,
            tolerance.min_mask_iou,
        )
    )
    return report


def compare_key_points(
    reference: List[ImageDetections],
    compiled: List[ImageDetections],
    tolerance: KeyPointsTolerance,
) -> VerificationReport:
    report = compare_detections(reference, compiled, tolerance)
    pairs, _, _ = _match_all_images(reference, compiled, tolerance)
    largest_distance, largest_confidence_difference, compared = 0.0, 0.0, 0
    for ref, comp, i, j in pairs:
        ref_confidence, comp_confidence = (
            ref.keypoints_confidence[i],
            comp.keypoints_confidence[j],
        )
        if ref_confidence.shape != comp_confidence.shape:
            raise ModelVerificationError(
                "Matched predictions differ in the number of key points: "
                f"{ref_confidence.shape[0]} vs {comp_confidence.shape[0]}"
            )
        # A key point counts when either model sees it: one that the compiled
        # model lost, or invented, must reach the checks too.
        visible = (ref_confidence >= tolerance.keypoint_confidence_threshold) | (
            comp_confidence >= tolerance.keypoint_confidence_threshold
        )
        if not visible.any():
            continue
        compared += int(visible.sum())
        distances = np.linalg.norm(
            ref.keypoints_xy[i][visible].astype(np.float64)
            - comp.keypoints_xy[j][visible].astype(np.float64),
            axis=1,
        )
        if not np.isfinite(distances).all():
            raise ModelVerificationError(
                "A model returned key point coordinates that are not finite "
                "(NaN or infinity) for a compared key point."
            )
        largest_distance = max(largest_distance, float(distances.max()))
        largest_confidence_difference = max(
            largest_confidence_difference,
            float(np.abs(ref_confidence[visible] - comp_confidence[visible]).max()),
        )
    if compared == 0:
        raise ModelVerificationError(
            "No key point of a matched prediction has confidence of at least "
            f"{tolerance.keypoint_confidence_threshold:.2f} in either model - "
            "nothing to compare. Provide images with visible key points, or "
            "lower `keypoint_confidence_threshold`."
        )
    report.metrics.extend(
        [
            at_most(
                "largest key point distance of matched predictions [px]",
                largest_distance,
                tolerance.max_keypoint_distance_px,
            ),
            at_most(
                "largest key point confidence difference of matched predictions",
                largest_confidence_difference,
                tolerance.max_keypoint_confidence_difference,
            ),
        ]
    )
    return report


def compare_classification(
    reference: List[np.ndarray],
    compiled: List[np.ndarray],
    tolerance: ClassificationTolerance,
) -> VerificationReport:
    """Compare per-image class confidence vectors of single-label classifiers."""
    _ensure_same_number_of_images(reference, compiled)
    largest_difference = _largest_difference(reference, compiled)
    same_top_class = [
        int(np.argmax(ref)) == int(np.argmax(comp))
        for ref, comp in zip(reference, compiled)
    ]
    return VerificationReport(
        metrics=[
            at_least(
                "fraction of images with the same top class",
                sum(same_top_class) / len(same_top_class),
                tolerance.min_top_class_agreement,
            ),
            at_most(
                "largest class confidence difference",
                largest_difference,
                tolerance.max_confidence_difference,
            ),
        ]
    )


def compare_multi_label_classification(
    reference: List[np.ndarray],
    compiled: List[np.ndarray],
    tolerance: MultiLabelClassificationTolerance,
) -> VerificationReport:
    _ensure_same_number_of_images(reference, compiled)
    return VerificationReport(
        metrics=[
            at_most(
                "largest class confidence difference",
                _largest_difference(reference, compiled),
                tolerance.max_confidence_difference,
            ),
        ]
    )


def compare_semantic_segmentation(
    reference: List[SegmentationMap],
    compiled: List[SegmentationMap],
    tolerance: SemanticSegmentationTolerance,
) -> VerificationReport:
    """Compare per-image class maps.

    Pixel agreement alone is dominated by the largest class: a compiled model
    that returns only background still agrees on every background pixel. The
    class IoU catches it:

        for each class present in either model, over all images:
            IoU = pixels both models give the class / pixels either model gives it
    """
    _ensure_same_number_of_images(reference, compiled)
    lowest_agreement = 1.0
    intersections: Dict[int, int] = {}
    unions: Dict[int, int] = {}
    for ref, comp in zip(reference, compiled):
        if ref.class_id.shape != comp.class_id.shape:
            raise ModelVerificationError(
                "Segmentation maps differ in shape: "
                f"{ref.class_id.shape} vs {comp.class_id.shape}"
            )
        _ensure_finite(ref.confidence, what="pixel confidences", model_name="ONNX")
        _ensure_finite(
            comp.confidence, what="pixel confidences", model_name="compiled"
        )
        same = ref.class_id == comp.class_id
        lowest_agreement = min(lowest_agreement, float(same.mean()))
        for class_id in np.union1d(ref.class_id, comp.class_id).tolist():
            in_ref, in_comp = ref.class_id == class_id, comp.class_id == class_id
            intersections[class_id] = intersections.get(class_id, 0) + int(
                np.logical_and(in_ref, in_comp).sum()
            )
            unions[class_id] = unions.get(class_id, 0) + int(
                np.logical_or(in_ref, in_comp).sum()
            )
    lowest_class_iou = min(
        intersections[class_id] / unions[class_id] for class_id in unions
    )
    return VerificationReport(
        metrics=[
            at_least(
                "lowest fraction of pixels with the same class",
                lowest_agreement,
                tolerance.min_pixel_agreement,
            ),
            at_least(
                "lowest class IoU over all images",
                lowest_class_iou,
                tolerance.min_class_iou,
            ),
        ]
    )


MatchedPair = Tuple[ImageDetections, ImageDetections, int, int]


def _match_all_images(
    reference: List[ImageDetections],
    compiled: List[ImageDetections],
    tolerance: DetectionsTolerance,
) -> Tuple[List[MatchedPair], int, int]:
    """Match predictions of all images in both directions.

    Returns:
        The matched (reference, compiled) pairs found in either direction, each
        pair once; the number of confident predictions of both models; and the
        number of those that have a counterpart.

        A pair found only in the compiled -> reference direction is a confident
        compiled prediction whose reference counterpart is below the confidence
        margin. It must reach the confidence, mask and key point checks too.
    """
    _ensure_same_number_of_images(reference, compiled)
    _ensure_finite_detections(reference, model_name="ONNX")
    _ensure_finite_detections(compiled, model_name="compiled")
    pairs: List[MatchedPair] = []
    confident, matched = 0, 0
    for ref, comp in zip(reference, compiled):
        forward, forward_confident = _match(ref, comp, tolerance)
        backward, backward_confident = _match(comp, ref, tolerance)
        image_pairs = dict.fromkeys(forward + [(i, j) for j, i in backward])
        pairs.extend((ref, comp, i, j) for i, j in image_pairs)
        confident += forward_confident + backward_confident
        matched += len(forward) + len(backward)
    if confident == 0:
        raise ModelVerificationError(
            "Neither model produced a prediction with confidence of at least "
            f"{tolerance.confidence_threshold + tolerance.confidence_margin:.2f} "
            "on the verification images - nothing to compare. Provide images "
            "with objects the model detects, or lower the threshold."
        )
    return pairs, confident, matched


def _match(
    source: ImageDetections,
    target: ImageDetections,
    tolerance: DetectionsTolerance,
) -> Tuple[List[Tuple[int, int]], int]:
    confident_from = tolerance.confidence_threshold + tolerance.confidence_margin
    confident = [
        int(i)
        for i in np.argsort(-source.confidence, kind="stable")
        if source.confidence[i] >= confident_from
    ]
    used = set()
    matches = []
    for i in confident:
        best_index, best_iou = None, 0.0
        for j in range(len(target.confidence)):
            if j in used or target.class_id[j] != source.class_id[i]:
                continue
            iou = _box_iou(source.xyxy[i], target.xyxy[j])
            if iou > best_iou:
                best_index, best_iou = j, iou
        if best_index is not None and best_iou >= tolerance.min_box_iou:
            used.add(best_index)
            matches.append((i, best_index))
    return matches, len(confident)


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = float(width) * float(height)
    union = (
        float(first[2] - first[0]) * float(first[3] - first[1])
        + float(second[2] - second[0]) * float(second[3] - second[1])
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        raise ModelVerificationError(
            f"Instance masks differ in shape: {first.shape} vs {second.shape}"
        )
    union = np.logical_or(first, second).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(first, second).sum() / union)


def _largest_difference(
    reference: List[np.ndarray], compiled: List[np.ndarray]
) -> float:
    largest = 0.0
    for ref, comp in zip(reference, compiled):
        if ref.shape != comp.shape:
            raise ModelVerificationError(
                f"Class confidences differ in shape: {ref.shape} vs {comp.shape}"
            )
        _ensure_finite(ref, what="class confidences", model_name="ONNX")
        _ensure_finite(comp, what="class confidences", model_name="compiled")
        largest = max(largest, float(np.abs(ref - comp).max()))
    return largest


def _ensure_same_number_of_images(reference: list, compiled: list) -> None:
    if len(reference) != len(compiled) or len(reference) == 0:
        raise ModelVerificationError(
            "Models returned predictions for a different number of images: "
            f"{len(reference)} vs {len(compiled)}"
        )


def _ensure_finite_detections(
    detections: List[ImageDetections], model_name: str
) -> None:
    for image_detections in detections:
        _ensure_finite(image_detections.xyxy, what="boxes", model_name=model_name)
        _ensure_finite(
            image_detections.confidence, what="confidences", model_name=model_name
        )
        if image_detections.keypoints_confidence is not None:
            _ensure_finite(
                image_detections.keypoints_confidence,
                what="key point confidences",
                model_name=model_name,
            )


def _ensure_finite(values: np.ndarray, what: str, model_name: str) -> None:
    """Refuse NaN and infinity: `max()` and `>=` silently drop them, so a broken
    model would otherwise report a difference of zero."""
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ModelVerificationError(
            f"The {model_name} model returned {what} that are not finite "
            "(NaN or infinity) on the verification images."
        )
