"""Registry of predictions verifiers used to check compilation results.

A verifier says, for one kind of model, how to turn its output into comparable
NumPy predictions, how to compare two sets of them and which tolerance schema
parametrises the comparison. Each task type has a default verifier; a model
architecture can register its own for a task and thereby define its own
tolerance fields.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
from pydantic import BaseModel

from inference_cli.lib.enterprise.inference_compiler.core.model_checks.entities import (
    ClassificationTolerance,
    DetectionsTolerance,
    InstanceSegmentationTolerance,
    KeyPointsTolerance,
    MultiLabelClassificationTolerance,
    SemanticSegmentationTolerance,
    VerificationReport,
)
from inference_cli.lib.enterprise.inference_compiler.core.model_checks.predictions_comparison import (
    ImageDetections,
    compare_classification,
    compare_detections,
    compare_instance_segmentation,
    compare_key_points,
    compare_multi_label_classification,
    SegmentationMap,
    compare_semantic_segmentation,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    VerificationConfigError,
)


@dataclass(frozen=True)
class PredictionsVerifier:
    """How to verify one kind of model.

    Attributes:
        tolerance_schema: Pydantic model of the tolerance object in the config.
        predict: Runs the model on one image (NumPy, BGR) with the given
            tolerance and returns a comparable prediction for that image.
        compare: Compares the per-image predictions of the reference and the
            compiled model.
    """

    tolerance_schema: Type[BaseModel]
    predict: Callable[[Any, np.ndarray, Any], Any]
    compare: Callable[[List[Any], List[Any], Any], VerificationReport]


def predict_detections(
    model: Any, image: np.ndarray, tolerance: DetectionsTolerance
) -> ImageDetections:
    prediction = model(image, confidence=tolerance.confidence_threshold)[0]
    detections = prediction.to_supervision()
    return ImageDetections(
        xyxy=detections.xyxy,
        class_id=detections.class_id,
        confidence=detections.confidence,
        masks=detections.mask,
    )


def predict_key_points(
    model: Any, image: np.ndarray, tolerance: KeyPointsTolerance
) -> ImageDetections:
    # The model's own key point threshold zeroes the coordinates and the
    # confidence of key points below it. Switched off, so that both models return
    # every key point and `keypoint_confidence_threshold` alone decides which
    # ones are compared.
    key_points, detections = model(
        image, confidence=tolerance.confidence_threshold, key_points_threshold=0.0
    )
    xy = key_points[0].xy.cpu().numpy()
    keypoints_confidence = key_points[0].confidence.cpu().numpy()
    if detections is not None:
        xyxy = detections[0].xyxy.cpu().numpy()
        confidence = detections[0].confidence.cpu().numpy()
    else:
        # Models without a box output: instances are matched on the box
        # enclosing their key points.
        xyxy = (
            np.concatenate([xy.min(axis=1), xy.max(axis=1)], axis=1)
            if len(xy)
            else np.zeros((0, 4), dtype=np.float32)
        )
        instance_confidence = key_points[0].detection_confidence
        confidence = (
            instance_confidence.cpu().numpy()
            if instance_confidence is not None
            else keypoints_confidence.mean(axis=1)
        )
    return ImageDetections(
        xyxy=xyxy,
        class_id=key_points[0].class_id.cpu().numpy(),
        confidence=confidence,
        keypoints_xy=xy,
        keypoints_confidence=keypoints_confidence,
    )


def predict_classification(model: Any, image: np.ndarray, tolerance: Any) -> np.ndarray:
    return model(image).confidence[0].float().cpu().numpy()


def predict_multi_label_classification(
    model: Any, image: np.ndarray, tolerance: Any
) -> np.ndarray:
    return model(image)[0].confidence.float().cpu().numpy()


def predict_semantic_segmentation(
    model: Any, image: np.ndarray, tolerance: Any
) -> SegmentationMap:
    result = model(image)[0]
    return SegmentationMap(
        class_id=result.segmentation_map.cpu().numpy(),
        confidence=result.confidence.float().cpu().numpy(),
    )


DEFAULT_VERIFIERS: Dict[str, PredictionsVerifier] = {
    "object-detection": PredictionsVerifier(
        tolerance_schema=DetectionsTolerance,
        predict=predict_detections,
        compare=compare_detections,
    ),
    "instance-segmentation": PredictionsVerifier(
        tolerance_schema=InstanceSegmentationTolerance,
        predict=predict_detections,
        compare=compare_instance_segmentation,
    ),
    "keypoint-detection": PredictionsVerifier(
        tolerance_schema=KeyPointsTolerance,
        predict=predict_key_points,
        compare=compare_key_points,
    ),
    "classification": PredictionsVerifier(
        tolerance_schema=ClassificationTolerance,
        predict=predict_classification,
        compare=compare_classification,
    ),
    "multi-label-classification": PredictionsVerifier(
        tolerance_schema=MultiLabelClassificationTolerance,
        predict=predict_multi_label_classification,
        compare=compare_multi_label_classification,
    ),
    "semantic-segmentation": PredictionsVerifier(
        tolerance_schema=SemanticSegmentationTolerance,
        predict=predict_semantic_segmentation,
        compare=compare_semantic_segmentation,
    ),
}

ARCHITECTURE_VERIFIERS: Dict[Tuple[str, str], PredictionsVerifier] = {}


def register_predictions_verifier(
    model_architecture: str, task_type: str, verifier: PredictionsVerifier
) -> None:
    """Register a verifier that replaces the task default for one architecture."""
    ARCHITECTURE_VERIFIERS[(model_architecture, task_type)] = verifier


def resolve_predictions_verifier(
    model_architecture: str, task_type: Optional[str]
) -> PredictionsVerifier:
    """Find the verifier for a model: its own if registered, else the task default.

    Raises:
        VerificationConfigError: When no verifier covers the model.
    """
    verifier = ARCHITECTURE_VERIFIERS.get((model_architecture, task_type))
    if verifier is None:
        verifier = DEFAULT_VERIFIERS.get(task_type)
    if verifier is None:
        raise VerificationConfigError(
            "Verification of compilation results is not supported for model "
            f"architecture '{model_architecture}' with task type '{task_type}'."
        )
    return verifier
