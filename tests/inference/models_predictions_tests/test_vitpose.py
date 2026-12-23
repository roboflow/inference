import numpy as np
import pytest

from inference.core.entities.responses.inference import (
    KeypointsDetectionInferenceResponse,
)
from inference.models.utils import get_model
from inference_models.models.vitpose.vitpose_hf import COCO_PERSON_KEYPOINT_NAMES


def _assert_pose_matches_reference(
    prediction_response: KeypointsDetectionInferenceResponse,
    reference_response: KeypointsDetectionInferenceResponse,
) -> None:
    assert len(prediction_response.predictions) >= 1
    ref_pred = reference_response.predictions[0]
    best_pred = min(
        prediction_response.predictions,
        key=lambda pred: abs(pred.x - ref_pred.x) + abs(pred.y - ref_pred.y),
    )

    assert best_pred.class_name == "person"
    assert best_pred.confidence >= 0.5
    assert abs(best_pred.x - ref_pred.x) <= 15.0
    assert abs(best_pred.y - ref_pred.y) <= 15.0

    ref_kps = {kp.class_name: kp for kp in ref_pred.keypoints}
    pred_kps = {kp.class_name: kp for kp in best_pred.keypoints}
    assert len(pred_kps) >= 10

    errors = []
    for name in COCO_PERSON_KEYPOINT_NAMES:
        if name not in ref_kps or ref_kps[name].confidence < 0.5:
            continue
        assert name in pred_kps, f"Missing expected visible keypoint: {name}"
        pred_kp = pred_kps[name]
        assert 0.0 <= pred_kp.confidence <= 1.0
        dist = float(np.hypot(pred_kp.x - ref_kps[name].x, pred_kp.y - ref_kps[name].y))
        errors.append(dist)

    assert len(errors) >= 10
    assert float(np.mean(errors)) <= 10.0
    assert float(np.max(errors)) <= 15.0


@pytest.mark.slow
def test_vitpose_base_simple_single_and_batch_inference(
    person_image: np.ndarray,
    yolo26_pose_reference_prediction: KeypointsDetectionInferenceResponse,
) -> None:
    model = get_model("vitpose/base-simple")

    single_result = model.infer(person_image, confidence=0.4)
    assert len(single_result) == 1
    _assert_pose_matches_reference(
        prediction_response=single_result[0],
        reference_response=yolo26_pose_reference_prediction,
    )

    batch_result = model.infer([person_image, person_image], confidence=0.4)
    assert len(batch_result) == 2
    for response in batch_result:
        _assert_pose_matches_reference(
            prediction_response=response,
            reference_response=yolo26_pose_reference_prediction,
        )


@pytest.mark.slow
def test_vitpose_plus_base_moe_inference(
    person_image: np.ndarray,
    yolo26_pose_reference_prediction: KeypointsDetectionInferenceResponse,
) -> None:
    model = get_model("vitpose/plus-base")

    result = model.infer(person_image, confidence=0.4)

    assert len(result) == 1
    _assert_pose_matches_reference(
        prediction_response=result[0],
        reference_response=yolo26_pose_reference_prediction,
    )
