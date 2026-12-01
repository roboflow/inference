import numpy as np
import pytest
import torch

# The ONNX fixture's model (RF-DETR Oriented 2X Large, forklifts, letterbox 1024) compiled by the platform's TRT
# compiler for T4 in FP16. Expected values are the ONNX package's (test_rfdetr_obb_predictions_onnx.py); FP16 engines
# stay within about 0.5 px and 0.001 rad of them, so the tolerances below leave room for the T4 build.
CLASS_HEADING = {"forklift": True, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
NUMPY_BOTH_CLASSES_OBB = np.array(
    [
        [190.97, 397.00, 243.18, 282.24, 0.1706],
        [1153.19, 427.53, 484.79, 198.84, -2.4668],
    ]
)
NUMPY_BOTH_CLASSES_CONFIDENCE = np.array([0.9868, 0.9722])
NUMPY_FORKLIFT_OBB = np.array([[999.23, 368.99, 486.50, 180.61, -1.7541]])
NUMPY_FORKLIFT_CONFIDENCE = np.array([0.9779])
TORCH_BOTH_CLASSES_OBB = np.array(
    [
        [190.96, 396.98, 241.05, 280.55, 0.1733],
        [1153.59, 427.17, 485.77, 197.72, -2.4623],
    ]
)
TORCH_BOTH_CLASSES_CONFIDENCE = np.array([0.9866, 0.9729])
TORCH_FORKLIFT_OBB = np.array([[998.28, 368.84, 487.82, 180.49, -1.7562]])
TORCH_FORKLIFT_CONFIDENCE = np.array([0.9758])


def _assert_oriented_detections(
    detections,
    class_names: list,
    heading: list,
    obb: np.ndarray,
    confidence: np.ndarray,
) -> None:
    assert detections.class_names == class_names
    assert detections.heading.tolist() == heading
    actual = detections.obb.cpu().numpy()
    assert np.allclose(actual[:, :4], obb[:, :4], atol=2.0)
    assert np.allclose(actual[:, 4], obb[:, 4], atol=0.01)
    assert np.allclose(detections.confidence.cpu().numpy(), confidence, atol=0.01)


def _assert_both_classes(detections, obb: np.ndarray, confidence: np.ndarray) -> None:
    _assert_oriented_detections(
        detections,
        class_names=["scissor-lift", "forklift"],
        heading=[False, True],
        obb=obb,
        confidence=confidence,
    )


def _assert_forklift(detections, obb: np.ndarray, confidence: np.ndarray) -> None:
    _assert_oriented_detections(
        detections,
        class_names=["forklift"],
        heading=[True],
        obb=obb,
        confidence=confidence,
    )


def _load_model(package_path: str):
    from inference_models.models.rfdetr.rfdetr_oriented_object_detection_trt import (
        RFDetrForOrientedObjectDetectionTRT,
    )

    return RFDetrForOrientedObjectDetectionTRT.from_pretrained(
        model_name_or_path=package_path,
        engine_host_code_allowed=True,
    )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_reads_class_heading_policy_from_inference_config(
    forklifts_rfdetr_obb_t4_trt_package: str,
) -> None:
    # when
    model = _load_model(forklifts_rfdetr_obb_t4_trt_package)

    # then
    assert model.class_names == ["forklift", "scissor-lift"]
    assert model.class_heading == CLASS_HEADING


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_numpy(
    forklift_and_scissor_lift_image_numpy: np.ndarray,
    forklifts_rfdetr_obb_t4_trt_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_t4_trt_package)

    # when
    predictions = model(forklift_and_scissor_lift_image_numpy, confidence=0.5)

    # then
    assert len(predictions) == 1
    _assert_both_classes(
        predictions[0], NUMPY_BOTH_CLASSES_OBB, NUMPY_BOTH_CLASSES_CONFIDENCE
    )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_torch(
    forklift_and_scissor_lift_image_torch: torch.Tensor,
    forklifts_rfdetr_obb_t4_trt_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_t4_trt_package)

    # when
    predictions = model(forklift_and_scissor_lift_image_torch, confidence=0.5)

    # then
    assert len(predictions) == 1
    _assert_both_classes(
        predictions[0], TORCH_BOTH_CLASSES_OBB, TORCH_BOTH_CLASSES_CONFIDENCE
    )


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_list_of_numpy(
    forklift_and_scissor_lift_image_numpy: np.ndarray,
    forklift_image_numpy: np.ndarray,
    forklifts_rfdetr_obb_t4_trt_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_t4_trt_package)

    # when
    predictions = model(
        [forklift_and_scissor_lift_image_numpy, forklift_image_numpy], confidence=0.5
    )

    # then
    assert len(predictions) == 2
    _assert_both_classes(
        predictions[0], NUMPY_BOTH_CLASSES_OBB, NUMPY_BOTH_CLASSES_CONFIDENCE
    )
    _assert_forklift(predictions[1], NUMPY_FORKLIFT_OBB, NUMPY_FORKLIFT_CONFIDENCE)


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_batch_of_torch(
    forklift_and_scissor_lift_image_torch: torch.Tensor,
    forklift_image_torch: torch.Tensor,
    forklifts_rfdetr_obb_t4_trt_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_t4_trt_package)

    # when
    predictions = model(
        torch.stack([forklift_and_scissor_lift_image_torch, forklift_image_torch]),
        confidence=0.5,
    )

    # then
    assert len(predictions) == 2
    _assert_both_classes(
        predictions[0], TORCH_BOTH_CLASSES_OBB, TORCH_BOTH_CLASSES_CONFIDENCE
    )
    _assert_forklift(predictions[1], TORCH_FORKLIFT_OBB, TORCH_FORKLIFT_CONFIDENCE)


@pytest.mark.slow
@pytest.mark.trt_extras
def test_trt_package_confidence_threshold_filters_detections(
    forklift_and_scissor_lift_image_numpy: np.ndarray,
    forklifts_rfdetr_obb_t4_trt_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_t4_trt_package)

    # when
    predictions = model(forklift_and_scissor_lift_image_numpy, confidence=0.98)

    # then
    assert predictions[0].class_names == ["scissor-lift"]
