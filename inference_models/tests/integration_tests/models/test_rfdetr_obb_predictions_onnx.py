import numpy as np
import pytest
import torch

# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts dataset), ONNX package with the
# platform's letterbox 1024 config. Forklifts have a front; scissor lifts do not.
CLASS_HEADING = {"forklift": True, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
# numpy and torch inputs are resized by different implementations, so each has its own expected values
# (they differ by up to about 2 px in box sides and 0.005 rad).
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
    # CPU and CUDA execution providers agree within 0.1 px and 0.0002 rad
    assert np.allclose(actual[:, :4], obb[:, :4], atol=1.0)
    assert np.allclose(actual[:, 4], obb[:, 4], atol=0.005)
    assert np.allclose(detections.confidence.cpu().numpy(), confidence, atol=0.005)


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
    from inference_models.models.rfdetr.rfdetr_oriented_object_detection_onnx import (
        RFDetrForOrientedObjectDetectionONNX,
    )

    return RFDetrForOrientedObjectDetectionONNX.from_pretrained(
        model_name_or_path=package_path,
        onnx_execution_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


@pytest.mark.slow
@pytest.mark.onnx_extras
def test_package_reads_class_heading_policy_from_inference_config(
    forklifts_rfdetr_obb_onnx_static_bs_letterbox_package: str,
) -> None:
    # when
    model = _load_model(forklifts_rfdetr_obb_onnx_static_bs_letterbox_package)

    # then
    assert model.class_names == ["forklift", "scissor-lift"]
    assert model.class_heading == CLASS_HEADING


@pytest.mark.slow
@pytest.mark.onnx_extras
def test_package_against_numpy_input(
    forklift_and_scissor_lift_image_numpy: np.ndarray,
    forklifts_rfdetr_obb_onnx_static_bs_letterbox_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_onnx_static_bs_letterbox_package)

    # when
    predictions = model(forklift_and_scissor_lift_image_numpy, confidence=0.5)

    # then
    assert len(predictions) == 1
    _assert_both_classes(
        predictions[0], NUMPY_BOTH_CLASSES_OBB, NUMPY_BOTH_CLASSES_CONFIDENCE
    )


@pytest.mark.slow
@pytest.mark.onnx_extras
def test_package_against_torch_input(
    forklift_and_scissor_lift_image_torch: torch.Tensor,
    forklifts_rfdetr_obb_onnx_static_bs_letterbox_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_onnx_static_bs_letterbox_package)

    # when
    predictions = model(forklift_and_scissor_lift_image_torch, confidence=0.5)

    # then
    assert len(predictions) == 1
    _assert_both_classes(
        predictions[0], TORCH_BOTH_CLASSES_OBB, TORCH_BOTH_CLASSES_CONFIDENCE
    )


@pytest.mark.slow
@pytest.mark.onnx_extras
def test_package_against_list_of_numpy_inputs(
    forklift_and_scissor_lift_image_numpy: np.ndarray,
    forklift_image_numpy: np.ndarray,
    forklifts_rfdetr_obb_onnx_static_bs_letterbox_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_onnx_static_bs_letterbox_package)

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
@pytest.mark.onnx_extras
def test_package_against_batch_of_torch_inputs(
    forklift_and_scissor_lift_image_torch: torch.Tensor,
    forklift_image_torch: torch.Tensor,
    forklifts_rfdetr_obb_onnx_static_bs_letterbox_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_onnx_static_bs_letterbox_package)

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
@pytest.mark.onnx_extras
def test_package_confidence_threshold_filters_detections(
    forklift_and_scissor_lift_image_numpy: np.ndarray,
    forklifts_rfdetr_obb_onnx_static_bs_letterbox_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_onnx_static_bs_letterbox_package)

    # when
    predictions = model(forklift_and_scissor_lift_image_numpy, confidence=0.98)

    # then
    assert predictions[0].class_names == ["scissor-lift"]


@pytest.mark.slow
@pytest.mark.onnx_extras
def test_package_predictions_convert_to_supervision(
    forklift_and_scissor_lift_image_numpy: np.ndarray,
    forklifts_rfdetr_obb_onnx_static_bs_letterbox_package: str,
) -> None:
    # given
    model = _load_model(forklifts_rfdetr_obb_onnx_static_bs_letterbox_package)
    predictions = model(forklift_and_scissor_lift_image_numpy, confidence=0.5)

    # when
    detections = predictions[0].to_supervision()

    # then
    corners = detections.data["xyxyxyxy"]
    assert corners.shape == (2, 4, 2)
    assert np.allclose(corners.mean(axis=1), NUMPY_BOTH_CLASSES_OBB[:, :2], atol=1.0)
    assert detections.data["class_name"].tolist() == ["scissor-lift", "forklift"]
