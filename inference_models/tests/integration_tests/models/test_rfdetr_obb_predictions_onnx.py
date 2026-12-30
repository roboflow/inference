import numpy as np
import pytest
import torch

# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts dataset), ONNX package with the
# platform's letterbox 1024 config. Forklifts have a front; scissor lifts do not.
CLASS_HEADING = {"forklift": True, "scissor-lift": False}
# The package's classes, in class_id order: forklift (0), scissor-lift (1).
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
# NumPy images are BGR (as cv2 reads them) and tensors RGB, so both inputs give the same predictions.
BOTH_CLASSES_OBB = np.array(
    [
        [190.96, 396.98, 241.05, 280.55, 0.1733],
        [1153.59, 427.17, 485.77, 197.72, -2.4623],
    ]
)
BOTH_CLASSES_CONFIDENCE = np.array([0.9866, 0.9729])
FORKLIFT_OBB = np.array([[998.28, 368.84, 487.82, 180.49, -1.7562]])
FORKLIFT_CONFIDENCE = np.array([0.9758])


def _assert_oriented_detections(
    detections,
    class_ids: list,
    heading: list,
    obb: np.ndarray,
    confidence: np.ndarray,
) -> None:
    assert detections.class_id.tolist() == class_ids
    assert detections.heading.tolist() == heading
    actual = detections.obb.cpu().numpy()
    # CPU and CUDA execution providers agree within 0.1 px and 0.0002 rad
    assert np.allclose(actual[:, :4], obb[:, :4], atol=1.0)
    assert np.allclose(actual[:, 4], obb[:, 4], atol=0.005)
    assert np.allclose(detections.confidence.cpu().numpy(), confidence, atol=0.005)


def _assert_both_classes(detections) -> None:
    _assert_oriented_detections(
        detections,
        class_ids=[1, 0],
        heading=[False, True],
        obb=BOTH_CLASSES_OBB,
        confidence=BOTH_CLASSES_CONFIDENCE,
    )


def _assert_forklift(detections) -> None:
    _assert_oriented_detections(
        detections,
        class_ids=[0],
        heading=[True],
        obb=FORKLIFT_OBB,
        confidence=FORKLIFT_CONFIDENCE,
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
    _assert_both_classes(predictions[0])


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
    _assert_both_classes(predictions[0])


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
    _assert_both_classes(predictions[0])
    _assert_forklift(predictions[1])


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
    _assert_both_classes(predictions[0])
    _assert_forklift(predictions[1])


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
    assert predictions[0].class_id.tolist() == [1]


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
    assert np.allclose(corners.mean(axis=1), BOTH_CLASSES_OBB[:, :2], atol=1.0)
    assert detections.class_id.tolist() == [1, 0]
    assert detections.data["heading"].tolist() == [False, True]
