import copy
import json

import cv2
import numpy as np
import pytest

from inference_server.active_learning.core import (
    prepare_image_to_registration_with_metadata,
)
from inference_server.active_learning.entities import (
    ImageDimensions,
    PredictionFormatNotSupported,
)
from inference_server.active_learning.post_processing import (
    adjust_bbox_coordinates_to_client_scaling_factor,
    adjust_object_detection_predictions_to_client_scaling_factor,
    adjust_points_coordinates_to_client_scaling_factor,
    adjust_prediction_to_client_scaling_factor,
    adjust_prediction_with_bbox_and_points_to_client_scaling_factor,
    encode_prediction,
)


def test_encode_prediction_when_non_classification_task_prediction_is_given() -> None:
    prediction = {
        "image": {"height": 960, "width": 1280},
        "predictions": [
            {
                "x": 200.0,
                "y": 400.0,
                "width": 400.0,
                "height": 600.0,
                "confidence": 0.9,
                "class": "A",
            }
        ],
    }

    result = encode_prediction(
        prediction=prediction, prediction_type="object-detection"
    )
    decoded_result = json.loads(result[0])

    assert result[1] == "json"
    assert decoded_result == prediction


def test_encode_prediction_when_classification_task_prediction_is_given() -> None:
    prediction = {
        "frame_id": None,
        "time": 0.1833498750002036,
        "image": {"width": 3487, "height": 2444},
        "predictions": [
            {"class": "Ambulance", "class_id": 0, "confidence": 0.6865},
            {"class": "Limousine", "class_id": 16, "confidence": 0.2673},
            {"class": "Truck", "class_id": 7, "confidence": 0.0008},
        ],
        "top": "Ambulance",
        "confidence": 0.6865,
    }

    result = encode_prediction(prediction=prediction, prediction_type="classification")

    assert result[1] == "txt"
    assert result[0] == "Ambulance"


def test_encode_prediction_when_multi_label_classification_task_prediction_is_given() -> (
    None
):
    prediction = {
        "frame_id": None,
        "time": 0.16578604099959193,
        "image": {"width": 499, "height": 417},
        "predictions": {
            "cat": {"confidence": 0.9713834524154663},
            "dog": {"confidence": 0.02873784303665161},
        },
        "predicted_classes": ["cat"],
    }

    with pytest.raises(PredictionFormatNotSupported):
        _ = encode_prediction(prediction=prediction, prediction_type="classification")


def test_adjust_points_coordinates_to_client_scaling_factor() -> None:
    points = [{"x": 50, "y": 100}, {"x": 80, "y": 120}]

    result = adjust_points_coordinates_to_client_scaling_factor(
        points=points,
        scale_x=0.5,
        scale_y=0.5,
    )

    assert result == [{"x": 25.0, "y": 50.0}, {"x": 40.0, "y": 60.0}]


def test_adjust_bbox_coordinates_to_client_scaling_factor() -> None:
    bbox = {
        "x": 50.0,
        "y": 100.0,
        "width": 100.0,
        "height": 150.0,
        "confidence": 0.9,
        "class": "A",
    }

    result = adjust_bbox_coordinates_to_client_scaling_factor(
        bbox=bbox,
        scale_x=0.5,
        scale_y=0.5,
    )

    assert result == {
        "x": 25.0,
        "y": 50.0,
        "width": 50.0,
        "height": 75.0,
        "confidence": 0.9,
        "class": "A",
    }


def test_adjust_prediction_with_bbox_and_points_to_client_scaling_factor() -> None:
    predictions = [
        {
            "x": 50.0,
            "y": 100.0,
            "width": 100.0,
            "height": 150.0,
            "confidence": 0.9,
            "class": "A",
            "points": [{"x": 50, "y": 100}, {"x": 80, "y": 120}],
        }
    ]

    result = adjust_prediction_with_bbox_and_points_to_client_scaling_factor(
        predictions=predictions,
        scale_x=0.5,
        scale_y=0.5,
        points_key="points",
    )

    assert result == [
        {
            "x": 25.0,
            "y": 50.0,
            "width": 50.0,
            "height": 75.0,
            "confidence": 0.9,
            "class": "A",
            "points": [{"x": 25.0, "y": 50.0}, {"x": 40.0, "y": 60.0}],
        }
    ]


def test_adjust_object_detection_predictions_to_client_scaling_factor() -> None:
    predictions = [
        {
            "x": 50.0,
            "y": 100.0,
            "width": 100.0,
            "height": 150.0,
            "confidence": 0.9,
            "class": "A",
        }
    ]

    result = adjust_object_detection_predictions_to_client_scaling_factor(
        predictions=predictions,
        scale_x=0.5,
        scale_y=0.5,
    )

    assert result == [
        {
            "x": 25.0,
            "y": 50.0,
            "width": 50.0,
            "height": 75.0,
            "confidence": 0.9,
            "class": "A",
        }
    ]


def test_adjust_prediction_to_client_scaling_factor_when_scaling_factor_is_not_enabled() -> (
    None
):
    prediction = {
        "visualization": None,
        "frame_id": None,
        "time": 0.26239124999847263,
        "image": {"width": 224, "height": 150},
        "predictions": [
            {"class": "Corn", "class_id": 1, "confidence": 0.4329},
            {"class": "Rice", "class_id": 0, "confidence": 0.3397},
        ],
        "top": "Corn",
        "confidence": 0.4329,
    }
    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="classification",
        scale_x=1.0,
        scale_y=1.0,
        final_size_wh=(224, 150),
    )

    assert result is prediction


def test_adjust_prediction_to_client_scaling_factor_when_scaling_is_enabled_against_classification() -> (
    None
):
    prediction = {
        "visualization": None,
        "frame_id": None,
        "time": 0.26239124999847263,
        "image": {"width": 224, "height": 150},
        "predictions": [
            {"class": "Corn", "class_id": 1, "confidence": 0.4329},
            {"class": "Rice", "class_id": 0, "confidence": 0.3397},
        ],
        "top": "Corn",
        "confidence": 0.4329,
    }
    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="classification",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(112, 75),
    )

    assert result["image"] == {"width": 112, "height": 75}
    for key in [
        "visualization",
        "frame_id",
        "time",
        "predictions",
        "top",
        "confidence",
    ]:
        assert result[key] == prediction[key]


def test_adjust_prediction_to_client_scaling_factor_when_scaling_is_enabled_against_object_detection() -> (
    None
):
    prediction = {
        "time": 0.26239124999847263,
        "image": {"width": 224, "height": 150},
        "predictions": [
            {
                "x": 21.0,
                "y": 128.0,
                "width": 42.0,
                "height": 48.0,
                "confidence": 0.9,
                "class": "wood-log",
                "class_id": 0,
            }
        ],
    }
    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="object-detection",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(112, 75),
    )

    assert result["image"] == {"width": 112, "height": 75}
    assert len(result["predictions"]) == 1
    assert result["predictions"][0] == {
        "x": 10.5,
        "y": 64.0,
        "width": 21.0,
        "height": 24.0,
        "confidence": 0.9,
        "class": "wood-log",
        "class_id": 0,
    }


def test_adjust_prediction_to_client_scaling_factor_when_scaling_is_enabled_against_instance_segmentation() -> (
    None
):
    prediction = {
        "visualization": None,
        "frame_id": None,
        "time": 0.26239124999847263,
        "image": {"width": 224, "height": 150},
        "predictions": [
            {
                "x": 21.0,
                "y": 128.0,
                "width": 42.0,
                "height": 48.0,
                "confidence": 0.9,
                "class": "wood-log",
                "class_id": 0,
                "points": [{"x": 100.0, "y": 200.0}],
            }
        ],
    }
    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="instance-segmentation",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(112, 75),
    )

    assert result["image"] == {"width": 112, "height": 75}
    assert len(result["predictions"]) == 1
    assert result["predictions"][0] == {
        "x": 10.5,
        "y": 64.0,
        "width": 21.0,
        "height": 24.0,
        "confidence": 0.9,
        "class": "wood-log",
        "class_id": 0,
        "points": [{"x": 50.0, "y": 100.0}],
    }


def test_adjust_prediction_to_client_scaling_factor_when_scaling_is_enabled_against_multi_label_classification() -> (
    None
):
    prediction = {
        "time": 0.14,
        "image": {"width": 224, "height": 224},
        "predictions": {"cat": {"confidence": 0.49}, "dog": {"confidence": 0.92}},
        "predicted_classes": ["cat", "dog"],
    }

    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="classification",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(112, 112),
    )

    assert result["image"] == {"width": 112, "height": 112}
    assert result["time"] == prediction["time"]
    assert result["predictions"] == prediction["predictions"]
    assert result["predicted_classes"] == prediction["predicted_classes"]


def test_adjust_prediction_to_client_scaling_factor_when_scaling_is_enabled_against_stub_prediction() -> (
    None
):
    prediction = {
        "time": 0.0002442499971948564,
        "is_stub": True,
        "model_id": "asl-poly-instance-seg/0",
        "task_type": "instance-segmentation",
    }

    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="object-detection",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(112, 75),
    )

    assert result == prediction


def test_adjust_prediction_to_client_scaling_factor_rescales_keypoints_with_the_boxes() -> (
    None
):
    prediction = {
        "image": {"width": 224, "height": 150},
        "predictions": [
            {
                "x": 21.0,
                "y": 128.0,
                "width": 42.0,
                "height": 48.0,
                "confidence": 0.9,
                "class": "person",
                "class_id": 0,
                "keypoints": [
                    {
                        "x": 100.0,
                        "y": 200.0,
                        "confidence": 0.8,
                        "class_id": 0,
                        "class": "nose",
                    }
                ],
            }
        ],
    }

    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="keypoint-detection",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(112, 75),
    )

    assert result["image"] == {"width": 112, "height": 75}
    detection = result["predictions"][0]
    assert (detection["x"], detection["y"]) == (10.5, 64.0)
    assert (detection["width"], detection["height"]) == (21.0, 24.0)
    assert detection["keypoints"] == [
        {"x": 50.0, "y": 100.0, "confidence": 0.8, "class_id": 0, "class": "nose"}
    ]


@pytest.mark.parametrize("original_wh", [(400, 200), (401, 200)])
def test_annotations_land_on_the_resized_image(original_wh) -> None:
    image = np.zeros((original_wh[1], original_wh[0], 3), dtype=np.uint8)
    prepared = prepare_image_to_registration_with_metadata(
        image=image,
        desired_size=ImageDimensions(width=200, height=100),
        jpeg_compression_level=95,
    )
    uploaded = cv2.imdecode(
        np.frombuffer(prepared.encoded_image, dtype=np.uint8), cv2.IMREAD_UNCHANGED
    )
    uploaded_wh = (uploaded.shape[1], uploaded.shape[0])
    assert uploaded_wh == prepared.final_size_wh
    assert uploaded_wh != original_wh
    point = {"x": 100.0, "y": 80.0}
    prediction = {
        "image": {"width": original_wh[0], "height": original_wh[1]},
        "predictions": [
            {
                "x": 100.0,
                "y": 80.0,
                "width": 40.0,
                "height": 20.0,
                "points": [dict(point)],
                "keypoints": [dict(point)],
            }
        ],
    }
    expected_x = 100.0 * uploaded_wh[0] / original_wh[0]
    expected_y = 80.0 * uploaded_wh[1] / original_wh[1]

    for task, key in [
        ("instance-segmentation", "points"),
        ("keypoint-detection", "keypoints"),
    ]:
        result = adjust_prediction_to_client_scaling_factor(
            prediction=copy.deepcopy(prediction),
            prediction_type=task,
            scale_x=prepared.scale_x,
            scale_y=prepared.scale_y,
            final_size_wh=prepared.final_size_wh,
        )
        detection = result["predictions"][0]
        assert result["image"] == {"width": uploaded_wh[0], "height": uploaded_wh[1]}
        assert detection["x"] == pytest.approx(expected_x)
        assert detection["y"] == pytest.approx(expected_y)
        assert detection["width"] == pytest.approx(
            40.0 * uploaded_wh[0] / original_wh[0]
        )
        assert detection["height"] == pytest.approx(
            20.0 * uploaded_wh[1] / original_wh[1]
        )
        assert detection[key][0]["x"] == pytest.approx(expected_x)
        assert detection[key][0]["y"] == pytest.approx(expected_y)
        assert 0 <= detection["x"] <= uploaded_wh[0]
        assert 0 <= detection["y"] <= uploaded_wh[1]


def test_object_detection_box_lands_on_the_resized_image() -> None:
    prediction = {
        "image": {"width": 400, "height": 200},
        "predictions": [{"x": 100.0, "y": 80.0, "width": 40.0, "height": 20.0}],
    }

    result = adjust_prediction_to_client_scaling_factor(
        prediction=prediction,
        prediction_type="object-detection",
        scale_x=0.5,
        scale_y=0.5,
        final_size_wh=(200, 100),
    )

    assert result["image"] == {"width": 200, "height": 100}
    assert result["predictions"] == [
        {"x": 50.0, "y": 40.0, "width": 20.0, "height": 10.0}
    ]
