"""Workflows V1 smoke cases."""

import cv2
import numpy as np
import pytest
from scenarios import (
    ASSETS,
    assert_breed,
    assert_detections,
    assert_rendered,
    fixture_image,
    request_workflow,
)


@pytest.mark.smoke
def test_focus():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "focus",
                "type": "roboflow_core/camera_focus@v2",
                "image": "$inputs.image",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "focus",
                "selector": "$steps.focus.focus_measure",
            }
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"focus"}
    assert row["focus"] > 0


@pytest.mark.smoke
def test_contours():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
            {
                "name": "blur",
                "type": "roboflow_core/image_blur@v1",
                "image": "$steps.gray.image",
            },
            {
                "name": "threshold",
                "type": "roboflow_core/threshold@v1",
                "image": "$steps.blur.image",
                "thresh_value": 200,
                "threshold_type": "binary_inv",
            },
            {
                "name": "contours",
                "type": "roboflow_core/contours_detection@v1",
                "image": "$steps.threshold.image",
                "line_thickness": 5,
                "raw_image": "$inputs.image",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "rendered", "selector": "$steps.blur.image"},
            {
                "type": "JsonField",
                "name": "count",
                "selector": "$steps.contours.number_contours",
            },
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"rendered", "count"}
    assert_rendered(row["rendered"])
    assert row["count"] > 0


@pytest.mark.smoke
def test_pose():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "pose",
                "type": "roboflow_core/roboflow_keypoint_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-pose-640",
            },
            {
                "name": "paint",
                "type": "roboflow_core/keypoint_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.pose.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "pose",
                "selector": "$steps.pose.predictions",
            },
            {"type": "JsonField", "name": "rendered", "selector": "$steps.paint.image"},
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("crowd")})
    (row,) = rows

    assert set(row) == {"pose", "rendered"}
    assert_rendered(row["rendered"], original=cv2.imread(str(ASSETS / "crowd.jpg")))
    poses = row["pose"]["predictions"]
    assert poses and poses[0]["keypoints"]
    assert {"class_id", "class", "confidence", "x", "y"} <= poses[0]["keypoints"][
        0
    ].keys()


@pytest.mark.smoke
def test_grayscale():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
            {
                "name": "blur",
                "type": "roboflow_core/image_blur@v1",
                "image": "$steps.gray.image",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "rendered", "selector": "$steps.blur.image"}
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"rendered"}
    gray = assert_rendered(row["rendered"])
    assert np.array_equal(gray[:, :, 0], gray[:, :, 1])


@pytest.mark.smoke
def test_detection():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"]) == [16, 16]


@pytest.mark.smoke
def test_boxes():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "paint",
                "type": "roboflow_core/bounding_box_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "rendered", "selector": "$steps.paint.image"},
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections", "rendered"}
    assert_rendered(row["rendered"])
    assert assert_detections(row["detections"]) == [16, 16]


@pytest.mark.smoke
def test_labels():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "paint",
                "type": "roboflow_core/label_visualization@v2",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "rendered", "selector": "$steps.paint.image"},
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections", "rendered"}
    assert_rendered(row["rendered"])
    assert assert_detections(row["detections"]) == [16, 16]


@pytest.mark.smoke
def test_segmentation():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"], masks=True) == [16, 16]


@pytest.mark.smoke
def test_masks():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            },
            {
                "name": "paint",
                "type": "roboflow_core/mask_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "rendered", "selector": "$steps.paint.image"},
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections", "rendered"}
    assert_rendered(row["rendered"])
    assert assert_detections(row["detections"], masks=True) == [16, 16]


@pytest.mark.smoke
def test_classification():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "breed",
                "type": "roboflow_core/roboflow_classification_model@v3",
                "image": "$inputs.image",
                "model_id": "dog-breed-xpaq6/1",
                "confidence_mode": "custom",
                "custom_confidence": 0.0,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "breed",
                "selector": "$steps.breed.predictions",
            }
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"breed"}
    assert_breed(row["breed"])


@pytest.mark.smoke
def test_dog_breeds():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["dog"],
            },
            {
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
            {
                "name": "breed",
                "type": "roboflow_core/roboflow_classification_model@v3",
                "image": "$steps.crop.crops",
                "model_id": "dog-breed-xpaq6/1",
                "confidence_mode": "custom",
                "custom_confidence": 0.0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            },
            {
                "type": "JsonField",
                "name": "breeds",
                "selector": "$steps.breed.predictions",
            },
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections", "breeds"}
    assert assert_detections(row["detections"]) == [16, 16]
    assert len(row["breeds"]) == 2
    assert [breed["parent_id"] for breed in row["breeds"]] == [
        item["detection_id"] for item in row["detections"]["predictions"]
    ]
    for breed in row["breeds"]:
        assert_breed(breed)


@pytest.mark.smoke
def test_empty():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["toaster"],
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    rows = request_workflow(definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"]) == []


@pytest.mark.smoke
def test_batch():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            }
        ],
    }

    rows = request_workflow(
        definition, inputs={"image": [fixture_image("dogs"), fixture_image("car")]}
    )
    first, second = rows
    assert set(first) == set(second) == {"detections"}
    assert assert_detections(first["detections"]) == [16, 16]
    car_classes = assert_detections(second["detections"])
    assert car_classes and car_classes != [16, 16]
