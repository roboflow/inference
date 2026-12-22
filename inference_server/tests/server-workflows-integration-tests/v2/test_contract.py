"""Compare equivalent V1 and V2 requests on one server."""

import base64

import cv2
import numpy as np
import pytest
from scenarios import (
    ASSETS,
    assert_breed,
    assert_detections,
    assert_rendered,
    decode_image,
    fixture_image,
    request_workflow,
)


@pytest.mark.parametrize("hd", [False, True], ids=["dogs", "many_instances_1080p"])
def test_parity_segmentation(hd):
    image = fixture_image("dogs")
    expected_shape = (427, 640)
    if hd:
        expected_shape = (1080, 1920)
        dogs = cv2.imread(str(ASSETS / "dogs.jpg"))
        tile = cv2.resize(dogs, (640, 540))
        ok, jpeg = cv2.imencode(".jpg", np.tile(tile, (2, 3, 1)))
        assert ok
        image = {"type": "base64", "value": base64.b64encode(jpeg).decode("ascii")}

    def check(prediction):
        classes = assert_detections(prediction, masks=True)
        assert prediction["image"]["height"] == expected_shape[0]
        assert prediction["image"]["width"] == expected_shape[1]
        if hd:
            # Exercise multiple dense masks even across model backends.
            assert classes.count(16) >= 6
        else:
            assert classes == [16, 16]

    legacy_definition = {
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

    rows = request_workflow(legacy_definition, inputs={"image": image})
    (row,) = rows

    assert set(row) == {"detections"}
    check(row["detections"])
    legacy = rows

    native_definition = {
        "version": "2.0",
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

    rows = request_workflow(native_definition, inputs={"image": image})
    (row,) = rows

    assert set(row) == {"detections"}
    check(row["detections"])
    native = rows

    for left, right in zip(legacy, native, strict=True):
        assert left.keys() == right.keys()
        _compare_boxes(left["detections"], right["detections"])


def test_parity_pose():
    legacy_definition = {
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

    rows = request_workflow(legacy_definition, inputs={"image": fixture_image("crowd")})
    (row,) = rows

    assert set(row) == {"pose", "rendered"}
    assert_rendered(row["rendered"], original=cv2.imread(str(ASSETS / "crowd.jpg")))
    poses = row["pose"]["predictions"]
    assert poses and poses[0]["keypoints"]
    assert {"class_id", "class", "confidence", "x", "y"} <= poses[0]["keypoints"][
        0
    ].keys()
    legacy = rows

    native_definition = {
        "version": "2.0",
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

    rows = request_workflow(native_definition, inputs={"image": fixture_image("crowd")})
    (row,) = rows

    assert set(row) == {"pose", "rendered"}
    assert_rendered(row["rendered"], original=cv2.imread(str(ASSETS / "crowd.jpg")))
    poses = row["pose"]["predictions"]
    assert poses and poses[0]["keypoints"]
    assert {"class_id", "class", "confidence", "x", "y"} <= poses[0]["keypoints"][
        0
    ].keys()
    native = rows

    for left, right in zip(legacy, native, strict=True):
        assert left.keys() == right.keys()
        _compare_boxes(left["pose"], right["pose"])
        difference = cv2.absdiff(
            decode_image(left["rendered"]), decode_image(right["rendered"])
        )
        assert difference.mean() < 5


def test_parity_classification():
    legacy_definition = {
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

    rows = request_workflow(legacy_definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"breed"}
    assert_breed(row["breed"])
    legacy = rows

    native_definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "breed",
                "type": "roboflow_core/roboflow_classification_model@v3",
                "image": "$inputs.image",
                "model_id": "dog-breed-xpaq6/1",
                "confidence": 0.0,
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

    rows = request_workflow(native_definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"breed"}
    assert_breed(row["breed"])
    native = rows

    for left, right in zip(legacy, native, strict=True):
        assert left.keys() == right.keys()
        assert left["breed"]["top"] == right["breed"]["top"]
        assert left["breed"]["confidence"] == pytest.approx(
            right["breed"]["confidence"], abs=0.01
        )


def test_parity_dog_breeds():
    legacy_definition = {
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

    rows = request_workflow(legacy_definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections", "breeds"}
    assert assert_detections(row["detections"]) == [16, 16]
    assert len(row["breeds"]) == 2
    assert [breed["parent_id"] for breed in row["breeds"]] == [
        item["detection_id"] for item in row["detections"]["predictions"]
    ]
    for breed in row["breeds"]:
        assert_breed(breed)
    legacy = rows

    native_definition = {
        "version": "2.0",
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

    rows = request_workflow(native_definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections", "breeds"}
    assert assert_detections(row["detections"]) == [16, 16]
    assert len(row["breeds"]) == 2
    assert [breed["parent_id"] for breed in row["breeds"]] == [
        item["detection_id"] for item in row["detections"]["predictions"]
    ]
    for breed in row["breeds"]:
        assert_breed(breed)
    native = rows

    for left, right in zip(legacy, native, strict=True):
        assert left.keys() == right.keys()
        for a, b in zip(left["breeds"], right["breeds"], strict=True):
            assert a["top"] == b["top"]
            assert a["confidence"] == pytest.approx(b["confidence"], abs=0.01)
        _compare_boxes(left["detections"], right["detections"])


def test_parity_batch():
    legacy_definition = {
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
        legacy_definition,
        inputs={"image": [fixture_image("dogs"), fixture_image("car")]},
    )
    first, second = rows
    assert set(first) == set(second) == {"detections"}
    assert assert_detections(first["detections"]) == [16, 16]
    car_classes = assert_detections(second["detections"])
    assert car_classes and car_classes != [16, 16]
    legacy = rows

    native_definition = {
        "version": "2.0",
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
        native_definition,
        inputs={"image": [fixture_image("dogs"), fixture_image("car")]},
    )
    first, second = rows
    assert set(first) == set(second) == {"detections"}
    assert assert_detections(first["detections"]) == [16, 16]
    car_classes = assert_detections(second["detections"])
    assert car_classes and car_classes != [16, 16]
    native = rows

    for left, right in zip(legacy, native, strict=True):
        assert left.keys() == right.keys()
        _compare_boxes(left["detections"], right["detections"])


def test_parity_empty():
    legacy_definition = {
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

    rows = request_workflow(legacy_definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"]) == []
    legacy = rows

    native_definition = {
        "version": "2.0",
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

    rows = request_workflow(native_definition, inputs={"image": fixture_image("dogs")})
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"]) == []
    native = rows

    for left, right in zip(legacy, native, strict=True):
        assert left.keys() == right.keys()
        _compare_boxes(left["detections"], right["detections"])


def _compare_boxes(left, right):
    assert left["image"] == right["image"]

    def ordered(value):
        return sorted(value["predictions"], key=lambda box: (box["class"], box["x"]))

    for old, new in zip(ordered(left), ordered(right), strict=True):
        assert old.keys() == new.keys()
        assert old["class"] == new["class"]
        for field in ("x", "y", "width", "height"):
            assert new[field] == pytest.approx(old[field], abs=1.0)
        if "rle_mask" in old:
            assert old["rle_mask"] == new["rle_mask"]
        if "keypoints" in old:
            assert len(old["keypoints"]) == len(new["keypoints"])

            for left_point, right_point in zip(
                old["keypoints"], new["keypoints"], strict=True
            ):
                assert left_point["class_id"] == right_point["class_id"]
                assert left_point["class"] == right_point["class"]
                for axis in ("x", "y"):
                    assert right_point[axis] == pytest.approx(left_point[axis], abs=1.0)
                assert right_point["confidence"] == pytest.approx(
                    left_point["confidence"], abs=0.01
                )
