"""Fixed V1 workflows for load tests."""

import cv2
import numpy as np
import pytest
import requests
from scenarios import (
    ASSETS,
    DOGS,
    assert_breed,
    assert_detections,
    assert_image_matches,
    assert_rendered,
    fixture_image,
    request_workflow,
)


def focus(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"focus"}
    assert row["focus"] > 0


def contours(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"rendered", "count"}
    assert_rendered(row["rendered"])
    assert row["count"] > 0


def pose(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("crowd")}
    )
    (row,) = rows

    assert set(row) == {"pose", "rendered"}
    assert_rendered(row["rendered"], original=cv2.imread(str(ASSETS / "crowd.jpg")))
    poses = row["pose"]["predictions"]
    assert poses and poses[0]["keypoints"]
    assert {"class_id", "class", "confidence", "x", "y"} <= poses[0]["keypoints"][
        0
    ].keys()


def grayscale(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"rendered"}
    gray = assert_rendered(row["rendered"])
    assert np.array_equal(gray[:, :, 0], gray[:, :, 1])


def detection(*, post=requests.post):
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
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"]) == [16, 16]


def boxes(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"detections", "rendered"}
    assert_rendered(row["rendered"])
    assert assert_detections(row["detections"]) == [16, 16]


def labels(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"detections", "rendered"}
    assert_rendered(row["rendered"])
    assert assert_detections(row["detections"]) == [16, 16]


def segmentation(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"], masks=True) == [16, 16]


def masks(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"detections", "rendered"}
    assert_rendered(row["rendered"])
    assert assert_detections(row["detections"], masks=True) == [16, 16]


def classification(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"breed"}
    assert_breed(row["breed"])


def dog_breeds(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"detections", "breeds"}
    assert assert_detections(row["detections"]) == [16, 16]
    assert len(row["breeds"]) == 2
    assert [breed["parent_id"] for breed in row["breeds"]] == [
        item["detection_id"] for item in row["detections"]["predictions"]
    ]
    for breed in row["breeds"]:
        assert_breed(breed)


def empty(*, post=requests.post):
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

    rows = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )
    (row,) = rows

    assert set(row) == {"detections"}
    assert assert_detections(row["detections"]) == []


def batch(*, post=requests.post):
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
        definition,
        post=post,
        inputs={"image": [fixture_image("dogs"), fixture_image("car")]},
    )
    first, second = rows
    assert set(first) == set(second) == {"detections"}
    assert assert_detections(first["detections"]) == [16, 16]
    car_classes = assert_detections(second["detections"])
    assert car_classes and car_classes != [16, 16]


def slice_overlapping_images(*, post=requests.post):
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "slice",
                "type": "roboflow_core/image_slicer@v2",
                "image": "$inputs.image",
                "slice_width": 384,
                "slice_height": 427,
                "overlap_ratio_width": 0.25,
                "overlap_ratio_height": 0.0,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "tiles", "selector": "$steps.slice.slices"}
        ],
    }

    (row,) = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )

    assert set(row) == {"tiles"}
    left, right = row["tiles"]
    assert_image_matches(left, DOGS[:, :384])
    assert_image_matches(right, DOGS[:, -384:])


def sahi_detection_and_stitch(*, post=requests.post):
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "slice",
                "type": "roboflow_core/image_slicer@v2",
                "image": "$inputs.image",
                "slice_width": 384,
                "slice_height": 427,
                "overlap_ratio_width": 0.25,
                "overlap_ratio_height": 0.0,
            },
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$steps.slice.slices",
                "model_id": "yolov8n-640",
            },
            {
                "name": "join",
                "type": "roboflow_core/detections_stitch@v1",
                "reference_image": "$inputs.image",
                "predictions": "$steps.detect.predictions",
                "overlap_filtering_strategy": "nms",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "stitched",
                "selector": "$steps.join.predictions",
            }
        ],
    }

    (row,) = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )

    assert set(row) == {"stitched"}
    assert row["stitched"]["image"] == {"width": 640, "height": 427}
    dogs = [box for box in row["stitched"]["predictions"] if box["class"] == "dog"]
    assert len(dogs) == 2
    assert min(box["x"] for box in dogs) < 320 < max(box["x"] for box in dogs)


def area_in_calibrated_units(*, post=requests.post):
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            },
            {
                "name": "measure",
                "type": "roboflow_core/mask_area_measurement@v1",
                "predictions": "$steps.detect.predictions",
                "pixels_per_unit": 2.0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "measured",
                "selector": "$steps.measure.predictions",
            }
        ],
    }

    (row,) = request_workflow(
        definition, post=post, inputs={"image": fixture_image("dogs")}
    )

    assert set(row) == {"measured"}
    items = row["measured"]["predictions"]
    assert len(items) == 2
    for item in items:
        assert item["area_px"] > 0
        assert item["area_converted"] == pytest.approx(item["area_px"] / 4, abs=0.1)


def json_selects_detector(*, post=requests.post):
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "config"},
        ],
        "steps": [
            {
                "name": "config",
                "type": "roboflow_core/json_parser@v1",
                "raw_json": "$inputs.config",
                "expected_fields": ["model_id"],
            },
            {
                "name": "detect",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "$steps.config.model_id",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "model",
                "selector": "$steps.config.model_id",
            },
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.detect.predictions",
            },
        ],
    }

    (row,) = request_workflow(
        definition,
        post=post,
        inputs={"image": fixture_image("dogs"), "config": '{"model_id":"yolov8n-640"}'},
    )

    assert set(row) == {"model", "boxes"}
    assert row["model"] == "yolov8n-640"
    assert [box["class"] for box in row["boxes"]["predictions"]] == ["dog", "dog"]
