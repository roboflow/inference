"""Workflows V1 crops over HTTP."""

import pytest
from scenarios import (
    DOGS,
    assert_image_matches,
    decode_image,
    fixture_image,
    request_workflow,
)


def test_static_crop_absolute():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "crop",
                "type": "roboflow_core/absolute_static_crop@v1",
                "image": "$inputs.image",
                "x_center": 320,
                "y_center": 213,
                "width": 560,
                "height": 400,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "crop", "selector": "$steps.crop.crops"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"crop"}
    expected = DOGS[13:413, 40:600]
    assert row["crop"]["parent_id"] != row["crop"]["root_parent_id"]
    assert row["crop"]["parent_origin"] == row["crop"]["root_parent_origin"]
    assert row["crop"]["parent_origin"] == dict(
        offset_x=40, offset_y=13, width=640, height=427
    )
    assert_image_matches(row["crop"], expected)


def test_static_crop_relative():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "crop",
                "type": "roboflow_core/relative_statoic_crop@v1",
                "image": "$inputs.image",
                "x_center": 0.5,
                "y_center": 0.5,
                "width": 0.75,
                "height": 0.8,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "crop", "selector": "$steps.crop.crops"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"crop"}
    expected = DOGS[43:385, 80:560]
    assert row["crop"]["parent_id"] != row["crop"]["root_parent_id"]
    assert row["crop"]["parent_origin"] == row["crop"]["root_parent_origin"]
    assert row["crop"]["parent_origin"] == dict(
        offset_x=80, offset_y=43, width=640, height=427
    )
    assert_image_matches(row["crop"], expected)


def test_static_crop_absolute_with_detection():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "crop",
                "type": "roboflow_core/absolute_static_crop@v1",
                "image": "$inputs.image",
                "x_center": 320,
                "y_center": 213,
                "width": 560,
                "height": 400,
            },
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$steps.crop.crops",
                "model_id": "yolov8n-640",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "crop", "selector": "$steps.crop.crops"},
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"crop", "detections"}
    expected = DOGS[13:413, 40:600]
    assert row["crop"]["parent_id"] != row["crop"]["root_parent_id"]
    assert row["crop"]["parent_origin"] == row["crop"]["root_parent_origin"]
    assert row["crop"]["parent_origin"] == dict(
        offset_x=40, offset_y=13, width=640, height=427
    )
    assert_image_matches(row["crop"], expected)
    items = row["detections"]["predictions"]
    assert [item["class"] for item in items] == ["dog", "dog"]
    assert all((0 < item["x"] < 640 and 0 < item["y"] < 427 for item in items))


def test_static_crop_relative_with_detection():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "crop",
                "type": "roboflow_core/relative_statoic_crop@v1",
                "image": "$inputs.image",
                "x_center": 0.5,
                "y_center": 0.5,
                "width": 0.75,
                "height": 0.8,
            },
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$steps.crop.crops",
                "model_id": "yolov8n-640",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "crop", "selector": "$steps.crop.crops"},
            {
                "type": "JsonField",
                "name": "detections",
                "selector": "$steps.model.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"crop", "detections"}
    expected = DOGS[43:385, 80:560]
    assert row["crop"]["parent_id"] != row["crop"]["root_parent_id"]
    assert row["crop"]["parent_origin"] == row["crop"]["root_parent_origin"]
    assert row["crop"]["parent_origin"] == dict(
        offset_x=80, offset_y=43, width=640, height=427
    )
    assert_image_matches(row["crop"], expected)
    items = row["detections"]["predictions"]
    assert [item["class"] for item in items] == ["dog", "dog"]
    assert all((0 < item["x"] < 640 and 0 < item["y"] < 427 for item in items))


def test_dynamic_crops_detection():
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
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"boxes", "crops"}
    items = row["boxes"]["predictions"]
    assert items
    for item, image in zip(items, row["crops"], strict=True):
        assert image["parent_id"] == item["detection_id"]
        assert decode_image(image).shape[:2] == pytest.approx(
            [item["height"], item["width"]], abs=2
        )


def test_dynamic_crops_segmentation():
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
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"boxes", "crops"}
    items = row["boxes"]["predictions"]
    assert items
    for item, image in zip(items, row["crops"], strict=True):
        assert image["parent_id"] == item["detection_id"]
        assert decode_image(image).shape[:2] == pytest.approx(
            [item["height"], item["width"]], abs=2
        )


def test_dynamic_crops_pose():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_keypoint_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-pose-640",
            },
            {
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("crowd")})

    assert set(row) == {"boxes", "crops"}
    items = row["boxes"]["predictions"]
    assert items
    for item, image in zip(items, row["crops"], strict=True):
        assert image["parent_id"] == item["detection_id"]
        assert decode_image(image).shape[:2] == pytest.approx(
            [item["height"], item["width"]], abs=2
        )


def test_dynamic_crops_empty():
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
                "class_filter": ["cat"],
            },
            {
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.model.predictions",
            },
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"boxes", "crops"}
    items = row["boxes"]["predictions"]
    assert items == [] and row["crops"] == []


def test_replace_classes():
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
            {
                "name": "replace",
                "type": "roboflow_core/detections_classes_replacement@v1",
                "object_detection_predictions": "$steps.model.predictions",
                "classification_predictions": "$steps.breed.predictions",
                "crops": "$steps.crop.crops",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "breeds",
                "selector": "$steps.breed.predictions",
            },
            {
                "type": "JsonField",
                "name": "replaced",
                "selector": "$steps.replace.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"breeds", "replaced"}
    classes = [x["class"] for x in row["replaced"]["predictions"]]
    assert len(classes) == 2
    assert classes == [x["top"] for x in row["breeds"]]


def test_stitch_crops():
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
                "name": "crop",
                "type": "roboflow_core/dynamic_crop@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
            {
                "name": "child",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$steps.crop.crops",
                "model_id": "yolov8n-640",
            },
            {
                "name": "stitch",
                "type": "roboflow_core/detections_stitch@v1",
                "reference_image": "$inputs.image",
                "predictions": "$steps.child.predictions",
                "overlap_filtering_strategy": "nms",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "dogs",
                "selector": "$steps.stitch.predictions",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"dogs"}
    assert row["dogs"]["image"] == {"width": 640, "height": 427}
    assert (
        len(
            {
                int(x["x"] > 320)
                for x in row["dogs"]["predictions"]
                if x["class"] == "dog"
            }
        )
        == 2
    )
