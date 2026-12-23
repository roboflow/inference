"""Workflows V2 visualizations over HTTP."""

import cv2
from scenarios import DOGS, decode_image, fixture_image, request_workflow


def test_visualization_circle():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/circle_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_corner():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/corner_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_dot():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/dot_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_ellipse():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/ellipse_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_triangle():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/triangle_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_color():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/color_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_blur():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/blur_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_pixelate():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/pixelate_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_crop():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/crop_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_background_color():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/background_color_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_visualization_polygon():
    definition = {
        "version": "2.0",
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
                "type": "roboflow_core/polygon_visualization@v2",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    image = decode_image(row["image"])
    assert image.shape == DOGS.shape
    assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25


def test_reference_path_overlay():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "paint",
                "type": "roboflow_core/reference_path_visualization@v1",
                "image": "$inputs.image",
                "reference_path": [[10, 10], [300, 10], [300, 200], [10, 200]],
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    changed = cv2.absdiff(decode_image(row["image"]), DOGS)
    assert changed[8:13, 20:290].mean() > 10


def test_polygon_zone_overlay():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "paint",
                "type": "roboflow_core/polygon_zone_visualization@v1",
                "image": "$inputs.image",
                "opacity": 0.8,
                "zone": [[10, 10], [300, 10], [300, 200], [10, 200]],
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    changed = cv2.absdiff(decode_image(row["image"]), DOGS)
    assert changed[20:180, 20:290].mean() > 10
    (legacy,) = request_workflow(
        dict(definition, version="1.0"), inputs={"image": fixture_image("dogs")}
    )
    difference = cv2.absdiff(decode_image(legacy["image"]), decode_image(row["image"]))
    assert difference.mean() < 1
    assert difference[20:180, 20:290].mean() < 1


def test_compare_models():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
                "image": "$inputs.image",
                "model_id": "yolov8n-seg-640",
            },
            {
                "name": "second",
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            },
            {
                "name": "paint",
                "type": "roboflow_core/model_comparison_visualization@v1",
                "image": "$inputs.image",
                "predictions_a": "$steps.model.predictions",
                "predictions_b": "$steps.second.predictions",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    assert cv2.absdiff(decode_image(row["image"]), DOGS).mean() > 3


def test_classification_label_single():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_classification_model@v3",
                "image": "$inputs.image",
                "model_id": "dog-breed-xpaq6/1",
            },
            {
                "name": "paint",
                "type": "roboflow_core/classification_label_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
                "text": "Class and Confidence",
                "text_position": "CENTER",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"},
            {
                "type": "JsonField",
                "name": "classification",
                "selector": "$steps.model.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image", "classification"}
    assert row["classification"]["predictions"]
    assert decode_image(row["image"]).shape == DOGS.shape


def test_classification_label_multilabel():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "model",
                "type": "roboflow_core/roboflow_multi_label_classification_model@v3",
                "image": "$inputs.image",
                "model_id": "deepfashion2-1000-items/1",
            },
            {
                "name": "paint",
                "type": "roboflow_core/classification_label_visualization@v1",
                "image": "$inputs.image",
                "predictions": "$steps.model.predictions",
                "text": "Class and Confidence",
                "text_position": "CENTER",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.paint.image"},
            {
                "type": "JsonField",
                "name": "classification",
                "selector": "$steps.model.predictions",
            },
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image", "classification"}
    assert row["classification"]["predictions"]
    assert decode_image(row["image"]).shape == DOGS.shape
