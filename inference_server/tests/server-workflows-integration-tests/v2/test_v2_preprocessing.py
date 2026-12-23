"""Workflows V2 preprocessing over HTTP."""

import cv2
import pytest
from scenarios import (
    DOGS,
    assert_image_matches,
    decode_image,
    fixture_image,
    request_workflow,
)


def test_preprocessing_resize():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "transform",
                "type": "roboflow_core/image_preprocessing@v1",
                "image": "$inputs.image",
                "task_type": "resize",
                "width": 320,
                "height": 180,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.transform.image",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"result"}
    expected = cv2.resize(DOGS, (320, 180), interpolation=cv2.INTER_AREA)
    assert_image_matches(row["result"], expected)


def test_preprocessing_rotate():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "transform",
                "type": "roboflow_core/image_preprocessing@v1",
                "image": "$inputs.image",
                "task_type": "rotate",
                "rotation_degrees": 90,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.transform.image",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"result"}
    expected = cv2.rotate(DOGS, cv2.ROTATE_90_COUNTERCLOCKWISE)
    assert_image_matches(row["result"], expected)


def test_preprocessing_horizontal_flip():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "transform",
                "type": "roboflow_core/image_preprocessing@v1",
                "image": "$inputs.image",
                "task_type": "flip",
                "flip_type": "horizontal",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.transform.image",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"result"}
    expected = cv2.flip(DOGS, 1)
    assert_image_matches(row["result"], expected)


def test_preprocessing_vertical_flip():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "transform",
                "type": "roboflow_core/image_preprocessing@v1",
                "image": "$inputs.image",
                "task_type": "flip",
                "flip_type": "vertical",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.transform.image",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"result"}
    expected = cv2.flip(DOGS, 0)
    assert_image_matches(row["result"], expected)


def test_blur_average():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "blur",
                "type": "roboflow_core/image_blur@v1",
                "image": "$inputs.image",
                "blur_type": "average",
                "kernel_size": 11,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.blur.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    expected = cv2.blur(DOGS, (11, 11))
    assert_image_matches(row["image"], expected)
    assert (
        cv2.Laplacian(decode_image(row["image"]), cv2.CV_64F).var()
        < cv2.Laplacian(DOGS, cv2.CV_64F).var()
    )


def test_blur_median():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "blur",
                "type": "roboflow_core/image_blur@v1",
                "image": "$inputs.image",
                "blur_type": "median",
                "kernel_size": 11,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.blur.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    expected = cv2.medianBlur(DOGS, 11)
    assert_image_matches(row["image"], expected)
    assert (
        cv2.Laplacian(decode_image(row["image"]), cv2.CV_64F).var()
        < cv2.Laplacian(DOGS, cv2.CV_64F).var()
    )


def test_blur_gaussian():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "blur",
                "type": "roboflow_core/image_blur@v1",
                "image": "$inputs.image",
                "blur_type": "gaussian",
                "kernel_size": 11,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.blur.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    expected = cv2.GaussianBlur(DOGS, (11, 11), 0)
    assert_image_matches(row["image"], expected)
    assert (
        cv2.Laplacian(decode_image(row["image"]), cv2.CV_64F).var()
        < cv2.Laplacian(DOGS, cv2.CV_64F).var()
    )


def test_morphology_erosion():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
            {
                "name": "binary",
                "type": "roboflow_core/threshold@v1",
                "image": "$steps.gray.image",
                "threshold_type": "binary",
                "thresh_value": 127,
            },
            {
                "name": "morph",
                "type": "roboflow_core/morphological_transformation@v2",
                "image": "$steps.binary.image",
                "operation": "Erosion",
                "kernel_size": 5,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "binary", "selector": "$steps.binary.image"},
            {"type": "JsonField", "name": "morph", "selector": "$steps.morph.image"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"binary", "morph"}
    binary = decode_image(row["binary"])[:, :, 0] > 127
    result = decode_image(row["morph"])[:, :, 0] > 127
    assert 0 < result.sum() < result.size
    assert result.sum() < binary.sum()


def test_morphology_dilation():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
            {
                "name": "binary",
                "type": "roboflow_core/threshold@v1",
                "image": "$steps.gray.image",
                "threshold_type": "binary",
                "thresh_value": 127,
            },
            {
                "name": "morph",
                "type": "roboflow_core/morphological_transformation@v2",
                "image": "$steps.binary.image",
                "operation": "Dilation",
                "kernel_size": 5,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "binary", "selector": "$steps.binary.image"},
            {"type": "JsonField", "name": "morph", "selector": "$steps.morph.image"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"binary", "morph"}
    binary = decode_image(row["binary"])[:, :, 0] > 127
    result = decode_image(row["morph"])[:, :, 0] > 127
    assert 0 < result.sum() < result.size
    assert result.sum() > binary.sum()


def test_morphology_opening():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
            {
                "name": "binary",
                "type": "roboflow_core/threshold@v1",
                "image": "$steps.gray.image",
                "threshold_type": "binary",
                "thresh_value": 127,
            },
            {
                "name": "morph",
                "type": "roboflow_core/morphological_transformation@v2",
                "image": "$steps.binary.image",
                "operation": "Opening",
                "kernel_size": 5,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "binary", "selector": "$steps.binary.image"},
            {"type": "JsonField", "name": "morph", "selector": "$steps.morph.image"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"binary", "morph"}
    binary = decode_image(row["binary"])[:, :, 0] > 127
    result = decode_image(row["morph"])[:, :, 0] > 127
    assert 0 < result.sum() < result.size
    assert result.sum() < binary.sum()


def test_morphology_gradient():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "gray",
                "type": "roboflow_core/convert_grayscale@v1",
                "image": "$inputs.image",
            },
            {
                "name": "binary",
                "type": "roboflow_core/threshold@v1",
                "image": "$steps.gray.image",
                "threshold_type": "binary",
                "thresh_value": 127,
            },
            {
                "name": "morph",
                "type": "roboflow_core/morphological_transformation@v2",
                "image": "$steps.binary.image",
                "operation": "Gradient",
                "kernel_size": 5,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "binary", "selector": "$steps.binary.image"},
            {"type": "JsonField", "name": "morph", "selector": "$steps.morph.image"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"binary", "morph"}
    binary = decode_image(row["binary"])[:, :, 0] > 127
    result = decode_image(row["morph"])[:, :, 0] > 127
    assert 0 < result.sum() < result.size
    assert (result != binary).mean() > 0.1


def test_contrast_enhancement():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "contrast",
                "type": "roboflow_core/contrast_enhancement@v1",
                "image": "$inputs.image",
                "contrast_multiplier": 1.6,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.contrast.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    changed = decode_image(row["image"])
    assert changed.shape == DOGS.shape
    assert cv2.absdiff(changed, DOGS).mean() > 5


def test_contrast_equalization():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "contrast",
                "type": "roboflow_core/contrast_equalization@v1",
                "image": "$inputs.image",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.contrast.image"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"image"}
    changed = decode_image(row["image"])
    assert changed.shape == DOGS.shape
    assert cv2.absdiff(changed, DOGS).mean() > 5


def test_color_count():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "count",
                "type": "roboflow_core/pixel_color_count@v1",
                "image": "$inputs.image",
                "target_color": "#000000",
                "tolerance": 0,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "count",
                "selector": "$steps.count.matching_pixels_count",
            }
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"count"}
    assert row["count"] == int((DOGS == 0).all(axis=2).sum())


def test_dominant_color():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "color",
                "type": "roboflow_core/dominant_color@v1",
                "image": "$inputs.image",
                "color_clusters": 1,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "rgb", "selector": "$steps.color.rgb_color"}
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"rgb"}
    assert row["rgb"] == pytest.approx(DOGS.mean(axis=(0, 1))[::-1], abs=5)


def test_deskew():
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "name": "rotate",
                "type": "roboflow_core/auto_rotate_on_edges@v1",
                "image": "$inputs.image",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "angle", "selector": "$steps.rotate.angle"},
            {"type": "JsonField", "name": "image", "selector": "$steps.rotate.image"},
        ],
    }

    (row,) = request_workflow(definition, inputs={"image": fixture_image("dogs")})

    assert set(row) == {"angle", "image"}
    assert abs(row["angle"]) <= 90
    assert decode_image(row["image"]).size > 0
