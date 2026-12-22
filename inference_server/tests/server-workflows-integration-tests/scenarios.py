"""HTTP transport, fixture images and shared response checks."""

import base64
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import requests

ASSETS = (
    Path(__file__).resolve().parents[3]
    / "tests/workflows/integration_tests/execution/assets"
)


@lru_cache
def fixture_image(name):
    """Load a named JPEG fixture into a workflow image input.

    Args:
        name: Asset filename without the JPEG extension.

    Returns:
        A base64 image input for the HTTP API.
    """
    value = base64.b64encode((ASSETS / f"{name}.jpg").read_bytes()).decode()
    return dict(type="base64", value=value)


def request_workflow(
    definition, *, inputs, post=requests.post, expected=200, **options
):
    """Submit an inline workflow without logging its request body.

    Args:
        definition: Workflow graph including its engine version.
        inputs: Runtime images and parameters.
        post: HTTP transport, optionally synchronized for load checks.
        expected: Required HTTP status.
        **options: Extra API request fields.

    Returns:
        Output rows for success or None for expected failures.

    Raises:
        AssertionError: If the server responds with an unexpected status.
    """
    url = os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076").rstrip("/")
    key = (
        Path(os.getenv("WORKFLOWS_TEST_KEY_FILE", "/run/secrets/rf_api_key"))
        .read_text()
        .strip()
    )
    response = post(
        url + "/workflows/run",
        json=dict(
            api_key=key,
            specification=definition,
            inputs=inputs,
            disable_sinks=True,
            **options,
        ),
        timeout=(5, 180),
        allow_redirects=False,
    )
    if response.status_code != expected:
        raise AssertionError(f"Expected HTTP {expected}, got {response.status_code}")
    if expected == 200:
        return response.json()["outputs"]


DOGS = cv2.imread(str(ASSETS / "dogs.jpg"))


def decode_image(value):
    """Decode an image from the V1 response envelope.

    Args:
        value: Serialized image output.

    Returns:
        The decoded BGR pixels."""
    assert {"type", "value", "video_metadata"} <= value.keys()
    assert value["type"] == "base64"
    data = base64.b64decode(value["value"], validate=True)
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert pixels is not None
    return pixels


def assert_image_matches(value, expected):
    """Compare a returned image with reference pixels allowing for JPEG loss.

    Args:
        value: Serialized image output.
        expected: Reference BGR pixels."""
    actual = decode_image(value)
    assert actual.shape == expected.shape
    # The server encodes images as JPEG.
    assert cv2.absdiff(actual, expected).mean() < 7


def assert_rendered(value, *, original=DOGS):
    """Verify an overlay changes the image and preserves its dimensions.

    Args:
        value: Serialized visualization.
        original: Input BGR pixels.

    Returns:
        The decoded visualization."""
    assert set(value) == {"type", "value", "video_metadata"}
    pixels = decode_image(value)
    assert pixels.shape == original.shape
    assert not np.array_equal(pixels, original)
    return pixels


def assert_detections(prediction, *, masks=False):
    """Check the V1 detection fields and optional segmentation masks.

    Args:
        prediction: Detection output for a single image.
        masks: Require a nonempty RLE mask for every instance.

    Returns:
        Class IDs in response order."""
    assert set(prediction) == {"image", "predictions"}
    assert prediction["image"]["width"] > 0 and prediction["image"]["height"] > 0
    for item in prediction["predictions"]:
        assert {
            "x",
            "y",
            "width",
            "height",
            "confidence",
            "class",
            "detection_id",
            "parent_id",
        } <= item.keys()
        assert item["width"] > 0 and item["height"] > 0
        if masks:
            assert item["rle_mask"]["size"] == [
                prediction["image"]["height"],
                prediction["image"]["width"],
            ]
            assert item["rle_mask"]["counts"]
    return [item["class_id"] for item in prediction["predictions"]]


def assert_breed(breed):
    """Check classification ranking and lineage fields.

    Args:
        breed: A dog breed prediction from the server."""
    assert breed["top"] == breed["predictions"][0]["class"]
    assert breed["confidence"] == breed["predictions"][0]["confidence"]
    assert {
        "image",
        "prediction_type",
        "inference_id",
        "parent_id",
        "root_parent_id",
    } <= breed.keys()
