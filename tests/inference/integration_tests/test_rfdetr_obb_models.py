import math
import os

import pytest
import requests

from tests.inference.integration_tests.conftest import (
    api_key_auth_headers,
    without_api_key_in_header_mode,
)

# The model's workspace has its own key (CI: LOAD_TEST_PRODUCTION_API_KEY, the hosted platform tests' production key).
api_key = os.environ.get("OBB_API_KEY")
port = os.environ.get("PORT", 9001)
base_url = os.environ.get("BASE_URL", "http://localhost")

# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts; letterbox 1024). Forklifts have a front,
# scissor lifts do not; the project's empty "obb-v1" class is part of its frozen class heading policy.
MODEL_ID = "paul-guerrie-tang1/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1"
IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.59, 397.38, 240.94, 279.12, 0.180]),
    ("forklift", True, 0.9847, [1153.33, 428.39, 490.85, 192.92, -2.464]),
]


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def assert_native_obb_response(response: requests.Response) -> None:
    response.raise_for_status()
    data = response.json()
    assert data["task_type"] == "oriented-object-detection"
    assert data["image"] == {"width": 1920, "height": 1200}
    assert data["class_heading"] == CLASS_HEADING
    predictions = data["predictions"]
    assert len(predictions) == len(EXPECTED)
    for prediction, (class_name, heading, confidence, obb) in zip(
        predictions, EXPECTED
    ):
        assert prediction["class"] == class_name
        assert prediction["heading"] is heading
        assert prediction["confidence"] == pytest.approx(confidence, abs=0.01)
        assert prediction["obb"][:4] == pytest.approx(obb[:4], abs=2.0)
        assert abs(_wrapped(prediction["obb"][4] - obb[4])) < 0.01


pytestmark = [
    pytest.mark.skipif(
        os.getenv("USE_INFERENCE_MODELS", "false").lower() != "true",
        reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
    ),
    pytest.mark.skipif(api_key is None, reason="OBB_API_KEY is not set"),
]


def test_rfdetr_obb_via_v1_endpoint(
    auth_mode: str, clean_loaded_models_every_test_fixture
) -> None:
    payload = {
        "model_id": MODEL_ID,
        "image": {"type": "url", "value": IMAGE_URL},
        "confidence": 0.5,
        "api_key": api_key,
    }

    response = requests.post(
        f"{base_url}:{port}/infer/oriented_object_detection",
        json=without_api_key_in_header_mode(auth_mode, payload),
        headers=api_key_auth_headers(auth_mode, api_key),
    )

    assert_native_obb_response(response)


def test_rfdetr_obb_via_legacy_endpoint(
    auth_mode: str, clean_loaded_models_every_test_fixture
) -> None:
    response = requests.post(
        f"{base_url}:{port}/{MODEL_ID}",
        params=without_api_key_in_header_mode(
            auth_mode,
            {"api_key": api_key, "image": IMAGE_URL, "confidence": 0.5},
        ),
        headers=api_key_auth_headers(auth_mode, api_key),
    )

    assert_native_obb_response(response)
