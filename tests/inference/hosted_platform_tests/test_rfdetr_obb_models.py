import math
import os

import pytest
import requests

from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    ROBOFLOW_API_KEY,
    PlatformEnvironment,
    api_key_auth_headers,
    apply_auth_mode,
    str2bool,
    without_api_key_in_header_mode,
)

IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts; letterbox 1024). Forklifts have a front,
# scissor lifts do not; the project's empty "obb-v1" class is part of its frozen class heading policy.
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@pytest.mark.flaky(retries=4, delay=1)
def test_infer_from_rfdetr_oriented_object_detection_model_when_valid_response_expected(
    platform_environment: PlatformEnvironment,
    object_detection_service_url: str,
    rfdetr_obb_model_id: str,
    auth_mode: str,
) -> None:
    # given
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    ).select_api_v0()
    client.configure(
        InferenceConfiguration(
            confidence_threshold=0.5, client_downsizing_disabled=True
        )
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    response = client.infer(IMAGE_URL, model_id=rfdetr_obb_model_id)

    # then
    _assert_oriented_predictions(response)

    # Keep the dataset URL check on every deployment. Opt into the typed
    # endpoint check only when the target also routes requests to it.
    if platform_environment in {
        PlatformEnvironment.ROBOFLOW_STAGING_SERVERLESS,
        PlatformEnvironment.ROBOFLOW_PLATFORM_SERVERLESS,
    } and str2bool(os.getenv("SERVERLESS_OBB_ENDPOINT_ENABLED", False)):
        _check_oriented_endpoint(
            object_detection_service_url, rfdetr_obb_model_id, auth_mode
        )


def _check_oriented_endpoint(
    object_detection_service_url: str,
    rfdetr_obb_model_id: str,
    auth_mode: str,
) -> None:
    payload = {
        "model_id": rfdetr_obb_model_id,
        "api_key": ROBOFLOW_API_KEY,
        "image": {"type": "url", "value": IMAGE_URL},
        "confidence": 0.5,
        "disable_active_learning": True,
    }
    response = requests.post(
        f"{object_detection_service_url}/infer/oriented_object_detection",
        json=without_api_key_in_header_mode(auth_mode, payload),
        headers=api_key_auth_headers(auth_mode, ROBOFLOW_API_KEY),
        timeout=120,
    )

    assert response.status_code == 200, response.text
    _assert_oriented_predictions(response.json())


def _assert_oriented_predictions(response: dict) -> None:
    assert response["task_type"] == "oriented-object-detection"
    assert response["image"] == {"width": 1920, "height": 1200}
    assert response["class_heading"] == CLASS_HEADING
    assert len(response["predictions"]) == len(EXPECTED)
    for prediction, (class_name, heading, confidence, obb) in zip(
        response["predictions"], EXPECTED
    ):
        assert prediction["class"] == class_name
        assert prediction["heading"] is heading
        assert prediction["confidence"] == pytest.approx(confidence, abs=0.01)
        assert prediction["obb"][:4] == pytest.approx(obb[:4], abs=2.0)
        assert abs(_wrapped(prediction["obb"][4] - obb[4])) < 0.01
