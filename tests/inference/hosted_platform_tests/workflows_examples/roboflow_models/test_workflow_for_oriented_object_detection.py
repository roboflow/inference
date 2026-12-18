import math

import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    ROBOFLOW_API_KEY,
    apply_auth_mode,
)

ORIENTED_OBJECT_DETECTION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "model_id"},
    ],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$inputs.image",
            "model_id": "$inputs.model_id",
            "confidence": 0.5,
        },
        {
            "type": "roboflow_core/oriented_box_visualization@v1",
            "name": "visualization",
            "image": "$inputs.image",
            "predictions": "$steps.model.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.model.predictions",
        },
        {
            "type": "JsonField",
            "name": "visualization",
            "selector": "$steps.visualization.image",
        },
    ],
}

IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts; letterbox 1024); staging serves a copy of the
# production model. Forklifts have a front, scissor lifts do not; the project's empty "obb-v1" class is part of its
# frozen class heading policy.
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@pytest.mark.flaky(retries=4, delay=1)
def test_oriented_object_detection_workflow(
    object_detection_service_url: str,
    rfdetr_obb_model_id: str,
    auth_mode: str,
) -> None:
    # given
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=ORIENTED_OBJECT_DETECTION_WORKFLOW,
        images={"image": IMAGE_URL},
        parameters={"model_id": rfdetr_obb_model_id},
    )

    # then
    assert len(result) == 1, "1 image submitted, expected one output"
    assert set(result[0].keys()) == {
        "predictions",
        "visualization",
    }, "Expected all outputs to be registered"
    native = result[0]["predictions"]
    assert native["task_type"] == "oriented-object-detection"
    assert native["image"] == {"width": 1920, "height": 1200}
    assert native["class_heading"] == CLASS_HEADING
    assert len(native["predictions"]) == len(EXPECTED)
    for prediction, (class_name, heading, confidence, obb) in zip(
        native["predictions"], EXPECTED
    ):
        assert prediction["class"] == class_name
        assert prediction["heading"] is heading
        assert prediction["confidence"] == pytest.approx(confidence, abs=0.01)
        assert prediction["obb"][:4] == pytest.approx(obb[:4], abs=2.0)
        assert abs(_wrapped(prediction["obb"][4] - obb[4])) < 0.01
    # The SDK client decodes a workflow image output to a base64 string.
    visualization = result[0]["visualization"]
    assert isinstance(visualization, str), "Expected the rendered image as base64"
    assert visualization, "Expected the rendered image"
