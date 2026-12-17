import base64
import io
from types import SimpleNamespace

import numpy as np
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway

MODEL_ID = "passthrough/2"


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return buf.getvalue()


def _gateway():
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={(MODEL_ID, "infer"): detections},
        model_info={MODEL_ID: {"class_names": ["cat"], "actions": {"infer": {}}}},
    )

    return gateway


def _post_typed(client, api_key):
    response = client.post(
        "/infer/object_detection",
        json={
            "model_id": MODEL_ID,
            "api_key": api_key,
            "image": {"type": "base64", "value": base64.b64encode(_jpeg()).decode()},
        },
    )

    return response


def test_typed_route_serves_project_slugged_passthrough_by_its_task_type(
    legacy_client, fake_stat
):
    fake_stat[MODEL_ID] = ("object-detection", "infer")

    response = _post_typed(legacy_client(_gateway()), "k")

    assert response.status_code == 200
    assert response.json()["predictions"][0]["class"] == "cat"


def test_catch_all_serves_project_slugged_passthrough_by_its_task_type(
    legacy_client, fake_stat
):
    fake_stat[MODEL_ID] = ("object-detection", "infer")

    response = legacy_client(_gateway()).post(
        f"/{MODEL_ID}?api_key=k",
        files={"file": ("a.jpg", _jpeg(), "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["predictions"][0]["class"] == "cat"


def test_project_slugged_passthrough_is_refused_to_a_key_without_access(
    legacy_client, key_gated_stat
):
    key_gated_stat.denied_keys = {"key-b"}
    gateway = _gateway()
    client = legacy_client(gateway)

    assert _post_typed(client, "key-a").status_code == 200
    refused = _post_typed(client, "key-b")

    assert refused.status_code == 401
    assert len([call for call in gateway.calls if call[0] == "infer"]) == 1
    assert (MODEL_ID, "key-b") in key_gated_stat.calls


def test_workflow_step_serves_project_slugged_passthrough_by_its_task_type(
    legacy_client, fake_stat
):
    fake_stat[MODEL_ID] = ("object-detection", "infer")
    specification = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v2",
                "name": "det",
                "image": "$inputs.image",
                "model_id": MODEL_ID,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.det.predictions",
            }
        ],
    }

    response = legacy_client(_gateway()).post(
        "/workflows/run",
        json={
            "specification": specification,
            "inputs": {
                "image": {
                    "type": "base64",
                    "value": base64.b64encode(_jpeg()).decode(),
                }
            },
            "api_key": "k",
        },
    )

    assert response.status_code == 200
    predictions = response.json()["outputs"][0]["predictions"]["predictions"]
    assert predictions[0]["class"] == "cat"
