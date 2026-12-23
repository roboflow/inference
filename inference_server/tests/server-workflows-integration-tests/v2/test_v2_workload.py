"""Check the shared workload contract against a running inference server."""

import os
from pathlib import Path

import requests


def test_model_workload():
    graph = {
        "version": "2.0",
        "inputs": [{"name": "image", "type": "WorkflowImage"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "name": "detect",
                "image": "$inputs.image",
                "model_id": "yolov8n-640",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "boxes",
                "selector": "$steps.detect.predictions",
            }
        ],
    }
    server = os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076").rstrip("/")
    key = (
        Path(os.getenv("WORKFLOWS_TEST_KEY_FILE", "/run/secrets/rf_api_key"))
        .read_text()
        .strip()
    )
    response = requests.post(
        f"{server}/workflows/describe_workload",
        json={"specification": graph},
        headers={"Authorization": f"Bearer {key}"},
        timeout=(5, 120),
        allow_redirects=False,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "workflow_introspection_v2"
    assert {node["id"] for node in body["nodes"]} == {
        "$inputs.image",
        "$steps.detect",
        "$outputs.boxes",
    }
    assert len(body["edges"]) == 2
    (step,) = body["steps"]
    assert step["operations"]["items"] == ["model_inference"]
    assert step["input_dimensionality"] == step["output_dimensionality"] == 1
    assert body["summary"]["models"]["complete"]
    (model,) = body["summary"]["models"]["items"]
    assert model["provider"] == "roboflow"
    assert model["model_id"] == "yolov8n-640"
    assert model["used_by_steps"] == ["$steps.detect"]
    assert model["metadata_status"] in {"available", "unavailable"}
    assert body["report"]["steps"]["$steps.detect"]["constructor_resources"]
