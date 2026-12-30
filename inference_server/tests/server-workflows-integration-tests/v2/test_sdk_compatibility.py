"""Verify the existing SDK can consume either engine with identical client code."""

import os
from pathlib import Path

import pytest
from scenarios import ASSETS

from inference_sdk import InferenceHTTPClient


def test_v1_sdk_prediction_contract():
    """Compare equivalent definitions and exclude visualization before encoding."""
    client = InferenceHTTPClient(
        api_url=os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076"),
        api_key=Path(os.getenv("WORKFLOWS_TEST_KEY_FILE", "/run/secrets/rf_api_key"))
        .read_text()
        .strip(),
    )
    v1_definition = {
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
    v2_definition = {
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

    predictions = []
    for definition in (v1_definition, v2_definition):
        rows = client.run_workflow(
            specification=definition,
            images={"image": str(ASSETS / "dogs.jpg")},
            excluded_fields=["rendered"],
            disable_sinks=True,
        )
        assert len(rows) == 1
        assert set(rows[0]) == {"detections"}
        result = rows[0]["detections"]
        assert result["image"] == {"width": 640, "height": 427}
        items = sorted(result["predictions"], key=lambda box: box["x"])
        assert [box["class"] for box in items] == ["dog", "dog"]
        predictions.append(items)

    for original, upgraded in zip(*predictions, strict=True):
        assert original.keys() == upgraded.keys()
        assert original["parent_id"] == upgraded["parent_id"]
        for field in ("x", "y", "width", "height"):
            assert upgraded[field] == pytest.approx(original[field], abs=1.0)
        assert upgraded["confidence"] == pytest.approx(original["confidence"], abs=0.01)
