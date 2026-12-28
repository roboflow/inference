"""Contract: the model row of a call that fails with a server error carries its status.

The platform leaves a Serverless usage row with a 5xx `error_status_code` out of
billing. A model row takes that status from its own error when the error carries
one, and otherwise from its route, which binds `model_call_server_error_status`
while it runs. Other rows keep no status from it, and a call refused for its
input bills as before. Here the real routes, model manager, workflow engine and
collector run; only the model's forward pass is replaced.
"""

import json
from typing import Dict, Optional
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import torch
from httpx import Response
from starlette.testclient import TestClient

from inference.core.managers.base import ModelManager
from inference.core.models.inference_models_adapters import (
    InferenceModelsObjectDetectionAdapter,
)
from inference_models.errors import ModelInputError
from tests.inference.unit_tests.core.interfaces.http.test_embeddings_billing_contract import (
    _image,
    _serverless_client,
)
from tests.inference.unit_tests.core.interfaces.http.test_workflow_billing_contract import (
    _rows_for_api_key,
)

MODEL_ID = "project/1"


@pytest.fixture
def api_key() -> str:
    # Rows outlive a test: every test on an xdist worker shares the collector.
    return f"failed-call-billing-contract-{uuid4().hex}"


def _detector(error: Exception) -> InferenceModelsObjectDetectionAdapter:
    """The detector hosted Inference runs, with a forward pass that raises."""
    backend = MagicMock(class_names=["cat"])
    backend.pre_process.side_effect = lambda images, **kwargs: (
        torch.zeros(len(images), 3, 64, 64),
        [],
    )
    backend.forward.side_effect = error
    model = InferenceModelsObjectDetectionAdapter.__new__(
        InferenceModelsObjectDetectionAdapter
    )
    model._model = backend
    model._preprocess_supports_independent_stage_execution = False
    model.api_key = "key-that-loaded-the-model"
    model.task_type = "object-detection"
    model.class_names = ["cat"]

    return model


def _manager(error: Exception) -> ModelManager:
    manager = ModelManager(MagicMock(), models={MODEL_ID: _detector(error)})

    return manager


def _error_status_codes(api_key: str) -> Dict[str, Optional[int]]:
    """The `error_status_code` of each failed row recorded for `api_key`."""
    status_codes = {}
    for key, row in _rows_for_api_key(api_key).items():
        details = json.loads(row["resource_details"])
        assert "error_type" in details, (key, details)
        status_codes[key.split(":", 1)[0]] = details.get("error_status_code")

    return status_codes


def _detect(client: TestClient, api_key: str) -> Response:
    """Serverless's object detection call: the model route with a base64 body."""
    response = client.post(
        f"/{MODEL_ID}",
        params={"api_key": api_key},
        content=_image()["value"],
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    return response


def _detection_workflow() -> dict:
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v2",
                "name": "detection",
                "images": "$inputs.image",
                "model_id": MODEL_ID,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.detection.predictions",
            }
        ],
    }


@pytest.mark.parametrize(
    "error, status_code, error_status_code",
    [
        (RuntimeError("CUDA out of memory"), 500, 500),
        (ModelInputError("bad shape"), 400, None),
    ],
    ids=["out_of_memory", "model_input_error"],
)
def test_a_failed_detection_reports_a_status_only_on_its_model_row(
    monkeypatch, api_key, error, status_code, error_status_code
):
    # given
    client = _serverless_client(monkeypatch, _manager(error))

    # when
    response = _detect(client, api_key)

    # then
    assert response.status_code == status_code
    # The platform leaves a Serverless row with a 5xx status out of billing.
    assert _error_status_codes(api_key) == {
        "request": None,
        "model": error_status_code,
    }


def test_a_workflow_whose_model_runs_out_of_memory_reports_it_on_the_model_row(
    monkeypatch, api_key
):
    # given
    client = _serverless_client(
        monkeypatch, _manager(RuntimeError("CUDA out of memory"))
    )

    # when
    response = client.post(
        "/workflows/run",
        json={
            "api_key": api_key,
            "specification": _detection_workflow(),
            "inputs": {"image": _image()},
        },
    )

    # then
    assert response.status_code == 500
    assert _error_status_codes(api_key) == {
        "request": None,
        "workflows": None,
        "model": 500,
    }
