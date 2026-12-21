import base64
import importlib
import io
import json

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image
from requests.structures import CaseInsensitiveDict

from inference_sdk.http.utils import executors
from inference_server import configuration
from inference_server.hosted import serverless_auth
from inference_server.hosted.serverless_auth import AuthorizationCacheEntry
from tests.unit_tests.legacy.conftest import FakeGateway

OD_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/roboflow_object_detection_model@v2",
            "name": "det",
            "image": "$inputs.image",
            "model_id": "ds/1",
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
REMOTE_PREDICTION = {
    "predictions": [
        {
            "x": 2.0,
            "y": 3.0,
            "width": 2.0,
            "height": 4.0,
            "confidence": 0.9,
            "class": "cat",
            "class_id": 0,
            "detection_id": "d1",
        }
    ],
    "image": {"width": 8, "height": 6},
}
RUN_ROUTES = [
    ("/workflows/run", True),
    ("/infer/workflows", True),
    ("/ws/workflows/wf", False),
    ("/infer/workflows/ws/wf", False),
]


def _jpeg_b64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return base64.b64encode(buffer.getvalue()).decode()


def _remote_response(headers):
    response = requests.Response()
    response.status_code = 200
    response.headers = CaseInsensitiveDict(headers)
    response._content = json.dumps(REMOTE_PREDICTION).encode("utf-8")

    return response


@pytest.fixture
def serverless_client(monkeypatch):
    app_mod = importlib.import_module("inference_server.app")
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode

    from inference_server.workflows import execution

    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)
    monkeypatch.setattr(
        "inference_server.gateway_resolver.resolve_gateway", lambda: FakeGateway()
    )
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: OD_WF,
    )
    build_init_parameters = execution.build_init_parameters
    monkeypatch.setattr(
        execution,
        "build_init_parameters",
        lambda **kwargs: build_init_parameters(
            **kwargs, step_execution_mode=StepExecutionMode.REMOTE
        ),
    )

    async def _authorized(request, api_key):
        return None, AuthorizationCacheEntry(expires_at=0.0, workspace_id="ws"), False

    monkeypatch.setattr(serverless_auth, "_authorize", _authorized)
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", True)
    module = importlib.reload(app_mod)
    client = TestClient(module.app, raise_server_exceptions=False)
    client.__enter__()

    def _run(path, with_specification, remote_headers):
        monkeypatch.setattr(
            executors,
            "make_parallel_requests",
            lambda requests_data, request_method: [
                _remote_response(remote_headers) for _ in requests_data
            ],
        )
        payload = {
            "inputs": {"image": {"type": "base64", "value": _jpeg_b64()}},
            "api_key": "k",
        }
        if with_specification:
            payload["specification"] = OD_WF

        return client.post(path, json=payload)

    yield _run
    client.__exit__(None, None, None)
    monkeypatch.undo()
    importlib.reload(app_mod)


@pytest.mark.parametrize("path, with_specification", RUN_ROUTES)
def test_remote_step_model_id_and_cold_start_reach_the_response_headers(
    serverless_client, path, with_specification
):
    response = serverless_client(
        path,
        with_specification,
        {
            "X-Processing-Time": "0.2",
            "X-Model-Id": "ds/1",
            "X-Model-Cold-Start": "true",
            "X-Model-Cold-Start-Count": "1",
            "X-Model-Load-Time": "1.5",
            "X-Model-Load-Details": json.dumps([{"m": "ds/1", "t": 1.5}]),
        },
    )

    assert response.status_code == 200, response.text
    predictions = response.json()["outputs"][0]["predictions"]
    assert predictions["predictions"][0]["class"] == "cat"
    assert response.headers["X-Model-Id"] == "ds/1"
    assert response.headers["X-Model-Cold-Start"] == "true"
    assert response.headers["X-Model-Cold-Start-Count"] == "1"
    assert float(response.headers["X-Model-Load-Time"]) == pytest.approx(1.5)
    assert json.loads(response.headers["X-Model-Load-Details"]) == [
        {"m": "ds/1", "t": 1.5}
    ]


def test_warm_remote_step_reports_its_model_id_without_cold_start(serverless_client):
    response = serverless_client(
        "/workflows/run",
        True,
        {"X-Processing-Time": "0.2", "X-Model-Id": "ds/1,ds/2"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["X-Model-Id"] == "ds/1,ds/2"
    assert response.headers["X-Model-Cold-Start"] == "false"
    assert response.headers["X-Model-Cold-Start-Count"] == "0"
    assert "X-Model-Load-Time" not in response.headers
    assert "X-Model-Load-Details" not in response.headers


def test_remote_model_ids_unsafe_for_a_header_value_are_left_out(serverless_client):
    response = serverless_client(
        "/workflows/run",
        True,
        {
            "X-Processing-Time": "0.2",
            "X-Model-Id": "ds/1",
            "X-Model-Cold-Start": "true",
            "X-Model-Load-Details": json.dumps(
                [{"m": "ds/2\r\nX-Injected: yes", "t": 1.0}, {"m": "ds/ł", "t": 2.0}]
            ),
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["X-Model-Id"] == "ds/1"
    assert "X-Injected" not in response.headers
    assert response.headers["X-Model-Cold-Start-Count"] == "2"
    assert json.loads(response.headers["X-Model-Load-Details"]) == [
        {"m": "ds/2\r\nX-Injected: yes", "t": 1.0},
        {"m": "ds/ł", "t": 2.0},
    ]
