import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import inference_server.app as app_mod
from tests.unit_tests.legacy.conftest import FakeGateway

IMAGE_URL = "https://example.com/a.jpg"
BEARER_REQUIRED = "Authorization: Bearer <api_key> header required"
QUERY_KEY_DIFFERS = (
    "api_key query parameter differs from the Authorization Bearer token"
)
MISSING_API_KEY = (
    "Required Roboflow API key is missing. Visit "
    "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
    "to learn how to retrieve one."
)
PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return buf.getvalue()


def _gateway(model_id):
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={(model_id, "infer"): detections},
        model_info={model_id: {"class_names": ["cat"], "actions": {"infer": {}}}},
    )
    return gateway


@pytest.fixture
def validate_api_key(monkeypatch):
    validate = AsyncMock(return_value=(True, "ws-1"))
    monkeypatch.setattr(app_mod, "validate_api_key", validate)
    return validate


@pytest.fixture
def fetched_urls(monkeypatch):
    seen = []

    async def _fetch(urls, destination_policy=None):
        seen.append(urls)
        return [_jpeg() for _ in urls], None

    monkeypatch.setattr("inference_server.legacy.common.fetch_images_from_urls", _fetch)
    return seen


@pytest.fixture
def root_path_client(fake_stat, monkeypatch, request):
    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)

    def _make(gateway, root_path):
        monkeypatch.setattr(
            "inference_server.gateway_resolver.resolve_gateway", lambda: gateway
        )
        client = TestClient(
            app_mod.app, root_path=root_path, raise_server_exceptions=False
        )
        client.__enter__()
        request.addfinalizer(lambda: client.__exit__(None, None, None))
        return client

    return _make


@pytest.mark.parametrize(
    "method,model_id", [("GET", "v2/1"), ("POST", "v2/1"), ("POST", "v2/models")]
)
def test_project_named_v2_is_served_by_the_legacy_route_with_query_key(
    legacy_client, fake_stat, validate_api_key, fetched_urls, method, model_id
):
    fake_stat[model_id] = ("object-detection", "infer")
    gateway = _gateway(model_id)

    response = legacy_client(gateway).request(
        method, f"/{model_id}?api_key=k&image={IMAGE_URL}"
    )

    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["class"] == "cat"
    assert [call[1] for call in gateway.calls if call[0] == "infer"] == [model_id]
    assert fetched_urls == [[IMAGE_URL]]
    validate_api_key.assert_not_awaited()


def test_workspace_named_v2_runs_its_workflow_with_body_key(
    legacy_client, validate_api_key, monkeypatch
):
    requested = []

    def _specification(**kwargs):
        requested.append((kwargs["workspace_id"], kwargs["workflow_id"]))
        return PASSTHROUGH_WF

    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification", _specification
    )

    response = legacy_client(FakeGateway()).post(
        "/v2/workflows/wf", json={"inputs": {"x": 1}, "api_key": "k"}
    )

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert requested == [("v2", "wf")]
    validate_api_key.assert_not_awaited()


@pytest.mark.parametrize(
    "path",
    ["/v2/workflows/wf/describe_interface", "/v2/workflows/wf/describe_workload"],
)
def test_workspace_named_v2_describe_route_without_key_answers_like_legacy(
    legacy_client, validate_api_key, path
):
    response = legacy_client(FakeGateway()).post(path, json={})

    assert response.status_code == 400
    assert response.json() == {"message": MISSING_API_KEY}
    validate_api_key.assert_not_awaited()


def test_v2_model_route_without_bearer_is_rejected(legacy_client, validate_api_key):
    response = legacy_client(FakeGateway()).post(
        "/v2/models/infer?model_id=ds/1&api_key=k"
    )

    assert response.status_code == 401
    assert response.text == BEARER_REQUIRED
    validate_api_key.assert_not_awaited()


def test_v2_model_route_with_invalid_bearer_is_rejected(
    legacy_client, validate_api_key
):
    validate_api_key.return_value = (False, None)

    response = legacy_client(FakeGateway()).get(
        "/v2/models/interface?model_id=ds/1",
        headers={"Authorization": "Bearer bad"},
    )

    assert response.status_code == 403
    assert response.text == "Invalid API key"
    validate_api_key.assert_awaited_once_with("bad")


def test_v2_model_route_with_valid_bearer_reaches_the_route(
    legacy_client, fake_stat, validate_api_key
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = FakeGateway()
    gateway.loaded["ds/1"] = {"actions": {"infer": {}}}

    response = legacy_client(gateway).get(
        "/v2/models/interface?model_id=ds/1",
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text
    detections = {"type": "roboflow-object-detection-compact-v1"}
    assert response.json() == {
        "model_id": "ds/1",
        "actions": {
            "infer": {"response_type": detections["type"], "output_schema": detections}
        },
    }
    validate_api_key.assert_awaited_once_with("k")


@pytest.mark.parametrize(
    "query_keys",
    ["api_key=other", "api_key=", "api_key=k&api_key=other", "api_key=other&api_key=k"],
)
def test_v2_model_route_with_query_key_differing_from_bearer_is_refused(
    legacy_client, validate_api_key, query_keys
):
    gateway = FakeGateway()

    response = legacy_client(gateway).post(
        f"/v2/models/infer?model_id=ds/1&{query_keys}",
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 400
    assert response.text == QUERY_KEY_DIFFERS
    validate_api_key.assert_not_awaited()
    assert gateway.calls == []


def test_v2_model_route_with_query_key_equal_to_bearer_reaches_the_route(
    legacy_client, fake_stat, validate_api_key
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = FakeGateway()
    gateway.loaded["ds/1"] = {"actions": {"infer": {}}}

    response = legacy_client(gateway).get(
        "/v2/models/interface?model_id=ds/1&api_key=k",
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text
    detections = {"type": "roboflow-object-detection-compact-v1"}
    assert response.json() == {
        "model_id": "ds/1",
        "actions": {
            "infer": {"response_type": detections["type"], "output_schema": detections}
        },
    }
    validate_api_key.assert_awaited_once_with("k")


def test_legacy_route_with_query_key_differing_from_bearer_is_still_served(
    legacy_client, fake_stat, validate_api_key, fetched_urls
):
    fake_stat["v2/1"] = ("object-detection", "infer")
    gateway = _gateway("v2/1")

    response = legacy_client(gateway).post(
        f"/v2/1?api_key=k&image={IMAGE_URL}",
        headers={"Authorization": "Bearer other"},
    )

    assert response.status_code == 200, response.text
    assert [call[1] for call in gateway.calls if call[0] == "infer"] == ["v2/1"]
    validate_api_key.assert_not_awaited()


def test_project_named_v2_under_root_path_is_served_by_the_legacy_route(
    root_path_client, fake_stat, validate_api_key, fetched_urls
):
    fake_stat["v2/1"] = ("object-detection", "infer")
    gateway = _gateway("v2/1")

    response = root_path_client(gateway, "/svc").post(
        f"/svc/v2/1?api_key=k&image={IMAGE_URL}"
    )

    assert response.status_code == 200, response.text
    assert [call[1] for call in gateway.calls if call[0] == "infer"] == ["v2/1"]
    validate_api_key.assert_not_awaited()


def test_v2_model_route_under_root_path_without_bearer_is_rejected(
    root_path_client, validate_api_key
):
    response = root_path_client(FakeGateway(), "/svc").post(
        "/svc/v2/models/infer?model_id=ds/1"
    )

    assert response.status_code == 401
    assert response.text == BEARER_REQUIRED
    validate_api_key.assert_not_awaited()
