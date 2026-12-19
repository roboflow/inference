import json

import pytest
import requests
import requests_mock

from inference_server import configuration
from inference_server.workflows import definition_cache
from tests.unit_tests.legacy.conftest import FakeGateway

_URL = "https://api.roboflow.com/ws/workflows/wf?api_key=k"
_SPECIFICATION = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}
_PAYLOAD = {
    "workflow": {
        "id": "wf-internal",
        "config": json.dumps({"specification": _SPECIFICATION}),
    }
}
_BODY = {"inputs": {"x": 1}, "api_key": "k", "use_cache": False}


@pytest.fixture
def warm_file_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(configuration, "MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(configuration, "SINGLE_TENANT_WORKFLOW_CACHE", False)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(configuration, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", True)
    path = definition_cache.cache_file_path(
        "ws", "wf", api_key="k", workflow_version_id=None
    )
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_PAYLOAD))


@pytest.mark.parametrize("platform_status", [500, 502, 503, 504, 599])
def test_saved_workflow_is_served_from_the_file_cache_on_a_platform_5xx(
    legacy_client, warm_file_cache, platform_status
):
    with requests_mock.Mocker() as mocker:
        mocker.get(_URL, status_code=platform_status, json={})
        response = legacy_client(FakeGateway()).post("/ws/workflows/wf", json=_BODY)

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]


@pytest.mark.parametrize(
    "error", [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
)
def test_saved_workflow_is_served_from_the_file_cache_when_the_platform_is_unreachable(
    legacy_client, warm_file_cache, error
):
    with requests_mock.Mocker() as mocker:
        mocker.get(_URL, exc=error)
        response = legacy_client(FakeGateway()).post("/ws/workflows/wf", json=_BODY)

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]


@pytest.mark.parametrize(
    "platform_status,status",
    [(400, 502), (401, 401), (403, 403), (404, 404), (429, 502)],
)
def test_saved_workflow_is_not_served_from_the_file_cache_on_a_platform_refusal(
    legacy_client, warm_file_cache, platform_status, status
):
    with requests_mock.Mocker() as mocker:
        mocker.get(_URL, status_code=platform_status, json={})
        response = legacy_client(FakeGateway()).post("/ws/workflows/wf", json=_BODY)

    assert response.status_code == status, response.text
    assert "outputs" not in response.json()


def test_saved_workflow_platform_5xx_without_a_cached_definition_is_refused(
    legacy_client, warm_file_cache, tmp_path
):
    with requests_mock.Mocker() as mocker:
        mocker.get(
            "https://api.roboflow.com/ws/workflows/other?api_key=k",
            status_code=503,
            json={},
        )
        response = legacy_client(FakeGateway()).post("/ws/workflows/other", json=_BODY)

    assert response.status_code == 502, response.text
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }


def test_platform_5xx_does_not_serve_a_definition_fetched_with_another_api_key(
    legacy_client, warm_file_cache
):
    client = legacy_client(FakeGateway())

    with requests_mock.Mocker() as mocker:
        mocker.get(
            "https://api.roboflow.com/ws/workflows/wf?api_key=a",
            json=_PAYLOAD,
        )
        mocker.get(
            "https://api.roboflow.com/ws/workflows/wf?api_key=b",
            status_code=503,
            json={},
        )
        fetched = client.post("/ws/workflows/wf", json={**_BODY, "api_key": "a"})
        response = client.post("/ws/workflows/wf", json={**_BODY, "api_key": "b"})

    assert fetched.status_code == 200, fetched.text
    assert response.status_code == 502, response.text
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }


def test_platform_5xx_does_not_serve_the_file_cache_when_file_caching_is_off(
    legacy_client, warm_file_cache, monkeypatch
):
    monkeypatch.setattr(
        configuration, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", False
    )

    with requests_mock.Mocker() as mocker:
        mocker.get(_URL, status_code=503, json={})
        response = legacy_client(FakeGateway()).post("/ws/workflows/wf", json=_BODY)

    assert response.status_code == 502, response.text
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }
