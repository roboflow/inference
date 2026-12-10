import json

import pytest
import requests
import requests_mock
from roboflow_workflows.execution_engine.profiling.core import NullWorkflowsProfiler

from inference_server import configuration
from inference_server.streams.host import ServerPipelineHost
from inference_server.workflows import definition_cache
from inference_server.workflows import host as workflows_host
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
_TRUNCATED = {"exc": requests.exceptions.ChunkedEncodingError}
_FETCHED = {"json": _PAYLOAD}


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(workflows_host, "_sleep", recorded.append)
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", set())
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 3)
    monkeypatch.setattr(
        configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL", 1
    )
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)

    return recorded


@pytest.fixture
def warm_file_cache(monkeypatch):
    monkeypatch.setattr(configuration, "SINGLE_TENANT_WORKFLOW_CACHE", False)
    monkeypatch.setattr(configuration, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", True)
    path = definition_cache.cache_file_path(
        "ws", "wf", api_key="k", workflow_version_id=None
    )
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_PAYLOAD))


def _run_saved_workflow(legacy_client, platform_answers):
    with requests_mock.Mocker() as mocker:
        mocker.get(_URL, platform_answers)
        response = legacy_client(FakeGateway()).post("/ws/workflows/wf", json=_BODY)

    return response, mocker.call_count


def test_truncated_definition_answer_is_retried_and_the_workflow_runs(
    legacy_client, sleeps
):
    response, calls = _run_saved_workflow(legacy_client, [_TRUNCATED, _FETCHED])

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert calls == 2
    assert len(sleeps) == 1
    assert 0 <= sleeps[0] <= 1


@pytest.mark.parametrize("platform_status", [429, 503])
def test_listed_transient_status_is_retried_and_the_workflow_runs(
    legacy_client, sleeps, monkeypatch, platform_status
):
    monkeypatch.setattr(
        configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {platform_status}
    )

    response, calls = _run_saved_workflow(
        legacy_client, [{"status_code": platform_status, "json": {}}, _FETCHED]
    )

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert calls == 2


def test_listed_status_below_400_is_not_retried(legacy_client, sleeps, monkeypatch):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {304})

    response, calls = _run_saved_workflow(
        legacy_client, [{"status_code": 304}, _FETCHED]
    )

    assert response.status_code == 502, response.text
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }
    assert calls == 1
    assert sleeps == []


def test_zero_retries_still_makes_one_try(legacy_client, sleeps, monkeypatch):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 0)

    response, calls = _run_saved_workflow(legacy_client, [_TRUNCATED, _FETCHED])

    assert response.status_code == 500, response.text
    assert response.json() == {"message": "Internal error."}
    assert calls == 1
    assert sleeps == []


def test_persistent_truncation_answers_internal_error_after_every_try(
    legacy_client, sleeps
):
    response, calls = _run_saved_workflow(legacy_client, [_TRUNCATED])

    assert response.status_code == 500, response.text
    assert response.json() == {"message": "Internal error."}
    assert calls == 3
    assert len(sleeps) == 2
    assert all(0 <= seconds <= 1 for seconds in sleeps)


def test_persistent_truncation_is_not_served_from_the_file_cache(
    legacy_client, sleeps, warm_file_cache
):
    response, calls = _run_saved_workflow(legacy_client, [_TRUNCATED])

    assert response.status_code == 500, response.text
    assert response.json() == {"message": "Internal error."}
    assert calls == 3


def test_number_of_tries_follows_the_configured_retries(
    legacy_client, sleeps, monkeypatch
):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 5)
    monkeypatch.setattr(
        configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL", 7
    )

    response, calls = _run_saved_workflow(legacy_client, [_TRUNCATED])

    assert response.status_code == 500, response.text
    assert calls == 5
    assert len(sleeps) == 4
    assert all(0 <= seconds <= 7 for seconds in sleeps)


def test_persistent_listed_status_answers_after_every_try(
    legacy_client, sleeps, monkeypatch
):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})

    response, calls = _run_saved_workflow(
        legacy_client, [{"status_code": 503, "json": {}}]
    )

    assert response.status_code == 502, response.text
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }
    assert calls == 3


def test_persistent_listed_status_falls_back_to_the_file_cache_after_every_try(
    legacy_client, sleeps, warm_file_cache, monkeypatch
):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})

    response, calls = _run_saved_workflow(
        legacy_client, [{"status_code": 503, "json": {}}]
    )

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert calls == 3


@pytest.mark.parametrize(
    "error", [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
)
def test_unreachable_platform_is_not_retried_by_default(legacy_client, sleeps, error):
    response, calls = _run_saved_workflow(legacy_client, [{"exc": error}, _FETCHED])

    assert response.status_code in (503, 504), response.text
    assert calls == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "error", [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
)
def test_unreachable_platform_is_retried_when_enabled(
    legacy_client, sleeps, monkeypatch, error
):
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)

    response, calls = _run_saved_workflow(legacy_client, [{"exc": error}, _FETCHED])

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert calls == 2


def test_persistent_connection_error_answers_unreachable_after_every_try(
    legacy_client, sleeps, monkeypatch
):
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)

    response, calls = _run_saved_workflow(
        legacy_client, [{"exc": requests.exceptions.ConnectionError}]
    )

    assert response.status_code == 503, response.text
    assert response.json() == {
        "message": "Internal error. Could not connect to Roboflow API."
    }
    assert calls == 3


def test_persistent_connection_error_falls_back_to_the_file_cache_after_every_try(
    legacy_client, sleeps, warm_file_cache, monkeypatch
):
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)

    response, calls = _run_saved_workflow(
        legacy_client, [{"exc": requests.exceptions.ConnectionError}]
    )

    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"y": 1}]
    assert calls == 3


@pytest.mark.parametrize(
    "platform_status,status", [(401, 401), (403, 403), (404, 404), (429, 502)]
)
def test_platform_refusal_is_not_retried(
    legacy_client, sleeps, monkeypatch, platform_status, status
):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)

    response, calls = _run_saved_workflow(
        legacy_client, [{"status_code": platform_status, "json": {}}, _FETCHED]
    )

    assert response.status_code == status, response.text
    assert calls == 1
    assert sleeps == []


def test_malformed_definition_answer_is_not_retried(legacy_client, sleeps):
    response, calls = _run_saved_workflow(
        legacy_client, [{"text": "not json"}, _FETCHED]
    )

    assert response.status_code == 502, response.text
    assert calls == 1


def test_inner_workflow_fetch_by_id_retries_a_truncated_answer(sleeps):
    url = "https://api.roboflow.com/ws/workflows/inner-wf?api_key=k"

    with requests_mock.Mocker() as mocker:
        mocker.get(url, [_TRUNCATED, _FETCHED])
        specification = workflows_host.inner_workflow_spec_resolver(
            workspace_id="ws",
            workflow_id="inner-wf",
            workflow_version_id=None,
            init_parameters={"workflows_core.api_key": "k"},
        )

    assert specification["outputs"] == _SPECIFICATION["outputs"]
    assert mocker.call_count == 2


def test_pipeline_initialisation_retries_a_truncated_definition_answer(
    sleeps, monkeypatch
):
    monkeypatch.setattr(
        "inference_server.gateway_resolver.resolve_gateway", lambda: FakeGateway()
    )
    url = "https://api.roboflow.com/ws/workflows/pipeline-wf?api_key=k"
    pipeline_host = ServerPipelineHost(gateway_kind="direct")

    try:
        with requests_mock.Mocker() as mocker:
            mocker.get(url, [_TRUNCATED, _FETCHED])
            specification, _, _ = pipeline_host.prepare_workflow(
                workflow_specification=None,
                workspace_name="ws",
                workflow_id="pipeline-wf",
                workflow_version_id=None,
                api_key="k",
                profiler=NullWorkflowsProfiler.init(),
            )
    finally:
        pipeline_host.close()

    assert specification["outputs"] == _SPECIFICATION["outputs"]
    assert mocker.call_count == 2
