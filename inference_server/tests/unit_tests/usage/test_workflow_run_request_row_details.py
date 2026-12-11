from types import SimpleNamespace

import pytest

from inference_server import configuration
from inference_server.usage.collector import UsageCollector
from tests.unit_tests.legacy.conftest import FakeGateway

OWN_SERVICE = "own-service"
OWN_SECRET = "own-secret-placeholder"
CALLER_SECRET = "caller-secret-placeholder"
PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}
ECHO_WF = {
    **PASSTHROUGH_WF,
    "steps": [{"type": "nope", "name": "echo"}],
}
SAVED_PATHS = ["/ws/workflows/wf", "/infer/workflows/ws/wf"]
INLINE_PATHS = ["/workflows/run", "/infer/workflows"]


@pytest.fixture
def saved_specification(monkeypatch):
    holder = {"specification": PASSTHROUGH_WF}
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: holder["specification"],
    )

    return holder


def _body(path):
    body = {"inputs": {"x": 3}, "api_key": "k"}
    if path in INLINE_PATHS:
        body["specification"] = PASSTHROUGH_WF

    return body


def _request_row(usage_collector):
    (row,) = [row for row in usage_collector.rows if row["category"] == "request"]

    return row


@pytest.mark.parametrize("path", SAVED_PATHS)
def test_saved_run_request_row_carries_no_steps(
    usage_client, usage_collector, saved_specification, path
):
    client = usage_client(FakeGateway())

    response = client.post(path, json=_body(path))

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["resource_details"] == {}


@pytest.mark.parametrize("path", INLINE_PATHS)
def test_inline_run_request_row_carries_the_steps_of_the_specification(
    usage_client, usage_collector, path
):
    client = usage_client(FakeGateway())

    response = client.post(path, json=_body(path))

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["resource_details"] == {"steps": []}


@pytest.mark.parametrize("path", SAVED_PATHS)
def test_failed_saved_run_request_row_keeps_its_error_fields_without_steps(
    usage_client, usage_collector, saved_specification, path
):
    saved_specification["specification"] = ECHO_WF
    client = usage_client(FakeGateway())

    response = client.post(path, json=_body(path))

    assert response.status_code == 400, response.text
    row = _request_row(usage_collector)
    assert row["resource_details"] == {
        "error": (
            "ValidationError: Could not parse workflow definition. Details "
            "provided in inner error."
        ),
        "error_type": "ValidationError",
    }
    assert row["error_type"] == "ValidationError"
    assert row["error_status_code"] is None


@pytest.fixture(
    params=[(OWN_SERVICE, OWN_SECRET), (None, None)],
    ids=["own-identity", "no-identity"],
)
def own_identity(request, monkeypatch):
    own_service, own_secret = request.param
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_NAME", own_service)
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", own_secret)

    return request.param


@pytest.fixture
def real_collector(own_identity, monkeypatch):
    monkeypatch.setattr(
        "inference_server.usage.delivery.requests.post",
        lambda url, **kwargs: SimpleNamespace(status_code=200),
    )
    usage_collector = UsageCollector()
    monkeypatch.setattr(
        "inference_server.app._start_usage_collector", lambda: usage_collector
    )

    return usage_collector


def _request_identity(usage_collector):
    (row,) = [
        row
        for row in usage_collector._usage["k"].values()
        if row["category"] == "request"
    ]

    return row.get("roboflow_service_name"), row.get("roboflow_internal_secret")


@pytest.mark.parametrize("path", SAVED_PATHS + INLINE_PATHS)
def test_run_request_row_ignores_the_caller_service_name(
    legacy_client, real_collector, own_identity, saved_specification, path
):
    client = legacy_client(FakeGateway())

    response = client.post(
        f"{path}?source_info=feat&service_secret={CALLER_SECRET}", json=_body(path)
    )

    assert response.status_code == 200, response.text
    assert _request_identity(real_collector) == own_identity
