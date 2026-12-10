import pytest

from inference_server import configuration
from inference_server.workflows import execution
from inference_server.workflows import router as workflows_router
from tests.unit_tests.legacy.conftest import FakeGateway

HEADER = {"Authorization": "Bearer header-key"}
PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}


@pytest.fixture(autouse=True)
def _no_server_key(monkeypatch):
    monkeypatch.setattr(configuration, "ALLOW_API_KEY_FROM_HEADERS", True)
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", None)


@pytest.fixture
def init_parameter_keys(monkeypatch):
    keys = []
    original = execution.build_init_parameters

    def _capture(**kwargs):
        keys.append(kwargs["api_key"])
        return original(**kwargs)

    monkeypatch.setattr(execution, "build_init_parameters", _capture)

    return keys


@pytest.fixture
def specification_keys(monkeypatch):
    keys = []

    def _fetch(**kwargs):
        keys.append(kwargs["api_key"])
        return PASSTHROUGH_WF

    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification", _fetch
    )

    return keys


@pytest.mark.parametrize(
    "path", ["/workflows/describe_interface", "/workflows/describe_workload"]
)
def test_describe_with_empty_body_key_and_no_server_key_is_served(legacy_client, path):
    response = legacy_client(FakeGateway()).post(
        path, json={"specification": PASSTHROUGH_WF, "api_key": ""}
    )

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "path",
    ["/ws/workflows/wf/describe_interface", "/ws/workflows/wf/describe_workload"],
)
def test_predefined_describe_fetches_with_the_empty_body_key(
    legacy_client, specification_keys, path
):
    response = legacy_client(FakeGateway()).post(path, json={"api_key": ""})

    assert response.status_code == 200, response.text
    assert specification_keys == [""]


def test_predefined_describe_with_empty_body_key_uses_the_header_key(
    legacy_client, specification_keys
):
    response = legacy_client(FakeGateway()).post(
        "/ws/workflows/wf/describe_interface", json={"api_key": ""}, headers=HEADER
    )

    assert response.status_code == 200, response.text
    assert specification_keys == ["header-key"]


def test_run_with_empty_body_key_runs_with_it(legacy_client, init_parameter_keys):
    response = legacy_client(FakeGateway()).post(
        "/workflows/run",
        json={"specification": PASSTHROUGH_WF, "inputs": {"x": 1}, "api_key": ""},
    )

    assert response.status_code == 200, response.text
    assert init_parameter_keys == [""]


def test_predefined_run_fetches_and_runs_with_the_empty_body_key(
    legacy_client, specification_keys, init_parameter_keys, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")

    response = legacy_client(FakeGateway()).post(
        "/ws/workflows/wf", json={"inputs": {"x": 1}, "api_key": ""}
    )

    assert response.status_code == 200, response.text
    assert specification_keys == [""]
    assert init_parameter_keys == [""]


def test_run_without_key_still_uses_the_server_key(
    legacy_client, init_parameter_keys, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")

    response = legacy_client(FakeGateway()).post(
        "/workflows/run", json={"specification": PASSTHROUGH_WF, "inputs": {"x": 1}}
    )

    assert response.status_code == 200, response.text
    assert init_parameter_keys == ["env-key"]


def test_validate_with_empty_query_key_ignores_the_header_key(
    legacy_client, init_parameter_keys
):
    response = legacy_client(FakeGateway()).post(
        "/workflows/validate?api_key=", json=PASSTHROUGH_WF, headers=HEADER
    )

    assert response.status_code == 200, response.text
    assert init_parameter_keys == [""]


def test_validate_without_query_key_still_uses_the_header_key(
    legacy_client, init_parameter_keys
):
    response = legacy_client(FakeGateway()).post(
        "/workflows/validate", json=PASSTHROUGH_WF, headers=HEADER
    )

    assert response.status_code == 200, response.text
    assert init_parameter_keys == ["header-key"]


@pytest.fixture
def blocks_description_keys(monkeypatch):
    keys = []
    original = workflows_router.describe_workflows_blocks

    def _capture(**kwargs):
        keys.append(kwargs["api_key"])
        return original(**kwargs)

    monkeypatch.setattr(workflows_router, "describe_workflows_blocks", _capture)

    return keys


def test_blocks_describe_with_empty_query_key_ignores_body_and_header_keys(
    legacy_client, blocks_description_keys
):
    response = legacy_client(FakeGateway()).post(
        "/workflows/blocks/describe?api_key=",
        json={"api_key": "body-key"},
        headers=HEADER,
    )

    assert response.status_code == 200, response.text
    assert blocks_description_keys == [""]


def test_blocks_describe_with_empty_body_key_uses_it(
    legacy_client, blocks_description_keys, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")

    response = legacy_client(FakeGateway()).post(
        "/workflows/blocks/describe", json={"api_key": ""}
    )

    assert response.status_code == 200, response.text
    assert blocks_description_keys == [""]


def test_blocks_describe_without_query_key_still_uses_the_header_key(
    legacy_client, blocks_description_keys
):
    response = legacy_client(FakeGateway()).post(
        "/workflows/blocks/describe", json={"api_key": "body-key"}, headers=HEADER
    )

    assert response.status_code == 200, response.text
    assert blocks_description_keys == ["header-key"]
