"""HTTP V2 selection, isolation and discovery without network or weights."""

import pytest

from inference_server import configuration
from inference_server.workflows import host
from tests.unit_tests.legacy.conftest import FakeGateway

GRAPH = {
    "version": "2.0",
    "inputs": [{"type": "WorkflowBatchInput", "name": "values", "kind": ["float"]}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "value", "selector": "$inputs.values"}],
}


@pytest.fixture
def client(legacy_client, monkeypatch):
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2", True)
    return legacy_client(FakeGateway())


@pytest.mark.parametrize(
    "route",
    [
        "/workflows/run",
        "/infer/workflows",
        "/space/workflows/example",
        "/infer/workflows/space/example",
    ],
)
def test_inline_and_saved_v2(client, monkeypatch, route):
    seen = []

    def fetch(**kwargs):
        seen.append(kwargs)
        return GRAPH

    monkeypatch.setattr(host, "get_workflow_specification", fetch)
    body = {"inputs": {"values": [1.25, 2.5]}, "api_key": "test-key"}
    if route.endswith("example"):
        body.update(workflow_version_id="v7", use_cache=False)
    else:
        body.update(specification=GRAPH)
    response = client.post(route, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [{"value": 1.25}, {"value": 2.5}]
    if route.endswith("example"):
        assert seen == [
            dict(
                api_key="test-key",
                workspace_id="space",
                workflow_id="example",
                use_cache=False,
                workflow_version_id="v7",
            )
        ]
    else:
        assert not seen


def test_v2_disabled(legacy_client, monkeypatch):
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2", False)
    client = legacy_client(FakeGateway())
    assert (
        "2.0"
        not in client.get("/workflows/execution_engine/versions").json()["versions"]
    )
    assert (
        client.post(
            "/workflows/run", json={"inputs": {"values": [1.0]}, "specification": GRAPH}
        ).status_code
        >= 400
    )


def test_v2_discovery(client):
    payload = dict(api_key="test-key", specification=GRAPH)
    assert (
        "2.0" in client.get("/workflows/execution_engine/versions").json()["versions"]
    )
    assert client.post("/workflows/validate", json=GRAPH).json() == {"status": "ok"}
    interface = client.post("/workflows/describe_interface", json=payload)
    assert interface.json()["outputs"] == {"value": ["float"]}
    report = client.post("/workflows/describe_workload", json=payload)
    assert report.json()["type"] == "workflow_introspection_v2"


@pytest.mark.parametrize(
    "change",
    [
        dict(dynamic_blocks_definitions=[{"code": "forbidden"}]),
        dict(steps=[{"type": "roboflow_core/webhook_sink@v1", "name": "send"}]),
        dict(
            steps=[
                {
                    "type": "roboflow_core/roboflow_object_detection_model@v3",
                    "model_package_id": "explicit",
                }
            ]
        ),
    ],
)
def test_invalid_v2_never_falls_back_to_v1(client, change):
    graph = {**GRAPH, **change}
    assert client.post("/workflows/validate", json=graph).status_code == 422
    assert (
        client.post(
            "/workflows/run", json=dict(specification=graph, inputs={})
        ).status_code
        == 422
    )
