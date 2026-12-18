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


def test_v2_definition_catalogue(client, monkeypatch):
    from inference_server.workflows import v2

    monkeypatch.setattr(configuration, "ENABLE_STREAM_API", False)
    path = "/workflows/definition/schema?execution_engine_version=2.0"
    response = client.get(path, headers={"Accept-Encoding": "identity"})
    assert response.status_code == 200
    assert "content-encoding" not in response.headers
    schema = response.json()["schema"]
    assert schema["properties"]["version"] == {"const": "2.0"}
    assert schema["properties"]["sources"]["items"] is False
    catalogue = client.post(
        "/workflows/blocks/describe", json={"execution_engine_version": "2.0.0"}
    ).json()
    assert catalogue["catalogue_version"] == "1.0"
    assert catalogue["engine_version"].startswith("2.")
    blocks = {block["type"]: block for block in catalogue["blocks"]}
    assert set(blocks) == set(v2._catalogue(video=False).block_types)
    assert "roboflow_core/webhook_sink@v1" in blocks
    invert = "roboflow_core/invert@v1"
    assert "image" in blocks[invert]["params_schema"]["properties"]
    assert invert in catalogue["connections"]
    assert catalogue["kinds"]
    assert not catalogue["sources"]
    assert blocks["roboflow_core/webhook_sink@v1"]["implementations"][0][
        "missing_required_resources"
    ] == ["webhook_client"]
    assert blocks[invert]["resources_satisfied"]
    compressed = client.get(path, headers={"Accept-Encoding": "gzip"})
    assert compressed.headers["content-encoding"] == "gzip"
    assert compressed.json() == response.json()


def test_v2_schema_versions(client, monkeypatch):
    from inference_server.workflows import router

    monkeypatch.setattr(router, "get_workflow_schema", lambda: {"legacy": True})
    path = "/workflows/definition/schema"
    for version in [None, "1.0", *router.get_available_versions()]:
        params = {"execution_engine_version": version} if version else {}
        assert client.get(path, params=params).json() == {"schema": {"legacy": True}}

    assert (
        client.get(path, params={"execution_engine_version": "3.0"}).status_code == 422
    )
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2", False)
    assert (
        client.get(path, params={"execution_engine_version": "2.0"}).status_code == 422
    )


def test_v2_disabled_sink(client):
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowParameter", "name": "text"}],
        "steps": [
            {
                "name": "save",
                "type": "roboflow_core/local_file_sink@v1",
                "content": "$inputs.text",
                "output_mode": "separate_files",
                "target_directory": "unused",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "message", "selector": "$steps.save.message"}
        ],
    }
    response = client.post(
        "/workflows/run",
        json={
            "specification": definition,
            "inputs": {"text": "test"},
            "disable_sinks": True,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["outputs"] == [
        {"message": "Sink was disabled by workflow execution policy"}
    ]


def test_v2_schema_validation(client):
    from jsonschema import Draft202012Validator

    schema = client.get(
        "/workflows/definition/schema?execution_engine_version=2.0"
    ).json()["schema"]
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    validator.validate(GRAPH)
    validator.validate(
        {
            "version": "2.0",
            "steps": [
                {
                    "type": "inner_workflow",
                    "name": "nested",
                    "workflow_definition": {
                        "version": "2.0",
                        "inputs": [{"type": "WorkflowImage", "name": "image"}],
                        "steps": [
                            {
                                "type": "roboflow_core/invert@v1",
                                "name": "invert",
                                "image": "$inputs.image",
                            }
                        ],
                    },
                }
            ],
        }
    )
    for invalid in [
        {"version": "1.0"},
        {"version": "2.0", "bad": True},
        {
            "version": "2.0",
            "inputs": [{"type": "WorkflowImage", "name": "x", "axes": []}],
        },
        {"version": "2.0", "steps": [{"name": "x", "type": "roboflow_core/invert@v1"}]},
        {"version": "2.0", "steps": [{"name": "x", "type": "unknown"}]},
        {
            "version": "2.0",
            "outputs": [
                *GRAPH["outputs"],
                {
                    "type": "OutputGroup",
                    "name": "frames",
                    "anchor": "$sources.camera.image",
                    "outputs": [],
                },
            ],
        },
    ]:
        assert not validator.is_valid(invalid)


def test_discovery_video_gate(client, monkeypatch):
    graph = {
        "version": "2.0",
        "sources": [{"name": "camera", "type": "video/stream@v1"}],
        "outputs": [
            {
                "name": "frames",
                "type": "OutputGroup",
                "anchor": "$sources.camera.image",
                "outputs": [{"name": "frame", "selector": "$sources.camera.image"}],
            }
        ],
    }
    monkeypatch.setattr(configuration, "ENABLE_STREAM_API", True)
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2_VIDEO", False)
    assert client.post("/workflows/validate", json=graph).status_code == 422
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2_VIDEO", True)
    assert client.post("/workflows/validate", json=graph).status_code == 200
    response = client.post(
        "/workflows/describe_interface",
        json={"api_key": "test", "specification": graph},
    )
    assert response.json()["output_groups"] == {"frames": {"frame": ["image"]}}


def test_disabled_v2_discovery(client, monkeypatch):
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2", False)
    assert (
        client.post(
            "/workflows/blocks/describe", json={"execution_engine_version": "2.0"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/workflows/blocks/dynamic_outputs?execution_engine_version=2.0", json={}
        ).status_code
        == 422
    )
