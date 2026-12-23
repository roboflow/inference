"""HTTP V2 selection, isolation and discovery without network or weights."""

from dataclasses import replace

import pytest
from fastapi import HTTPException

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
    response = client.post(
        "/workflows/run", json={"inputs": {"values": [1.0]}, "specification": GRAPH}
    )
    assert response.status_code == 400, response.text
    assert response.json()["error_type"] == "NotSupportedExecutionEngineError"


def test_v2_patch_version_and_requested_outputs(client):
    graph = dict(
        GRAPH,
        version="2.0.0",
        outputs=[*GRAPH["outputs"], dict(GRAPH["outputs"][0], name="omit")],
    )
    assert client.post("/workflows/validate", json=graph).status_code == 200
    response = client.post(
        "/workflows/run",
        json=dict(
            specification=graph, inputs={"values": [1.0]}, excluded_fields=["omit"]
        ),
    )
    assert response.json()["outputs"] == [{"value": 1.0}]


def test_v1_compatible_discovery(client, monkeypatch):
    path = "/workflows/definition/schema"
    assert (
        client.get(path, params={"execution_engine_version": "1.0.0"}).status_code
        == 200
    )
    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2", False)
    assert (
        client.get(path, params={"execution_engine_version": "other"}).status_code
        == 200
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
    "change, status",
    [
        (dict(dynamic_blocks_definitions=[{"code": "forbidden"}]), 422),
        (
            dict(
                steps=[
                    {
                        "type": "roboflow_core/webhook_sink@v1",
                        "name": "send",
                        "url": "https://example.com/hook",
                        "method": "POST",
                    }
                ]
            ),
            400,
        ),
        (
            dict(
                steps=[
                    {
                        "type": "roboflow_core/roboflow_object_detection_model@v3",
                        "model_package_id": "explicit",
                    }
                ]
            ),
            422,
        ),
    ],
)
def test_invalid_v2_never_falls_back_to_v1(client, change, status):
    graph = {**GRAPH, **change}
    assert client.post("/workflows/validate", json=graph).status_code == status
    assert (
        client.post(
            "/workflows/run", json=dict(specification=graph, inputs={})
        ).status_code
        == status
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
    for unavailable in (
        "webhook_sink@v1",
        "open_ai@v7",
        "sam3_video@v1",
        "roboflow_dataset_upload@v2",
        "environment_secrets_store@v1",
    ):
        assert f"roboflow_core/{unavailable}" not in blocks

    assert "roboflow_core/roboflow_object_detection_model@v3" in blocks
    invert = "roboflow_core/invert@v1"
    assert "image" in blocks[invert]["params_schema"]["properties"]
    assert invert in catalogue["connections"]
    assert catalogue["kinds"]
    assert not catalogue["sources"]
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
        client.get(path, params={"execution_engine_version": "2.0"}).status_code == 200
    )


def test_v2_unsupported_sink_rejected_even_when_disabled(client):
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
    assert response.status_code == 400
    assert client.post("/workflows/validate", json=definition).status_code == 400


def _configure(monkeypatch, **settings):
    original = host.SERVER_WORKFLOWS_CONFIGURATION
    monkeypatch.setattr(
        host,
        "SERVER_WORKFLOWS_CONFIGURATION",
        replace(original, engine=replace(original.engine, **settings)),
    )


def test_v2_catalogue_honours_v1_policy_and_v2_names(monkeypatch):
    from inference_server.workflows import v2

    _configure(
        monkeypatch,
        disabled_block_types=("model",),
        disabled_block_patterns=(
            "inference.core.workflows.core_steps.transformations.dynamic_crop",
            "INVERTBLOCK",
        ),
    )
    disabled = {
        "roboflow_core/roboflow_object_detection_model@v3",
        "roboflow_core/dynamic_crop@v1",
        "roboflow_core/invert@v1",
    }
    for video in (False, True):
        catalogue = v2._catalogue(video)
        assert disabled.isdisjoint(catalogue.block_types)
        assert "roboflow_core/resize@v1" in catalogue.block_types

    with pytest.raises(HTTPException) as error:
        v2.dynamic_outputs({"type": "roboflow_core/invert@v1", "image": "$inputs.x"})
    assert error.value.status_code == 422


@pytest.mark.parametrize(
    "setting", ["max_inner_workflow_count", "max_inner_workflow_depth"]
)
def test_v2_nested_limit(monkeypatch, setting):
    from inference_server.workflows import v2

    graph = {
        "version": "2.0",
        "steps": [
            {
                "type": "inner_workflow",
                "name": "nested",
                "workflow_definition": {
                    "version": "2.0",
                    "steps": [{"type": "roboflow_core/current_time@v1", "name": "now"}],
                },
            }
        ],
    }
    v2.prepare(graph)
    _configure(monkeypatch, **{setting: 0})
    with pytest.raises(HTTPException) as error:
        v2.prepare(graph)
    assert error.value.status_code == 422


def test_v2_disabled_inner_workflow_also_applies_in_handlers(monkeypatch):
    from inference_server.workflows import v2
    from inference_server.workflows.schema import definition_schema

    _configure(monkeypatch, disabled_block_types=("flow_control",))
    catalogue = v2.catalogue_description(video=False)
    assert not catalogue["deployment"]["nested_workflows"]
    assert "Nested" not in definition_schema(catalogue)["$defs"]

    handler = {
        "name": "handler",
        "on": "$signals.tick",
        "workflow": {
            "steps": [
                {
                    "type": "inner_workflow",
                    "name": "nested",
                    "workflow_definition": {
                        "version": "2.0",
                        "steps": [
                            {"type": "roboflow_core/current_time@v1", "name": "now"}
                        ],
                    },
                }
            ]
        },
    }
    definition = {
        "version": "2.0",
        "signals": [{"name": "tick"}],
        "handlers": [handler],
    }
    with pytest.raises(HTTPException) as error:
        v2.prepare(definition)
    assert error.value.detail == "Inner workflows are disabled."


def test_v2_denied_step_fails_validation_and_run(client, monkeypatch):
    _configure(monkeypatch, disabled_block_patterns=("invert",))
    graph = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/invert@v1",
                "name": "invert",
                "image": "$inputs.image",
            }
        ],
    }
    assert client.post("/workflows/validate", json=graph).status_code == 400
    response = client.post(
        "/workflows/run", json={"specification": graph, "inputs": {}}
    )
    assert response.status_code == 400
    assert response.json()["detail"]["error"] == "UnknownBlockError"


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
    path = "/workflows/blocks/dynamic_outputs"
    manifest = {
        "type": "roboflow_core/roboflow_object_detection_model@v3",
        "name": "model",
        "image": "$inputs.image",
        "model_id": "project/1",
    }
    legacy = client.post(path, json=manifest)
    assert legacy.status_code == 200, legacy.text
    ignored = client.post(
        path, params={"execution_engine_version": "2.0"}, json=manifest
    )
    assert ignored.status_code == legacy.status_code
    assert ignored.json() == legacy.json()


def _http_image_graph(*, input_type="WorkflowImage", steps=()):
    declaration = {"name": "frame", "type": input_type}
    if input_type == "WorkflowBatchInput":
        declaration["kind"] = ["image"]

    return {
        "version": "2.0",
        "inputs": [declaration],
        "steps": [
            {
                "type": "roboflow_core/invert@v1",
                "name": name,
                "image": "$inputs.frame",
            }
            for name in steps
        ],
        "outputs": [
            {"name": name, "selector": f"$steps.{name}.image"} for name in steps
        ]
        or [{"name": "original", "selector": "$inputs.frame"}],
    }


def _url_image():
    return {"type": "url", "value": "https://example.test/one.jpg"}


@pytest.fixture
def guarded_urls(monkeypatch):
    import numpy as np

    seen = []

    def fetch(url):
        seen.append(url)
        return np.zeros((8, 8, 3), dtype=np.uint8)

    monkeypatch.setattr(host.GUARDED_IMAGE_CODEC, "fetch_url", fetch)
    return seen


@pytest.mark.parametrize(
    "input_type", ["WorkflowImage", "InferenceImage", "WorkflowBatchInput"]
)
def test_http_images_retain_metadata_and_identity(client, guarded_urls, input_type):
    crop = {
        **_url_image(),
        "parent_id": "crop",
        "root_parent_id": "source",
        "root_parent_origin": {"offset_x": 2, "offset_y": 4, "width": 20, "height": 20},
        "video_metadata": {
            "video_identifier": "camera/test",
            "frame_number": 23,
            "frame_timestamp": "2026-01-01T04:05:06",
            "fps": 12,
        },
    }
    response = client.post(
        "/workflows/run",
        json={
            "specification": _http_image_graph(input_type=input_type),
            "inputs": {"frame": [crop, _url_image(), _url_image()]},
        },
    )
    assert response.status_code == 200, response.text
    first, second, third = [row["original"] for row in response.json()["outputs"]]
    assert guarded_urls == [_url_image()["value"]] * 3
    assert first["root_parent_origin"] == crop["root_parent_origin"]
    assert first["video_metadata"]["video_identifier"] == "camera/test"
    assert first["video_metadata"]["frame_number"] == 23
    assert first["video_metadata"]["fps"] == 12
    assert second["video_metadata"]["frame_number"] == 0
    assert second["video_metadata"]["fps"] == 30
    assert (
        second["video_metadata"]["video_identifier"]
        != third["video_metadata"]["video_identifier"]
    )


def test_http_stills_are_isolated_without_consuming_camera_slots(client, guarded_urls):
    graph = _http_image_graph()
    graph["steps"] = [
        {
            "type": "roboflow_core/image_stack@v1",
            "name": "stack",
            "image": "$inputs.frame",
            "max_sources": 1,
        }
    ]
    graph["outputs"] = [{"name": "count", "selector": "$steps.stack.frames_count"}]
    still = {**_url_image(), "parent_id": "shared"}
    camera = {
        **_url_image(),
        "video_metadata": {
            "video_identifier": "shared",
            "frame_number": 0,
            "frame_timestamp": "2026-01-01T04:05:06",
            "fps": 30,
        },
    }
    # Exercise both unique generated identifiers and collisions with the camera.
    frames = [_url_image()] * 150 + [camera] + [still] * 150 + [camera]
    response = client.post(
        "/workflows/run", json={"specification": graph, "inputs": {"frame": frames}}
    )

    assert response.status_code == 200, response.text
    assert [row["count"] for row in response.json()["outputs"]] == [1] * 301 + [2]


def test_http_parallel_steps_use_configured_budget(client, guarded_urls, monkeypatch):
    from threading import Barrier

    from roboflow_workflows.v2.blocks import InvertBlock

    monkeypatch.setattr(configuration, "WORKFLOWS_MAX_CONCURRENT_STEPS", 2)
    barrier = Barrier(2, timeout=5)
    original_run = InvertBlock.run

    def wait_for_peer(self, *, image):
        barrier.wait()
        return original_run(self, image=image)

    monkeypatch.setattr(InvertBlock, "run", wait_for_peer)
    response = client.post(
        "/workflows/run",
        json={
            "specification": _http_image_graph(steps=("a", "b")),
            "inputs": {"frame": _url_image()},
        },
    )
    assert response.status_code == 200, response.text
    row = response.json()["outputs"][0]
    assert row["a"]["value"] == row["b"]["value"]


@pytest.mark.parametrize("deprecated", [False, True])
def test_http_step_error_categories(
    client, guarded_urls, monkeypatch, caplog, deprecated
):
    from roboflow_workflows.prototypes.platform_errors import FeatureDeprecatedError
    from roboflow_workflows.v2.blocks import InvertBlock

    def fail(self, *, image):
        if deprecated:
            raise FeatureDeprecatedError("old", replacement="new")
        raise RuntimeError("never-echo-a-secret")

    monkeypatch.setattr(InvertBlock, "run", fail)
    response = client.post(
        "/workflows/run",
        json={
            "specification": _http_image_graph(steps=("a",)),
            "inputs": {"frame": _url_image()},
        },
    )
    if deprecated:
        assert response.status_code == 410, response.text
        assert "new" in response.text
    else:
        assert response.status_code == 500, response.text
        assert response.json()["detail"]["step_path"] == ["a"]
        assert "RuntimeError" in caplog.text
        assert "never-echo-a-secret" not in response.text + caplog.text


def test_v2_input_and_compile_errors_are_actionable(client):
    graph = _http_image_graph(steps=("broken",))
    graph["steps"][0]["image"] = "$inputs.typo"
    response = client.post("/workflows/validate", json=graph)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["step_path"] == ["broken"]
    assert "selector" in detail["message"].lower()
    response = client.post(
        "/workflows/run",
        json={"specification": GRAPH, "inputs": {}},
    )
    assert response.status_code == 400
    assert "inputs" in response.json()["detail"]["message"]


@pytest.mark.parametrize("field", ["operators", "state_machines"])
def test_http_rejects_graphs_needing_history(client, field):
    graph = {**GRAPH, field: [{"name": "history"}]}
    response = client.post("/workflows/validate", json=graph)
    assert response.status_code == 422
    assert "active video" in response.text


@pytest.mark.parametrize("port", ["*", "segmentation", "predictions"])
def test_instance_segmentation_outputs_validated_before_model_load(client, port):
    graph = _http_image_graph()
    graph["steps"] = [
        {
            "type": "roboflow_core/roboflow_instance_segmentation_model@v4",
            "image": "$inputs.frame",
            "name": "segment",
            "model_id": "test/1",
        }
    ]
    graph["outputs"] = [{"name": "out", "selector": f"$steps.segment.{port}"}]
    response = client.post("/workflows/validate", json=graph)
    assert response.status_code == (
        200 if port == "predictions" else 422
    ), response.text


def test_http_native_image_provenance_after_decoding(guarded_urls):
    from inference_server.workflows import v2

    source = v2._image(_url_image(), name="original")
    crop = source.crop((1, 2, 6, 8))
    serialized = {
        **_url_image(),
        "image_id": crop.image_id,
        "parent": crop.parent.to_dict(),
        "root": crop.root.to_dict(),
    }
    restored = v2._image(serialized, name="request")
    assert restored.image_id == crop.image_id
    assert restored.root == crop.root
    assert restored.parent == crop.parent


def _saved_child_graph():
    return {
        **GRAPH,
        "steps": [
            {
                "type": "inner_workflow",
                "name": name,
                "workflow_workspace_id": "workspace",
                "workflow_id": "example",
                "workflow_version_id": "pinned",
                "parameter_bindings": {"values": "$inputs.values"},
            }
            for name in ("left", "right")
        ],
        "outputs": [
            {"type": "JsonField", "name": "echo", "selector": "$steps.left.value"}
        ],
    }


@pytest.mark.parametrize("route", ["run", "validate", "describe_interface"])
def test_saved_children_use_request_key_once_per_compile(client, monkeypatch, route):
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs)
        return {
            **GRAPH,
            "steps": [{"type": "roboflow_core/current_time@v1", "name": "now"}],
        }

    monkeypatch.setattr(host, "get_workflow_specification", fetch)
    definition = _saved_child_graph()
    body = definition if route == "validate" else {"specification": definition}
    if route == "run":
        body["inputs"] = {"values": [1.5]}
    response = client.post(
        f"/workflows/{route}", json=body, headers={"Authorization": "Bearer test-key"}
    )

    assert response.status_code == 200, response.text
    if route == "run":
        assert response.json()["outputs"] == [{"echo": 1.5}]
    assert calls == [
        dict(
            api_key="test-key",
            workspace_id="workspace",
            workflow_id="example",
            workflow_version_id="pinned",
        )
    ]


def test_saved_child_without_key_or_with_disallowed_graph_is_rejected(
    client, monkeypatch
):
    fetched = []

    def fetch(**kwargs):
        fetched.append(kwargs)
        return {**GRAPH, "recording": {}}

    monkeypatch.setattr(host, "get_workflow_specification", fetch)
    graph = _saved_child_graph()
    assert client.post("/workflows/validate", json=graph).status_code == 400
    assert not fetched
    response = client.post(
        "/workflows/validate", json=graph, params={"api_key": "test-key"}
    )
    assert response.status_code == 400
    assert len(fetched) == 1


@pytest.mark.parametrize("nested", [False, True])
def test_dynamic_definition_rejected_before_compilation(client, nested):
    code = {
        "type": "DynamicBlockDefinition",
        "manifest": {
            "type": "ManifestDescription",
            "block_type": "Echo",
            "inputs": {},
            "outputs": {"out": {"type": "DynamicOutputDefinition", "kind": []}},
        },
        "code": {
            "type": "PythonCode",
            "run_function_code": "def run(self):\n    return {'out': 1}",
        },
    }
    graph = {
        "version": "2.0",
        "dynamic_blocks_definitions": [code],
        "steps": [{"type": "Echo", "name": "echo"}],
    }
    if nested:
        graph = {
            "version": "2.0",
            "steps": [
                {
                    "type": "inner_workflow",
                    "name": "child",
                    "workflow_definition": graph,
                }
            ],
        }
    response = client.post("/workflows/validate", json=graph)
    assert response.status_code == 422
    assert response.json()["detail"] == "Dynamic code and recording are unavailable."


def test_output_serialization_failure_reaches_usage_observer(client, monkeypatch):
    from inference_server.workflows import v2

    failures = []

    def observe(*, run, **kwargs):
        try:
            return run()
        except HTTPException as error:
            failures.append(error.status_code)
            raise

    def reject(*args, **kwargs):
        raise HTTPException(422, "Unsupported output")

    monkeypatch.setattr(v2.request_observer(), "observe_workflow_run", observe)
    monkeypatch.setattr(v2, "serialize_row", reject)
    response = client.post(
        "/workflows/run", json={"inputs": {"values": [1.0]}, "specification": GRAPH}
    )
    assert response.status_code == 422
    assert failures == [422]


@pytest.mark.parametrize("kind", ["roboflow_api_key", "ROBOFLOW_MANAGED_KEY"])
def test_v2_prevents_credential_outputs(client, kind):
    graph = dict(GRAPH, inputs=[dict(GRAPH["inputs"][0], kind=[kind])])
    response = client.post(
        "/workflows/run",
        json={"inputs": {"values": ["rf_key:account"]}, "specification": graph},
    )
    assert response.status_code == 422, response.text
    assert "Output cannot be serialized" in response.text
    assert "rf_key:account" not in response.text
