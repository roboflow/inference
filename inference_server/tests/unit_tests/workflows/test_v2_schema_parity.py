"""Check common definition shapes against both the server and the engine."""

import pytest
from fastapi import HTTPException
from jsonschema import Draft202012Validator
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.engine._selectors import (
    DATA_SELECTOR_PATTERN,
    SELECTOR_SEGMENT,
)
from roboflow_workflows.v2.engine.compilation import compile_workflow
from roboflow_workflows.v2.engine.compilation.definition import parse_workflow
from roboflow_workflows.v2.engine.errors import WorkflowCompileError

from inference_server.workflows import v2
from inference_server.workflows.schema import definition_schema


@pytest.mark.parametrize(
    "input_fields, coordinates, valid",
    [
        (
            {"type": "WorkflowImage", "kind": ["image"], "dimensionality": 1},
            "own",
            True,
        ),
        ({"type": "WorkflowImage", "kind": "float"}, "parent", False),
        ({"type": "WorkflowVideoMetadata"}, "parent", False),
        ({"type": "WorkflowParameter", "dimensionality": 0}, "root", True),
        ({"type": "WorkflowParameter"}, "bogus", False),
        ({"type": "WorkflowBatchInput", "dimensionality": 9}, "own", False),
    ],
)
def test_schema_and_parser_agree_on_inputs_and_output_options(
    input_fields, coordinates, valid
):
    schema = definition_schema(
        {
            "selector_grammar": {
                "name_segment": SELECTOR_SEGMENT,
                "data_selector": DATA_SELECTOR_PATTERN,
            },
            "blocks": [],
            "sources": [],
            "operators": [],
        }
    )
    graph = {
        "version": "2.0",
        "inputs": [{"name": "x", **input_fields}],
        "outputs": [
            {"name": "y", "selector": "$inputs.x", "coordinates_system": coordinates}
        ],
    }
    assert Draft202012Validator(schema).is_valid(graph) is valid
    if valid:
        parse_workflow(graph)
    else:
        with pytest.raises(WorkflowCompileError):
            parse_workflow(graph)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("blocked", ["dynamic", "package"])
def test_gateway_policy_blocks_otherwise_compilable_workflows(nested, blocked):
    graph = {"version": "2.0"}
    if blocked == "dynamic":
        graph["dynamic_blocks_definitions"] = [
            {
                "type": "DynamicBlockDefinition",
                "manifest": {
                    "type": "ManifestDescription",
                    "block_type": "Probe",
                    "inputs": {},
                    "outputs": {"out": {"type": "DynamicOutputDefinition", "kind": []}},
                },
                "code": {
                    "type": "PythonCode",
                    "run_function_code": "def run(self):\n    return {'out': 1}",
                },
            }
        ]
        graph["steps"] = [{"type": "Probe", "name": "probe"}]
        message = "Dynamic code and recording are unavailable"
    else:
        graph["inputs"] = [{"type": "WorkflowImage", "name": "frame"}]
        graph["steps"] = [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v3",
                "name": "detect",
                "image": "$inputs.frame",
                "model_id": "example/1",
                "model_package_id": "explicit",
            }
        ]
        message = "Explicit model packages are unavailable"
    if nested:
        graph = {
            "version": "2.0",
            "inputs": graph.get("inputs", []),
            "steps": [
                {
                    "type": "inner_workflow",
                    "name": "child",
                    "workflow_definition": graph,
                    "parameter_bindings": (
                        {"frame": "$inputs.frame"} if blocked == "package" else {}
                    ),
                }
            ],
        }

    compile_workflow(graph, catalogue=create_catalogue())
    with pytest.raises(HTTPException) as error:
        v2.prepare(graph)
    assert error.value.status_code == 422
    assert message in error.value.detail


def test_schema_matches_public_parser_fields():
    from roboflow_workflows.v2.engine.compilation.definition import DECLARATION_KEYS

    schema = definition_schema(v2.catalogue_description(video=False))
    root = schema["properties"]
    defs = schema["$defs"]
    inputs = defs["Input"]["oneOf"]
    controls = root["controls"]["additionalProperties"]["oneOf"]
    handler = root["handlers"]["items"]
    synchronous, asynchronous = handler["properties"]["execution"]["oneOf"]
    assert synchronous["properties"]["input_ownership"]["default"] == "borrowed"
    assert asynchronous["properties"]["input_ownership"]["default"] == "shared"
    shapes = {
        "definition": schema,
        "explicit_input": inputs[0],
        "axis": inputs[0]["properties"]["axes"]["items"],
        "nested_step": defs["Nested"],
        "output": defs["JsonField"],
        "output_group": defs["OutputGroup"],
        "state": root["state"],
        "handler": handler,
        "signal": root["signals"]["items"],
        "execution": asynchronous,
        "queue": asynchronous["properties"]["queue"],
        "execution_settings": root["execution"],
        "enable_control": controls[0],
        "input_control": controls[1],
    }
    active = definition_schema(v2.catalogue_description(video=True))
    shapes["machine"] = active["properties"]["state_machines"]["items"]
    shapes["transition"] = shapes["machine"]["properties"]["transitions"]["items"]
    shapes["emit"] = shapes["transition"]["properties"]["emit"]
    keys = {name: set(shape["properties"]) for name, shape in shapes.items()}
    keys["typed_input"] = set().union(*(entry["properties"] for entry in inputs[1:]))
    keys["definition"].update({"recording", "retrospective"})
    assert keys == DECLARATION_KEYS


@pytest.mark.parametrize(
    "reference, valid",
    [
        ({"workflow_workspace_id": "site", "workflow_id": "child"}, True),
        ({"workflow_workspace_id": "site"}, False),
        ({"workflow_id": "child"}, False),
        (
            {
                "workflow_id": "child",
                "workflow_workspace_id": "site",
                "workflow_definition": {
                    "version": "2.0",
                    "steps": [
                        {
                            "type": "roboflow_core/invert@v1",
                            "name": "invert",
                            "image": "$inputs.image",
                        }
                    ],
                },
            },
            False,
        ),
    ],
)
def test_saved_nested_step_schema_matches_parser(reference, valid):
    graph = {
        "version": "2.0",
        "steps": [{"name": "child", "type": "inner_workflow", **reference}],
    }
    schema = definition_schema(v2.catalogue_description(video=False))
    assert Draft202012Validator(schema).is_valid(graph) is valid
    if valid:
        parse_workflow(graph)
    else:
        with pytest.raises(WorkflowCompileError):
            parse_workflow(graph)


def test_http_missing_and_unknown_names_use_only_trusted_declarations(
    legacy_client, monkeypatch
):
    from inference_server import configuration
    from tests.unit_tests.legacy.conftest import FakeGateway

    monkeypatch.setattr(configuration, "ENABLE_WORKFLOWS_V2", True)
    client = legacy_client(FakeGateway())
    graph = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowBatchInput", "name": "values", "kind": ["float"]}],
        "outputs": [{"name": "value", "selector": "$inputs.values"}],
    }
    response = client.post(
        "/workflows/run",
        json={"specification": graph, "inputs": {"SECRET-KEY": "SECRET-VALUE"}},
    )
    assert response.status_code == 400
    message = response.json()["detail"]["message"]
    assert "Missing required inputs: values" in message
    assert "1 undeclared input" in message
    assert "SECRET" not in response.text


def test_recovery_settings_are_discoverable_and_step_settings_inherit():
    from roboflow_workflows.v2.engine.introspection import describe_workflow

    catalogue = v2.catalogue_description(video=False)
    policies = catalogue["execution_policies"]
    assert policies["workflow"]["on_error"]["default"] == "fail"
    assert policies["workflow"]["recovery_mode"]["default"] == "best_effort"
    assert policies["step"]["on_error"]["inherits"] == "workflow"
    assert policies["handler"]["on_error"]["when_omitted"]["sync"] == "propagate"
    assert policies["handler"]["input_ownership"] == {
        "enum": ["borrowed", "shared", "private"],
        "when_omitted": {"sync": "borrowed", "async": "shared"},
    }
    assert catalogue["system_events"]["handler_failed"]["fields"]["handler"] == ["string"]
    block = next(b for b in catalogue["blocks"] if b["type"] == "roboflow_core/invert@v1")
    assert "run" in block["implementations"][0]["recovery"]
    schema = definition_schema(catalogue)
    validator = Draft202012Validator(schema)
    graph = {
        "version": "2.0",
        "execution": {"on_error": "continue"},
        "inputs": [{"type": "WorkflowImage", "name": "frame"}],
        "steps": [
            {
                "name": "invert",
                "type": block["type"],
                "image": "$inputs.frame",
                "execution": {"recovery_mode": "best_effort"},
            }
        ],
        "outputs": [{"name": "out", "selector": "$steps.invert.image"}],
    }
    validator.validate(graph)
    plan = compile_workflow(graph, catalogue=create_catalogue())
    step = describe_workflow(plan)["steps"][0]
    assert step["recovery"]["mode"] == "best_effort"
    assert step["recovery"]["on_error"] == "continue"
    graph["steps"][0]["execution"] = {"on_error": "unknown"}
    assert not validator.is_valid(graph)
    with pytest.raises(WorkflowCompileError, match="on_error"):
        compile_workflow(graph, catalogue=create_catalogue())


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "field, value, allowed",
    [
        ("on_error", "continue", True),
        ("on_error", "fail", True),
        ("on_error", "retry", False),
        ("on_error", None, False),
        ("input_ownership", "borrowed", True),
        ("input_ownership", "shared", True),
        ("input_ownership", "private", True),
        ("input_ownership", "copy", False),
        ("input_ownership", None, False),
    ],
)
def test_handler_policy_schema_matches_parser(mode, field, value, allowed):
    schema = definition_schema(v2.catalogue_description(video=True))
    workflow = {
        "version": "2.0",
        "handlers": [
            {
                "name": "monitor",
                "on": "$system.events.handler_failed",
                "execution": {"mode": mode, field: value},
                "workflow": {
                    "inputs": [{"name": "frame", "type": "WorkflowImage"}],
                    "steps": [
                        {
                            "type": "roboflow_core/invert@v1",
                            "name": "invert",
                            "image": "$inputs.frame",
                        }
                    ],
                },
            }
        ],
    }
    assert Draft202012Validator(schema).is_valid(workflow) is allowed
    if allowed:
        parse_workflow(workflow)
    else:
        with pytest.raises(WorkflowCompileError, match=f"execution.{field}"):
            parse_workflow(workflow)


@pytest.mark.parametrize(
    "policy, valid",
    [
        ("fail", True),
        ("reinitialize", True),
        ({"action": "recover", "state": "safe"}, True),
        ({"action": "recover"}, False),
        ({"action": "recover", "state": "safe", "extra": True}, False),
        ("recover", False),
        (None, False),
    ],
)
def test_machine_state_loss_schema_matches_parser(policy, valid):
    schema = definition_schema(v2.catalogue_description(video=True))
    workflow = {
        "version": "2.0",
        "state_machines": [
            {
                "name": "gate",
                "scope": "global",
                "initial_state": "idle",
                "states": ["idle", "safe"],
                "transitions": [],
                "on_state_loss": policy,
            }
        ],
    }
    assert Draft202012Validator(schema).is_valid(workflow) is valid
    if valid:
        parse_workflow(workflow)
    else:
        with pytest.raises(WorkflowCompileError, match="on_state_loss"):
            parse_workflow(workflow)
