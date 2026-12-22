"""Exercise selective tail discovery and representative compiled offline journeys."""

import builtins
import importlib
import json
import threading

import pytest
import torch
from roboflow_workflows.v2 import blocks
from roboflow_workflows.v2.data.language import LANGUAGE_MODEL_OUTPUT_KIND
from roboflow_workflows.v2.data.secrets import SECRET_KIND, Secret
from roboflow_workflows.v2.engine import Catalogue, compile_workflow
from roboflow_workflows.v2.engine.declaration import spec_of
from roboflow_workflows.v2.engine.errors import UnknownBlockError

from inference_models.models.base.object_detection import Detections
from tests.v2.support.catalogue_snapshot import RECORDS


@pytest.mark.parametrize("route", ["create", "plugin", "factory"])
def test_registered_blocks_export_their_public_classes_and_schemas(route):
    catalogue = (
        blocks.create_catalogue()
        if route == "create"
        else Catalogue.from_modules(
            ["roboflow_workflows.v2.blocks"],
            **({"attribute": "create_catalogue"} if route == "factory" else {}),
        )
    )
    assert catalogue.block_types == blocks.create_catalogue().block_types
    description = catalogue.describe()
    json.dumps(description)
    schemas = {row["type"]: row["params_schema"] for row in description["blocks"]}
    for row in RECORDS:
        block = getattr(importlib.import_module(row["module"]), row["class"])
        package = importlib.import_module(
            "roboflow_workflows.v2.blocks." + row["package"]
        )
        assert catalogue.block_types.count(row["type"]) == 1
        assert getattr(blocks, row["class"]) is getattr(package, row["class"]) is block
        assert (
            blocks.__all__.count(row["class"])
            == package.__all__.count(row["class"])
            == 1
        )
        assert package.BLOCKS.count(block) == 1
        for identity in spec_of(block).identities:
            assert catalogue.entry(identity).spec is spec_of(block)
        assert schemas[row["type"]] == spec_of(block).params_model.model_json_schema()
    assert catalogue.kind("secret") is SECRET_KIND
    assert catalogue.kind("language_model_output") is LANGUAGE_MODEL_OUTPUT_KIND
    assert (
        blocks.__all__.count("SECRET_KIND")
        == blocks.__all__.count("LANGUAGE_MODEL_OUTPUT_KIND")
        == 1
    )
    assert "roboflow_core/window@v1" in catalogue.operator_types
    assert not hasattr(blocks, "BufferBlock")
    assert {name for values in catalogue.providers.values() for name in values} == {
        "object_cache"
    }


def test_retired_identities_stay_rejected_and_active_q3_is_selective():
    catalogue = blocks.create_catalogue()
    retired = [
        "roboflow_core/qwen25vl@v1",
        "roboflow_core/qwen3vl@v1",
        "roboflow_core/byte_tracker@v3",
        "roboflow_core/llama_vision@v2",
        "roboflow_core/qwen3_5_openrouter@v1",
        "roboflow_core/qwen3_6_openrouter@v1",
        "roboflow_core/vlm_as_classifier@v2",
        "roboflow_core/vlm_as_detector@v2",
        "v2/lmm@v1",
    ]
    for identity in retired:
        assert catalogue.find(identity) is None
        with pytest.raises(UnknownBlockError):
            compile_workflow(
                {
                    "version": "2.0",
                    "inputs": [],
                    "steps": [{"type": identity, "name": "retired"}],
                    "outputs": [],
                },
                catalogue=catalogue,
            )
    assert catalogue.find("roboflow_core/smolvlm2@v1") is not None
    assert catalogue.block_types.count("roboflow_core/qwen3_5vl@v2") == 1


def test_industrial_selection_session_and_disabled_paths_acquire_no_optional_resources(
    monkeypatch,
):
    acquired = []
    original_import = builtins.__import__
    optional = {
        "paho",
        "asyncua",
        "zeep",
        "confluent_kafka",
        "psycopg2",
        "pyodbc",
        "pycomm3",
        "pymodbus",
        "kafka",
    }

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in optional:
            acquired.append(name)
            raise AssertionError("Optional SDK acquired: " + name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(
        threading.Thread, "start", lambda self: pytest.fail("Thread acquired")
    )
    monkeypatch.setattr(
        Secret, "reveal", lambda self: pytest.fail("Secret revealed on disabled path")
    )
    catalogue = blocks.create_catalogue()
    samples = {
        "ip_address": "127.0.0.1",
        "tag": "x",
        "value": 1,
        "host": "offline",
        "server": "offline",
        "database": "d",
        "username": "u",
        "user_name": "u",
        "table_name": "records",
        "data": {"x": 1},
        "message": "payload",
        "bootstrap_servers": "offline:9092",
        "topic": "t",
        "url": "opc.tcp://offline",
        "namespace": "2",
        "object_name": "x",
        "variable_name": "x",
        "predictions": "$inputs.predictions",
        "camera_ip": "offline",
        "camera_port": 80,
        "camera_username": "u",
        "camera_password": "$inputs.secret",
        "password": "$inputs.secret",
    }
    records = RECORDS
    for row in (row for row in records if row["owner"] == "G12"):
        block = getattr(blocks, row["class"])
        spec = spec_of(block)
        step = {"type": block.type, "name": "industrial"}
        for name, field in spec.params_model.model_fields.items():
            if field.is_required():
                step[name] = samples[name]
        disabled = False
        for flag in ("disable_sink", "disable_reader"):
            if flag in spec.params_model.model_fields:
                step[flag] = True
                disabled = True
        definition = {
            "version": "2.0",
            "inputs": [
                {"type": "WorkflowParameter", "name": "secret", "kind": ["secret"]},
                {
                    "type": "WorkflowBatchInput",
                    "name": "predictions",
                    "kind": ["object_detection_prediction"],
                },
            ],
            "steps": [step],
            "outputs": [
                {
                    "type": "JsonField",
                    "name": name,
                    "selector": "$steps.industrial." + name,
                }
                for name in spec.outputs
            ],
        }
        plan = compile_workflow(definition, catalogue=catalogue)
        with plan.create_session({"disable_sinks": True}) as session:
            if disabled:
                predictions = Detections(
                    xyxy=torch.zeros((0, 4)),
                    class_id=torch.zeros(0, dtype=torch.int64),
                    confidence=torch.zeros(0),
                )
                result = session.run(
                    {
                        "secret": Secret.unavailable("offline"),
                        "predictions": [predictions],
                    }
                )
                assert (
                    "offline" not in json.dumps(result.rows(serialize=True))
                    or row["class"] == "OnvifTrackingBlock"
                )
    assert acquired == []
