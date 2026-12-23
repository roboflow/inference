"""Specialized scalar inputs keep their validation through generic ports."""

import pytest
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.data import (
    FLOAT_KIND,
    FLOAT_ZERO_TO_ONE_KIND,
    ROBOFLOW_MODEL_ID_KIND,
    STRING_KIND,
    kinds_compatible,
)
from roboflow_workflows.v2.engine import Catalogue, compile_workflow
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Output, Ref
from roboflow_workflows.v2.engine.errors import KindMismatchError, WorkflowInputError
from roboflow_workflows.v2.engine.introspection import describe_catalogue


class Generic(Block):
    type = "test/generic_scalar@v1"
    outputs = {"text": Output(STRING_KIND), "number": Output(FLOAT_KIND)}

    class Params(BlockParams):
        text: Ref(STRING_KIND)
        number: Ref(FLOAT_KIND)

    def run(self, *, text, number):
        return {"text": text, "number": number}


class Specific(Block):
    type = "test/specific_scalar@v1"
    outputs = {
        "text": Output(ROBOFLOW_MODEL_ID_KIND),
        "number": Output(FLOAT_ZERO_TO_ONE_KIND),
    }

    class Params(BlockParams):
        text: Ref(ROBOFLOW_MODEL_ID_KIND)
        number: Ref(FLOAT_ZERO_TO_ONE_KIND)

    def run(self, *, text, number):
        return {"text": text, "number": number}


@pytest.fixture(scope="module")
def catalogue() -> Catalogue:
    return create_catalogue().with_blocks([Generic, Specific])


def definition(text_kind, number_kind="float_zero_to_one", block=Generic):
    return {
        "version": "2.0",
        "inputs": [
            {"type": "WorkflowParameter", "name": name, "kind": [kind]}
            for name, kind in [("text", text_kind), ("number", number_kind)]
        ],
        "steps": [
            {
                "type": block.type,
                "name": "echo",
                "text": "$inputs.text",
                "number": "$inputs.number",
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": name, "selector": f"$steps.echo.{name}"}
            for name in ("text", "number")
        ],
    }


@pytest.mark.parametrize(
    "kind",
    [
        "roboflow_model_id",
        "roboflow_project",
        "roboflow_solution",
        "inference_id",
        "parent_id",
        "prediction_type",
        "top_class",
    ],
)
def test_specialized_inputs_feed_generic_ports(catalogue, kind):
    plan = compile_workflow(definition(kind), catalogue=catalogue)
    with plan.create_session() as session:
        for number in (0, 0.25, 1):
            values = {"text": "model-alias", "number": number}
            assert session.run(values).rows(serialize=True) == [values]
        with pytest.raises(WorkflowInputError, match=kind):
            session.run({"text": 1, "number": 0.5})


@pytest.mark.parametrize(
    "number", [-0.1, 1.1, True, False, "0.5", float("nan"), float("inf"), -float("inf")]
)
def test_range_checked_even_for_generic_consumer(catalogue, number):
    plan = compile_workflow(definition("string"), catalogue=catalogue)
    with (
        plan.create_session() as session,
        pytest.raises(WorkflowInputError, match="float_zero_to_one"),
    ):
        session.run({"text": "example", "number": number})


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("string", "float_zero_to_one"),
        ("roboflow_project", "float_zero_to_one"),
        ("roboflow_model_id", "float"),
    ],
)
def test_broad_or_unrelated_inputs_cannot_feed_specialized_ports(
    catalogue, text, number
):
    with pytest.raises(KindMismatchError):
        compile_workflow(definition(text, number, Specific), catalogue=catalogue)


def test_directional_matching_also_preserves_unions_and_wildcards():
    assert kinds_compatible(["parent_id"], ["integer", "string"])
    assert kinds_compatible(["*"], ["float_zero_to_one"])
    assert kinds_compatible(["inference_id"], ["*"])
    assert not kinds_compatible(["inference_id"], ["parent_id"])


def test_catalogue_connections_follow_directional_matching():
    connections = describe_catalogue(Catalogue([Generic, Specific]))["connections"]
    for field in ("number", "text"):
        assert f"{Specific.type}.{field}" in connections[Generic.type][field]
        assert f"{Generic.type}.{field}" not in connections[Specific.type][field]
