"""A shared event value must not feed a declared in-place mutator."""

import pytest
from roboflow_workflows.v2.data.kinds import DICTIONARY_KIND
from roboflow_workflows.v2.engine.catalogue import Catalogue
from roboflow_workflows.v2.engine.compilation import compile_workflow
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Output, Ref
from roboflow_workflows.v2.engine.errors import MutationConflictError

from tests.v2.support.execution.blocks import Mutate
from tests.v2.support.reactions.feeds import Feed


class CopyPayload(Block):
    """Keep the original context but return an independent dictionary."""

    type = "test/copy_payload@v1"
    outputs = {"payload": Output(DICTIONARY_KIND, source="value")}

    class Params(BlockParams):
        value: Ref(DICTIONARY_KIND)

    def run(self, value):
        return {"payload": dict(value)}


CATALOGUE = Catalogue([Mutate, CopyPayload], sources=[Feed])


def definition(mode, ownership=None, *, value="$event.metadata"):
    execution = {"mode": mode}
    if ownership:
        execution["input_ownership"] = ownership

    return {
        "version": "2.0",
        "sources": [{"type": Feed.type, "name": "cam", "feed": "cam"}],
        "signals": [{"name": "update", "fields": {"metadata": ["dictionary"]}}],
        "steps": [],
        "outputs": [],
        "handlers": [
            {
                "name": "edit",
                "on": "$signals.update",
                "execution": execution,
                "bindings": {"item": value},
                "workflow": {
                    "inputs": [{"name": "item", "kind": ["dictionary"]}],
                    "steps": [
                        {
                            "type": Mutate.type,
                            "name": "change",
                            "payload": "$inputs.item",
                        }
                    ],
                    "outputs": [
                        {
                            "type": "JsonField",
                            "name": "value",
                            "selector": "$steps.change.payload",
                        }
                    ],
                },
            }
        ],
    }


@pytest.mark.parametrize(
    "mode,ownership", [("sync", "shared"), ("async", "shared"), ("async", None)]
)
def test_shared_binding_rejected_even_under_default_mutation_warning_policy(
    mode, ownership
):
    with pytest.raises(
        MutationConflictError, match=r"shared \$event.metadata.*\$steps.change.*private"
    ) as error:
        compile_workflow(definition(mode, ownership), catalogue=CATALOGUE)
    assert error.value.step_path == ("edit",)
    assert error.value.field_path == ("bindings", "item")


@pytest.mark.parametrize(
    "mode,ownership",
    [
        ("sync", None),
        ("sync", "borrowed"),
        ("sync", "private"),
        ("async", "borrowed"),
        ("async", "private"),
    ],
)
def test_other_ownership_modes_permit_mutation(mode, ownership):
    compile_workflow(definition(mode, ownership), catalogue=CATALOGUE)


def test_handler_constant_does_not_alias_an_event_field():
    compile_workflow(definition("async", value={"count": 0}), catalogue=CATALOGUE)


def test_context_source_is_not_proof_of_identity():
    workflow = definition("async")
    steps = workflow["handlers"][0]["workflow"]["steps"]
    steps[0]["payload"] = "$steps.copy.payload"
    steps.insert(0, {"type": CopyPayload.type, "name": "copy", "value": "$inputs.item"})
    compile_workflow(workflow, catalogue=CATALOGUE)


def test_nested_input_boundary_preserves_shared_payload_identity():
    workflow = definition("async")
    handler = workflow["handlers"][0]["workflow"]
    handler["steps"] = [
        {
            "type": "roboflow_core/inner_workflow@v1",
            "name": "child",
            "parameter_bindings": {"item": "$inputs.item"},
            "workflow_definition": {
                "version": "2.0",
                "inputs": [
                    {
                        "type": "WorkflowParameter",
                        "name": "item",
                        "kind": ["dictionary"],
                    }
                ],
                "steps": handler["steps"],
                "outputs": handler["outputs"],
            },
        }
    ]
    handler["outputs"] = [
        {"type": "JsonField", "name": "value", "selector": "$steps.child.value"}
    ]
    with pytest.raises(MutationConflictError, match=r"\$steps.child/change"):
        compile_workflow(workflow, catalogue=CATALOGUE)
