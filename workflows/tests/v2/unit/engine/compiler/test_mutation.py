"""Declared in-place mutation: warn by default, reject when strict."""

from typing import List

import pytest
from roboflow_workflows.v2.engine.catalogue import Catalogue
from roboflow_workflows.v2.engine.compilation import compile_workflow, compiler
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Output, Ref
from roboflow_workflows.v2.engine.errors import MutationConflictError
from roboflow_workflows.v2.engine.plan import CompileOptions

from tests.v2.support.compilation.fixture_blocks import (
    ALL_BLOCKS,
    CATALOGUE,
    gate,
    nested,
    parameter,
    step,
    workflow,
)

PAYLOAD = [parameter("payload", kind=["dictionary"])]
STRICT = CompileOptions(mutation_conflicts="error")
CHAIN_DEPTH = 10
CHAIN_WIDTH = 10


class Fan(Block):
    """Passes on the payload of any of its list elements."""

    type = "test/fan@v1"
    outputs = {"value": Output(source="values")}

    class Params(BlockParams):
        values: List[Ref()]

    def run(self, *, values) -> dict:
        return {"value": values[0]}


FAN_CATALOGUE = Catalogue(ALL_BLOCKS + (Fan,), namespace="test")


def _warnings(steps, *, inputs=PAYLOAD):
    plan = compile_workflow(workflow(steps, inputs=inputs), catalogue=CATALOGUE)

    return plan.warnings


def test_unordered_reader_of_a_mutated_payload_warns_by_default() -> None:
    steps = [
        step("increment", "change", value="$inputs.payload"),
        step("reader", "read", value="$inputs.payload"),
    ]

    warnings = _warnings(steps)

    assert warnings == (
        "$steps.change value ($inputs.payload) is mutated in place, and $steps.read "
        "value ($inputs.payload) may see the same payload without an ordering "
        "dependency between the two steps",
    )


def test_strict_policy_rejects_with_step_and_field_paths() -> None:
    steps = [
        step("increment", "change", value="$inputs.payload"),
        step("reader", "read", value="$inputs.payload"),
    ]

    with pytest.raises(MutationConflictError) as info:
        compile_workflow(
            workflow(steps, inputs=PAYLOAD), catalogue=CATALOGUE, options=STRICT
        )

    assert info.value.step_path == ("change",)
    assert info.value.field_path == ("value",)
    assert "$steps.read value" in str(info.value)


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(
            [
                step("increment", "change", value="$inputs.payload"),
                step("reader", "read", value="$steps.change.value"),
            ],
            id="reader-after-mutator",
        ),
        pytest.param(
            [
                gate("check", "$inputs.payload", ["change"]),
                step("increment", "change", value="$inputs.payload"),
            ],
            id="reader-before-mutator-by-control",
        ),
        pytest.param(
            [
                step("increment", "change", value="$inputs.payload"),
                step("reader", "read", value="$inputs.other"),
            ],
            id="different-payloads",
        ),
        pytest.param(
            [
                step("compound", "copy", params={"p": "$inputs.payload"}),
                step("increment", "change", value="$steps.copy.echo"),
                step("reader", "read", value="$inputs.payload"),
            ],
            id="output-without-declared-source",
        ),
    ],
)
def test_causally_ordered_or_unshared_mutation_compiles_without_warning(steps) -> None:
    plan = compile_workflow(
        workflow(steps, inputs=PAYLOAD + [parameter("other", kind=["dictionary"])]),
        catalogue=CATALOGUE,
        options=STRICT,
    )

    assert plan.warnings == ()


def test_declared_output_source_carries_a_potential_alias() -> None:
    steps = [
        step("echo", "forward", value="$inputs.payload"),
        step("increment", "change", value="$steps.forward.value"),
        step("reader", "read", value="$inputs.payload"),
    ]

    warnings = _warnings(steps)

    assert len(warnings) == 1
    assert warnings[0].startswith("$steps.change value ($steps.forward.value)")
    assert "$steps.read value ($inputs.payload)" in warnings[0]


def test_two_unordered_mutators_are_reported_once() -> None:
    steps = [
        step("increment", "first", value="$inputs.payload"),
        step("increment", "second", value="$inputs.payload"),
    ]

    warnings = _warnings(steps)

    assert len(warnings) == 1
    assert "$steps.first" in warnings[0] and "$steps.second" in warnings[0]


def test_a_shared_nested_default_is_a_potential_alias() -> None:
    child = workflow(
        [
            step("increment", "change", value="$inputs.state"),
            step("reader", "read", value="$inputs.state"),
        ],
        inputs=[parameter("state", default={"count": 0}, kind=["dictionary"])],
    )
    scalar_child = workflow(
        [step("scale", "a", value="$inputs.x"), step("scale", "b", value="$inputs.x")],
        inputs=[parameter("x", default=1.0)],
    )

    warnings = _warnings(
        [
            nested("child", workflow_definition=child),
            nested("scalars", workflow_definition=scalar_child),
        ],
        inputs=[],
    )

    assert len(warnings) == 1
    assert warnings[0].startswith("$steps.child/change value ($inputs.state)")


def _fan_chain() -> List[dict]:
    """Pass-through steps, each repeating the previous selector in a list.

    Tracing every path separately visits the input ``CHAIN_WIDTH **
    CHAIN_DEPTH`` times; tracing each port once stays linear in the steps.
    """
    steps = [step("fan", "fan_0", values=["$inputs.payload"] * CHAIN_WIDTH)]
    for index in range(1, CHAIN_DEPTH):
        previous = f"$steps.fan_{index - 1}.value"
        steps.append(step("fan", f"fan_{index}", values=[previous] * CHAIN_WIDTH))

    return steps


def _count_origin_traces(monkeypatch) -> List[int]:
    calls = [0]
    original = compiler._payload_origins

    def counting(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(compiler, "_payload_origins", counting)

    return calls


def test_workflow_without_mutators_traces_no_payload_origins(monkeypatch) -> None:
    calls = _count_origin_traces(monkeypatch)
    steps = _fan_chain() + [
        step("reader", "read", value=f"$steps.fan_{CHAIN_DEPTH - 1}.value"),
        step("reader", "read_input", value="$inputs.payload"),
    ]

    plan = compile_workflow(
        workflow(steps, inputs=PAYLOAD), catalogue=FAN_CATALOGUE, options=STRICT
    )

    assert plan.warnings == ()
    assert calls[0] == 0


def test_repeated_selectors_trace_each_origin_once(monkeypatch) -> None:
    calls = _count_origin_traces(monkeypatch)
    steps = _fan_chain() + [
        step("increment", "change", value=f"$steps.fan_{CHAIN_DEPTH - 1}.value"),
        step("reader", "read", value="$inputs.payload"),
    ]

    plan = compile_workflow(workflow(steps, inputs=PAYLOAD), catalogue=FAN_CATALOGUE)

    # Each binding initiates exactly one walk. Repeated edges resolve from
    # the same plan cache, even with 10 ** 10 paths to the input.
    assert calls[0] == CHAIN_DEPTH * CHAIN_WIDTH + 2
    assert plan.warnings == (
        f"$steps.change value ($steps.fan_{CHAIN_DEPTH - 1}.value) is mutated in "
        "place, and $steps.read value ($inputs.payload) may see the same payload "
        "without an ordering dependency between the two steps",
    )


def test_deep_reverse_order_chain_preserves_payload_aliases():
    source = "$inputs.payload"
    steps = []
    for index in range(1200):
        name = f"pass_{index}"
        steps.append(step("fan", name, values=[source]))
        source = f"$steps.{name}.value"
    steps.reverse()
    steps.extend(
        [
            step("increment", "change", value=source),
            step("reader", "read", value="$inputs.payload"),
        ]
    )
    plan = compile_workflow(workflow(steps, inputs=PAYLOAD), catalogue=FAN_CATALOGUE)
    assert plan.steps[0].path == ("pass_0",)
    assert len(plan.warnings) == 1
    assert "$steps.read" in plan.warnings[0]
