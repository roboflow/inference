"""Caller-written sizes are bounded at compile time.

Regressions for compiler-schema-types-10 (unbounded ``dimensionality``) and
compiler-schema-types-11 (unbounded window ``size``).
"""

import pytest
from roboflow_workflows.v2.engine import compile_workflow
from roboflow_workflows.v2.engine.compilation.definition import (
    MAX_INPUT_DIMENSIONALITY,
)
from roboflow_workflows.v2.engine.compilation.operators import MAX_OPERATOR_SIZE
from roboflow_workflows.v2.engine.errors import WorkflowCompileError

from tests.v2.unit.engine.compiler.test_operator_compilation import (
    CATALOGUE,
    PAIR,
    compile_definition,
    step,
    window,
)


def _batch_input_definition(dimensionality):
    definition = {
        "version": "2.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "x",
                "dimensionality": dimensionality,
            }
        ],
        "steps": [],
        "outputs": [{"type": "JsonField", "name": "x", "selector": "$inputs.x"}],
    }

    return definition


def test_dimensionality_at_the_limit_compiles():
    plan = compile_workflow(
        _batch_input_definition(MAX_INPUT_DIMENSIONALITY), catalogue=CATALOGUE
    )

    assert plan is not None


@pytest.mark.parametrize("dimensionality", [MAX_INPUT_DIMENSIONALITY + 1, 1_000_000])
def test_dimensionality_above_the_limit_is_a_compile_error(dimensionality):
    with pytest.raises(WorkflowCompileError, match="dimensionality must be"):
        compile_workflow(_batch_input_definition(dimensionality), catalogue=CATALOGUE)


def _window_plan(size):
    plan = compile_definition(
        [step("scale", "scale", value="$operators.pair.left")],
        [window("clip", {"scaled": "$steps.scale.scaled"}, size=size), PAIR],
    )

    return plan


def test_window_size_at_the_limit_compiles():
    plan = _window_plan(MAX_OPERATOR_SIZE)

    assert plan.operator("clip").params.size == MAX_OPERATOR_SIZE


def test_window_size_above_the_limit_is_a_compile_error():
    with pytest.raises(WorkflowCompileError, match="size must be at most") as caught:
        _window_plan(MAX_OPERATOR_SIZE + 1)

    assert caught.value.field_path == ("size",)
