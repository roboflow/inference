"""Runs of one compiled workflow share its execution order, and nothing else.

The order of steps is established once per compiled execution graph and reused
by every run. These tests drive the real engine - compilation, branching, a
step that is skipped - and compare what it returns with what it returned when
every run rebuilt the order from a copy of the graph.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any, Dict, List, Optional
from unittest import mock

import pytest
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.v1.executor import flow_coordinator

# `gate` lets `upper` run only for values longer than five characters, so some
# runs skip a step that other runs of the same compiled workflow execute.
WORKFLOW_WITH_A_BRANCH = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "value"}],
    "steps": [
        {
            "type": "roboflow_core/first_non_empty_or_default@v1",
            "name": "first",
            "data": ["$inputs.value"],
            "default": "missing",
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "length",
            "data": "$steps.first.output",
            "operations": [{"type": "SequenceLength"}],
        },
        {
            "type": "roboflow_core/continue_if@v1",
            "name": "gate",
            "condition_statement": {
                "type": "StatementGroup",
                "statements": [
                    {
                        "type": "BinaryStatement",
                        "left_operand": {
                            "type": "DynamicOperand",
                            "operand_name": "length",
                        },
                        "comparator": {"type": "(Number) >"},
                        "right_operand": {"type": "StaticOperand", "value": 5},
                    }
                ],
            },
            "evaluation_parameters": {"length": "$steps.length.output"},
            "next_steps": ["$steps.upper"],
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "upper",
            "data": "$steps.first.output",
            "operations": [{"type": "StringToUpperCase"}],
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "length", "selector": "$steps.length.output"},
        {"type": "JsonField", "name": "upper", "selector": "$steps.upper.output"},
    ],
}


def _expected(value: str) -> List[Dict[str, Any]]:
    upper: Optional[str] = value.upper() if len(value) > 5 else None
    return [{"length": len(value), "upper": upper}]


def _engine(
    executor: Optional[ThreadPoolExecutor] = None,
    definition_marker: Optional[str] = None,
) -> ExecutionEngine:
    workflow_definition = WORKFLOW_WITH_A_BRANCH
    if definition_marker is not None:
        # A definition no other test compiles: the compilation cache hands
        # engines of one definition the same execution graph, and with it an
        # order some earlier test may already have established.
        workflow_definition = deepcopy(WORKFLOW_WITH_A_BRANCH)
        workflow_definition["steps"][0]["default"] = definition_marker

    return ExecutionEngine.init(
        workflow_definition=workflow_definition,
        init_parameters={},
        max_concurrent_steps=4,
        executor=executor,
    )


def _run(engine: ExecutionEngine, value: str) -> List[Dict[str, Any]]:
    return engine.run(runtime_parameters={"value": value})


def _order_rebuilt_for_every_run(execution_graph):
    """What the coordinator did before the order was reused: copy, then compute."""
    return flow_coordinator._freeze_execution_order(
        flow_coordinator.establish_execution_order(
            execution_graph=execution_graph.copy()
        )
    )


VALUES = ["short", "long enough", "", "tiny", "another long value", "exact5"]


@pytest.mark.parametrize("with_host_executor", [False, True])
def test_consecutive_runs_return_what_runs_with_a_rebuilt_order_returned(
    with_host_executor: bool,
) -> None:
    # given
    executor = ThreadPoolExecutor(max_workers=4) if with_host_executor else None
    try:
        engine = _engine(executor=executor)
        with mock.patch.object(
            flow_coordinator,
            "get_execution_order",
            side_effect=_order_rebuilt_for_every_run,
        ):
            results_before = [_run(engine, value) for value in VALUES * 2]

        # when
        results = [_run(engine, value) for value in VALUES * 2]
    finally:
        if executor is not None:
            executor.shutdown()

    # then - same outputs, in runs that skip `upper` and in runs that execute it
    assert results == results_before
    assert results == [_expected(value) for value in VALUES * 2]


def test_execution_order_is_established_once_across_runs_of_an_engine() -> None:
    # given
    engine = _engine(definition_marker="established-once-across-runs")

    with mock.patch.object(
        flow_coordinator,
        "establish_execution_order",
        wraps=flow_coordinator.establish_execution_order,
    ) as establish_execution_order:
        # when
        results = [_run(engine, value) for value in VALUES]

    # then
    assert results == [_expected(value) for value in VALUES]
    assert establish_execution_order.call_count == 1


def test_runs_do_not_copy_the_execution_graph() -> None:
    # given
    engine = _engine()
    _ = _run(engine, "warm up")

    with mock.patch(
        "networkx.DiGraph.copy",
        side_effect=AssertionError("execution graph must not be copied per run"),
    ):
        # when
        result = _run(engine, "long enough")

    # then
    assert result == _expected("long enough")


@pytest.mark.parametrize("with_host_executor", [False, True])
def test_interleaved_runs_from_several_threads_return_each_runs_own_result(
    with_host_executor: bool,
) -> None:
    # given - one engine, used from several threads at once, with inputs that
    # take different branches
    executor = ThreadPoolExecutor(max_workers=4) if with_host_executor else None
    engine = _engine(executor=executor)
    threads_number, runs_per_thread = 8, 40
    start = threading.Barrier(threads_number)
    failures: List[str] = []

    def worker(thread_index: int) -> None:
        start.wait()
        for run_index in range(runs_per_thread):
            value = VALUES[(thread_index + run_index) % len(VALUES)] + "x" * (
                thread_index % 3
            )
            try:
                result = _run(engine, value)
            except Exception as error:  # reported below, in the main thread
                failures.append(f"{value!r}: {error!r}")
                continue
            if result != _expected(value):
                failures.append(f"{value!r}: {result!r}")

    threads = [
        threading.Thread(target=worker, args=(index,))
        for index in range(threads_number)
    ]

    # when
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        if executor is not None:
            executor.shutdown()

    # then
    assert failures == []


def test_two_engines_compiled_from_one_definition_share_the_order_not_the_run_state() -> (
    None
):
    # given - the compilation cache hands both engines the same execution graph
    first_engine = _engine(definition_marker="two-engines-one-definition")
    second_engine = _engine(definition_marker="two-engines-one-definition")

    with mock.patch.object(
        flow_coordinator,
        "establish_execution_order",
        wraps=flow_coordinator.establish_execution_order,
    ) as establish_execution_order:
        # when
        results = [
            _run(first_engine, "long enough"),
            _run(second_engine, "tiny"),
            _run(first_engine, "tiny"),
            _run(second_engine, "long enough"),
        ]

    # then
    assert results == [
        _expected("long enough"),
        _expected("tiny"),
        _expected("tiny"),
        _expected("long enough"),
    ]
    assert establish_execution_order.call_count == 1
