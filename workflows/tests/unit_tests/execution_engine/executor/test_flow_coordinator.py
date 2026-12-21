import gc
import threading
import weakref
from typing import List, Optional, Set
from unittest import mock
from unittest.mock import MagicMock

import networkx as nx
from roboflow_workflows.execution_engine.v1.compiler.entities import (
    InputNode,
    NodeCategory,
    OutputNode,
    StepNode,
)
from roboflow_workflows.execution_engine.v1.executor import flow_coordinator
from roboflow_workflows.execution_engine.v1.executor.flow_coordinator import (
    ParallelStepExecutionCoordinator,
    get_execution_order,
)


def test_parallel_flow_coordinator_when_there_is_simple_execution_path() -> None:
    # given
    graph = nx.DiGraph()
    graph.add_node("input_1", node_compilation_output=assembly_dummy_input("input_1"))
    graph.add_node("step_1", node_compilation_output=assembly_dummy_step("step_1"))
    graph.add_node("step_2", node_compilation_output=assembly_dummy_step("step_2"))
    graph.add_node(
        "output_1", node_compilation_output=assembly_dummy_output("output_1")
    )
    graph.add_edge("input_1", "step_1")
    graph.add_edge("step_1", "step_2")
    graph.add_edge("step_2", "output_1")

    # when
    coordinator = ParallelStepExecutionCoordinator.init(execution_graph=graph)

    # then
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {"step_1"}, "At first step_1 must be executed"
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {"step_2"}, "As second - step_2 should be executed"
    result = coordinator.get_steps_to_execute_next()
    assert result is None, "Execution path should end up to this point"


def test_parallel_flow_coordinator_when_there_is_ensemble_of_models() -> None:
    # given
    graph = nx.DiGraph()
    graph.add_node("input_1", node_compilation_output=assembly_dummy_input("input_1"))
    graph.add_node("step_1", node_compilation_output=assembly_dummy_step("step_1"))
    graph.add_node("step_2", node_compilation_output=assembly_dummy_step("step_2"))
    graph.add_node("step_3", node_compilation_output=assembly_dummy_step("step_3"))
    graph.add_node(
        "output_1", node_compilation_output=assembly_dummy_output("output_1")
    )
    graph.add_edge("input_1", "step_1")
    graph.add_edge("input_1", "step_2")
    graph.add_edge("step_1", "step_3")
    graph.add_edge("step_2", "step_3")
    graph.add_edge("step_3", "output_1")

    # when
    coordinator = ParallelStepExecutionCoordinator.init(execution_graph=graph)

    # then
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {
        "step_1",
        "step_2",
    }, "As first two steps - step_1 and step_2 must be taken in any order"
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {"step_3"}, "As third - step_3 should be executed"
    result = coordinator.get_steps_to_execute_next()
    assert result is None, "Execution path should end up to this point"


def test_parallel_flow_coordinator_when_there_is_condition_step() -> None:
    # given
    graph = nx.DiGraph()
    graph.add_node("input_1", node_compilation_output=assembly_dummy_input("input_1"))
    graph.add_node("step_1", node_compilation_output=assembly_dummy_step("step_1"))
    graph.add_node("step_2", node_compilation_output=assembly_dummy_step("step_2"))
    graph.add_node("step_3", node_compilation_output=assembly_dummy_step("step_3"))
    graph.add_node("step_4", node_compilation_output=assembly_dummy_step("step_4"))
    graph.add_node("step_5", node_compilation_output=assembly_dummy_step("step_5"))
    graph.add_node(
        "output_1", node_compilation_output=assembly_dummy_output("output_1")
    )
    graph.add_node(
        "output_2", node_compilation_output=assembly_dummy_output("output_2")
    )
    graph.add_edge("input_1", "step_1")
    graph.add_edge("step_1", "step_2")
    graph.add_edge("step_2", "step_5")
    graph.add_edge("step_1", "step_3")
    graph.add_edge("step_3", "step_4")
    graph.add_edge("step_5", "output_1")
    graph.add_edge("step_4", "output_2")

    # when
    coordinator = ParallelStepExecutionCoordinator.init(execution_graph=graph)

    # then
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {"step_1"}, "Step_1 should be executed at first"
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {
        "step_2",
        "step_3",
    }, "As third - step_2, step_3 should be suggested to be executed, as this is the branching start"
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {
        "step_4",
        "step_5",
    }, "step_4 is the only successor of step_3 and step_5 is the successor of step_2 - both should be suggested"
    result = coordinator.get_steps_to_execute_next()
    assert result is None, "Execution path should end up to this point"


def test_parallel_flow_coordinator_when_there_are_two_parallel_execution_paths() -> (
    None
):
    # given
    graph = nx.DiGraph()
    graph.add_node("input_1", node_compilation_output=assembly_dummy_input("input_1"))
    graph.add_node("step_1", node_compilation_output=assembly_dummy_step("step_1"))
    graph.add_node("step_2", node_compilation_output=assembly_dummy_step("step_2"))
    graph.add_node("step_3", node_compilation_output=assembly_dummy_step("step_3"))
    graph.add_node("step_4", node_compilation_output=assembly_dummy_step("step_4"))
    graph.add_node(
        "output_1", node_compilation_output=assembly_dummy_output("output_1")
    )
    graph.add_node(
        "output_2", node_compilation_output=assembly_dummy_output("output_2")
    )
    graph.add_edge("input_1", "step_1")
    graph.add_edge("step_1", "step_2")
    graph.add_edge("step_2", "output_1")
    graph.add_edge("input_1", "step_3")
    graph.add_edge("step_3", "step_4")
    graph.add_edge("step_4", "output_2")

    # when
    coordinator = ParallelStepExecutionCoordinator.init(execution_graph=graph)

    # then
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {
        "step_1",
        "step_3",
    }, "As first, two steps - step_1 and step_3 must be taken in any order"
    result = coordinator.get_steps_to_execute_next()
    assert set(result) == {
        "step_2",
        "step_4",
    }, "As second, two steps - step_2 and step_4 must be taken in any order"
    result = coordinator.get_steps_to_execute_next()
    assert result is None, "Execution path should end up to this point"


def _graph_with_condition_step() -> nx.DiGraph:
    """input_1 -> step_1 -> (step_2 -> step_5 -> output_1 | step_3 -> step_4 -> output_2)"""
    graph = nx.DiGraph()
    graph.add_node("input_1", node_compilation_output=assembly_dummy_input("input_1"))
    for name in ("step_1", "step_2", "step_3", "step_4", "step_5"):
        graph.add_node(name, node_compilation_output=assembly_dummy_step(name))
    for name in ("output_1", "output_2"):
        graph.add_node(name, node_compilation_output=assembly_dummy_output(name))
    graph.add_edge("input_1", "step_1")
    graph.add_edge("step_1", "step_2")
    graph.add_edge("step_2", "step_5")
    graph.add_edge("step_1", "step_3")
    graph.add_edge("step_3", "step_4")
    graph.add_edge("step_5", "output_1")
    graph.add_edge("step_4", "output_2")
    return graph


def _all_waves(coordinator: ParallelStepExecutionCoordinator) -> List[List[str]]:
    waves = []
    next_steps: Optional[List[str]] = coordinator.get_steps_to_execute_next()
    while next_steps is not None:
        waves.append(next_steps)
        next_steps = coordinator.get_steps_to_execute_next()
    return waves


# Which steps share a wave is fixed by the graph. Their order inside a wave is
# not: it follows the iteration order of a set of selectors, which differs
# between processes (string hashing) and is stable within one.
EXPECTED_WAVES_WITH_CONDITION_STEP = [
    {"step_1"},
    {"step_2", "step_3"},
    {"step_4", "step_5"},
]


def _as_sets(waves: List[List[str]]) -> List[Set[str]]:
    assert all(len(set(wave)) == len(wave) for wave in waves)
    return [set(wave) for wave in waves]


def _order_rebuilt_from_a_copy(graph: nx.DiGraph) -> List[List[str]]:
    """What every run used to do: copy the graph, then derive the order."""
    return flow_coordinator.establish_execution_order(execution_graph=graph.copy())


def test_execution_order_is_established_once_for_consecutive_runs_of_a_graph() -> None:
    # given
    graph = _graph_with_condition_step()

    with mock.patch.object(
        flow_coordinator,
        "establish_execution_order",
        wraps=flow_coordinator.establish_execution_order,
    ) as establish_execution_order:
        # when - every run builds its own coordinator, as the executor does
        runs = [
            _all_waves(ParallelStepExecutionCoordinator.init(execution_graph=graph))
            for _ in range(5)
        ]

    # then - every run got exactly what a run that rebuilt the order would get
    assert runs == [_order_rebuilt_from_a_copy(graph)] * 5
    assert _as_sets(runs[0]) == EXPECTED_WAVES_WITH_CONDITION_STEP
    assert establish_execution_order.call_count == 1


def test_coordinator_does_not_copy_the_execution_graph() -> None:
    # given
    graph = _graph_with_condition_step()

    with mock.patch.object(
        nx.DiGraph, "copy", side_effect=AssertionError("graph must not be copied")
    ):
        # when
        coordinator = ParallelStepExecutionCoordinator.init(execution_graph=graph)
        waves = _all_waves(coordinator)

    # then
    assert waves == _order_rebuilt_from_a_copy(graph)


def test_coordinator_leaves_the_execution_graph_untouched() -> None:
    # given
    graph = _graph_with_condition_step()
    nodes_before = {node: dict(data) for node, data in graph.nodes(data=True)}
    edges_before = list(graph.edges)

    # when
    _ = _all_waves(ParallelStepExecutionCoordinator.init(execution_graph=graph))

    # then - in particular, no `distance` attribute is written onto its nodes
    assert {node: dict(data) for node, data in graph.nodes(data=True)} == nodes_before
    assert list(graph.edges) == edges_before


def test_interleaved_runs_of_one_graph_keep_their_own_position() -> None:
    # given - two runs of the same compiled graph in flight at the same time
    graph = _graph_with_condition_step()
    first = ParallelStepExecutionCoordinator.init(execution_graph=graph)
    second = ParallelStepExecutionCoordinator.init(execution_graph=graph)

    first_wave, second_wave, third_wave = _order_rebuilt_from_a_copy(graph)

    # when / then
    assert first.get_steps_to_execute_next() == first_wave
    assert first.get_steps_to_execute_next() == second_wave
    assert second.get_steps_to_execute_next() == first_wave
    assert first.get_steps_to_execute_next() == third_wave
    assert second.get_steps_to_execute_next() == second_wave
    assert first.get_steps_to_execute_next() is None
    assert second.get_steps_to_execute_next() == third_wave
    assert second.get_steps_to_execute_next() is None
    assert first.get_steps_to_execute_next() is None


def test_steps_handed_to_a_run_can_be_modified_without_affecting_the_next_run() -> None:
    # given
    graph = _graph_with_condition_step()
    first = ParallelStepExecutionCoordinator.init(execution_graph=graph)

    # when - the executor filters the list it gets (flush path); it may as well edit it
    for wave in _all_waves(first):
        wave.clear()
    second = ParallelStepExecutionCoordinator.init(execution_graph=graph)

    # then
    assert _all_waves(second) == _order_rebuilt_from_a_copy(graph)


def test_execution_order_is_kept_per_graph() -> None:
    # given
    graph_with_condition_step = _graph_with_condition_step()
    linear_graph = nx.DiGraph()
    linear_graph.add_node("step_1", node_compilation_output=assembly_dummy_step("s1"))
    linear_graph.add_node("step_2", node_compilation_output=assembly_dummy_step("s2"))
    linear_graph.add_edge("step_1", "step_2")

    # when
    waves = [
        _all_waves(ParallelStepExecutionCoordinator.init(execution_graph=graph))
        for graph in (graph_with_condition_step, linear_graph) * 2
    ]

    # then
    assert (
        waves
        == [
            _order_rebuilt_from_a_copy(graph_with_condition_step),
            [["step_1"], ["step_2"]],
        ]
        * 2
    )
    assert _as_sets(waves[0]) == EXPECTED_WAVES_WITH_CONDITION_STEP


def test_execution_order_is_shared_immutable_and_matches_a_fresh_computation() -> None:
    # given
    graph = _graph_with_condition_step()

    # when
    first = get_execution_order(execution_graph=graph)
    second = get_execution_order(execution_graph=graph)

    # then
    assert first is second
    assert isinstance(first, tuple)
    assert all(isinstance(wave, tuple) for wave in first)
    assert [list(wave) for wave in first] == _order_rebuilt_from_a_copy(graph)


def test_execution_order_is_released_together_with_its_graph() -> None:
    # given - graphs of earlier tests may still be waiting for the collector
    gc.collect()
    graph = _graph_with_condition_step()
    _ = get_execution_order(execution_graph=graph)
    assert graph in flow_coordinator._EXECUTION_ORDER_CACHE
    graph_reference = weakref.ref(graph)
    entries_with_graph = len(flow_coordinator._EXECUTION_ORDER_CACHE)

    # when
    del graph
    gc.collect()

    # then - the stored order does not keep the graph alive, and goes with it
    assert graph_reference() is None
    assert len(flow_coordinator._EXECUTION_ORDER_CACHE) == entries_with_graph - 1


def test_concurrent_first_runs_of_one_graph_all_get_the_same_order() -> None:
    # given
    graph = _graph_with_condition_step()
    threads_number = 16
    start = threading.Barrier(threads_number)
    waves: List[List[List[str]]] = []
    orders = []

    def run() -> None:
        start.wait()
        orders.append(get_execution_order(execution_graph=graph))
        coordinator = ParallelStepExecutionCoordinator.init(execution_graph=graph)
        waves.append(_all_waves(coordinator))

    threads = [threading.Thread(target=run) for _ in range(threads_number)]

    # when
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # then - whichever thread computed it first, one stored order serves them all
    assert waves == [_order_rebuilt_from_a_copy(graph)] * threads_number
    assert len({id(order) for order in orders}) == 1


def assembly_dummy_input(name: str) -> InputNode:
    return InputNode(
        node_category=NodeCategory.INPUT_NODE,
        name=name,
        selector=f"$inputs.{name}",
        data_lineage=[],
        input_manifest=MagicMock(),
    )


def assembly_dummy_step(name: str) -> StepNode:
    return StepNode(
        node_category=NodeCategory.STEP_NODE,
        name=name,
        selector=f"$steps.{name}",
        data_lineage=[],
        step_manifest=MagicMock(),
    )


def assembly_dummy_output(name: str) -> OutputNode:
    return OutputNode(
        node_category=NodeCategory.OUTPUT_NODE,
        name=name,
        selector=f"$outputs.{name}",
        data_lineage=[],
        output_manifest=MagicMock(),
    )
