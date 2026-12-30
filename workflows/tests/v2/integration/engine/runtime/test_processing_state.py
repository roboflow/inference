"""Private state lifetime, phase admission and recovery across real engine calls."""

import threading
from dataclasses import replace

import pytest
from roboflow_workflows.v2.data.kinds import FLOAT_KIND, INTEGER_KIND
from roboflow_workflows.v2.engine import (
    Block,
    BlockParams,
    Ref,
    Catalogue,
    CompileOptions,
    Output,
    compile_workflow,
    phase,
)
from roboflow_workflows.v2.engine.errors import StepExecutionError
from roboflow_workflows.v2.engine.pipelining.options import PipelineOptions
from roboflow_workflows.v2.engine.pipelining.stages import step_stage_units
from roboflow_workflows.v2.engine.state import (
    ManagedState,
    NativeState,
    OrderedAccess,
    SerializableState,
    StatePartition,
    StateRequirements,
    StateStorage,
    StateOnError,
    StateScopeError,
)
from roboflow_workflows.v2.engine.state.codec import processing_storage_key

from tests.v2.support.reactions.feeds import Feed, WAIT
from tests.v2.support.reactions.machines import Journal, Record, recorder


class Counter(Block):
    type = "test/private_counter@v1"
    outputs = {"out": Output(INTEGER_KIND)}
    state_requirements = StateRequirements(
        StatePartition.GLOBAL, (NativeState(dict), SerializableState(dict, dict, dict))
    )

    def __init__(self, *, managed_state: ManagedState):
        self.state = managed_state
        self.fail = False

    def run(self):
        state = self.state.current()
        state["n"] = state.get("n", 0) + 1
        if self.fail:
            raise ValueError("broken update")

        return {"out": state["n"]}


def plan_for(block=Counter, **options):
    return compile_workflow(
        {
            "version": "2.0",
            "inputs": [],
            "steps": [{"type": block.type, "name": "count"}],
            "outputs": [{"name": "n", "selector": "$steps.count.out"}],
        },
        catalogue=Catalogue([block]),
        options=CompileOptions(**options),
    )


def test_declared_storage_survives_only_its_owner():
    plan = plan_for()
    with plan.create_session() as session:
        assert [session.run({}).outputs.data["n"] for _ in range(2)] == [1, 1]
    with plan.create_session(state_lifetime="session") as session:
        assert [session.run({}).outputs.data["n"] for _ in range(2)] == [1, 2]
        with pytest.raises(StateScopeError):
            session.managed_state.current()

    plan = plan_for(state_storage=StateStorage.PERSISTENT)
    backend = ManagedState()
    for expected in [1, 2]:
        with plan.create_session({"managed_state": backend}) as session:
            assert session.run({}).outputs.data["n"] == expected
    backend.close()


@pytest.mark.parametrize(
    "policy,expected", [(StateOnError.DISCARD, 1), (StateOnError.PRESERVE, 3)]
)
def test_mutation_failure_isolated(policy, expected):
    class Faulty(Counter):
        type = "test/broken_update@v1"
        state_requirements = replace(Counter.state_requirements, on_error=policy)

    with plan_for(Faulty).create_session(state_lifetime="session") as session:
        block = session.instances[("count",)]
        assert session.run({}).outputs.data["n"] == 1
        block.fail = True
        with pytest.raises(StepExecutionError, match="broken update"):
            session.run({})
        block.fail = False
        assert session.run({}).outputs.data["n"] == expected


@pytest.mark.parametrize("lifetime,expected", [("auto", [1, 1]), ("session", [1, 2])])
def test_phase_interval_is_one_ordered_turn_with_other_phases_free(lifetime, expected):
    entered = threading.Event()

    class Phased(Counter):
        type = "test/phased_counter@v1"
        state_requirements = replace(
            Counter.state_requirements, access=OrderedAccess(start="read", end="write")
        )

        @phase
        def prepare(self):
            with pytest.raises(StateScopeError):
                self.state.current()
            return 1

        @phase
        def read(self, *, prepare):
            return self.state.current().get("n", 0) + prepare

        @phase
        def calculate(self, *, read):
            entered.set()
            return read

        @phase
        def write(self, *, calculate):
            self.state.current()["n"] = calculate
            return calculate

        @phase
        def finish(self, *, write):
            with pytest.raises(StateScopeError):
                self.state.current()
            return {"out": write}

    plan = plan_for(Phased, block_execution="phases")
    assert step_stage_units(plan.steps[0]) == ("prepare", "read", "finish")
    with plan.create_session(state_lifetime=lifetime) as session:
        with session.pipeline(options=PipelineOptions(max_in_flight=2)) as pipeline:
            pending = [pipeline.submit({}) for _ in range(2)]
            assert entered.wait(5)
            assert [f.result(timeout=5).outputs.data["n"] for f in pending] == expected


def test_missing_record_reinitializes_only_the_lost_source_and_emits_once():
    counts = []

    class CameraCounter(Counter):
        type = "test/camera_counter@v1"
        state_requirements = replace(
            Counter.state_requirements, partition=StatePartition.SOURCE
        )

        class Params(BlockParams):
            tick: Ref(FLOAT_KIND)

        def run(self, tick):
            if tick == 3:
                assert self.state.backend.delete(key)

            for source in ("front", "back"):
                state = self.state.current(source_id=source)
                state["n"] = state.get("n", 0) + 1
            counts.append(
                tuple(
                    self.state.current(source_id=name)["n"]
                    for name in ("front", "back")
                )
            )
            return {"out": len(counts)}

    handlers = [
        {
            "name": "observe_" + field,
            "on": "$system.events.processing_state_lost",
            "execution": {"mode": "sync"},
            "bindings": {"value": "$event." + field},
            "workflow": recorder(field),
        }
        for field in ("step", "reason", "source_id")
    ]
    plan = compile_workflow(
        {
            "version": "2.0",
            "inputs": [],
            "sources": [{"type": Feed.type, "name": "cam", "feed": "cam"}],
            "steps": [
                {
                    "type": CameraCounter.type,
                    "name": "count",
                    "tick": "$sources.cam.value",
                }
            ],
            "handlers": handlers,
            "outputs": [],
        },
        catalogue=Catalogue([CameraCounter, Record], sources=[Feed]),
        options=CompileOptions(state_storage=StateStorage.PERSISTENT),
    )
    service = ManagedState()
    journal = Journal()
    key = processing_storage_key(service.namespace, ("count",), ("source", "front"))
    try:
        with plan.create_session(
            {
                "managed_state": service,
                "journal": journal,
                "feeds": {"cam": [1, 2, 3, 4]},
            }
        ) as session:
            run = session.start()
            assert run.wait(WAIT)
            assert counts == [(1, 1), (2, 2), (1, 3), (2, 4)]
            assert journal.values("step") == ["count"]
            assert journal.values("reason") == ["record_missing"]
            assert journal.values("source_id") == ["front"]
    finally:
        service.close()
