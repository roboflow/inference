"""Machine diagnostics in active workflows, including re-entrant inspections."""

import threading

import pytest
from roboflow_workflows.v2.engine import MachineLifecycle
from roboflow_workflows.v2.engine.compilation import compile_workflow
from roboflow_workflows.v2.engine.errors import WorkflowCompileError
from roboflow_workflows.v2.engine.plan import ExecutionObserver
from roboflow_workflows.v2.engine.reactions.machines import MachineStateError
from roboflow_workflows.v2.engine.state.codec import machine_storage_key

from tests.v2.support.reactions.feeds import WAIT
from tests.v2.support.reactions.machines import CATALOGUE, Journal, inspection, recorder


class Notices(ExecutionObserver):
    def __init__(self):
        self.events = []

    def on_machine_lifecycle(self, *, event):
        self.events.append(event)


def listen(event, field, *, mode="sync"):
    return {
        "name": event,
        "on": f"$system.events.{event}",
        "execution": {"mode": mode},
        "bindings": {"value": f"$event.{field}"},
        "workflow": recorder(event),
    }


def setup_run(definition, *items):
    observer = Notices()
    journal = Journal()
    gate = threading.Event()
    plan = compile_workflow(definition, catalogue=CATALOGUE)
    session = plan.create_session(
        resources={"journal": journal, "feeds": {"cam_a": [gate, *items]}},
        observer=observer,
    )
    run = session.start()

    return run, session.managed_state, observer, journal, gate


@pytest.mark.parametrize("source_id", [None, "cam_a"])
def test_machine_loss_and_recovery_notify_handler_and_global_machine(source_id):
    definition = inspection(
        scope="global" if source_id is None else "source",
        handlers=(
            listen("machine_state_lost", "machine"),
            listen("machine_state_recovered", "generation", mode="async"),
        ),
    )
    definition["state_machines"][0]["on_state_loss"] = "reinitialize"
    definition["state_machines"].append(
        {
            "name": "health",
            "scope": "global",
            "states": ["ok", "lost", "restored"],
            "initial_state": "ok",
            "transitions": [
                {
                    "name": "lost",
                    "from": ["ok"],
                    "to": "lost",
                    "on": "$system.events.machine_state_lost",
                },
                {
                    "name": "restored",
                    "from": ["lost"],
                    "to": "restored",
                    "on": "$system.events.machine_state_recovered",
                },
            ],
        }
    )
    run, state, observer, journal, gate = setup_run(definition)
    try:
        assert run.machine_state("inspection_state", source_id=source_id) == ("idle", 0)
        state.backend.delete(
            machine_storage_key(state.namespace, source_id, "inspection_state")
        )
        assert run.machine_state("inspection_state", source_id=source_id) == ("idle", 0)
    finally:
        gate.set()
    assert run.wait(WAIT)
    lost, recovered = observer.events
    assert lost == MachineLifecycle(
        event="machine_state_lost",
        machine="inspection_state",
        source_id=source_id,
        state="",
        version=0,
        generation="",
        reason="record_missing",
    )
    assert recovered.event == "machine_state_recovered"
    assert recovered.state == "idle"
    assert recovered.generation
    assert journal.values(lost.event) == ["inspection_state"]
    assert journal.values(recovered.event) == [recovered.generation]
    assert journal.entries(lost.event)[0][2].source_id == source_id
    assert run.machine_state("health") == ("restored", 2)


def test_incompatible_state_observed_without_subscribers_and_record_unchanged():
    run, state, observer, _, gate = setup_run(inspection(scope="global"))
    key = machine_storage_key(state.namespace, None, "inspection_state")
    record = '{"state":"removed","version":8}'
    try:
        run.machine_state("inspection_state")
        state.backend.set(key, record, only_if_absent=False)
        with pytest.raises(MachineStateError, match="incompatible"):
            run.machine_state("inspection_state")
    finally:
        gate.set()
    assert run.wait(WAIT)
    assert state.backend.get(key) == record
    assert observer.events == [
        MachineLifecycle(
            event="machine_state_incompatible",
            machine="inspection_state",
            source_id=None,
            state="removed",
            version=8,
            generation="",
            reason="unknown_state",
        )
    ]
    assert run.reaction_outcomes() == ()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_machine_listener_inspecting_missing_record_cannot_reenter_itself(mode):
    definition = inspection(
        audit=mode,
        handlers=(listen("machine_state_lost", "reason", mode=mode),),
    )
    run, state, observer, journal, gate = setup_run(definition, 0.9)
    key = machine_storage_key(state.namespace, "cam_a", "inspection_state")
    inspected = []

    def inspect_record(label, value):
        if label == "audit":
            state.backend.delete(key)
        if label in ("audit", "machine_state_lost"):
            with pytest.raises(MachineStateError, match="missing"):
                run.machine_state("inspection_state", source_id="cam_a")
            inspected.append(label)

    journal.on_record = inspect_record
    gate.set()
    assert run.wait(WAIT)
    assert inspected == ["audit", "machine_state_lost"]
    assert journal.values("machine_state_lost") == ["record_missing"]
    assert observer.events[0].reason == "record_missing"
    assert all(outcome.status == "completed" for outcome in run.reaction_outcomes())


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_explicit_reset_from_loss_listener_reports_a_distinct_event(mode):
    definition = inspection(
        scope="global",
        handlers=(
            listen("machine_state_lost", "machine", mode=mode),
            listen("machine_state_reset", "state"),
        ),
    )
    run, state, observer, journal, gate = setup_run(definition)

    def reset_if_lost(label, value):
        if label == "machine_state_lost":
            run.reset_machine(value)

    journal.on_record = reset_if_lost
    try:
        run.machine_state("inspection_state")
        state.backend.delete(
            machine_storage_key(state.namespace, None, "inspection_state")
        )
        with pytest.raises(MachineStateError, match="missing"):
            run.machine_state("inspection_state")
        assert journal.started("machine_state_reset", "idle").wait(WAIT)
    finally:
        gate.set()
    assert run.wait(WAIT)
    assert journal.values("machine_state_reset") == ["idle"]
    lost, reset = observer.events
    assert (lost.event, reset.event) == ("machine_state_lost", "machine_state_reset")
    assert reset.reason == "explicit_reset"
    assert reset.generation


def test_machine_status_is_not_a_guaranteed_per_source_trigger():
    definition = inspection()
    definition["state_machines"][0]["transitions"] = [
        {
            "name": "lost",
            "from": ["idle"],
            "to": "reviewing",
            "on": "$system.events.machine_state_lost",
        }
    ]
    definition["handlers"] = []
    with pytest.raises(WorkflowCompileError, match="source"):
        compile_workflow(definition, catalogue=CATALOGUE)


def test_machine_reset_from_reaction_observer_waits_for_callback_unlock():
    definition = inspection(
        scope="global", audit="sync", handlers=(listen("machine_state_reset", "state"),)
    )
    order = []
    gate = threading.Event()

    class Reset:
        def on_reaction_finished(self, *, outcome, error, result):
            if outcome.handler == "$handlers.audit":
                order.append("before")
                run.reset_machine("inspection_state")
                order.append("after")
            elif outcome.handler == "$handlers.machine_state_reset":
                order.append("reset")

    session = compile_workflow(definition, catalogue=CATALOGUE).create_session(
        resources={"journal": Journal(), "feeds": {"cam_a": [gate, 0.9]}},
        reaction_observer=Reset(),
    )
    run = session.start()
    gate.set()
    assert run.wait(WAIT)
    assert order == ["before", "after", "reset"]
    assert run.machine_state("inspection_state") == ("idle", 0)
