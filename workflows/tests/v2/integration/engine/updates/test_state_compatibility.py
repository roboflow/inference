"""Retaining caller-owned machine records across explicit processing resets."""

import threading

import pytest
from roboflow_workflows.v2.engine import (
    ManagedState,
    PipelineOptions,
    StateCompatibilityPolicy,
)
from roboflow_workflows.v2.engine.catalogue import Catalogue
from roboflow_workflows.v2.engine.compilation import compile_workflow
from roboflow_workflows.v2.engine.errors import ContractError, IncompatibleUpdateError
from roboflow_workflows.v2.engine.updates import RESET, UNSUPPORTED

from tests.v2.support.updates.active_blocks import END, WAIT, Feed, Log, active

CATALOGUE = Catalogue([], sources=[Feed])
EXACT = StateCompatibilityPolicy.REQUIRE_EXACT
START = {
    "name": "begin",
    "from": ["idle"],
    "to": "running",
    "on": "$system.events.started",
}
FINISH = {
    "name": "finish",
    "from": ["running"],
    "to": "finished",
    "on": "$system.events.ended",
}


def _machine(**changes):
    return {
        "name": "gate",
        "scope": "global",
        "initial_state": "idle",
        "states": ["idle", "running"],
        "transitions": [],
        **changes,
    }


def _plan(*machines):
    definition = active(
        ["cam"],
        [],
        [],
        state={"global": {"n": 0}},
        state_machines=list(machines),
    )
    return compile_workflow(definition, catalogue=CATALOGUE)


def _session(plan, *, service=None, gate=None):
    return plan.create_session(
        resources={
            "managed_state": service,
            "feeds": {"cam": [gate, END]},
            "log": Log(),
        }
    )


@pytest.mark.parametrize("pipeline", [None, PipelineOptions(max_in_flight=2)])
def test_running_reset_retains_state_and_version_but_uses_new_transitions(pipeline):
    gate = threading.Event()
    service = ManagedState()
    session = _session(_plan(_machine(transitions=[START])), service=service, gate=gate)
    updated = _plan(
        _machine(
            initial_state="finished",
            states=["idle", "running", "finished"],
            transitions=[FINISH],
        ),
        _machine(name="other"),
    )
    run = session.start(pipeline=pipeline)
    try:
        assert run.machine_state("gate") == ("running", 1)
        assert session.assess_update(updated).kind == RESET
        with pytest.raises(IncompatibleUpdateError):
            session.prepare_update(updated)
        with pytest.raises(IncompatibleUpdateError):
            session.prepare_update(updated, reset=True, state_compatibility=EXACT)
        candidate = session.prepare_update(updated, reset=True)
        receipt = run.apply_update(candidate)
        assert receipt.reset
        assert run.machine_state("gate") == ("running", 1)
        assert run.machine_state("other") == ("idle", 0)
    finally:
        gate.set()
        assert run.wait(WAIT)

    assert run.machine_state("gate") == ("finished", 2)


@pytest.mark.parametrize(
    "change",
    [
        {"states": ["running", "idle", "ready"]},
        {"initial_state": "running"},
        {"transitions": [START]},
    ],
)
def test_exact_rejects_even_storage_compatible_edits(change):
    original = _plan(_machine())
    session = _session(original, service=ManagedState())
    updated = _plan(_machine(**change))

    assert session.assess_update(original, state_compatibility=EXACT).reset
    assert session.assess_update(updated).kind == RESET
    assessment = session.assess_update(updated, state_compatibility="require_exact")
    assert assessment.kind == UNSUPPORTED
    assert "require_exact" in assessment.blockers[0].detail
    with pytest.raises(IncompatibleUpdateError):
        session.update(updated, reset=True, state_compatibility=EXACT)
    assert session.plan is original
    assert session.update(updated, reset=True).reset


@pytest.mark.parametrize(
    "machines, reason",
    [
        ([], "removes state machine"),
        ([_machine(name="renamed")], "removes state machine"),
        ([_machine(scope="source")], "changes scope"),
        ([_machine(states=["idle"])], "removes states"),
    ],
)
def test_compatible_rejects_lost_record_addresses_and_states(machines, reason):
    original = _plan(_machine())
    session = _session(original, service=ManagedState())
    updated = _plan(*machines)

    assessment = session.assess_update(updated)
    assert assessment.kind == UNSUPPORTED
    assert assessment.blockers[0].reason == "retained_state_schema_changed"
    assert reason in assessment.blockers[0].detail
    with pytest.raises(IncompatibleUpdateError):
        session.prepare_update(updated, reset=True)
    assert session.plan is original
    replacement = session.update(
        updated,
        resources={"managed_state": ManagedState()},
        reset=True,
        state_compatibility=EXACT,
    )
    assert replacement.reset


def test_exact_does_not_constrain_a_fresh_store():
    session = _session(_plan(_machine()))
    assert session.update(
        _plan(_machine(name="new")), reset=True, state_compatibility=EXACT
    ).reset


def test_invalid_policy_rejected_even_without_a_machine_edit():
    original = _plan(_machine())
    session = _session(original, service=ManagedState())

    for method in (session.assess_update, session.prepare_update, session.update):
        with pytest.raises(ContractError, match="state_compatibility"):
            method(original, state_compatibility="ignore")
    assert session.graph_version == 0
