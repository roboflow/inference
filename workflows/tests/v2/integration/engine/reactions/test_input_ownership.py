"""Handler input ownership through the authored workflow and active runtime."""

from copy import deepcopy

import numpy as np
import pytest
from roboflow_workflows.v2.engine import compile_workflow

from tests.v2.integration.engine.reactions.test_runtime import (
    CATALOGUE,
    NOTIFY,
    PAYLOAD_HANDLER,
    WAIT,
    Probe,
    active_definition,
    eventually,
    start,
)


def subscriber(name, mode, ownership=None):
    execution = {"mode": mode}
    if mode == "async":
        execution["queue"] = {"max_depth": 1, "overflow": "synchronous"}
    if ownership is not None:
        execution["input_ownership"] = ownership

    # Distinguish subscribers by step name, independently of worker scheduling.
    workflow = deepcopy(PAYLOAD_HANDLER)
    workflow["steps"][0]["name"] = name
    workflow["outputs"][0]["selector"] = f"$steps.{name}.value"
    return {
        "name": name,
        "on": "$steps.emitter.events.seen",
        "execution": execution,
        "bindings": {"value": "$event.value", "payload": "$event.payload"},
        "workflow": workflow,
    }


def plan_for(*subscribers):
    definition = active_definition()
    definition["handlers"] = list(subscribers)
    return compile_workflow(definition, catalogue=CATALOGUE)


def test_all_snapshots_precede_the_first_borrowed_sync_mutation():
    class MutatingProbe(Probe):
        def react(self, value, *, context, payload):
            name = context.step_path[-1]
            with self.changed:
                received[name] = payload
                before[name] = payload.item()
                if name in writes:
                    payload.fill(writes[name])

    received, before = {}, {}
    writes = {"writer": 9, "first_private": 5, "second_private": 6}
    probe = MutatingProbe()
    original = np.array([3], dtype=np.uint8)
    probe.payloads[0] = original
    plan = plan_for(
        subscriber("writer", "sync"),
        subscriber("first_private", "sync", "private"),
        subscriber("sync_reader", "sync", "shared"),
        subscriber("borrowed_reader", "sync", "borrowed"),
        subscriber("default_reader", "async"),
        subscriber("async_reader", "async", "shared"),
        subscriber("second_private", "async", "private"),
        subscriber("async_borrowed", "async", "borrowed"),
    )

    run = start(plan, probe, {"cam_a": [0]})
    assert run.wait(WAIT)

    assert before == {
        "writer": 3,
        "first_private": 3,
        "sync_reader": 3,
        "borrowed_reader": 9,
        "default_reader": 3,
        "async_reader": 3,
        "second_private": 3,
        "async_borrowed": 9,
    }
    assert received["writer"] is received["borrowed_reader"] is original
    assert received["async_borrowed"] is original
    shared = received["sync_reader"]
    assert shared is received["default_reader"] is received["async_reader"]
    assert original.item() == 9
    assert shared.item() == 3
    assert received["first_private"].item() == 5
    assert received["second_private"].item() == 6


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_explicit_borrowed_can_deliver_an_opaque_handle(mode):
    probe = Probe()
    handle = object()
    probe.payloads[0] = handle
    plan = plan_for(subscriber("notify", mode, "borrowed"))

    run = start(plan, probe, {"cam_a": [0]})
    assert run.wait(WAIT)

    assert probe.seen[0][3] is handle
    assert run.reaction_counters[NOTIFY].snapshots == 0


@pytest.mark.parametrize("ownership", [None, "shared", "private", "borrowed"])
def test_async_ownership_survives_synchronous_overflow(ownership):
    probe = Probe()
    gate = probe.hold(0)
    probe.payloads.update({i: np.array([i]) for i in range(3)})
    plan = plan_for(subscriber("notify", "async", ownership))
    run = start(plan, probe, {"cam_a": [0, probe.started(0), 1, 2]})
    try:
        # E0 is held in the worker, E1 queued, E2 waiting to run on its emitter.
        eventually(lambda: run.reaction_counters[NOTIFY].blocked == 1)
        for payload in probe.payloads.values():
            payload.fill(42)
    finally:
        gate.set()
    assert run.wait(WAIT)

    assert run.reaction_counters[NOTIFY].overflow_sync == 1
    assert probe.threads("react")[2] == probe.threads("emit")[2]
    assert probe.values("react") == [0, 1, 2]
    for value, _, _, payload in probe.seen:
        if ownership == "borrowed":
            assert payload is probe.payloads[value]
            assert payload.item() == 42
        else:
            assert payload is not probe.payloads[value]
            assert payload.item() == value


def test_default_async_readers_share_only_within_one_emission():
    probe = Probe()
    buffer = np.array([4])
    probe.payloads.update({0: buffer, 1: buffer})
    probe.after_emit = lambda value, payload: payload.fill(5 + value)
    plan = plan_for(subscriber("a", "async"), subscriber("b", "async"))

    run = start(plan, probe, {"cam_a": [0, 1]})
    assert run.wait(WAIT)

    assert buffer.item() == 6
    for event in (0, 1):
        left, right = [payload for value, _, _, payload in probe.seen if value == event]
        assert left is right
        assert left.item() == 4 + event
