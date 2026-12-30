"""Timer and lifecycle scheduling on active serial and pipelined runs."""

import threading
import time

import pytest
from roboflow_workflows.v2.engine.events import SourceLifecycle
from roboflow_workflows.v2.engine.operators.alignment import Align
from roboflow_workflows.v2.engine.pipelining.options import PipelineOptions

from tests.v2.integration.engine.runtime.test_active_operators import (
    OperatorHarness,
    operator,
    with_operators,
)
from tests.v2.integration.engine.runtime.test_active_runtime import Events
from tests.v2.support.runtime.active import (
    UNTIL_STOP,
    WAIT,
    Log,
    active,
    emit,
    group,
    source,
)


@pytest.fixture(
    params=[
        None,
        PipelineOptions(max_in_flight=1),
        PipelineOptions(max_in_flight=3),
        PipelineOptions(max_in_flight=2, source_overload={"a": "latest"}),
    ],
    ids=["serial", "one_worker", "pipeline", "latest"],
)
def pipeline(request):
    return request.param


def _definition(**options):
    return with_operators(
        active(
            [source("a"), source("b")],
            [],
            [
                group(
                    name,
                    f"$operators.pair.{name}",
                    left="$operators.pair.left",
                    right="$operators.pair.right",
                )
                for name in ("left", "right")
            ],
        ),
        operator(
            Align,
            "pair",
            inputs={"left": "$sources.a.value", "right": "$sources.b.value"},
            clock="media",
            missing="partial",
            **options,
        ),
    )


def test_timer_emits_partial_leader_while_both_readers_idle(pipeline):
    second = threading.Event()
    harness = OperatorHarness(
        _definition(max_wait_ms=30),
        {
            "a": [emit(value=1.0, pts=0), second, emit(value=2.0, pts=1), UNTIL_STOP],
            "b": [UNTIL_STOP],
        },
    )
    results = Log()
    started = time.monotonic_ns()
    run = harness.start(
        {"left": results.append, "right": results.append}, pipeline=pipeline
    )
    try:
        results.wait_for(lambda: bool(results))
        assert time.monotonic_ns() - started >= 30_000_000
        second.set()
        results.wait_for(lambda: len(results) >= 2)
        assert not run.done
    finally:
        second.set()
        run.stop()
        assert run.wait(WAIT)

    assert len(results) == 2
    assert results[1].rows() == [{"left": 2.0, "right": None}]
    assert results[0].rows() == [{"left": 1.0, "right": None}]
    assert [cause.source for cause in results[0].causes] == ["a"]


def _status(event):
    return SourceLifecycle(
        event=event,
        source_id="logical-camera",
        connection_generation=int(event == "source_reconnected"),
        attempt=1,
        disconnection_duration_ms=0,
        reason="test",
    )


def test_disconnect_fences_old_frames_and_restores_preferred_leader(pipeline):
    events = Events()
    events.events = Log()
    resume = threading.Event()
    follow = threading.Event()
    harness = OperatorHarness(
        _definition(leader=["left", "right"]),
        {
            "a": [
                emit(value=1.0, pts=1),
                _status("source_disconnected"),
                resume,
                _status("source_reconnected"),
                emit(value=3.0, pts=3),
                UNTIL_STOP,
            ],
            "b": [follow, emit(value=2.0, pts=2), UNTIL_STOP],
        },
        observer=events,
    )
    results = Log()
    run = harness.start(
        {"left": results.append, "right": results.append}, pipeline=pipeline
    )
    try:
        harness.log.wait_for(lambda: harness.log.count("wait", "a") == 1)
        results.wait_for(lambda: len(results) >= 1)
        follow.set()
        results.wait_for(lambda: len(results) >= 2)
        assert [result.rows()[0] for result in results] == [
            {"left": 1.0, "right": None},
            {"left": None, "right": 2.0},
        ]
        resume.set()
        events.events.wait_for(
            lambda: ("pulse_finished", "a", 1, True) in events.events
        )
    finally:
        resume.set()
        follow.set()
        run.stop()
        assert run.wait(WAIT)

    assert len(results) == 3
    assert results[2].rows() == [{"left": 3.0, "right": None}]
    assert [result.pulse.sequence for result in results] == [0, 1, 2]
