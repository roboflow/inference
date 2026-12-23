"""Ordered clock negotiation, live deadlines and reconnect boundaries."""

import pytest
from roboflow_workflows.v2.data.batch import EntryLayout, EntryMetadata, TemporalContext
from roboflow_workflows.v2.engine.errors import OperatorError, ParamsValidationError
from roboflow_workflows.v2.engine.execution.entries import scalar_entry
from roboflow_workflows.v2.engine.operators import OperatorInput, spec_of_operator
from roboflow_workflows.v2.engine.operators.alignment import Align

from .test_operators import FLOAT, arrive, at, payloads


def _align(**settings):
    spec = spec_of_operator(Align)
    params = spec.validate_params(settings)
    inputs = [
        OperatorInput(name, "input", EntryLayout(), (FLOAT,))
        for name in ("front", "back")
    ]
    spec.plan_ports("pair", params, inputs)
    return Align(name="pair", params=params, inputs=inputs)


def _sample(name, ms, *, media=None, clock="video", capture=None):
    context = TemporalContext(
        observed_coverage=at(ms, clock="engine.monotonic"),
        media_coverage=at(media, clock=clock) if media is not None else None,
        capture_coverage=at(capture, clock="site") if capture is not None else None,
    )
    entry = scalar_entry(ms, metadata=EntryMetadata(temporal={(): context}))
    return arrive(name, entry, ms)


def test_selects_first_common_clock_with_preference_tolerance():
    op = _align(
        align_by=["capture", {"source": "media", "tolerance_ms": 0}, "observation"],
        tolerance_ms=10,
    )
    assert not op.push([_sample("front", 1, capture=1, media=100)])
    assert payloads(op.push([_sample("back", 81, media=100)])) == [
        {"front": 1, "back": 81}
    ]
    events = op.drain_events()
    assert [name for name, _ in events] == [
        "alignment_initialized",
        "alignment_degraded",
    ]
    assert events[0][1]["timestamp_source"] == "media"
    assert events[0][1]["clock"] == "video"


def test_incompatible_media_origins_fall_back_together():
    op = _align(align_by=["media", "observation"])
    pair = [
        _sample("front", 20, media=100),
        _sample("back", 20, media=150, clock="other"),
    ]
    assert payloads(op.push(pair)) == [{"front": 20, "back": 20}]
    assert op.drain_events()[0][1]["timestamp_source"] == "observation"
    with pytest.raises(OperatorError, match="no common"):
        _align(align_by="media").push(pair)


@pytest.mark.parametrize(
    "settings",
    [
        {"align_by": []},
        {"align_by": ["capture", "capture"]},
        {"align_by": "observation", "coverage": "media"},
        {"leader": []},
        {"leader": ["front", "front"]},
        {"align_by": [{"source": "media", "tolerance_ms": -1}]},
        {"max_wait_ms": True},
        {"on_overflow": "discard"},
    ],
)
def test_bad_configuration(settings):
    with pytest.raises(ParamsValidationError):
        _align(**settings)


@pytest.mark.parametrize("missing", ["drop", "partial"])
def test_deadline_includes_wait_for_initial_negotiation(missing):
    op = _align(align_by=["media", "observation"], max_wait_ms=10, missing=missing)
    assert not op.push([_sample("front", 4)])
    deadline = op.next_deadline_ns()
    assert not op.expire(deadline - 1)
    assert payloads(op.expire(deadline)) == (
        [{"front": 4}] if missing == "partial" else []
    )
    assert op.next_deadline_ns() is None
    assert not op.push([_sample("back", 4)])
    assert not op.expire(deadline + 1)


def test_deadline_keeps_closest_in_tolerance_and_never_revises():
    op = _align(align_by="observation", max_wait_ms=1000, tolerance_ms=30)
    assert not op.push([_sample("front", 20), _sample("back", 23)])
    assert payloads(op.expire(op.next_deadline_ns())) == [{"front": 20, "back": 23}]
    assert not op.push([_sample("back", 51)])


def test_overflow_resolves_oldest_and_keeps_follower_storage_bounded():
    op = _align(
        align_by="observation",
        on_overflow="resolve_oldest",
        max_pending=1,
        missing="partial",
    )
    assert not op.push([_sample("front", 1)])
    assert payloads(op.push([_sample("front", 2)])) == [{"front": 1}]
    assert payloads(op.push([_sample("back", 2)])) == [{"front": 2, "back": 2}]
    op.push([_sample("back", 3)])
    op.push([_sample("back", 4)])
    assert op.counters.evicted >= 1


def test_disconnected_follower_resolves_outstanding_and_return_drops_old_samples():
    op = _align(align_by="observation", missing="partial", tolerance_ms=50)
    assert not op.push([_sample("front", 10), _sample("back", 10)])
    assert payloads(op.source_status(["back"], "source_disconnected")) == [
        {"front": 10, "back": 10}
    ]
    assert payloads(op.push([_sample("front", 20)])) == [{"front": 20}]
    op.source_status(["back"], "source_reconnected")
    assert not op.push([_sample("back", 30)])
    assert not op.push([_sample("front", 30)])
    assert payloads(op.push([_sample("back", 80)])) == [{"front": 30, "back": 30}]
    assert op.drain_events()[-1][0] == "alignment_restored"


@pytest.mark.parametrize("failover", [True, False])
def test_leader_outage_and_return(failover):
    op = _align(
        leader=["front", "back"] if failover else "front",
        align_by="observation",
        missing="partial",
    )
    op.push([_sample("front", 1), _sample("back", 1)])
    op.source_status(["front"], "source_disconnected")
    for ms in range(2, 55):
        assert payloads(op.push([_sample("back", ms)])) == (
            [{"back": ms}] if failover else []
        )
    op.source_status(["front"], "source_reconnected")
    assert payloads(op.push([_sample("back", 60), _sample("front", 60)])) == [
        {"front": 60, "back": 60}
    ]
    changes = [
        data["leader"]
        for event, data in op.drain_events()
        if event == "alignment_reset"
    ]
    assert changes == (["back", "front"] if failover else [])


def test_rollback_on_reconnect_switches_all_inputs_and_flushes_incompatible_frames():
    op = _align(align_by=["media", "observation"], missing="partial")
    op.push([_sample("front", 1, media=100), _sample("back", 2, media=100)])
    op.source_status(["back"], "source_disconnected")
    op.source_status(["back"], "source_reconnected")
    assert not op.push([_sample("back", 5, media=0)])
    assert payloads(op.push([_sample("front", 5, media=150)])) == [
        {"front": 5, "back": 5}
    ]
    resets = [data for event, data in op.drain_events() if event == "alignment_reset"]
    assert len(resets) == 1
    assert resets[0]["timestamp_source"] == "observation"
    assert resets[0]["generation"] == 1


def test_rollback_preserves_other_members_of_the_returning_pulse():
    op = _align(align_by=["media", "observation"])
    op.push([_sample("front", 1, media=100), _sample("back", 2, media=100)])
    op.source_status(["back"], "source_disconnected")
    op.source_status(["back"], "source_reconnected")
    result = op.push([_sample("front", 5, media=150), _sample("back", 5, media=0)])
    assert payloads(result) == [{"front": 5, "back": 5}]


def test_rollback_on_strict_clock_fails():
    op = _align(align_by="media")
    op.push([_sample("front", 1, media=100), _sample("back", 2, media=100)])
    op.source_status(["back"], "source_disconnected")
    op.source_status(["back"], "source_reconnected")
    with pytest.raises(OperatorError, match="no common"):
        op.push([_sample("back", 5, media=0)])
