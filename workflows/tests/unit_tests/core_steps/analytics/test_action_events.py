"""Stream-level tests for the two action event blocks."""

from types import SimpleNamespace

import pytest
from roboflow_workflows.core_steps.analytics.action_events.for_each import (
    ForEachActionBlockV1,
)
from roboflow_workflows.core_steps.analytics.action_events.sequence import (
    ActionSequenceValidatorBlockV1,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.entities import (
    ActionRecognitionPrediction,
    ActionRecognitionResult,
)


def _events(labels, start=1):
    return [
        ActionRecognitionPrediction(
            class_name=name, start_frame_idx=i, end_frame_idx=i, class_id=1
        )
        for i, name in enumerate(labels, start)
    ]


def _frame(number, video="a"):
    return SimpleNamespace(
        video_metadata=SimpleNamespace(
            video_identifier=video, frame_number=number, comes_from_video_file=False
        )
    )


def _context(generation="g", coverage=((1, 100),)):
    return ActionRecognitionResult(
        timeline=[],
        analyzed_from_frame=coverage[-1][0],
        analyzed_until_frame=coverage[-1][1],
        stream_generation=generation,
        source_fps=2,
        covered_frame_ranges=coverage,
    )


def _run(
    block,
    labels="",
    *,
    number=20,
    video="a",
    context=None,
    reset=False,
    strict=True,
    start=1,
    seconds=45
):
    return block.run(
        image=[_frame(number, video)],
        completed_actions=[list(reversed(_events(labels, start)))],
        predictions=[context or _context()],
        expected_sequence=list("ABCD"),
        strict_order=strict,
        max_cycle_duration_seconds=seconds,
        reset=reset,
    )[0]


def test_multi_cycle_finish_order_retries_and_pulses():
    block = ActionSequenceValidatorBlockV1()
    passed, missing, early = _run(block, "ABBCDABDACBD")
    assert passed["cycle_record"]["status"] == "pass"
    assert passed["cycle_record"]["duration_seconds"] == 2.5
    assert missing["missing_steps"] == ["C"]
    assert early["out_of_order_steps"] == ["C"]
    assert [r["has_violation"] for r in [passed, missing, early]] == [False, True, True]
    assert _run(block) == [
        dict(
            cycle_completed=False,
            has_violation=False,
            summary="",
            cycle_record={},
            missing_steps=[],
            out_of_order_steps=[],
        )
    ]
    assert (
        _run(block, "ACBD", start=15, strict=False)[0]["cycle_record"]["status"]
        == "pass"
    )


def test_stream_isolation_gaps_and_resets():
    block = ActionSequenceValidatorBlockV1()
    _run(block, "AB", number=3)
    _run(block, "A", number=3, video="b")
    assert not _run(block, number=4)[0]["cycle_completed"]
    assert _run(block, "CD", start=3)[0]["cycle_record"]["status"] == "pass"
    gap = _run(
        block, "D", start=6, video="b", context=_context(coverage=((1, 2), (5, 20)))
    )[0]
    assert gap["cycle_record"]["status"] == "review"
    assert not gap["has_violation"] and not gap["missing_steps"]
    _run(block, "A", start=8)
    old = _run(block, "AD", context=_context("new"), number=2)[0]["cycle_record"]
    assert old["stream_generation"] == "g" and old["reason"] == "stream reset"
    assert not _run(block, "A", reset=True, number=5, context=_context("new"))[0][
        "cycle_completed"
    ]
    assert not _run(block, "AD", start=5, context=_context("new"))[0]["cycle_completed"]


def test_timeout_on_unrelated_action_and_restart():
    block = ActionSequenceValidatorBlockV1()
    first, second, third = _run(block, "AAXXXZAD", seconds=2)
    assert [row["cycle_record"]["reason"] for row in (first, second)] == [
        "new start",
        "timeout",
    ]
    assert second["cycle_record"]["end_frame_idx"] == 5
    assert third["missing_steps"] == ["B", "C"]


def test_two_actions_share_anchor_but_have_distinct_keys_and_skip_transition():
    block = ForEachActionBlockV1()
    frame = _frame(5)
    frame.video_metadata.frame_timestamp = None
    anchor = frame.video_metadata
    rows, transition = block.run(
        image=[frame, frame],
        actions=[_events("ABB"), _events("B")],
        predictions=[_context(), _context("next")],
        class_filter=["B"],
        anchor=[anchor, anchor],
    )
    assert [r["start_frame_idx"] for r in rows] == [2, 3]
    assert len({r["event_key"] for r in rows}) == 2
    assert all(r["anchor"] is anchor for r in rows)
    assert transition == []


@pytest.mark.parametrize(
    "selector,labels",
    [
        ("$steps.ar.new_actions", "ABC"),
        ("$steps.other.completed_actions", "ABC"),
        ("$steps.ar.completed_actions", "ABA"),
        ("$steps.ar.completed_actions", "ABBC"),
    ],
)
def test_invalid_sources_or_boundaries(selector, labels):
    with pytest.raises(ValueError):
        ActionSequenceValidatorBlockV1.get_manifest()(
            type="roboflow_core/action_sequence_validator@v1",
            name="check",
            image="$inputs.image",
            predictions="$steps.ar.predictions",
            completed_actions=selector,
            expected_sequence=list(labels),
        )


def test_reset_discards_partial_cycle_without_reusing_closed_cycle_id():
    block = ActionSequenceValidatorBlockV1()
    assert _run(block, "ABCDA", number=6)[0]["cycle_record"]["cycle_id"] == 1
    assert not _run(block, number=7, reset=True)[0]["cycle_completed"]
    (second,) = _run(block, "ADABCD", start=7)
    assert second["cycle_record"]["cycle_id"] == 2
    assert second["cycle_record"]["status"] == "pass"


def test_simultaneous_steps_require_review_even_with_complete_coverage():
    events = _events("ABCD")
    events[2].start_frame_idx = events[2].end_frame_idx = 2
    (rows,) = ActionSequenceValidatorBlockV1().run(
        image=[_frame(5)],
        predictions=[_context()],
        completed_actions=[events],
        expected_sequence=list("ABCD"),
        strict_order=True,
        max_cycle_duration_seconds=45,
        reset=False,
    )
    assert rows[0]["cycle_record"]["reason"] == "ambiguous order"
    assert not rows[0]["has_violation"]


def test_pre_reset_completion_cannot_time_out_a_fresh_cycle():
    block = ActionSequenceValidatorBlockV1()
    _run(block, number=5, reset=True)
    _run(block, "A", start=6, number=7, seconds=2)
    stale = _events("D", start=5)
    stale[0].end_frame_idx = 10
    (rows,) = block.run(
        image=[_frame(10)],
        predictions=[_context()],
        completed_actions=[stale],
        expected_sequence=list("ABCD"),
        strict_order=True,
        max_cycle_duration_seconds=2,
        reset=False,
    )
    assert not rows[0]["cycle_completed"]
    (row,) = _run(block, "BCD", start=7, number=11, seconds=2)
    assert row["cycle_record"]["status"] == "pass"
