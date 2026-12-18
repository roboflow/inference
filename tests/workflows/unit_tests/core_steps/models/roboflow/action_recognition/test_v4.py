"""Reconcile early action IDs with final ranges across windows and resets."""

import pytest
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v4 import (
    ActionRecognitionModelBlockV4,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v4_tensor import (
    ActionRecognitionModelBlockV4 as TensorActionRecognitionModelBlockV4,
)

from inference_models import ActionRecognitionPrediction

from .helpers import _make_frame, _model_segment, _run, make_block


@pytest.mark.parametrize(
    "block_type", [ActionRecognitionModelBlockV4, TensorActionRecognitionModelBlockV4]
)
def test_merges_follow_the_first_issued_id_through_a_chain(block_type):
    # The first range starts last in video time. The other two join each
    # other first, then join the oldest ID on the final file frame.
    block, _ = make_block(
        block_type,
        responses=[
            [],
            [],
            [],
            [],
            [_model_segment("walk", 5, 5)],
            [_model_segment("walk", 0, 0), _model_segment("walk", 2, 2)],
            [_model_segment("walk", 0, 2)],
            [_model_segment("walk", 2, 5)],
        ],
    )
    events = []
    for number in range(1, 18):
        frame = _make_frame(number, comes_from_video_file=True, total_frames=17)
        output = _run(block, frame, window_seconds=5.0)
        events.extend(output["action_events"])

    a, b, c, first_merge, last_merge, final = events
    assert [event["start_frame_idx"] for event in (a, b, c)] == [11, 1, 5]
    assert len({event["event_id"] for event in (a, b, c)}) == 3
    assert [
        (event["type"], event["event_id"], event["merged_into"])
        for event in (first_merge, last_merge)
    ] == [
        ("merged", c["event_id"], b["event_id"]),
        ("merged", b["event_id"], a["event_id"]),
    ]
    assert final == {**a, "type": "completed", "start_frame_idx": 1}
    assert output["action_events"] == [last_merge, final]


def test_widening_and_score_changes_preserve_the_id_and_first_observation():
    block, _ = make_block(
        ActionRecognitionModelBlockV4,
        responses=[
            [_model_segment("walk", 0, 0)],
            [_model_segment("walk", 0, 2)],
            [ActionRecognitionPrediction(0, 2, "walk", confidence=0.9)],
        ],
    )
    events = []
    for number in range(1, 8):
        frame = _make_frame(number, comes_from_video_file=True, total_frames=7)
        events.extend(_run(block, frame, window_seconds=2.0)["action_events"])

    first, final = events
    assert first["end_frame_idx"] == 1
    assert "confidence" not in first
    assert final == {
        **first,
        "type": "completed",
        "end_frame_idx": 5,
        "confidence": 0.9,
    }


def test_concurrent_streams_and_a_rollback_keep_original_ids():
    block, _ = make_block(
        ActionRecognitionModelBlockV4,
        responses=[[_model_segment("walk")]] * 3,
    )
    ids = []
    for video in ("one", "two", "one"):
        outputs = [
            _run(block, _make_frame(number, video_id=video)) for number in range(1, 4)
        ]
        if len(ids) == 2:
            (old,) = outputs[0]["action_events"]
            assert (old["type"], old["event_id"]) == ("completed", ids[0])

        (started,) = outputs[-1]["action_events"]
        ids.append(started["event_id"])

    assert len(set(ids)) == 3
    (other,) = _run(block, _make_frame(1, video_id="two"))["action_events"]
    assert (other["type"], other["event_id"]) == ("completed", ids[1])


@pytest.mark.parametrize("corrected", [True, False])
def test_extra_frames_can_redirect_ids_after_an_early_file_end(corrected):
    block, _ = make_block(
        ActionRecognitionModelBlockV4,
        responses=[
            [_model_segment("walk", 0, 0)],
            [_model_segment("walk", 2, 2)],
            [_model_segment("walk", 0, 2)],
        ],
    )
    events = []
    for number in range(1, 14):
        frame = _make_frame(
            number,
            comes_from_video_file=True,
            total_frames=13 if corrected and number > 3 else 3,
        )
        events.extend(_run(block, frame, window_seconds=2.0)["action_events"])

    first, completed, second, *later, merge = events
    assert completed == {**first, "type": "completed"}
    assert later == ([] if corrected else [{**second, "type": "completed"}])
    assert merge == {
        **second,
        "type": "merged",
        "merged_into": first["event_id"],
        "start_frame_idx": 1,
    }


def test_rejected_window_cannot_partially_change_an_open_range():
    block, _ = make_block(
        ActionRecognitionModelBlockV4,
        responses=[
            [_model_segment("walk")],
            [
                _model_segment("walk", 0, 2),
                ActionRecognitionPrediction(2, 2, "walk", confidence=1.1),
            ],
            [_model_segment("walk", 0, 3)],
        ],
    )
    events = []
    for number in range(1, 8):
        frame = _make_frame(number, comes_from_video_file=True, total_frames=7)
        if number == 5:
            with pytest.raises(ValueError, match="confidence"):
                _run(block, frame, window_seconds=2.0)
            continue

        events.extend(_run(block, frame, window_seconds=2.0)["action_events"])

    first, final = events
    assert final == {**first, "type": "completed", "end_frame_idx": 7}
