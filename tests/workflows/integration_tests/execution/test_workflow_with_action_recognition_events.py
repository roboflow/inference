"""Workflows that alert on and count action ranges of Action Recognition Model v3."""

import json
from collections import Counter

from roboflow_workflows.core_steps.sinks.webhook import v1 as webhook_v1

from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.execution_engine.core import ExecutionEngine
from inference_models import VideoSampling
from tests.workflows.unit_tests.core_steps.models.roboflow.action_recognition.helpers import (
    _FakeActionRecognitionModel,
    _make_frame,
    _model_segment,
)

TOTAL_FRAMES = 60
# Calls fire every two frames over a four-sample window. Two separate falls,
# one of them seen by several overlapping windows, and two separate walks.
MODEL_ANSWERS = [
    [],
    [_model_segment("fall", 2, 3)],
    [_model_segment("fall", 1, 3)],
    [_model_segment("fall", 0, 1), _model_segment("walk", 2, 3)],
    [_model_segment("walk", 1, 3)],
    [],
    [],
    [],
    [],
    [_model_segment("walk", 3, 3)],
    [],
    [],
    [],
    [],
    [_model_segment("fall", 1, 2)],
    [_model_segment("fall", 0, 1)],
]


def _action_step(version: str) -> dict:
    step = {
        "type": f"roboflow_core/roboflow_action_recognition_model@{version}",
        "name": "actions",
        "images": "$inputs.image",
        "model_id": "my-actions/1",
        "stride_seconds": 0.5,
    }

    return step


ALERT_ON_NEW_FALL = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        _action_step("v3"),
        {
            "type": "roboflow_core/continue_if@v1",
            "name": "new_fall",
            "condition_statement": {
                "type": "StatementGroup",
                "statements": [
                    {
                        "type": "BinaryStatement",
                        "left_operand": {"type": "StaticOperand", "value": ["fall"]},
                        "comparator": {"type": "any in (Sequence)"},
                        "right_operand": {
                            "type": "DynamicOperand",
                            "operand_name": "new_actions",
                            "operations": [
                                {
                                    "type": "ActionRecognitionPredictionsPropertyExtract",
                                    "property_name": "class_name",
                                }
                            ],
                        },
                    }
                ],
            },
            "evaluation_parameters": {"new_actions": "$steps.actions.new_actions"},
            "next_steps": ["$steps.alert"],
        },
        {
            "type": "roboflow_core/webhook_sink@v1",
            "name": "alert",
            "url": "https://alerts.example.com/hook",
            "method": "POST",
            "json_payload": {"actions": "$steps.actions.new_actions"},
            "json_payload_operations": {
                "actions": [{"type": "ActionRecognitionPredictionsToDictionaries"}]
            },
            "fire_and_forget": False,
            "cooldown_seconds": 0,
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "alert", "selector": "$steps.alert.message"},
        {
            "type": "JsonField",
            "name": "completed",
            "selector": "$steps.actions.completed_actions",
        },
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.actions.predictions",
        },
    ],
}

COUNT_COMPLETED_ACTIONS = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        _action_step("v3"),
        {
            "type": "roboflow_core/data_aggregator@v1",
            "name": "counts",
            "data": {"actions": "$steps.actions.completed_actions"},
            "data_operations": {
                "actions": [
                    {
                        "type": "ActionRecognitionPredictionsPropertyExtract",
                        "property_name": "class_name",
                    }
                ]
            },
            "aggregation_mode": {"actions": ["values_counts"]},
            "interval": TOTAL_FRAMES,
            "interval_unit": "runs",
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "counts", "selector": "$steps.counts.*"},
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.actions.predictions",
        },
    ],
}


class _ModelsProvider:
    def __init__(self, responses):
        self.model = _FakeActionRecognitionModel(responses=responses)
        self.model.video_sampling = VideoSampling(
            window_seconds=2.0, sample_fps=2.0, min_frames=1
        )

    def load_action_recognition_model(self, model_id, api_key=None):
        return self.model


def _run_video(workflow_definition: dict, *, responses=None) -> list:
    if responses is None:
        responses = MODEL_ANSWERS

    engine = ExecutionEngine.init(
        workflow_definition=workflow_definition,
        init_parameters={
            "workflows_core.model_manager": _ModelsProvider(responses),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            "workflows_core.background_tasks": None,
            "workflows_core.thread_pool_executor": None,
        },
    )
    results = [
        engine.run(
            runtime_parameters={
                "image": [
                    _make_frame(
                        frame_number,
                        comes_from_video_file=True,
                        total_frames=TOTAL_FRAMES,
                    )
                ]
            },
            serialize_results=True,
        )[0]
        for frame_number in range(1, TOTAL_FRAMES + 1)
    ]

    return results


def _capture_webhook_bodies(monkeypatch) -> list:
    bodies = []

    class _Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def close(self):
            pass

    class _Adapter:
        def __init__(self, *, allow_non_global_addresses):
            pass

        def send(self, request, **kwargs):
            # The request is fully prepared here, so its body is the bytes sent.
            bodies.append(request.body)
            return _Response()

        def close(self):
            pass

    monkeypatch.setattr(webhook_v1, "SSRFProtectedHTTPAdapter", _Adapter)
    monkeypatch.setattr(
        webhook_v1, "ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES", False
    )

    return bodies


def test_alert_workflow_sends_json_for_two_separate_falls(monkeypatch) -> None:
    # given
    bodies = _capture_webhook_bodies(monkeypatch)

    # when
    results = _run_video(ALERT_ON_NEW_FALL)

    # then
    timeline = results[-1]["predictions"]["timeline"]
    falls = [entry for entry in timeline if entry["class"] == "fall"]
    assert len(falls) == 2
    assert len(bodies) == len(falls)
    payloads = [json.loads(body) for body in bodies]
    for payload, fall in zip(payloads, falls):
        (sent,) = [entry for entry in payload["actions"] if entry["class"] == "fall"]
        # The alert carries the range as it first appeared; it can grow later.
        assert sent["start_frame_idx"] >= fall["start_frame_idx"]
        assert sent["end_frame_idx"] <= fall["end_frame_idx"]
    sent_messages = [result["alert"] for result in results if result["alert"]]
    assert sent_messages == ["Notification sent successfully"] * len(falls)


def test_webhook_groups_new_ranges_by_frame_even_when_they_later_merge(monkeypatch):
    bodies = _capture_webhook_bodies(monkeypatch)
    # Frames 3 and 5 trigger separate alerts before frame 7 joins the ranges.
    # Frame 15 reports two more ranges in a single call.
    responses = [
        [_model_segment("fall", 0, 0)],
        [_model_segment("fall", 2, 2)],
        [_model_segment("fall", 0, 2)],
        [],
        [],
        [],
        [_model_segment("fall", 0, 0), _model_segment("fall", 3, 3)],
    ]

    results = _run_video(ALERT_ON_NEW_FALL, responses=responses)

    assert [i for i, row in enumerate(results, 1) if row["alert"]] == [3, 5, 15]
    assert [
        [entry["start_frame_idx"] for entry in json.loads(body)["actions"]]
        for body in bodies
    ] == [[1], [5], [9, 15]]
    assert [
        (i, entry["start_frame_idx"], entry["end_frame_idx"])
        for i, row in enumerate(results, 1)
        for entry in row["completed"]
    ] == [(15, 1, 5), (19, 9, 9), (25, 15, 15)]


def test_aggregator_counts_completed_actions_like_the_final_timeline() -> None:
    # when
    results = _run_video(COUNT_COMPLETED_ACTIONS)

    # then
    timeline = results[-1]["predictions"]["timeline"]
    expected = Counter(entry["class"] for entry in timeline)
    assert expected == {"fall": 2, "walk": 2}
    assert results[-1]["counts"]["actions_values_counts"] == expected


def test_v3_predictions_match_the_v2_workflow() -> None:
    # given
    v2_definition = {
        "version": "1.0",
        "inputs": COUNT_COMPLETED_ACTIONS["inputs"],
        "steps": [_action_step("v2")],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.actions.predictions",
            }
        ],
    }

    # when
    v2_results = _run_video(v2_definition)
    v3_results = _run_video(COUNT_COMPLETED_ACTIONS)

    # then
    for v2_result, v3_result in zip(v2_results, v3_results):
        v2_predictions = dict(v2_result["predictions"])
        v3_predictions = dict(v3_result["predictions"])
        v2_predictions.pop("stream_generation")
        v3_predictions.pop("stream_generation")
        assert v3_predictions == v2_predictions


def test_completed_actions_route_to_individual_webhooks_and_cycle_checks(monkeypatch):
    bodies = _capture_webhook_bodies(monkeypatch)
    inputs = dict(image="$inputs.image", predictions="$steps.actions.predictions")
    workflow = {
        "version": "1.0",
        "inputs": COUNT_COMPLETED_ACTIONS["inputs"],
        "steps": [
            _action_step("v3"),
            dict(
                type="roboflow_core/video_clip_recorder@v1",
                name="recorder",
                image="$inputs.image",
            ),
            dict(
                type="roboflow_core/for_each_action@v1",
                name="each",
                anchor="$steps.recorder.anchor",
                actions="$steps.actions.completed_actions",
                class_filter=["walk"],
                **inputs,
            ),
            dict(
                type="roboflow_core/action_sequence_validator@v1",
                name="sop",
                completed_actions="$steps.actions.completed_actions",
                expected_sequence=["fall", "inspect", "walk"],
                **inputs,
            ),
            dict(
                ALERT_ON_NEW_FALL["steps"][-1],
                json_payload={"event": "$steps.each.event_key"},
                json_payload_operations={},
            ),
            dict(
                type="roboflow_core/continue_if@v1",
                name="on_violation",
                evaluation_parameters={"failed": "$steps.sop.has_violation"},
                condition_statement={
                    "type": "StatementGroup",
                    "statements": [
                        {
                            "type": "UnaryStatement",
                            "operand": {
                                "type": "DynamicOperand",
                                "operand_name": "failed",
                            },
                            "operator": {"type": "(Boolean) is True"},
                        }
                    ],
                },
                next_steps=["$steps.report"],
            ),
            dict(
                ALERT_ON_NEW_FALL["steps"][-1],
                name="report",
                json_payload={"cycle": "$steps.sop.cycle_record"},
                json_payload_operations={},
            ),
        ],
        "outputs": [
            dict(type="JsonField", name=name, selector=f"$steps.{selector}")
            for name, selector in [
                ("records", "sop.cycle_record"),
                ("events", "each.event_key"),
                ("alert", "alert.message"),
                ("report", "report.message"),
            ]
        ],
    }
    results = _run_video(workflow)
    events = [key for result in results for key in result["events"]]
    records = [record for result in results for record in result["records"] if record]
    assert len(set(events)) == 2
    payloads = [json.loads(body) for body in bodies]
    assert [p["event"] for p in payloads if "event" in p] == events
    assert [p["cycle"] for p in payloads if "cycle" in p] == records[:1]
    assert [r["status"] for r in records] == ["violation", "review"]
    assert records[0]["missing_steps"] == ["inspect"]
