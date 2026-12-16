"""Exercise Decision Model through the engine, including real video capture."""

import base64
import io
import json
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.video_clips.admission import default_budget
from roboflow_workflows.core_steps.common.video_clips.capture import (
    ClipAnchor,
    PendingCapture,
)
from roboflow_workflows.core_steps.models.foundation.decision_model._clips import (
    _read_clip,
)
from roboflow_workflows.core_steps.models.foundation.decision_model.v1 import (
    BlockManifest,
)
from roboflow_workflows.errors import StepExecutionError
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

STEP = {
    "type": "roboflow_core/decision_model@v1",
    "name": "check",
    "media": "$inputs.image",
    "question": "Is the package damaged?",
}
GEMINI = "gemini-decision-2"
IMAGE = np.zeros((48, 64, 3), dtype=np.uint8)


def _engine(
    client,
    *,
    step=STEP,
    outputs=("decision", "error_status"),
    before=(),
    after=(),
    **init,
):
    return ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "steps": [*before, step, *after],
            "outputs": [
                {"type": "JsonField", "name": name, "selector": f"$steps.check.{name}"}
                for name in outputs
            ]
            + (
                [
                    {
                        "type": "JsonField",
                        "name": "routed",
                        "selector": "$steps.route.output",
                    }
                ]
                if after
                else []
            ),
        },
        init_parameters={
            "workflows_core.api_key": "rf-test",
            "workflows_core.platform_client": client,
            **init,
        },
    )


@pytest.mark.parametrize("model", ["gpt-6-luna", GEMINI])
def test_predicate_controls_branch_per_image_at_threshold(model):
    client = RecordingPlatformClient()

    def respond(**kwargs):
        payload = kwargs["payload"]
        request = payload["input"]
        if model == GEMINI:
            jpeg = request[0]["data"]
            assert payload["questions"]["result"]["type"] == "noul"
            assert json.loads(request[1]["text"]) == {"line": 5}
        else:
            content = request[0]["content"]
            jpeg = content[0]["image_url"].split(",")[1]
            assert payload["questions"][0]["type"] == "predicate"
            assert json.loads(content[1]["text"]) == {"line": 5}

        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(jpeg), np.uint8), cv2.IMREAD_COLOR
        )
        p = 0.8 if image.mean() > 127 else 0.79
        if model == GEMINI:
            return {
                "answers": {"result": {"type": "noul", "noul": p}},
                "usage": {"total_input_tokens": 91, "total_output_tokens": 0},
            }

        return {
            "answers": [{"type": "predicate", "probability": p}],
            "usage": {"input_tokens": 91, "output_tokens": 0},
        }

    client.post_mock.side_effect = respond
    engine = _engine(
        client,
        step={**STEP, "model_version": model, "threshold": 0.8, "context": {"line": 5}},
        outputs=("decision", "probability", "input_tokens", "output_tokens"),
        after=[
            {
                "type": "roboflow_core/continue_if@v1",
                "name": "gate",
                "evaluation_parameters": {"damage": "$steps.check.decision"},
                "condition_statement": {
                    "type": "StatementGroup",
                    "statements": [
                        {
                            "type": "UnaryStatement",
                            "operand": {
                                "type": "DynamicOperand",
                                "operand_name": "damage",
                            },
                            "operator": {"type": "(Boolean) is True"},
                        }
                    ],
                },
                "next_steps": ["$steps.route"],
            },
            {
                "type": "roboflow_core/property_definition@v1",
                "name": "route",
                "data": "$steps.check.probability",
                "operations": [],
            },
        ],
    )
    try:
        results = engine.run(runtime_parameters={"image": [IMAGE, 255 - IMAGE]})
    finally:
        engine.close()

    assert results == [
        {
            "decision": False,
            "probability": 0.79,
            "input_tokens": 91,
            "output_tokens": 0,
            "routed": None,
        },
        {
            "decision": True,
            "probability": 0.8,
            "input_tokens": 91,
            "output_tokens": 0,
            "routed": 0.8,
        },
    ]
    provider = "gemini" if model == GEMINI else "openai"
    for post in client.posts:
        assert post["endpoint"] == f"apiproxy/{provider}/decisions"
        assert post["api_key"] == "rf-test"
        assert (
            post["payload"]["google_api_key" if model == GEMINI else "openai_api_key"]
            == "rf_key:account"
        )


@pytest.mark.parametrize("model", ["gpt-6-luna", GEMINI])
@pytest.mark.parametrize("kind", ["choice", "score"])
def test_choice_and_score_share_outputs_across_models(model, kind):
    options = ["minor", "severe"]
    answer = {"type": kind, "confidence": 0.6}
    answer.update({"choice": "severe"} if kind == "choice" else {"score": 0.8})
    if model == GEMINI:
        answer["probabilities"] = (
            {"minor": 0.2, "severe": 0.8} if kind == "choice" else {"0": 0.2, "1": 0.8}
        )
        answers = {"result": answer}
    else:
        key = "value" if kind == "choice" else "label"
        answer["probabilities"] = [
            {key: "minor", "probability": 0.2},
            {key: "severe", "probability": 0.8},
        ]
        answers = [answer]
    client = RecordingPlatformClient(post_response={"answers": answers})
    expected = {"probabilities": {"minor": 0.2, "severe": 0.8}, "error_status": False}
    expected.update(
        {"choice": "severe", "probability": 0.8} if kind == "choice" else {"score": 0.8}
    )
    engine = _engine(
        client,
        step={
            **STEP,
            "model_version": model,
            "question_type": kind,
            "options": options,
        },
        outputs=tuple(expected),
    )
    try:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [expected]
    finally:
        engine.close()
    questions = client.posts[0]["payload"]["questions"]
    if model == GEMINI:
        assert questions["result"]["criteria"] == (
            {"minor": "minor", "severe": "severe"} if kind == "choice" else options
        )
    else:
        assert questions[0]["choices" if kind == "choice" else "levels"] == [
            {key: label} for label in options
        ]


@pytest.mark.parametrize("choice", ["minor", "severe"])
def test_choice_routes_to_the_matching_switch_case(choice):
    client = RecordingPlatformClient(
        post_response={
            "answers": {
                "result": {
                    "type": "choice",
                    "choice": choice,
                    "probabilities": {
                        label: float(label == choice) for label in ("minor", "severe")
                    },
                }
            }
        }
    )
    engine = _engine(
        client,
        step={
            **STEP,
            "model_version": GEMINI,
            "question_type": "choice",
            "options": ["minor", "severe"],
        },
        outputs=("choice",),
        after=[
            {
                "type": "roboflow_core/switch_case@v1",
                "name": "severity",
                "value": "$steps.check.choice",
                "cases": {"severe": "$steps.route"},
            },
            {
                "type": "roboflow_core/property_definition@v1",
                "name": "route",
                "data": "$steps.check.choice",
                "operations": [],
            },
        ],
    )
    try:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"choice": choice, "routed": "severe" if choice == "severe" else None}
        ]
    finally:
        engine.close()


@pytest.mark.parametrize(
    "model,key", [("gpt-6-luna", "AIza-test"), (GEMINI, "sk-test")]
)
@patch(
    "roboflow_workflows.core_steps.models.foundation.openai_decisions.v1._get_openai_client"
)
def test_switching_model_does_not_send_known_key_to_another_provider(
    get_client, model, key, requests_mock
):
    client = RecordingPlatformClient()
    engine = _engine(client, step={**STEP, "model_version": model, "api_key": key})
    try:
        with pytest.raises(StepExecutionError):
            engine.run(runtime_parameters={"image": [IMAGE]})
    finally:
        engine.close()
    get_client.assert_not_called()
    assert not requests_mock.called
    assert not client.posts


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "refusal"},
        {"type": "predicate", "probability": -0.1},
        {"type": "predicate", "probability": float("nan")},
        {"type": "predicate", "probability": True},
        None,
    ],
)
def test_refusal_or_invalid_probability_is_not_false(answer):
    engine = _engine(RecordingPlatformClient(post_response={"answers": [answer]}))
    try:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"decision": None, "error_status": True}
        ]
    finally:
        engine.close()


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "score", "score": 2.1, "probabilities": {"0": 0.1, "1": 0.9}},
        {"type": "score", "score": 0.9, "probabilities": {"0": 0.1, "2": 0.9}},
        {"type": "choice", "choice": "unknown", "probabilities": {"a": 0.8, "b": 0.2}},
        {"type": "choice", "choice": "a", "probabilities": {"a": 0.8}},
    ],
)
def test_incomplete_or_invalid_distribution_is_an_error(answer):
    client = RecordingPlatformClient(post_response={"answers": {"result": answer}})
    kind = answer["type"]
    engine = _engine(
        client,
        step={
            **STEP,
            "model_version": GEMINI,
            "question_type": kind,
            "options": ["a", "b"],
        },
        outputs=(kind, "probabilities", "error_status"),
    )
    try:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {kind: None, "probabilities": None, "error_status": True}
        ]
    finally:
        engine.close()


@patch(
    "roboflow_workflows.core_steps.models.foundation.openai_decisions.v1._get_openai_client"
)
def test_direct_openai_uses_decisions_sdk_without_managed_proxy(get_client):
    sdk = get_client.return_value
    sdk.decisions.create.return_value.to_dict.return_value = {
        "answers": [{"type": "predicate", "probability": 0.5}]
    }
    client = RecordingPlatformClient()
    engine = _engine(client, step={**STEP, "api_key": "sk-test"})
    try:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"decision": True, "error_status": False}
        ]
    finally:
        engine.close()

    get_client.assert_called_once_with("sk-test")
    assert sdk.decisions.create.call_args.kwargs["model"] == "gpt-6-luna"
    assert not client.posts


@pytest.mark.parametrize("options", [[], ["one"], ["a", "a"], ["", "b"], [" a", "b"]])
def test_invalid_options_rejected_at_compile_time(options):
    with pytest.raises(ValidationError):
        BlockManifest(**STEP, question_type="choice", options=options)


def test_gemini_direct_key_stays_out_of_url_and_payload(requests_mock):
    client = RecordingPlatformClient()
    upstream = requests_mock.post(
        "https://generativelanguage.googleapis.com/v1beta/decisions",
        json={"answers": {"result": {"type": "noul", "noul": 0.99}}},
    )
    engine = _engine(
        client, step={**STEP, "model_version": GEMINI, "api_key": "direct-test-key"}
    )
    try:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"decision": True, "error_status": False}
        ]
    finally:
        engine.close()
    assert not client.posts
    assert upstream.last_request.headers["x-goog-api-key"] == "direct-test-key"
    assert (
        "direct-test-key" not in upstream.last_request.text + upstream.last_request.url
    )


@pytest.mark.parametrize("partial,size", [("stalled", 16), (None, 15 * 1024 * 1024)])
def test_unusable_clip_releases_capture_and_budget_without_reading_bytes(partial, size):
    now = datetime.now()
    capture = PendingCapture(
        capture_id="test",
        video_identifier="test",
        backend="x264",
        requested_window=(now - timedelta(seconds=5), now),
        available_from=None,
        estimated_size_bytes=16,
    )
    artifact = Mock(size_bytes=size)
    artifact.report.partial = partial
    capture.future.set_result(artifact)
    anchor = ClipAnchor(
        recorder_step="recorder",
        video_identifier="test",
        frame_timestamp=now,
        frame_number=10,
        availability="ok",
        label="test",
        pre_roll_seconds=5,
        post_roll_seconds=2,
        _capture=Mock(return_value=capture),
    )
    before = default_budget().usage()

    assert _read_clip(anchor) is None

    assert capture.released
    artifact.release.assert_called_once()
    artifact.read_bytes.assert_not_called()
    assert default_budget().usage().pending_captures == before.pending_captures
    assert default_budget().usage().ticket_bytes == before.ticket_bytes


@pytest.mark.parametrize("enabled", [False, True])
def test_recorded_mp4_reaches_gemini_without_waiting_for_a_future_frame(
    monkeypatch, enabled
):
    av = pytest.importorskip("av")
    monkeypatch.setattr(
        "roboflow_workflows.core_steps.fusion.video_clip_recorder.v1.WORKFLOWS_VIDEO_CLIP_RECORDING_ENABLED",
        enabled,
    )
    client = RecordingPlatformClient(
        post_response={"answers": {"result": {"type": "noul", "noul": 0.9}}}
    )
    engine = _engine(
        client,
        step={**STEP, "model_version": GEMINI, "media": "$steps.recorder.anchor"},
        before=[
            {
                "type": "roboflow_core/video_clip_recorder@v1",
                "name": "recorder",
                "image": "$inputs.image",
            },
            {
                "type": "roboflow_core/rate_limiter@v2",
                "name": "limit",
                "depends_on": "$steps.recorder.anchor",
                "video_reference_image": "$inputs.image",
                "cooldown_seconds": 0.2,
                "next_steps": ["$steps.check"],
            },
        ],
        **{"workflows_core.host_manages_block_lifecycle": True},
    )
    start = datetime.now()
    try:
        for index in range(3):
            result = engine.run(
                runtime_parameters={
                    "image": [
                        {
                            "type": "numpy_object",
                            "value": IMAGE + index * 100,
                            "video_metadata": {
                                "video_identifier": "test",
                                "frame_number": index + 1,
                                "frame_timestamp": (
                                    start + timedelta(seconds=index / 10)
                                ).isoformat(),
                                "fps": 10,
                                "comes_from_video_file": True,
                            },
                        }
                    ]
                }
            )
            if index == 0:
                # The triggering frame is never passed off as a clip.
                assert result == [{"decision": None, "error_status": True}]
                assert not client.posts
            elif index == 1:
                assert result == [{"decision": None, "error_status": None}]
                assert not client.posts
    finally:
        engine.close()

    if not enabled:
        assert not client.posts
        assert result == [{"decision": None, "error_status": True}]
        return

    assert result == [{"decision": True, "error_status": False}]
    assert len(client.posts) == 1
    part = client.posts[-1]["payload"]["input"][0]
    assert (part["type"], part["mime_type"]) == ("video", "video/mp4")
    with av.open(io.BytesIO(base64.b64decode(part["data"]))) as video:
        frames = [
            frame.to_ndarray(format="bgr24").mean() for frame in video.decode(video=0)
        ]
        assert frames == pytest.approx([0, 100], abs=5)
