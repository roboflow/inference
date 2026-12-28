"""Exercise Decision Model through the engine, including real video capture."""

import base64
import io
import json
from contextlib import closing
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
    DecisionModelBlockV1,
)
from roboflow_workflows.errors import RuntimeInputError, StepExecutionError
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
    parameters=(),
    before=(),
    after=(),
    **init,
):
    fields = {name: f"$steps.check.{name}" for name in outputs}
    if after:
        fields["routed"] = "$steps.route.output"

    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                *({"type": "WorkflowParameter", "name": name} for name in parameters),
            ],
            "steps": [*before, step, *after],
            "outputs": [
                {"type": "JsonField", "name": name, "selector": selector}
                for name, selector in fields.items()
            ],
        },
        init_parameters={
            "workflows_core.api_key": "rf-test",
            "workflows_core.platform_client": client,
            **init,
        },
    )

    return closing(engine)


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
            "answers": [{"type": "predicate", "name": "result", "probability": p}],
            "usage": {"input_tokens": 91, "output_tokens": 0},
        }

    client.post_mock.side_effect = respond
    with _engine(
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
    ) as engine:
        results = engine.run(runtime_parameters={"image": [IMAGE, 255 - IMAGE]})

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
        answers = [{**answer, "name": "result"}]
    client = RecordingPlatformClient(post_response={"answers": answers})
    expected = {"probabilities": {"minor": 0.2, "severe": 0.8}, "error_status": False}
    expected.update(
        {"choice": "severe", "probability": 0.8} if kind == "choice" else {"score": 0.8}
    )
    with _engine(
        client,
        step={
            **STEP,
            "model_version": model,
            "question_type": kind,
            "options": options,
        },
        outputs=tuple(expected),
    ) as engine:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [expected]
    questions = client.posts[0]["payload"]["questions"]
    if model == GEMINI:
        assert questions["result"]["criteria"] == (
            {"minor": "minor", "severe": "severe"} if kind == "choice" else options
        )
    else:
        assert questions[0]["choices" if kind == "choice" else "levels"] == [
            {key: label} for label in options
        ]


@pytest.mark.parametrize("model", ["gpt-6-luna", GEMINI])
def test_a_missing_answer_leaves_the_others_in_place(model):
    options = ["intact", "dented"]
    if model == GEMINI:
        answer = {
            "type": "choice",
            "choice": "dented",
            "probabilities": {"intact": 0.1, "dented": 0.9},
        }
        answers = {"question_3": answer, "question_1": None}
    else:
        answer = {
            "type": "choice",
            "choice": "dented",
            "probabilities": [
                {"value": "intact", "probability": 0.1},
                {"value": "dented", "probability": 0.9},
            ],
        }
        answers = [
            {**answer, "name": "question_3"},
            {"type": "refusal", "name": "question_1"},
        ]
    client = RecordingPlatformClient(post_response={"answers": answers})
    step = {
        **STEP,
        "model_version": model,
        "question_type": "choice",
        "question": "$inputs.questions",
        "options": "$inputs.options",
    }
    with _engine(
        client,
        step=step,
        parameters=("questions", "options"),
        outputs=("answers", "choice", "error_status"),
    ) as engine:
        results = engine.run(
            runtime_parameters={
                "image": [IMAGE, IMAGE],
                "questions": ["The lid?", "The base?", "The side?"],
                "options": options,
            }
        )

    missing = {
        "choice": None,
        "probability": None,
        "probabilities": None,
        "error_status": True,
    }
    found = {
        "choice": "dented",
        "probability": 0.9,
        "probabilities": {"intact": 0.1, "dented": 0.9},
        "error_status": False,
    }
    assert results == 2 * [
        {"answers": [missing, missing, found], "choice": None, "error_status": True}
    ]
    assert [len(post["payload"]["questions"]) for post in client.posts] == [3, 3]


@pytest.mark.parametrize("model", ["gpt-6-luna", GEMINI])
@pytest.mark.parametrize(
    "source,media",
    [
        (
            {
                "type": "roboflow_core/buffer@v1",
                "data": "$inputs.image",
                "length": 2,
            },
            "$steps.frames.output",
        ),
        (
            {"type": "roboflow_core/image_stack@v2", "image": "$inputs.image"},
            "$steps.frames.frames",
        ),
    ],
)
def test_list_of_images_shares_one_request_in_order(model, source, media):
    if model == GEMINI:
        answers = {
            "question_1": {"type": "noul", "noul": 0.9},
            "question_2": {"type": "noul", "noul": 0.1},
        }
    else:
        answers = [
            {"type": "predicate", "name": "question_1", "probability": 0.9},
            {"type": "predicate", "name": "question_2", "probability": 0.1},
        ]
    client = RecordingPlatformClient(post_response={"answers": answers})
    step = {
        **STEP,
        "model_version": model,
        "media": media,
        "question": ["Did it move?", "Did it tip over?"],
        "context": {"line": 5},
    }
    with _engine(
        client,
        step=step,
        before=[{**source, "name": "frames"}],
        outputs=("answers", "error_status"),
    ) as engine:
        engine.run(runtime_parameters={"image": [IMAGE]})
        results = engine.run(runtime_parameters={"image": [IMAGE + 200]})

    assert results == [
        {
            "answers": [
                {"decision": True, "probability": 0.9, "error_status": False},
                {"decision": False, "probability": 0.1, "error_status": False},
            ],
            "error_status": False,
        }
    ]
    assert len(client.posts) == 2
    request = client.posts[-1]["payload"]["input"]
    if model == GEMINI:
        parts = request
        jpegs = [part["data"] for part in parts[1:4:2]]
    else:
        parts = request[0]["content"]
        jpegs = [part["image_url"].split(",")[1] for part in parts[1:4:2]]
    assert [part["text"] for part in parts[::2]] == [
        "Frame 1:",
        "Frame 2:",
        '{"line": 5}',
    ]
    brightness = [
        cv2.imdecode(
            np.frombuffer(base64.b64decode(jpeg), np.uint8), cv2.IMREAD_COLOR
        ).mean()
        for jpeg in jpegs
    ]
    assert brightness == pytest.approx([200, 0], abs=5)


def test_batch_of_lists_gets_one_request_per_list():
    client = RecordingPlatformClient()
    client.post_mock.side_effect = lambda **kwargs: {
        "answers": {
            "result": {"type": "noul", "noul": len(kwargs["payload"]["input"]) / 10}
        }
    }
    block = DecisionModelBlockV1(api_key="rf-test", platform_client=client)
    results = block.run(
        media=[[b"a"], [], [b"a", b"b", b"c"]],
        model_version=GEMINI,
        question_type="predicate",
        question=STEP["question"],
        options=[],
        threshold=0.5,
        context={},
        api_key="rf_key:account",
        max_concurrent_requests=None,
    )

    # The empty list is an error without a request.
    assert [result["probability"] for result in results] == [0.2, None, 0.6]
    assert [result["error_status"] for result in results] == [False, True, False]
    assert len(client.posts) == 2


@pytest.mark.parametrize(
    "length,message", [(2, "contains only images"), (65, "up to 64 images")]
)
def test_invalid_list_of_images_stops_before_the_request(length, message):
    client = RecordingPlatformClient()
    buffer = {
        "type": "roboflow_core/buffer@v1",
        "name": "buffer",
        "data": "$inputs.image",
        "length": length,
        "pad": True,
    }
    step = {**STEP, "media": "$steps.buffer.output"}
    with _engine(client, step=step, before=[buffer]) as engine, pytest.raises(
        StepExecutionError, match=message
    ):
        engine.run(runtime_parameters={"image": [IMAGE]})
    assert not client.posts


@pytest.mark.parametrize("options", ["dented", ["dented"], [" dented", "intact"]])
def test_invalid_options_from_an_input_stop_before_the_request(options):
    client = RecordingPlatformClient()
    step = {**STEP, "question_type": "choice", "options": "$inputs.options"}
    with _engine(
        client, step=step, parameters=("options",), outputs=("choice",)
    ) as engine, pytest.raises(RuntimeInputError):
        engine.run(runtime_parameters={"image": [IMAGE], "options": options})
    assert not client.posts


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
    with _engine(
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
    ) as engine:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"choice": choice, "routed": "severe" if choice == "severe" else None}
        ]


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "refusal", "name": "result"},
        {"type": "predicate", "name": "result", "probability": -0.1},
        {"type": "predicate", "name": "result", "probability": float("nan")},
        {"type": "predicate", "name": "result", "probability": True},
        None,
    ],
)
def test_refusal_or_invalid_probability_is_not_false(answer):
    client = RecordingPlatformClient(
        post_response={"answers": [answer], "usage": {"input_tokens": 23}}
    )
    with _engine(
        client, outputs=("decision", "error_status", "input_tokens")
    ) as engine:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"decision": None, "error_status": True, "input_tokens": 23}
        ]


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
    with _engine(
        client,
        step={
            **STEP,
            "model_version": GEMINI,
            "question_type": kind,
            "options": ["a", "b"],
        },
        outputs=(kind, "probabilities", "error_status"),
    ) as engine:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {kind: None, "probabilities": None, "error_status": True}
        ]


@patch(
    "roboflow_workflows.core_steps.models.foundation.openai_decisions.v1._get_openai_client"
)
def test_direct_openai_uses_decisions_sdk_without_managed_proxy(get_client):
    sdk = get_client.return_value
    sdk.decisions.create.return_value.to_dict.return_value = {
        "answers": [{"type": "predicate", "name": "result", "probability": 0.5}]
    }
    client = RecordingPlatformClient()
    with _engine(client, step={**STEP, "api_key": "sk-test"}) as engine:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"decision": True, "error_status": False}
        ]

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
    with _engine(
        client, step={**STEP, "model_version": GEMINI, "api_key": "direct-test-key"}
    ) as engine:
        assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
            {"decision": True, "error_status": False}
        ]
    assert not client.posts
    assert upstream.last_request.headers["x-goog-api-key"] == "direct-test-key"
    assert (
        "direct-test-key" not in upstream.last_request.text + upstream.last_request.url
    )


@pytest.mark.parametrize("model", ["gpt-6-luna", GEMINI])
@pytest.mark.parametrize("bad", ["\n", "\r", "\r\n", "\x00", "\x7f", "\u201c", "\xe9"])
@patch(
    "roboflow_workflows.core_steps.models.foundation.openai_decisions.v1._get_openai_client"
)
def test_malformed_key_is_rejected_without_being_quoted(
    get_client, requests_mock, caplog, bad, model
):
    client = RecordingPlatformClient()
    with _engine(
        client,
        step={
            **STEP,
            "model_version": model,
            "api_key": f"secret-head{bad}secret-tail",
        },
    ) as engine, pytest.raises(StepExecutionError) as error:
        engine.run(runtime_parameters={"image": [IMAGE]})

    chain, raised = "", error.value
    while raised is not None:
        chain += f"{raised!s} {raised!r}"
        raised = raised.__cause__ or raised.__context__
    assert "The provider key contains characters" in chain
    for part in ("secret-head", "secret-tail"):
        assert part not in chain + caplog.text
    assert not get_client.called
    assert not requests_mock.called
    assert not client.posts


def test_whitespace_around_a_key_is_ignored(requests_mock):
    upstream = requests_mock.post(
        "https://generativelanguage.googleapis.com/v1beta/decisions",
        json={"answers": {"result": {"type": "noul", "noul": 0.99}}},
    )
    client = RecordingPlatformClient(
        post_response={"answers": {"result": {"type": "noul", "noul": 0.99}}}
    )
    for key in (" direct-test-key\r\n", "\trf_key:account\n"):
        with _engine(
            client, step={**STEP, "model_version": GEMINI, "api_key": key}
        ) as engine:
            assert engine.run(runtime_parameters={"image": [IMAGE]}) == [
                {"decision": True, "error_status": False}
            ]

    assert upstream.call_count == 1
    assert upstream.last_request.headers["x-goog-api-key"] == "direct-test-key"
    assert [post["payload"]["google_api_key"] for post in client.posts] == [
        "rf_key:account"
    ]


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


@pytest.mark.parametrize(
    "enabled,clip_fps,clip_frames",
    [(False, None, None), (True, None, [0, 100]), (True, 1, [0])],
)
def test_recorded_mp4_reaches_gemini_without_waiting_for_a_future_frame(
    monkeypatch, enabled, clip_fps, clip_frames
):
    av = pytest.importorskip("av")
    monkeypatch.setattr(
        "roboflow_workflows.core_steps.fusion.video_clip_recorder.v1.WORKFLOWS_VIDEO_CLIP_RECORDING_ENABLED",
        enabled,
    )
    client = RecordingPlatformClient(
        post_response={"answers": {"result": {"type": "noul", "noul": 0.9}}}
    )
    with _engine(
        client,
        step={**STEP, "model_version": GEMINI, "media": "$steps.recorder.anchor"},
        before=[
            {
                "type": "roboflow_core/video_clip_recorder@v1",
                "name": "recorder",
                "image": "$inputs.image",
                # At 1 fps the recorder skips the frame that triggers the decision.
                "clip_fps": clip_fps,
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
    ) as engine:
        start = datetime.now()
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
        assert frames == pytest.approx(clip_frames, abs=5)
