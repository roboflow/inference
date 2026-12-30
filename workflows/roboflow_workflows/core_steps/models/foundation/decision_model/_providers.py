"""Translate a single Workflow question to provider requests and typed answers."""

import base64
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import requests
from roboflow_workflows.core_steps.common.token_usage import (
    as_optional_int,
    parse_responses_api_usage,
)
from roboflow_workflows.core_steps.common.video_clips.capture import ClipAnchor
from roboflow_workflows.core_steps.models.foundation.decision_model._clips import (
    _read_clip,
)
from roboflow_workflows.core_steps.models.foundation.openai_decisions.v1 import (
    build_decision_input,
    execute_decision_request,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.prototypes.platform_client import RoboflowPlatformClient
from roboflow_workflows.utils.images import encode_image_to_jpeg_bytes

QuestionType = Literal["predicate", "choice", "score"]
ANSWER_OUTPUTS = {
    "predicate": ("decision", "probability"),
    "choice": ("choice", "probability", "probabilities"),
    "score": ("score", "probabilities"),
}
Media = WorkflowImageData | ClipAnchor
_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"


@dataclass(frozen=True)
class _Request:
    model: str
    question_type: QuestionType
    question: str
    options: list[str]
    threshold: float
    api_key: str = field(repr=False)
    roboflow_api_key: str | None = field(repr=False)
    platform_client: RoboflowPlatformClient


@dataclass(frozen=True)
class _Response:
    answer: dict | None = None
    usage: tuple[int | None, int | None] = (None, None)


def _openai(media: Media, *, request: _Request, context: str | None) -> _Response:
    if isinstance(media, ClipAnchor):
        raise ValueError(
            "Video clips require a video decision model such as Gemini Decision 2."
        )

    question: dict[str, Any] = {
        "type": request.question_type,
        "instructions": request.question,
        "name": "result",
    }
    if request.question_type == "choice":
        question["choices"] = [{"value": option} for option in request.options]
    elif request.question_type == "score":
        question["levels"] = [{"label": option} for option in request.options]

    response = execute_decision_request(
        roboflow_api_key=request.roboflow_api_key,
        platform_client=request.platform_client,
        openai_api_key=request.api_key,
        decision_input=build_decision_input(media, image_detail="auto", prompt=context),
        questions=[question],
        model_version=request.model,
    )

    if not isinstance(response, dict):
        return _Response()

    return _Response(
        answer=_openai_answer(response.get("answers")),
        usage=parse_responses_api_usage(response.get("usage")),
    )


def _openai_answer(answers: Any) -> dict | None:
    if (
        not isinstance(answers, list)
        or len(answers) != 1
        or not isinstance(answers[0], dict)
    ):
        return None

    answer = answers[0]
    if answer.get("type") not in ("choice", "score"):
        return answer

    key = "value" if answer["type"] == "choice" else "label"
    entries = answer.get("probabilities")
    if not isinstance(entries, list):
        return None

    probabilities = {}
    for entry in entries:
        label = entry.get(key) if isinstance(entry, dict) else None
        if not isinstance(label, str) or label in probabilities:
            return None

        probabilities[label] = entry.get("probability")

    return {**answer, "probabilities": probabilities}


# https://aistudio.google.com/docs/decisions-api
def _gemini(media: Media, *, request: _Request, context: str | None) -> _Response:
    if isinstance(media, ClipAnchor):
        data = _read_clip(media)
        if data is None:
            return _Response()

        kind, mime = "video", "video/mp4"
    else:
        data = encode_image_to_jpeg_bytes(media.numpy_image)
        kind, mime = "image", "image/jpeg"

    parts = [
        {
            "type": kind,
            "mime_type": mime,
            "data": base64.b64encode(data).decode("ascii"),
        }
    ]
    if context:
        parts.append({"type": "text", "text": context})

    # Gemini calls its yes/no question and the resulting P(yes) "noul".
    question: dict[str, Any] = {
        "type": (
            "noul" if request.question_type == "predicate" else request.question_type
        ),
        "instructions": request.question,
    }
    if request.question_type == "choice":
        question["criteria"] = {option: option for option in request.options}
    elif request.question_type == "score":
        question["criteria"] = request.options

    payload = {
        "model": request.model,
        "input": parts,
        "questions": {"result": question},
    }
    if request.api_key.startswith("rf_key:"):
        if not request.roboflow_api_key:
            raise ValueError(
                "A Roboflow API key is required for managed Gemini requests."
            )

        response = request.platform_client.post(
            endpoint="apiproxy/gemini/decisions",
            api_key=request.roboflow_api_key,
            payload={**payload, "google_api_key": request.api_key},
        )
    else:
        result = requests.post(
            _GEMINI_ENDPOINT,
            headers={"x-goog-api-key": request.api_key},
            json=payload,
            allow_redirects=False,
            timeout=120,
        )
        result.raise_for_status()
        response = result.json()

    if not isinstance(response, dict):
        return _Response()

    usage = response.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    return _Response(
        answer=_gemini_answer(response.get("answers"), request.options),
        usage=(
            as_optional_int(usage.get("total_input_tokens")),
            as_optional_int(usage.get("total_output_tokens")),
        ),
    )


def _gemini_answer(answers: Any, options: list[str]) -> dict | None:
    if not isinstance(answers, dict) or set(answers) != {"result"}:
        return None

    answer = answers["result"]
    if not isinstance(answer, dict):
        return None

    if answer.get("type") == "noul":
        return {"type": "predicate", "probability": answer.get("noul")}

    if answer.get("type") == "score":
        levels = answer.get("probabilities")
        if not isinstance(levels, dict) or len(levels) != len(options):
            return None

        return {
            **answer,
            "probabilities": {
                label: levels.get(str(i)) for i, label in enumerate(options)
            },
        }

    return answer if answer.get("type") == "choice" else None


@dataclass(frozen=True)
class _Model:
    name: str
    provider: str
    run: Callable[..., _Response]


MODELS = {
    "gpt-6-luna": _Model("GPT-6 Luna", "openai", _openai),
    "gemini-decision-2": _Model("Gemini Decision 2", "google", _gemini),
}


def _number(value: Any, *, maximum: int = 1) -> float:
    if type(value) not in (int, float) or not 0 <= value <= maximum:
        raise ValueError("Invalid decision value.")

    number = float(value)

    return number


def _outputs(answer: dict | None, *, request: _Request) -> dict:
    if answer is None or answer.get("type") != request.question_type:
        raise ValueError("Refusal or wrong answer type.")

    if request.question_type == "predicate":
        probability = _number(answer["probability"])
        return {
            "probability": probability,
            "decision": probability >= request.threshold,
        }

    probabilities = answer["probabilities"]
    if not isinstance(probabilities, dict) or set(probabilities) != set(
        request.options
    ):
        raise ValueError("Missing or unexpected options.")

    values = {key: _number(p) for key, p in probabilities.items()}
    if request.question_type == "choice":
        choice = answer["choice"]
        return {
            "choice": choice,
            "probability": values[choice],
            "probabilities": values,
        }

    return {
        "score": _number(answer["score"], maximum=len(values) - 1),
        "probabilities": values,
    }


def _decide(media: Media, *, request: _Request, context: str | None) -> dict:
    response = MODELS[request.model].run(media, request=request, context=context)
    try:
        outputs = _outputs(response.answer, request=request)
        error_status = False
    except (ValueError, KeyError, TypeError):
        # A refusal, unreadable response or unavailable clip is never a negative answer.
        outputs = dict.fromkeys(ANSWER_OUTPUTS[request.question_type])
        error_status = True

    input_tokens, output_tokens = response.usage
    return {
        **outputs,
        "error_status": error_status,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
