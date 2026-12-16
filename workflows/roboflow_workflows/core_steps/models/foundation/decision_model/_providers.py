"""Translate a single Workflow question to provider requests and typed answers."""

import base64
import math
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


def _openai(media: Media, *, request: _Request, context: str | None) -> Any:
    if isinstance(media, ClipAnchor):
        raise ValueError(
            "Video clips require a video decision model such as Gemini Decision 2."
        )
    if request.api_key.startswith(("AIza", "AQ.")):
        raise ValueError("Use an OpenAI key with GPT-6 Luna.")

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

    return response


def _gemini(media: Media, *, request: _Request, context: str | None) -> Any:
    if request.api_key.startswith("sk-"):
        raise ValueError("Use a Gemini key with Gemini Decision 2.")

    if isinstance(media, ClipAnchor):
        data = _read_clip(media)
        if data is None:
            return None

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

    return response


def _openai_answer(answers: Any, _options: list[str]) -> dict:
    if (
        not isinstance(answers, list)
        or len(answers) != 1
        or not isinstance(answers[0], dict)
    ):
        raise ValueError("Expected one answer.")

    answer = answers[0]
    if answer.get("type") in ("choice", "score"):
        key = "value" if answer["type"] == "choice" else "label"
        entries = answer["probabilities"]
        probabilities = {entry[key]: entry["probability"] for entry in entries}
        if len(entries) != len(probabilities):
            raise ValueError("Duplicate probability.")

        answer = {**answer, "probabilities": probabilities}

    return answer


def _gemini_answer(answers: Any, options: list[str]) -> dict:
    if (
        not isinstance(answers, dict)
        or set(answers) != {"result"}
        or not isinstance(answers["result"], dict)
    ):
        raise ValueError("Expected one named answer.")

    answer = answers["result"]
    if answer.get("type") == "noul":
        return {"type": "predicate", "probability": answer["noul"]}

    if answer.get("type") == "score":
        levels = answer["probabilities"]
        if not isinstance(levels, dict) or len(levels) != len(options):
            raise ValueError("Unexpected levels.")

        return {
            **answer,
            "probabilities": {label: levels[str(i)] for i, label in enumerate(options)},
        }

    if answer.get("type") != "choice":
        raise ValueError("Unexpected answer type.")

    return answer


def _gemini_usage(usage: Any) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None

    return as_optional_int(usage.get("total_input_tokens")), as_optional_int(
        usage.get("total_output_tokens")
    )


@dataclass(frozen=True)
class _Model:
    name: str
    provider: str
    send: Callable[..., Any]
    read_answer: Callable[[Any, list[str]], dict]
    read_usage: Callable[[Any], tuple[int | None, int | None]]


MODELS = {
    "gpt-6-luna": _Model(
        "GPT-6 Luna", "openai", _openai, _openai_answer, parse_responses_api_usage
    ),
    "gemini-decision-2": _Model(
        "Gemini Decision 2", "google", _gemini, _gemini_answer, _gemini_usage
    ),
}


def _number(value: Any, *, maximum: int = 1) -> float:
    if (
        type(value) not in (int, float)
        or not 0 <= value <= maximum
        or not math.isfinite(value)
    ):
        raise ValueError("Invalid decision value.")

    number = float(value)

    return number


def _outputs(answer: dict, *, request: _Request) -> dict:
    if answer["type"] != request.question_type:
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
    model = MODELS[request.model]
    response = model.send(media, request=request, context=context)
    body = response if isinstance(response, dict) else {}
    input_tokens, output_tokens = model.read_usage(body.get("usage"))
    result = {
        **dict.fromkeys(ANSWER_OUTPUTS[request.question_type]),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error_status": False,
    }
    try:
        answer = model.read_answer(body.get("answers"), request.options)
        result.update(_outputs(answer, request=request))
    except (ValueError, KeyError, TypeError):
        # A refusal, unreadable response or unavailable clip is never a negative answer.
        result["error_status"] = True

    return result
