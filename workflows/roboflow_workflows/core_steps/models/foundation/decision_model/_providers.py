"""Translate a set of Workflow questions to provider requests and typed answers."""

import base64
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import cv2
import requests
from openai import RateLimitError
from roboflow_workflows.core_steps.common.token_usage import (
    as_optional_int,
    parse_responses_api_usage,
)
from roboflow_workflows.core_steps.common.video_clips.capture import ClipAnchor
from roboflow_workflows.core_steps.models.foundation.decision_model._clips import (
    _read_clip,
)
from roboflow_workflows.core_steps.models.foundation.openai_decisions.v1 import (
    execute_decision_request,
)
from roboflow_workflows.errors import DecisionRateLimitError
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
JEV = "typesafe/jev-1.16"
_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"


@dataclass(frozen=True)
class _Request:
    model: str
    question_type: QuestionType
    questions: dict[str, str]
    descriptions: dict[str, str]
    max_image_size: int | None
    options: list[str]
    threshold: float
    api_key: str = field(repr=False)
    roboflow_api_key: str | None = field(repr=False)
    platform_client: RoboflowPlatformClient


@dataclass(frozen=True)
class _Response:
    answers: dict[str, dict | None] = field(default_factory=dict)
    usage: tuple[int | None, int | None] = (None, None)


def _image_part(image: WorkflowImageData, *, request: _Request) -> dict[str, str]:
    pixels = image.numpy_image
    height, width = pixels.shape[:2]
    limit = request.max_image_size or (1568 if request.model == JEV else None)
    if limit and max(height, width) > limit:
        scale = limit / max(height, width)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
        pixels = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
    if request.model == JEV:
        # Jev requires each edge to be at least 280 px, including narrow crops.
        dy, dx = max(0, 280 - height), max(0, 280 - width)
        if dy or dx:
            pixels = cv2.copyMakeBorder(
                pixels,
                dy // 2,
                dy - dy // 2,
                dx // 2,
                dx - dx // 2,
                cv2.BORDER_CONSTANT,
            )
    data = base64.b64encode(encode_image_to_jpeg_bytes(pixels)).decode("ascii")
    return {"type": "image", "mime_type": "image/jpeg", "data": data}


def _parts(
    media: Media,
    *,
    request: _Request,
    context: str | None,
    examples: list[tuple[str, WorkflowImageData]],
) -> list[dict[str, str]]:
    parts = []
    for label, image in examples:
        parts.append(
            {"type": "text", "text": f"Example for option {json.dumps(label)}:"}
        )
        parts.append(_image_part(image, request=request))
    if examples:
        parts.append({"type": "text", "text": "Evaluate only the following target:"})
    if isinstance(media, ClipAnchor):
        if request.model != "gemini-decision-2":
            raise ValueError(
                "Video clips require a video decision model such as Gemini Decision 2."
            )
        data = _read_clip(media)
        if data is None:
            return []
        parts.append(
            {
                "type": "video",
                "mime_type": "video/mp4",
                "data": base64.b64encode(data).decode("ascii"),
            }
        )
    else:
        parts.append(_image_part(media, request=request))
    if context:
        parts.append({"type": "text", "text": context})
    return parts


def _openai(parts: list[dict[str, str]], *, request: _Request) -> _Response:
    content = [
        (
            {"type": "input_text", "text": part["text"]}
            if part["type"] == "text"
            else {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64," + part["data"],
                "detail": "auto",
            }
        )
        for part in parts
    ]
    question: dict[str, Any] = {"type": request.question_type}
    if request.question_type != "predicate":
        field, key = (
            ("choices", "value")
            if request.question_type == "choice"
            else ("levels", "label")
        )
        question[field] = [
            {
                key: label,
                **(
                    {"description": request.descriptions[label]}
                    if label in request.descriptions
                    else {}
                ),
            }
            for label in request.options
        ]
    response = execute_decision_request(
        roboflow_api_key=request.roboflow_api_key,
        platform_client=request.platform_client,
        openai_api_key=request.api_key,
        decision_input=[{"role": "user", "content": content}],
        questions=[
            {**question, "name": name, "instructions": q}
            for name, q in request.questions.items()
        ],
        model_version=request.model,
    )
    if not isinstance(response, dict):
        return _Response()
    rows = response.get("answers")
    answers = {}
    if isinstance(rows, list):
        # A shorter unnamed list cannot safely be matched to the original indices.
        positional = len(rows) == len(request.questions) and all(
            not isinstance(row, dict) or row.get("name") is None for row in rows
        )
        names = list(request.questions)
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            name = names[index] if positional else row.get("name")
            if isinstance(name, str) and name in request.questions:
                answers[name] = _openai_answer(row) if name not in answers else None
    return _Response(
        answers=answers, usage=parse_responses_api_usage(response.get("usage"))
    )


def _openai_answer(answer: dict) -> dict | None:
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


def _decisions(parts: list[dict[str, str]], *, request: _Request) -> _Response:
    # Gemini and OpenRouter Decisions both use a map of named questions.
    question: dict[str, Any] = {
        "type": (
            "noul" if request.question_type == "predicate" else request.question_type
        ),
    }
    if request.question_type == "choice":
        question["criteria"] = {
            option: request.descriptions.get(option, option)
            for option in request.options
        }
    elif request.question_type == "score":
        question["criteria"] = [
            (
                f"{label}: {request.descriptions[label]}"
                if label in request.descriptions
                else label
            )
            for label in request.options
        ]

    payload = {
        "model": request.model,
        "input": parts,
        "questions": {
            name: {**question, "instructions": q}
            for name, q in request.questions.items()
        },
    }
    if request.api_key.startswith("rf_key:"):
        if not request.roboflow_api_key:
            raise ValueError("A Roboflow API key is required for managed requests.")
        provider, key = (
            ("openrouter", "openrouter_api_key")
            if request.model == JEV
            else ("gemini", "google_api_key")
        )
        response = request.platform_client.post(
            endpoint=f"apiproxy/{provider}/decisions",
            api_key=request.roboflow_api_key,
            payload={**payload, key: request.api_key},
            http_errors_handlers={429: DecisionRateLimitError.from_http_error},
        )
    else:
        result = requests.post(
            _GEMINI_ENDPOINT,
            headers={"x-goog-api-key": request.api_key},
            json=payload,
            allow_redirects=False,
            timeout=120,
        )
        if result.status_code == 429:
            raise DecisionRateLimitError(result.headers.get("Retry-After"))
        result.raise_for_status()
        response = result.json()

    if not isinstance(response, dict):
        return _Response()
    usage = response.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    answers = response.get("answers")
    if not isinstance(answers, dict):
        answers = {}
    return _Response(
        answers={
            name: _decision_answer(answers.get(name), options=request.options)
            for name in request.questions
        },
        usage=(
            as_optional_int(usage.get("total_input_tokens")),
            as_optional_int(usage.get("total_output_tokens")),
        ),
    )


def _decision_answer(answer: Any, *, options: list[str]) -> dict | None:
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
    "gemini-decision-2": _Model("Gemini Decision 2", "google", _decisions),
    JEV: _Model("Jev 1.16 (OpenRouter)", "openrouter", _decisions),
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


def _typed_answer(answer: dict | None, *, request: _Request) -> dict:
    try:
        return {**_outputs(answer, request=request), "error_status": False}
    except (ValueError, KeyError, TypeError):
        # A refusal, unreadable response or unavailable clip is never a negative answer.
        return {
            **dict.fromkeys(ANSWER_OUTPUTS[request.question_type]),
            "error_status": True,
        }


def _decide(
    media: Media,
    *,
    request: _Request,
    context: str | None,
    examples: list[tuple[str, WorkflowImageData]],
) -> dict:
    parts = _parts(media, request=request, context=context, examples=examples)
    try:
        response = (
            MODELS[request.model].run(parts, request=request) if parts else _Response()
        )
    except RateLimitError as error:
        raise DecisionRateLimitError(
            error.response.headers.get("Retry-After")
        ) from None
    answers = [
        _typed_answer(response.answers.get(name), request=request)
        for name in request.questions
    ]
    input_tokens, output_tokens = response.usage
    return {
        **(
            answers[0]
            if "result" in request.questions
            else dict.fromkeys(ANSWER_OUTPUTS[request.question_type])
        ),
        "answers": answers,
        "error_status": any(answer["error_status"] for answer in answers),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
