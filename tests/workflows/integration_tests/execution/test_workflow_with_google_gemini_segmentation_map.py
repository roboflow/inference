"""Offline runs of the Google Gemini Segmentation Map block through the Execution Engine.

Requests stop at the HTTP transport (`requests_mock`), so the server's platform
client and the block's request, retry and decoding code run unchanged, on both
ways to reach Gemini: the Roboflow proxy with the managed key, and Google with
the user's own key.
"""

import base64
import json
import re
from typing import Any, Dict, Generator, List, Union
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest
import requests

from inference.core.env import WORKFLOWS_MAX_CONCURRENT_STEPS
from inference.core.interfaces.roboflow_platform_client import (
    workflows_platform_bindings,
)
from inference.core.roboflow_api import ROBOFLOW_CLIENT_TIMEOUT_HEADER
from inference.core.workflows.errors import StepExecutionError
from inference.core.workflows.execution_engine.core import ExecutionEngine

ROBOFLOW_API_KEY = "rf-test-roboflow-key"
GOOGLE_API_KEY = "google-test-key"
MANAGED_API_KEY = "rf_key:account"
MODEL = "gemini-nano-banana-3"
PROXY_URL = re.compile(r".*/apiproxy/gemini(\?.*)?$")
GOOGLE_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
)
# Not a working prompt: the class between the angle brackets tells the fake
# which class a request is for.
PROMPT = "Test prompt <{class_name}>, then <{class_name}> again."
OUTPUTS = [
    "predictions",
    "error_status",
    "inference_id",
    "input_tokens",
    "output_tokens",
    "image_output_tokens",
]

IMAGE_HEIGHT, IMAGE_WIDTH = 48, 64
# Two instances drawn on a black 96x128 map, twice the image's size: the
# rectangle in the drawing, its color, and its box on the image.
TWO_CARS = [
    ((0, 0, 64, 48), (255, 0, 0), [0, 0, 32, 24]),
    ((80, 56, 120, 88), (0, 200, 0), [40, 28, 60, 44]),
]

Reply = Union[dict, int, type]
WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "classes"},
        {"type": "WorkflowParameter", "name": "prompt"},
        {"type": "WorkflowParameter", "name": "gemini_api_key"},
    ],
    "steps": [
        {
            "type": "roboflow_core/google_gemini_segmentation_map@v1",
            "name": "gemini",
            "images": "$inputs.image",
            "classes": "$inputs.classes",
            "prompt": "$inputs.prompt",
            "api_key": "$inputs.gemini_api_key",
        }
    ],
    "outputs": [
        {"type": "JsonField", "name": output, "selector": f"$steps.gemini.{output}"}
        for output in OUTPUTS
    ],
}


def _drawing(instances: list) -> dict:
    drawing = np.zeros((IMAGE_HEIGHT * 2, IMAGE_WIDTH * 2, 3), dtype=np.uint8)
    for (x1, y1, x2, y2), color, _ in instances:
        drawing[y1:y2, x1:x2] = color
    png = cv2.imencode(".png", drawing)[1].tobytes()

    return {
        "inlineData": {
            "mimeType": "image/png",
            "data": base64.b64encode(png).decode("ascii"),
        }
    }


def _answer(part: dict) -> dict:
    drew = "inlineData" in part
    usage = {
        "promptTokenCount": 1000,
        "candidatesTokenCount": 1700 if drew else 20,
        "thoughtsTokenCount": 300,
    }
    if drew:
        usage["candidatesTokensDetails"] = [
            {"modality": "TEXT", "tokenCount": 20},
            {"modality": "IMAGE", "tokenCount": 1680},
        ]

    return {
        "candidates": [
            {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}
        ],
        "usageMetadata": usage,
    }


TWO_CARS_DRAWN = _answer(_drawing(TWO_CARS))
IN_WORDS = _answer({"text": "Some words and no image."})
FILTERED = {
    "candidates": [{"finishReason": "IMAGE_SAFETY"}],
    "usageMetadata": {"promptTokenCount": 1000, "thoughtsTokenCount": 300},
}


class FakeGemini:
    """Answers each class with its next listed reply and records the requests.

    A reply is an answer, an HTTP error status, or an exception class to raise
    as the transport failing.
    """

    def __init__(self, transport: str, api_key: str) -> None:
        self.transport = transport
        self.api_key = api_key
        self.replies: Dict[str, List[Reply]] = {}
        self.requests: List[requests.PreparedRequest] = []

    def respond(self, request: requests.PreparedRequest, context: Any) -> dict:
        self.requests.append(request)
        reply = self.replies[_class_of(request.json())].pop(0)
        if isinstance(reply, type):
            raise reply("connection dropped")
        if isinstance(reply, int):
            context.status_code = reply
            return {"error": {"code": reply}}
        return reply


@pytest.fixture(params=["proxy", "direct"])
def gemini(request, requests_mock) -> Generator[FakeGemini, None, None]:
    if request.param == "proxy":
        fake = FakeGemini(transport="proxy", api_key=MANAGED_API_KEY)
        requests_mock.post(PROXY_URL, json=fake.respond)
    else:
        fake = FakeGemini(transport="direct", api_key=GOOGLE_API_KEY)
        requests_mock.post(GOOGLE_URL, json=fake.respond)
    yield fake


def _class_of(body: dict) -> str:
    return re.search(r"<([^>]*)>", body["contents"][0]["parts"][0]["text"])[1]


def _run_workflow(
    gemini: FakeGemini, classes: List[str], images: List[np.ndarray]
) -> List[Dict[str, Any]]:
    execution_engine = ExecutionEngine.init(
        workflow_definition=WORKFLOW,
        init_parameters={
            **workflows_platform_bindings(),
            "workflows_core.api_key": ROBOFLOW_API_KEY,
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    result = execution_engine.run(
        runtime_parameters={
            "image": images,
            "classes": classes,
            "prompt": PROMPT,
            "gemini_api_key": gemini.api_key,
        },
        serialize_results=True,
    )

    assert json.loads(json.dumps(result)) == result, "Outputs must serialize to JSON"
    return result


def _image() -> np.ndarray:
    return np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 127, dtype=np.uint8)


def _sent_image(body: dict) -> np.ndarray:
    jpeg = base64.b64decode(body["contents"][0]["parts"][1]["inline_data"]["data"])
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def _boxes(predictions: dict) -> List[List[int]]:
    return [
        [
            round(prediction["x"] - prediction["width"] / 2),
            round(prediction["y"] - prediction["height"] / 2),
            round(prediction["x"] + prediction["width"] / 2),
            round(prediction["y"] + prediction["height"] / 2),
        ]
        for prediction in predictions["predictions"]
    ]


def test_segments_each_class_with_a_request_of_its_own(gemini: FakeGemini) -> None:
    gemini.replies = {"car": [TWO_CARS_DRAWN], "dog": [IN_WORDS]}

    result = _run_workflow(gemini, ["car", "dog"], [_image()])

    assert len(result) == 1
    predictions = result[0]["predictions"]
    assert predictions["image"] == {"width": IMAGE_WIDTH, "height": IMAGE_HEIGHT}
    assert [p["class"] for p in predictions["predictions"]] == ["car", "car"]
    assert [p["class_id"] for p in predictions["predictions"]] == [0, 0]
    assert [p["confidence"] for p in predictions["predictions"]] == [1.0, 1.0]
    assert sorted(_boxes(predictions)) == sorted(box for _, _, box in TWO_CARS)
    for prediction in predictions["predictions"]:
        assert prediction["rle_mask"]["size"] == [IMAGE_HEIGHT, IMAGE_WIDTH]
        assert isinstance(prediction["rle_mask"]["counts"], str)
    assert "Some words" not in json.dumps(result)
    assert result[0]["error_status"] is False
    assert result[0]["input_tokens"] == 2000
    assert result[0]["output_tokens"] == (1700 - 1680 + 300) + (20 + 300)
    assert result[0]["image_output_tokens"] == 1680

    bodies = [request.json() for request in gemini.requests]
    assert sorted(_class_of(body) for body in bodies) == ["car", "dog"]
    for request, body in zip(gemini.requests, bodies):
        class_name = _class_of(body)
        assert body["contents"][0]["parts"][0] == {
            "text": PROMPT.replace("{class_name}", class_name)
        }
        assert _sent_image(body).shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
        assert body["generationConfig"] == {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"imageSize": "2K"},
            "thinkingConfig": {"thinkingLevel": "high"},
        }
        query = parse_qs(urlparse(request.url).query)
        if gemini.transport == "proxy":
            assert query["api_key"] == [ROBOFLOW_API_KEY]
            assert body["model"] == MODEL
            assert body["google_api_key"] == MANAGED_API_KEY
            assert ROBOFLOW_CLIENT_TIMEOUT_HEADER in request.headers
        else:
            assert "api_key" not in query
            assert request.headers["x-goog-api-key"] == GOOGLE_API_KEY
            assert set(body) == {"contents", "generationConfig"}


def test_segments_each_image_of_a_batch(gemini: FakeGemini) -> None:
    gemini.replies = {"car": [TWO_CARS_DRAWN, IN_WORDS]}

    result = _run_workflow(gemini, ["car"], [_image(), _image()])

    assert [len(item["predictions"]["predictions"]) for item in result] == [2, 0]
    assert [item["error_status"] for item in result] == [False, False]
    assert len({item["inference_id"] for item in result}) == 2


def test_an_answer_without_a_drawing_twice_flags_the_image(gemini: FakeGemini) -> None:
    gemini.replies = {"car": [TWO_CARS_DRAWN], "dog": [FILTERED, FILTERED]}

    result = _run_workflow(gemini, ["car", "dog"], [_image()])

    assert result[0]["error_status"] is True
    assert [p["class"] for p in result[0]["predictions"]["predictions"]] == [
        "car",
        "car",
    ]
    assert sorted(_class_of(request.json()) for request in gemini.requests) == [
        "car",
        "dog",
        "dog",
    ]


@pytest.mark.parametrize(
    "failure",
    [500, 502, 503, requests.exceptions.ConnectionError],
    ids=["500", "502", "503", "connection-error"],
)
def test_a_request_that_failed_on_its_way_is_sent_once_more(
    gemini: FakeGemini, failure: Reply
) -> None:
    gemini.replies = {"car": [failure, TWO_CARS_DRAWN]}

    result = _run_workflow(gemini, ["car"], [_image()])

    assert len(result[0]["predictions"]["predictions"]) == 2
    assert len(gemini.requests) == 2


@pytest.mark.parametrize(
    "failures",
    [[402], [429], [504], [502, 502]],
    ids=["402", "429", "504", "502-twice"],
)
def test_a_refused_or_twice_failed_request_fails_the_run(
    gemini: FakeGemini, failures: List[int]
) -> None:
    gemini.replies = {"car": list(failures)}

    with pytest.raises(StepExecutionError):
        _run_workflow(gemini, ["car"], [_image()])

    assert len(gemini.requests) == len(failures)
