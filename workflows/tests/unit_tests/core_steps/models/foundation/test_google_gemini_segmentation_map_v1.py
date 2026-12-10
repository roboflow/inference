"""Tests for the Google Gemini Segmentation Map block (v1).

Gemini is faked at the block's two transports: the platform client for the
Roboflow-managed key and ``requests.post`` for the user's own Google key. Each
class gets its own answers, found by the class name the prompt carries.
"""

import base64
import json
import logging
import re
import threading
from typing import Any, Dict, List, Optional, Union
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import requests
from pycocotools import mask as mask_utils
from pydantic import ValidationError
from roboflow_workflows.core_steps.loader import KINDS_SERIALIZERS, load_blocks
from roboflow_workflows.core_steps.models.foundation.google_gemini_segmentation_map import (
    v1,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini_segmentation_map.v1 import (
    BlockManifest,
    GoogleGeminiSegmentationMapBlockV1,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.workload import WorkOperation
from roboflow_workflows.prototypes.block import third_party_model
from roboflow_workflows.prototypes.platform_errors import (
    RoboflowAPIConnectionError,
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
)

from tests.unit_tests.core_steps._vlm_prediction_readers import (
    detection_boxes,
    detection_class_ids,
    detection_class_names,
    detection_confidences,
    detection_count,
    detection_masks,
)

BLOCK_TYPE = "roboflow_core/google_gemini_segmentation_map@v1"
REQUESTS_POST = (
    "roboflow_workflows.core_steps.models.foundation."
    "google_gemini_segmentation_map.v1.requests.post"
)
WORKFLOW_API_KEY = "workflow-key"
MANAGED_KEY = "rf_key:user:workspace:ai-labeling"
GOOGLE_KEY = "google-key"
# Not a working prompt: the class between the angle brackets tells the fakes
# which class a request is for.
PROMPT = "Test prompt <{class_name}>, then <{class_name}> again."

# A 640x480 image, drawn back at 800x600: 0.8 image pixels per drawing pixel.
IMAGE_SIZE = (480, 640)
DRAWING_SIZE = (600, 800)
# Two instances: (x1, y1, x2, y2) in the drawing, and the BGR color drawn.
TWO_INSTANCES = [((0, 0, 400, 300), (255, 0, 0)), ((500, 350, 750, 550), (0, 200, 0))]
# The same rectangles on the image, the bigger first.
TWO_INSTANCES_BOXES = [[0, 0, 320, 240], [400, 280, 600, 440]]

Reply = Union[dict, Exception]


def _drawing_part(rectangles: list, size: tuple = DRAWING_SIZE) -> dict:
    drawing = np.zeros((*size, 3), dtype=np.uint8)
    for (x1, y1, x2, y2), color in rectangles:
        drawing[y1:y2, x1:x2] = color
    jpeg = cv2.imencode(".jpg", drawing)[1].tobytes()

    return {
        "inlineData": {
            "mimeType": "image/jpeg",
            "data": base64.b64encode(jpeg).decode("ascii"),
        }
    }


def _answer(*parts: dict, finish_reason: Optional[str] = "STOP") -> dict:
    drew = any("inlineData" in part for part in parts)
    candidate = {"content": {"role": "model", "parts": list(parts)}}
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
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

    return {"candidates": [candidate], "usageMetadata": usage}


DREW_TWO = _answer(_drawing_part(TWO_INSTANCES))
IN_WORDS = _answer({"text": "Some words and no image."})
FILTERED = {
    "candidates": [{"finishReason": "IMAGE_SAFETY"}],
    "usageMetadata": {"promptTokenCount": 1000, "thoughtsTokenCount": 300},
}


def _http_error(status: int) -> RoboflowAPIUnsuccessfulRequestError:
    """The error the platform client raises for an HTTP error status."""
    response = requests.Response()
    response.status_code = status
    try:
        raise requests.exceptions.HTTPError(response=response)
    except requests.exceptions.HTTPError as http_error:
        try:
            raise RoboflowAPIUnsuccessfulRequestError(
                f"Unsuccessful request to Roboflow API with response code: {status}"
            ) from http_error
        except RoboflowAPIUnsuccessfulRequestError as error:
            return error


def _class_of(request: dict) -> str:
    return re.search(r"<([^>]*)>", request["contents"][0]["parts"][0]["text"])[1]


class FakeGemini:
    """Answers each class with its next listed reply and records the requests."""

    def __init__(self, **replies: List[Reply]) -> None:
        self.replies = {
            class_name: list(queue) for class_name, queue in replies.items()
        }
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def reply(self, request: dict, **recorded: Any) -> dict:
        with self._lock:
            self.requests.append({"body": request, **recorded})
            reply = self.replies[_class_of(request)].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def classes_asked(self) -> List[str]:
        return [_class_of(request["body"]) for request in self.requests]


class FakePlatformClient:
    """The managed-key transport: the Roboflow proxy, answered by FakeGemini."""

    def __init__(self, gemini: FakeGemini) -> None:
        self._gemini = gemini

    def post(
        self,
        endpoint: str,
        api_key: Optional[str],
        payload: Optional[dict] = None,
        params: Optional[list] = None,
        http_errors_handlers: Optional[dict] = None,
    ) -> dict:
        return self._gemini.reply(payload, endpoint=endpoint, api_key=api_key)


def _workflow_image(height: int = IMAGE_SIZE[0], width: int = IMAGE_SIZE[1]):
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        numpy_image=np.zeros((height, width, 3), dtype=np.uint8),
    )


def _run(
    gemini: FakeGemini,
    classes: List[str],
    *,
    prompt: str = PROMPT,
    api_key: str = MANAGED_KEY,
    images: Optional[List[WorkflowImageData]] = None,
    image_size: str = "2K",
    thinking_level: str = "high",
) -> List[dict]:
    block = GoogleGeminiSegmentationMapBlockV1(
        api_key=WORKFLOW_API_KEY, platform_client=FakePlatformClient(gemini)
    )
    images = images if images is not None else [_workflow_image()]
    results = block.run(
        images=Batch.init(
            content=images, indices=[(index,) for index in range(len(images))]
        ),
        classes=classes,
        prompt=prompt,
        model_version="gemini-nano-banana-3",
        image_size=image_size,
        thinking_level=thinking_level,
        api_key=api_key,
    )

    return results


def _run_with_own_key(gemini: FakeGemini, classes: List[str]) -> tuple:
    """Run the block with a Google key; Google is reached through requests.post."""

    def post(url: str, **kwargs: Any) -> Mock:
        body = gemini.reply(kwargs["json"], url=url, **kwargs)
        response = Mock(status_code=200)
        response.json.return_value = body
        return response

    with patch(REQUESTS_POST, side_effect=post) as mocked_post:
        results = _run(gemini, classes, api_key=GOOGLE_KEY)

    return results, mocked_post


def _specification(**overrides: Any) -> dict:
    specification = {
        "type": BLOCK_TYPE,
        "name": "step_1",
        "images": "$inputs.image",
        "classes": ["person"],
        "prompt": PROMPT,
    }
    specification.update(overrides)

    return specification


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------


def test_manifest_parses_a_minimal_specification_with_defaults() -> None:
    manifest = BlockManifest.model_validate(_specification())

    assert manifest.model_version == "gemini-nano-banana-3"
    assert manifest.image_size == "2K"
    assert manifest.thinking_level == "high"
    assert manifest.api_key == "rf_key:account"


def test_manifest_has_no_default_prompt() -> None:
    specification = _specification()
    del specification["prompt"]

    with pytest.raises(ValidationError):
        BlockManifest.model_validate(specification)
    assert BlockManifest.model_fields["prompt"].is_required()


def test_manifest_leaves_the_prompt_check_to_the_run() -> None:
    # A manifest error would quote the prompt it rejected.
    manifest = BlockManifest.model_validate(_specification(prompt="No placeholder."))

    assert manifest.prompt == "No placeholder."


def test_manifest_accepts_prompt_and_classes_from_inputs() -> None:
    manifest = BlockManifest.model_validate(
        _specification(prompt="$inputs.prompt", classes="$inputs.classes")
    )

    assert manifest.prompt == "$inputs.prompt"
    assert manifest.classes == "$inputs.classes"


@pytest.mark.parametrize("classes", [[], ["person", " "]])
def test_manifest_rejects_no_class_or_a_blank_one(classes: List[str]) -> None:
    with pytest.raises(ValidationError, match="at least one class"):
        BlockManifest.model_validate(_specification(classes=classes))


@pytest.mark.parametrize(
    "field_name, value",
    [
        ("model_version", "gemini-4-carbon"),
        ("image_size", "4K"),
        ("thinking_level", "low"),
    ],
)
def test_manifest_rejects_values_the_block_does_not_offer(
    field_name: str, value: str
) -> None:
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(**{field_name: value}))


def test_manifest_declares_rle_instance_segmentation_first() -> None:
    outputs = {output.name: output.kind for output in BlockManifest.describe_outputs()}

    assert outputs["predictions"] == [
        RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
        INSTANCE_SEGMENTATION_PREDICTION_KIND,
    ]
    assert list(outputs) == [
        "predictions",
        "error_status",
        "inference_id",
        "input_tokens",
        "output_tokens",
        "image_output_tokens",
    ]


def test_manifest_declares_the_google_model_and_an_external_request() -> None:
    manifest = BlockManifest.model_validate(_specification())

    assert manifest.discover_dependent_resources() == [
        third_party_model(provider="google", model_id="gemini-nano-banana-3")
    ]
    assert WorkOperation.EXTERNAL_REQUEST in manifest.discover_work_operations()
    assert manifest.get_air_gapped_availability().available is False


def test_block_is_registered() -> None:
    assert GoogleGeminiSegmentationMapBlockV1 in load_blocks()


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


def test_sends_one_request_per_class_with_the_prompt_filled_in() -> None:
    gemini = FakeGemini(person=[DREW_TWO], dog=[IN_WORDS])

    _run(gemini, ["person", "dog"])

    sent = {
        _class_of(request["body"]): request["body"]["contents"]
        for request in gemini.requests
    }
    assert sorted(sent) == ["dog", "person"]
    for class_name, contents in sent.items():
        [message] = contents
        text_part, image_part = message["parts"]
        assert message["role"] == "user"
        # The prompt is the only text the block sends.
        assert text_part == {
            "text": f"Test prompt <{class_name}>, then <{class_name}> again."
        }
        assert image_part["inline_data"]["mime_type"] == "image/jpeg"


def test_managed_key_request_goes_to_the_gemini_proxy_with_the_settings() -> None:
    gemini = FakeGemini(person=[DREW_TWO])

    _run(gemini, ["person"], image_size="1K", thinking_level="minimal")

    [request] = gemini.requests
    assert request["endpoint"] == "apiproxy/gemini"
    assert request["api_key"] == WORKFLOW_API_KEY
    assert request["body"]["model"] == "gemini-nano-banana-3"
    assert request["body"]["google_api_key"] == MANAGED_KEY
    assert request["body"]["generationConfig"] == {
        "responseModalities": ["TEXT", "IMAGE"],
        "imageConfig": {"imageSize": "1K"},
        "thinkingConfig": {"thinkingLevel": "minimal"},
    }


def test_own_key_request_goes_to_google_with_the_key_in_a_header() -> None:
    gemini = FakeGemini(person=[DREW_TWO])

    [result], mocked_post = _run_with_own_key(gemini, ["person"])

    [request] = gemini.requests
    assert request["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-nano-banana-3:generateContent"
    )
    assert request["headers"]["x-goog-api-key"] == GOOGLE_KEY
    assert request["timeout"] == v1.DIRECT_REQUEST_TIMEOUT_SECONDS
    assert set(request["body"]) == {"contents", "generationConfig"}
    assert detection_count(result["predictions"]) == 2


def _sent_image(request: dict) -> np.ndarray:
    image_part = request["body"]["contents"][0]["parts"][1]
    jpeg = base64.b64decode(image_part["inline_data"]["data"])

    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def test_sends_a_big_image_with_its_longest_side_at_2048_pixels() -> None:
    gemini = FakeGemini(person=[IN_WORDS])

    _run(gemini, ["person"], images=[_workflow_image(height=2000, width=4000)])

    assert _sent_image(gemini.requests[0]).shape == (1024, 2048, 3)


def test_sends_a_small_image_at_its_own_size() -> None:
    gemini = FakeGemini(person=[IN_WORDS])

    _run(gemini, ["person"])

    assert _sent_image(gemini.requests[0]).shape == (*IMAGE_SIZE, 3)


def test_asks_for_a_class_listed_twice_once() -> None:
    gemini = FakeGemini(person=[DREW_TWO])

    [result] = _run(gemini, ["person", " person "])

    assert gemini.classes_asked() == ["person"]
    assert detection_count(result["predictions"]) == 2


def test_sends_the_requests_of_an_image_side_by_side() -> None:
    # Each answer waits for the other two requests to arrive.
    barrier = threading.Barrier(3, timeout=10)

    class WaitingGemini(FakeGemini):
        def reply(self, request: dict, **recorded: Any) -> dict:
            barrier.wait()
            return super().reply(request, **recorded)

    gemini = WaitingGemini(cat=[IN_WORDS], dog=[IN_WORDS], bird=[IN_WORDS])

    [result] = _run(gemini, ["cat", "dog", "bird"])

    assert result["error_status"] is False
    assert sorted(gemini.classes_asked()) == ["bird", "cat", "dog"]


def test_sends_at_most_ten_requests_of_an_image_at_once() -> None:
    classes = [f"class-{index}" for index in range(12)]
    gemini = FakeGemini(**{class_name: [IN_WORDS] for class_name in classes})

    with patch.object(v1, "run_in_parallel", wraps=v1.run_in_parallel) as parallel:
        _run(gemini, classes)

    assert parallel.call_args.kwargs["max_workers"] == 10


@pytest.mark.parametrize(
    "classes, message",
    [([], "at least one class"), ("person", "in a list")],
)
def test_run_rejects_classes_the_manifest_could_not_check(
    classes: List[str], message: str
) -> None:
    gemini = FakeGemini()

    with pytest.raises(ValueError, match=message):
        _run(gemini, classes)
    assert gemini.requests == []


def test_run_rejects_a_prompt_without_the_placeholder_without_quoting_it() -> None:
    gemini = FakeGemini()

    with pytest.raises(ValueError, match="class_name") as error:
        _run(gemini, ["person"], prompt="Private text, no placeholder.")
    assert "Private" not in str(error.value)
    assert gemini.requests == []


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------


def test_decodes_each_color_of_a_drawing_into_a_mask_at_the_image_size() -> None:
    gemini = FakeGemini(person=[DREW_TWO])

    [result] = _run(gemini, ["person"])

    predictions = result["predictions"]
    assert detection_class_names(predictions) == ["person", "person"]
    assert detection_class_ids(predictions) == [0, 0]
    assert detection_confidences(predictions) == [1.0, 1.0]
    assert np.allclose(detection_boxes(predictions), TWO_INSTANCES_BOXES, atol=2)
    masks = detection_masks(predictions)
    assert [mask.shape for mask in masks] == [IMAGE_SIZE, IMAGE_SIZE]
    assert [int(mask.sum()) for mask in masks] == pytest.approx(
        [320 * 240, 200 * 160], rel=0.03
    )
    assert result["error_status"] is False


def test_numbers_the_classes_in_the_order_given() -> None:
    gemini = FakeGemini(
        dog=[IN_WORDS],
        cat=[_answer(_drawing_part([((100, 100, 200, 200), (0, 0, 255))]))],
    )

    [result] = _run(gemini, ["dog", "cat"])

    assert detection_class_names(result["predictions"]) == ["cat"]
    assert detection_class_ids(result["predictions"]) == [1]


def test_serializes_the_masks_as_rle() -> None:
    gemini = FakeGemini(person=[DREW_TWO])

    [result] = _run(gemini, ["person"])

    serializer = KINDS_SERIALIZERS[RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND.name]
    serialized = serializer(result["predictions"])
    rles = [prediction["rle_mask"] for prediction in serialized["predictions"]]
    assert [rle["size"] for rle in rles] == [list(IMAGE_SIZE)] * 2
    assert [int(mask_utils.area(rle)) for rle in rles] == pytest.approx(
        [320 * 240, 200 * 160], rel=0.03
    )


def test_an_all_black_drawing_gives_no_masks() -> None:
    gemini = FakeGemini(person=[_answer(_drawing_part([]))])

    [result] = _run(gemini, ["person"])

    assert detection_count(result["predictions"]) == 0
    assert result["error_status"] is False


def test_reads_the_last_drawing_of_the_answer_and_skips_thoughts() -> None:
    draft = _drawing_part([((0, 0, 800, 600), (255, 255, 255))])
    first = _drawing_part([((0, 0, 100, 100), (0, 0, 255))])
    last = _drawing_part(TWO_INSTANCES)
    answer = _answer({**draft, "thought": True}, first, {"text": "Done."}, last)
    gemini = FakeGemini(person=[answer])

    [result] = _run(gemini, ["person"])

    assert np.allclose(
        detection_boxes(result["predictions"]), TWO_INSTANCES_BOXES, atol=2
    )


# --------------------------------------------------------------------------
# Answers without a drawing
# --------------------------------------------------------------------------


def test_a_reply_in_words_gives_the_class_no_masks_and_is_not_an_error() -> None:
    gemini = FakeGemini(person=[DREW_TWO], dog=[IN_WORDS])

    [result] = _run(gemini, ["person", "dog"])

    assert detection_class_names(result["predictions"]) == ["person", "person"]
    assert result["error_status"] is False
    assert sorted(gemini.classes_asked()) == ["dog", "person"]


@pytest.mark.parametrize(
    "first_answer",
    [
        FILTERED,
        {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
        _answer(finish_reason="STOP"),
        _answer({"text": "Here is the map"}, finish_reason="MAX_TOKENS"),
    ],
    ids=["content-filter", "blocked-prompt", "empty", "cut-short"],
)
def test_asks_again_when_an_answer_has_no_drawing_and_no_reply(
    first_answer: dict,
) -> None:
    gemini = FakeGemini(person=[first_answer, DREW_TWO])

    [result] = _run(gemini, ["person"])

    assert detection_count(result["predictions"]) == 2
    assert result["error_status"] is False
    assert gemini.classes_asked() == ["person", "person"]


def test_keeps_the_other_classes_when_one_is_never_drawn() -> None:
    gemini = FakeGemini(person=[DREW_TWO], dog=[FILTERED, FILTERED])

    [result] = _run(gemini, ["person", "dog"])

    assert detection_class_names(result["predictions"]) == ["person", "person"]
    assert result["error_status"] is True
    assert gemini.classes_asked().count("dog") == 2


def test_segments_each_image_of_a_batch_on_its_own() -> None:
    gemini = FakeGemini(person=[DREW_TWO, FILTERED, FILTERED])

    results = _run(gemini, ["person"], images=[_workflow_image(), _workflow_image()])

    assert [detection_count(result["predictions"]) for result in results] == [2, 0]
    assert [result["error_status"] for result in results] == [False, True]
    assert results[0]["inference_id"] != results[1]["inference_id"]


# --------------------------------------------------------------------------
# Failed requests
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure",
    [
        _http_error(500),
        _http_error(502),
        _http_error(503),
        RoboflowAPIConnectionError(),
    ],
    ids=["500", "502", "503", "no-connection"],
)
def test_sends_a_request_that_failed_on_its_way_once_more(failure: Exception) -> None:
    gemini = FakeGemini(person=[failure, DREW_TWO])

    [result] = _run(gemini, ["person"])

    assert detection_count(result["predictions"]) == 2
    assert gemini.classes_asked() == ["person", "person"]


def test_fails_when_the_second_request_fails_too() -> None:
    gemini = FakeGemini(person=[_http_error(502), _http_error(502)])

    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _run(gemini, ["person"])
    assert gemini.classes_asked() == ["person", "person"]


@pytest.mark.parametrize(
    "failure",
    [
        _http_error(402),
        _http_error(429),
        _http_error(504),
        RoboflowAPITimeoutError("Timeout when attempting to connect to Roboflow API."),
    ],
    ids=["402", "429", "504", "timeout"],
)
def test_fails_at_once_when_the_proxy_refuses_or_times_out(failure: Exception) -> None:
    gemini = FakeGemini(person=[failure])

    with pytest.raises(type(failure)):
        _run(gemini, ["person"])
    assert gemini.classes_asked() == ["person"]


def _google_http_error(status: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status

    return requests.exceptions.HTTPError(response=response)


@pytest.mark.parametrize(
    "failure",
    [_google_http_error(503), requests.exceptions.ConnectionError()],
    ids=["503", "no-connection"],
)
def test_own_key_request_that_failed_on_its_way_is_sent_once_more(
    failure: Exception,
) -> None:
    gemini = FakeGemini(person=[failure, DREW_TWO])

    [result], _ = _run_with_own_key(gemini, ["person"])

    assert detection_count(result["predictions"]) == 2
    assert gemini.classes_asked() == ["person", "person"]


@pytest.mark.parametrize(
    "failure",
    [_google_http_error(400), requests.exceptions.ReadTimeout()],
    ids=["400", "timeout"],
)
def test_own_key_request_fails_at_once_on_a_refusal_or_a_timeout(
    failure: Exception,
) -> None:
    gemini = FakeGemini(person=[failure])

    with pytest.raises(type(failure)):
        _run_with_own_key(gemini, ["person"])
    assert gemini.classes_asked() == ["person"]


def test_own_key_request_raises_the_status_google_answered_with() -> None:
    response = Mock(status_code=403)
    response.raise_for_status.side_effect = _google_http_error(403)

    with patch(REQUESTS_POST, return_value=response):
        with pytest.raises(requests.exceptions.HTTPError):
            _run(FakeGemini(), ["person"], api_key=GOOGLE_KEY)
    response.json.assert_not_called()


# --------------------------------------------------------------------------
# Token usage
# --------------------------------------------------------------------------


def test_reports_text_and_drawing_tokens_apart_over_every_request() -> None:
    gemini = FakeGemini(person=[FILTERED, DREW_TWO], dog=[IN_WORDS])

    [result] = _run(gemini, ["person", "dog"])

    # Three answers: the filtered one, the drawing and the reply in words.
    assert result["input_tokens"] == 3000
    assert result["output_tokens"] == 300 + (1700 - 1680 + 300) + (20 + 300)
    assert result["image_output_tokens"] == 1680


def test_reports_no_token_count_when_no_answer_has_one() -> None:
    answer = {"candidates": [{"content": {"parts": [{"text": "No."}]}}]}
    gemini = FakeGemini(person=[answer])

    [result] = _run(gemini, ["person"])

    assert result["input_tokens"] is None
    assert result["output_tokens"] is None
    assert result["image_output_tokens"] is None
    assert result["error_status"] is False


# --------------------------------------------------------------------------
# Execution Engine
# --------------------------------------------------------------------------

OUTPUTS = [
    "predictions",
    "error_status",
    "inference_id",
    "input_tokens",
    "output_tokens",
    "image_output_tokens",
]
WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "classes"},
        {"type": "WorkflowParameter", "name": "prompt"},
    ],
    "steps": [
        {
            "type": BLOCK_TYPE,
            "name": "segmentation_map",
            "images": "$inputs.image",
            "classes": "$inputs.classes",
            "prompt": "$inputs.prompt",
            "api_key": MANAGED_KEY,
        }
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": name,
            "selector": f"$steps.segmentation_map.{name}",
        }
        for name in OUTPUTS
    ],
}


def _run_workflow(gemini: FakeGemini, classes: List[str], prompt: str) -> dict:
    execution_engine = ExecutionEngine.init(
        workflow_definition=WORKFLOW,
        init_parameters={
            "workflows_core.api_key": WORKFLOW_API_KEY,
            "workflows_core.platform_client": FakePlatformClient(gemini),
        },
        max_concurrent_steps=1,
    )

    [result] = execution_engine.run(
        runtime_parameters={
            "image": np.zeros((*IMAGE_SIZE, 3), dtype=np.uint8),
            "classes": classes,
            "prompt": prompt,
        },
        serialize_results=True,
    )

    return result


def test_workflow_returns_serialized_rle_masks() -> None:
    gemini = FakeGemini(person=[DREW_TWO], dog=[IN_WORDS])

    result = _run_workflow(gemini, ["person", "dog"], PROMPT)

    assert json.loads(json.dumps(result)) == result
    predictions = result["predictions"]["predictions"]
    assert [prediction["class"] for prediction in predictions] == ["person", "person"]
    assert [prediction["rle_mask"]["size"] for prediction in predictions] == [
        list(IMAGE_SIZE)
    ] * 2
    assert result["error_status"] is False
    assert result["image_output_tokens"] == 1680


def test_no_output_or_log_line_carries_the_prompt_or_the_models_words(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gemini = FakeGemini(
        person=[_http_error(503), DREW_TWO],
        dog=[_answer({"text": "Private words of the model."})],
        cat=[FILTERED, FILTERED],
    )

    with caplog.at_level(logging.DEBUG):
        result = _run_workflow(
            gemini, ["person", "dog", "cat"], "Private prompt <{class_name}>."
        )

    assert result["error_status"] is True
    assert "Private" not in json.dumps(result)
    logged = [record.getMessage() for record in caplog.records]
    assert logged, "The retry and the class drawn nothing are logged"
    assert not [message for message in logged if "Private" in message]


def test_a_failed_run_does_not_quote_the_prompt() -> None:
    with pytest.raises(Exception) as error:
        _run_workflow(FakeGemini(), ["person"], "Private prompt, no placeholder.")

    chain = []
    exception = error.value
    while exception is not None:
        chain.append(str(exception))
        exception = exception.__cause__ or exception.__context__
    assert any("class_name" in message for message in chain)
    assert not [message for message in chain if "Private" in message]
