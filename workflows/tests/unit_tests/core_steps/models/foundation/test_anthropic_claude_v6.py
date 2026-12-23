"""Tests for the Anthropic Claude v6 block.

The block is a full copy of v5 plus ``on_selected_model_discontinuation``, so
this file covers the whole module on its own: manifest, prompt builders, image
preparation, both request paths, ``run()`` wiring and model discontinuation.

Shared decoders are tested in ``common/test_vlm_decoding.py``. Claude's
multipart masks are tested here through ``run()``.
"""

import base64
import json
import logging
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest
from anthropic import NOT_GIVEN
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import model_discontinuation
from roboflow_workflows.core_steps.common.model_discontinuation import ModelTransition
from roboflow_workflows.core_steps.common.vlm_decoding import (
    build_object_detection_prompt,
)
from roboflow_workflows.core_steps.models.foundation.anthropic_claude import v6
from roboflow_workflows.core_steps.models.foundation.anthropic_claude.v6 import (
    PROMPT_BUILDERS,
    AnthropicClaudeBlockV6,
    BlockManifest,
    encode_image_for_task,
    execute_claude_request,
)
from roboflow_workflows.errors import ModelDiscontinuationError, RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.v1.compiler.entities import InputSubstitution
from roboflow_workflows.execution_engine.v1.executor.runtime_input_validator import (
    validate_runtime_input,
)

from tests.unit_tests.core_steps._vlm_prediction_readers import (
    detection_boxes,
    detection_class_names,
    detection_masks,
)
from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

BLOCK_TYPE = "roboflow_core/anthropic_claude@v6"
ANTHROPIC_CLIENT = (
    "roboflow_workflows.core_steps.models.foundation.anthropic_claude.v6"
    ".anthropic.Anthropic"
)

# Accepts `temperature` and a manual thinking budget.
LEGACY_MODEL = "claude-sonnet-4-6"
# Rejects `temperature`; thinking is adaptive.
NEW_GENERATION_MODEL = "claude-sonnet-5-5"

# Two models the block offers. The discontinuation tests pretend Anthropic
# retired the first one and replaced it with the second.
RETIRED_MODEL = "claude-opus-4-1"
SERVED_MODEL = "claude-opus-4-5"
SERVED_MODEL_EXACT_VERSION = "claude-opus-4-5-20251101"

MESSAGES = [{"role": "user", "content": "Hello"}]
PROXY_RESPONSE = {
    "stop_reason": "end_turn",
    "content": [{"type": "text", "text": "ok"}],
    "usage": {"input_tokens": 11, "output_tokens": 7},
}


def _specification(**overrides: Any) -> Dict[str, Any]:
    specification = {
        "type": BLOCK_TYPE,
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "prompt": "describe the image",
    }
    specification.update(overrides)

    return specification


def _image(width: int, height: int) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _workflow_image(width: int, height: int) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        numpy_image=_image(width, height),
    )


def _build_prompt(task_type: str, **overrides: Any) -> tuple:
    arguments = {
        "base64_image": "BASE64",
        "prompt": "what is it?",
        "classes": ["cat", "dog"],
        "output_structure": {"color": "color of the object"},
        "image_width": 640,
        "image_height": 480,
        "media_type": "image/png",
    }
    arguments.update(overrides)

    return PROMPT_BUILDERS[task_type](**arguments)


def _image_part(media_type: str = "image/jpeg") -> dict:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": "BASE64"},
    }


def _request_with_managed_key(
    client: RecordingPlatformClient, **overrides: Any
) -> tuple:
    arguments = {
        "roboflow_api_key": "workspace-key",
        "anthropic_api_key": "rf_key:account",
        "system_prompt": "be brief",
        "messages": MESSAGES,
        "model_version": LEGACY_MODEL,
        "max_tokens": None,
        "temperature": None,
        "extended_thinking": None,
        "thinking_budget_tokens": None,
    }
    arguments.update(overrides)

    return execute_claude_request(platform_client=client, **arguments)


def _anthropic_response(
    stop_reason: str = "end_turn", blocks: Optional[List[Mock]] = None
) -> Mock:
    if blocks is None:
        blocks = [Mock(type="text", text="ok")]

    return Mock(
        stop_reason=stop_reason,
        content=blocks,
        usage=Mock(input_tokens=11, output_tokens=7),
    )


def _request_with_own_key(response: Mock, **overrides: Any) -> tuple:
    """Run a request with the user's Anthropic key against a mocked SDK client.

    Returns the block's result and the arguments the SDK client was called with.
    """
    arguments = {
        "roboflow_api_key": None,
        "anthropic_api_key": "sk-ant-test",
        "system_prompt": None,
        "messages": MESSAGES,
        "model_version": LEGACY_MODEL,
        "max_tokens": 100,
        "temperature": None,
        "extended_thinking": None,
        "thinking_budget_tokens": None,
    }
    arguments.update(overrides)
    with patch(ANTHROPIC_CLIENT) as anthropic_class:
        stream = MagicMock()
        stream.__enter__.return_value = stream
        stream.get_final_message.return_value = response
        anthropic_class.return_value.messages.stream.return_value = stream
        result = execute_claude_request(platform_client=MagicMock(), **arguments)
        sdk_arguments = anthropic_class.return_value.messages.stream.call_args.kwargs

    return result, sdk_arguments


def _run_block(
    client: RecordingPlatformClient,
    *,
    task_type: str = "caption",
    classes: Optional[List[str]] = None,
    image: Optional[WorkflowImageData] = None,
    model_version: str = LEGACY_MODEL,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    block = AnthropicClaudeBlockV6(api_key="workspace-key", platform_client=client)
    image = image if image is not None else _workflow_image(width=64, height=64)
    results = block.run(
        images=Batch.init(content=[image], indices=[(0,)]),
        task_type=task_type,
        prompt=None,
        output_structure=None,
        classes=classes,
        model_version=model_version,
        max_tokens=None,
        temperature=None,
        extended_thinking=None,
        thinking_budget_tokens=None,
        max_image_size=1024,
        max_concurrent_requests=1,
        api_key="rf_key:account",
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


@pytest.fixture
def retired_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend Anthropic retired RETIRED_MODEL in favour of SERVED_MODEL."""
    monkeypatch.setitem(
        v6.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(successor=SERVED_MODEL),
    )
    # The substitution warning is logged once per process; start clean.
    monkeypatch.setattr(model_discontinuation, "_WARNINGS_EMITTED", set())


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------


def test_manifest_parses_minimal_specification_with_defaults() -> None:
    # when
    manifest = BlockManifest.model_validate(_specification())

    # then
    assert manifest.type == BLOCK_TYPE
    assert manifest.model_version == "claude-sonnet-5-5"
    assert manifest.api_key == "rf_key:account"
    assert manifest.max_image_size == 1024
    assert manifest.on_selected_model_discontinuation == "substitute_with_successor"


@pytest.mark.parametrize(
    "task_type, missing_field",
    [
        ("unconstrained", "prompt"),
        ("visual-question-answering", "prompt"),
        ("classification", "classes"),
        ("multi-label-classification", "classes"),
        ("object-detection", "classes"),
        ("structured-answering", "output_structure"),
    ],
)
def test_manifest_requires_the_field_each_task_depends_on(
    task_type: str, missing_field: str
) -> None:
    # given
    specification = _specification(task_type=task_type, prompt=None)

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert f"`{missing_field}` parameter required" in str(error.value)


def test_manifest_accepts_tasks_that_need_no_extra_field() -> None:
    # when
    manifests = [
        BlockManifest.model_validate(_specification(task_type=task_type, prompt=None))
        for task_type in ("ocr", "caption", "detailed-caption")
    ]

    # then
    assert [m.task_type for m in manifests] == ["ocr", "caption", "detailed-caption"]


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_claude_56_supports_all_tasks(model: str) -> None:
    for task in PROMPT_BUILDERS:
        BlockManifest.model_validate(
            _specification(
                task_type=task,
                model_version=model,
                classes=["cat"],
                output_structure={"color": "color of the cat"},
            )
        )

    _, request = _request_with_own_key(
        _anthropic_response(), model_version=model, max_tokens=None
    )
    assert request["model"] == model
    assert request["max_tokens"] == 128000


def test_segmentation_rejects_unsupported_models_before_request() -> None:
    task = "instance-segmentation"
    with pytest.raises(ValidationError, match="Instance segmentation"):
        BlockManifest.model_validate(_specification(task_type=task, classes=["cat"]))

    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)
    with pytest.raises(ValueError, match="Instance segmentation"):
        _run_block(client, task_type=task, classes=["cat"], model_version=LEGACY_MODEL)
    assert not client.posts


def test_manifest_rejects_temperature_combined_with_extended_thinking() -> None:
    # given
    specification = _specification(extended_thinking=True, temperature=0.5)

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "`temperature` cannot be used" in str(error.value)


def test_manifest_rejects_thinking_budget_not_below_max_tokens() -> None:
    # given
    specification = _specification(
        extended_thinking=True, thinking_budget_tokens=4096, max_tokens=4096
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "must be less than `max_tokens`" in str(error.value)


def test_manifest_rejects_a_model_the_block_never_offered() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(model_version="claude-2"))


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------


def test_unconstrained_prompt_sends_the_user_prompt_without_system_prompt() -> None:
    # when
    system_prompt, messages = _build_prompt("unconstrained", prompt="what is it?")

    # then
    assert system_prompt is None
    assert messages == [
        {
            "role": "user",
            "content": [_image_part(), {"type": "text", "text": "what is it?"}],
        }
    ]


def test_ocr_prompt_sends_only_the_image() -> None:
    # when
    system_prompt, messages = _build_prompt("ocr")

    # then
    assert system_prompt.startswith("You act as OCR model.")
    assert messages == [{"role": "user", "content": [_image_part()]}]


def test_vqa_prompt_sends_the_question() -> None:
    # when
    system_prompt, messages = _build_prompt(
        "visual-question-answering", prompt="how many cats?"
    )

    # then
    assert system_prompt.startswith("You act as Visual Question Answering model.")
    assert messages[0]["content"] == [
        _image_part(),
        {"type": "text", "text": "Question: how many cats?"},
    ]


def test_caption_prompt_asks_for_a_short_caption() -> None:
    # when
    system_prompt, messages = _build_prompt("caption")

    # then
    assert system_prompt.endswith("Caption should be short.")
    assert messages == [{"role": "user", "content": [_image_part()]}]


def test_detailed_caption_prompt_asks_for_an_extensive_caption() -> None:
    # when
    system_prompt, messages = _build_prompt("detailed-caption")

    # then
    assert system_prompt.endswith("Caption should be extensive.")
    assert messages == [{"role": "user", "content": [_image_part()]}]


def test_classification_prompt_lists_the_classes_and_the_answer_structure() -> None:
    # when
    system_prompt, messages = _build_prompt("classification", classes=["cat", "dog"])

    # then
    assert '{"class_name": "class-name", "confidence": 0.4}' in system_prompt
    assert messages[0]["content"] == [
        _image_part(),
        {
            "type": "text",
            "text": "List of all classes to be recognised by model: cat, dog",
        },
    ]


def test_multi_label_classification_prompt_asks_for_a_list_of_classes() -> None:
    # when
    system_prompt, messages = _build_prompt(
        "multi-label-classification", classes=["cat", "dog"]
    )

    # then
    assert '{"predicted_classes": [{"class": "class-name-1"' in system_prompt
    assert messages[0]["content"][1]["text"].endswith("model: cat, dog")


def test_structured_answering_prompt_serialises_the_output_structure() -> None:
    # when
    system_prompt, messages = _build_prompt(
        "structured-answering", output_structure={"color": "color of the object"}
    )

    # then
    assert system_prompt.startswith("You are supposed to produce responses in JSON.")
    assert messages[0]["content"][1]["text"] == (
        "Specification of requirements regarding output fields: \n"
        '{\n    "color": "color of the object"\n}'
    )


def test_object_detection_prompt_uses_the_absolute_pixel_template() -> None:
    # given
    expected_text = build_object_detection_prompt(
        box_format="xyxy_absolute",
        classes=["cat", "dog"],
        upload_width=640,
        upload_height=480,
    )

    # when
    system_prompt, messages = _build_prompt(
        "object-detection",
        classes=["cat", "dog"],
        image_width=640,
        image_height=480,
        media_type="image/png",
    )

    # then
    assert system_prompt is None
    assert messages[0]["content"] == [
        _image_part(media_type="image/png"),
        {"type": "text", "text": expected_text},
    ]


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------


def test_detection_image_is_resized_to_claude_dimensions_and_sent_as_png() -> None:
    # given: Claude resizes a 3200x1600 upload to 2576x1288
    image = _image(width=3200, height=1600)

    # when
    encoded_image, media_type, width, height = encode_image_for_task(
        image, task_type="object-detection", max_image_size=1024
    )

    # then
    decoded_image = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded_image), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert media_type == "image/png"
    assert (width, height) == (2576, 1288)
    assert decoded_image.shape[:2] == (1288, 2576)


def test_detection_image_falls_back_to_jpeg_when_the_png_is_too_large(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    monkeypatch.setattr(v6, "DETECTION_MAX_PNG_PAYLOAD_BYTES", 10)
    image = _image(width=3200, height=1600)

    # when
    _, media_type, width, height = encode_image_for_task(
        image, task_type="object-detection", max_image_size=1024
    )

    # then: the format changes, the resolution does not
    assert media_type == "image/jpeg"
    assert (width, height) == (2576, 1288)


def test_other_tasks_downscale_the_image_to_max_image_size_as_jpeg() -> None:
    # given
    image = _image(width=3200, height=1600)

    # when
    _, media_type, width, height = encode_image_for_task(
        image, task_type="caption", max_image_size=1024
    )

    # then
    assert media_type == "image/jpeg"
    assert (width, height) == (1024, 512)


# --------------------------------------------------------------------------
# Request through the Roboflow proxy (Roboflow-managed key)
# --------------------------------------------------------------------------


def test_managed_key_request_posts_the_payload_to_the_anthropic_proxy() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    result = _request_with_managed_key(client, temperature=0.4)

    # then
    assert result == ("ok", 11, 7)
    assert len(client.posts) == 1
    assert client.posts[0]["endpoint"] == "apiproxy/anthropic"
    assert client.posts[0]["api_key"] == "workspace-key"
    assert client.posts[0]["payload"] == {
        "model": LEGACY_MODEL,
        "anthropic_api_key": "rf_key:account",
        "messages": MESSAGES,
        "max_tokens": v6.MAX_OUTPUT_TOKENS[LEGACY_MODEL],
        "system": "be brief",
        "temperature": 0.4,
    }


def test_managed_key_request_sends_a_thinking_budget_to_a_legacy_model() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _request_with_managed_key(
        client,
        model_version=LEGACY_MODEL,
        extended_thinking=True,
        thinking_budget_tokens=5000,
    )

    # then
    payload = client.posts[0]["payload"]
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 5000}
    assert "temperature" not in payload


def test_managed_key_request_adapts_controls_for_a_new_generation_model() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _request_with_managed_key(client, model_version=NEW_GENERATION_MODEL)
    _request_with_managed_key(
        client,
        model_version=NEW_GENERATION_MODEL,
        temperature=0.4,
        extended_thinking=True,
        thinking_budget_tokens=5000,
    )

    # then: temperature is dropped and thinking is adaptive
    plain_payload, thinking_payload = [post["payload"] for post in client.posts]
    assert "thinking" not in plain_payload
    assert "temperature" not in thinking_payload
    assert thinking_payload["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize(
    "response, expected_message",
    [
        ({"stop_reason": "max_tokens", "content": []}, "max_tokens limit was reached"),
        ({"stop_reason": "refusal", "content": []}, "unexpected stop reason: refusal"),
        ({"stop_reason": "end_turn", "content": []}, "returned no content"),
        (
            {"stop_reason": "end_turn", "content": [{"type": "thinking"}]},
            "returned no text content",
        ),
    ],
)
def test_managed_key_request_raises_for_an_unusable_response(
    response: dict, expected_message: str
) -> None:
    # given
    client = RecordingPlatformClient(post_response=response)

    # when / then
    with pytest.raises(ValueError, match=expected_message):
        _request_with_managed_key(client)


# --------------------------------------------------------------------------
# Request straight to Anthropic (user's own key)
# --------------------------------------------------------------------------


def test_own_key_request_calls_anthropic_with_the_exact_model_version() -> None:
    # when
    result, sdk_arguments = _request_with_own_key(
        _anthropic_response(),
        model_version="claude-haiku-4-5",
        system_prompt="be brief",
        temperature=0.4,
    )

    # then
    assert result == ("ok", 11, 7)
    assert sdk_arguments == {
        "system": "be brief",
        "messages": MESSAGES,
        "max_tokens": 100,
        "model": "claude-haiku-4-5-20251001",
        "temperature": 0.4,
    }


def test_own_key_request_adapts_controls_for_a_new_generation_model() -> None:
    # when
    _, sdk_arguments = _request_with_own_key(
        _anthropic_response(),
        model_version=NEW_GENERATION_MODEL,
        max_tokens=None,
        temperature=0.4,
        extended_thinking=True,
        thinking_budget_tokens=5000,
    )

    # then
    assert sdk_arguments["system"] is NOT_GIVEN
    assert sdk_arguments["temperature"] is NOT_GIVEN
    assert sdk_arguments["thinking"] == {"type": "adaptive"}
    assert sdk_arguments["max_tokens"] == v6.MAX_OUTPUT_TOKENS[NEW_GENERATION_MODEL]


def test_own_key_request_returns_the_text_that_follows_a_thinking_block() -> None:
    # given
    response = _anthropic_response(
        blocks=[Mock(type="thinking"), Mock(type="text", text="the answer")]
    )

    # when
    result, _ = _request_with_own_key(response)

    # then
    assert result == ("the answer", 11, 7)


@pytest.mark.parametrize(
    "response, expected_message",
    [
        (_anthropic_response(stop_reason="max_tokens"), "max_tokens limit was reached"),
        (_anthropic_response(stop_reason="refusal"), "unexpected stop reason: refusal"),
        (_anthropic_response(blocks=[Mock(type="thinking")]), "no text content"),
    ],
)
def test_own_key_request_raises_for_an_unusable_response(
    response: Mock, expected_message: str
) -> None:
    # when / then
    with pytest.raises(ValueError, match=expected_message):
        _request_with_own_key(response)


# --------------------------------------------------------------------------
# run(): wiring of the request and the shared decoder
# --------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_claude_56_segments_disconnected_regions_in_original_pixels(model: str) -> None:
    # The second region sits inside the first region's hole.
    components = [
        {
            "outer": [322, 161, 1610, 161, 1610, 1127, 322, 1127],
            "holes": [[644, 322, 1288, 322, 1288, 966, 644, 966]],
        },
        {"outer": [805, 483, 1127, 483, 1127, 805, 805, 805], "holes": []},
    ]
    answer = json.dumps({"segmentations": [{"label": "cat", "components": components}]})
    client = RecordingPlatformClient(
        post_response={**PROXY_RESPONSE, "content": [{"type": "text", "text": answer}]}
    )
    (result,) = _run_block(
        client,
        task_type="instance-segmentation",
        model_version=model,
        classes=["cat"],
        image=_workflow_image(width=3200, height=1600),
    )

    payload = client.posts[0]["payload"]
    assert payload["model"] == model
    assert payload["max_tokens"] == 128000
    image, prompt = payload["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/png"
    assert prompt["text"].startswith(
        "Segment every visible instance of these classes: cat."
    )
    assert "2576 pixels wide and 1288 pixels high" in prompt["text"]
    assert 'Each instance has "label" and "components".' in prompt["text"]
    assert 'Each component has "outer" and "holes".' in prompt["text"]
    assert 'return {"segmentations": []}.' in prompt["text"]
    assert result["error_status"] is False
    assert detection_class_names(result["predictions"]) == ["cat"]
    assert detection_boxes(result["predictions"]) == [[400, 200, 2000, 1400]]
    (mask,) = detection_masks(result["predictions"])
    expected = np.zeros((1600, 3200), dtype=bool)
    expected[200:1400, 400:2000] = True
    expected[400:1200, 800:1600] = False
    expected[600:1000, 1000:1400] = True
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize(
    "components",
    [
        [],
        [{"outer": [0, 0, 20, 0, 0, 20]}],
        [{"outer": [0, 0, 20, 0, 0, 20], "holes": [[40, 40, 50, 40, 40, 50]]}],
        [{"outer": [0, 0, 65, 0, 0, 20], "holes": []}],
        [{"outer": [0, 0, 20, 0, 0, 20], "holes": []}] * 167,
    ],
)
def test_claude_rejects_an_invalid_mask(components: list) -> None:
    answer = json.dumps({"segmentations": [{"label": "cat", "components": components}]})
    client = RecordingPlatformClient(
        post_response={**PROXY_RESPONSE, "content": [{"type": "text", "text": answer}]}
    )
    (result,) = _run_block(
        client,
        task_type="instance-segmentation",
        model_version="claude-opus-5-6",
        classes=["cat"],
    )
    assert result["error_status"] is True
    assert result["predictions"] is None


@pytest.mark.parametrize(
    "entries, expected_labels",
    [
        ([], []),
        (
            [
                {"label": "cat", "components": []},
                {
                    "label": "cat",
                    "components": [{"outer": [0, 0, 20, 0, 0, 20], "holes": []}],
                },
            ],
            ["cat"],
        ),
    ],
)
def test_claude_accepts_empty_or_partially_valid_segmentations(
    entries: list, expected_labels: list
) -> None:
    answer = json.dumps({"segmentations": entries})
    client = RecordingPlatformClient(
        post_response={**PROXY_RESPONSE, "content": [{"type": "text", "text": answer}]}
    )
    (result,) = _run_block(
        client,
        task_type="instance-segmentation",
        model_version="claude-sonnet-5-6",
        classes=["cat"],
    )
    assert result["error_status"] is False
    assert detection_class_names(result["predictions"]) == expected_labels


def test_run_decodes_detections_into_pixels_of_the_original_image() -> None:
    # given: a 3200x1600 image is uploaded as 2576x1288, so the box Claude
    # returns in upload pixels is 3200 / 2576 times smaller than the original
    answer = '[{"box_2d": [644, 322, 1288, 966], "label": "cat"}]'
    client = RecordingPlatformClient(
        post_response={**PROXY_RESPONSE, "content": [{"type": "text", "text": answer}]}
    )

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=3200, height=1600),
    )

    # then
    assert set(result) == {
        "output",
        "classes",
        "input_tokens",
        "output_tokens",
        "predictions",
        "error_status",
        "inference_id",
    }
    assert result["output"] == answer
    assert result["classes"] == ["cat", "dog"]
    assert (result["input_tokens"], result["output_tokens"]) == (11, 7)
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[800.0, 400.0, 1600.0, 1200.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


# --------------------------------------------------------------------------
# Dependent resources
# --------------------------------------------------------------------------


def test_fixed_model_is_reported_under_its_exact_version() -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version="claude-haiku-4-5")
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.metadata.provider == "anthropic"
    assert resource.metadata.model_id == "claude-haiku-4-5-20251001"


# --------------------------------------------------------------------------
# Model discontinuation
#
# The mechanism is shared code tested in `common/test_model_discontinuation.py`.
# These tests cover this block's table, defaults and wiring. The table ships
# empty, so the `retired_model` fixture pretends Anthropic retired a model.
# --------------------------------------------------------------------------


def test_every_default_model_is_served() -> None:
    # when
    default_model = BlockManifest.model_fields["model_version"].default

    # then: a default must never be a discontinued model
    assert default_model in v6.MODEL_VERSION_IDS


def test_every_transition_points_at_a_served_model() -> None:
    # then: a successor is never a retired model, so there is no chain to follow
    for retired_model, transition in v6.DISCONTINUED_MODEL_TRANSITIONS.items():
        assert retired_model not in v6.MODEL_VERSION_IDS
        assert transition.successor in v6.MODEL_VERSION_IDS


def test_every_transition_yields_settings_the_successor_accepts() -> None:
    # given: every task the block supports, with the fields each one requires
    specifications = [
        _specification(
            task_type=task_type,
            prompt="describe the image",
            classes=["cat", "dog"],
            output_structure={"color": "color of the object"},
        )
        for task_type in v6.SUPPORTED_TASK_TYPES_LIST
    ]

    # then: a retired model either compiles or is refused as discontinued;
    # any other error means the transition needs `adapt_parameters`
    for retired_model in v6.DISCONTINUED_MODEL_TRANSITIONS:
        for specification in specifications:
            try:
                BlockManifest.model_validate(
                    {**specification, "model_version": retired_model}
                )
            except ValidationError as error:
                assert "was discontinued" in str(error), (retired_model, specification)


def test_policy_field_offers_two_named_options() -> None:
    # when
    schema = BlockManifest.model_json_schema()

    # then
    policy_schema = schema["properties"]["on_selected_model_discontinuation"]
    assert policy_schema["default"] == "substitute_with_successor"
    assert policy_schema["enum"] == ["substitute_with_successor", "raise_error"]
    assert policy_schema["values_metadata"] == {
        "substitute_with_successor": {
            "name": "Substitute with successor",
            "description": "Run the model that replaced it, adjusting settings it does not accept",
        },
        "raise_error": {
            "name": "Raise error",
            "description": "Fail the step, so the model never changes without your decision",
        },
    }


def test_manifest_rejects_an_unknown_policy() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(
            _specification(on_selected_model_discontinuation="ignore")
        )


def test_manifest_keeps_a_fixed_discontinued_model_and_reports_its_successor(
    retired_model: None,
) -> None:
    # when
    manifest = BlockManifest.model_validate(_specification(model_version=RETIRED_MODEL))
    (resource,) = manifest.discover_dependent_resources()

    # then: the saved value is not rewritten; `run()` does the swap
    assert manifest.model_version == RETIRED_MODEL
    assert resource.metadata.model_id == SERVED_MODEL_EXACT_VERSION


def test_manifest_rejects_a_fixed_discontinued_model_under_raise_error(
    retired_model: None,
) -> None:
    # given
    specification = _specification(
        model_version=RETIRED_MODEL, on_selected_model_discontinuation="raise_error"
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert f"Model `{RETIRED_MODEL}` was discontinued by Anthropic" in str(error.value)
    assert f"its successor is `{SERVED_MODEL}`" in str(error.value)


def test_manifest_rejects_a_task_the_transition_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: a successor that, unlike the retired model, cannot detect objects
    def refuse_object_detection(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters["task_type"] == "object-detection":
            raise ModelDiscontinuationError(
                f"Model `{RETIRED_MODEL}` was discontinued by Anthropic. Its "
                f"successor `{SERVED_MODEL}` does not support object detection."
            )
        return parameters

    monkeypatch.setitem(
        v6.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=refuse_object_detection
        ),
    )

    # when
    caption_manifest = BlockManifest.model_validate(
        _specification(model_version=RETIRED_MODEL, task_type="caption")
    )
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(
            _specification(
                model_version=RETIRED_MODEL,
                task_type="object-detection",
                classes=["cat"],
            )
        )

    # then
    assert caption_manifest.model_version == RETIRED_MODEL
    assert "does not support object detection" in str(error.value)


def test_manifest_leaves_a_model_selector_untouched(retired_model: None) -> None:
    # given
    specification = _specification(
        model_version="$inputs.model", on_selected_model_discontinuation="raise_error"
    )

    # when
    manifest = BlockManifest.model_validate(specification)
    (resource,) = manifest.discover_dependent_resources()

    # then: the selector is reported as it is. Under `raise_error` its
    # resolver names a served model and declares a discontinued one
    # unresolvable, because the step will fail before any request.
    assert manifest.model_version == "$inputs.model"
    assert resource.metadata.model_id == "$inputs.model"
    assert (
        resource.metadata.model_id_resolver(SERVED_MODEL) == SERVED_MODEL_EXACT_VERSION
    )
    assert resource.metadata.model_id_resolver(RETIRED_MODEL) is None


def test_selector_resolver_names_the_successor_of_a_discontinued_model(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version="$inputs.model")
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert (
        resource.metadata.model_id_resolver(SERVED_MODEL) == SERVED_MODEL_EXACT_VERSION
    )
    assert (
        resource.metadata.model_id_resolver(RETIRED_MODEL) == SERVED_MODEL_EXACT_VERSION
    )


def test_discontinued_workflow_input_is_accepted_under_substitution(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version="$inputs.model")
    )

    # when / then: the engine's input validation does not raise
    validate_runtime_input(
        runtime_parameters={"model": RETIRED_MODEL},
        input_substitutions=[
            InputSubstitution(
                input_parameter_name="model",
                step_manifest=manifest,
                manifest_property="model_version",
            )
        ],
    )


def test_discontinued_workflow_input_fails_input_validation_under_raise_error(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(
            model_version="$inputs.model",
            on_selected_model_discontinuation="raise_error",
        )
    )

    # when: the engine validates workflow inputs before any step runs
    with pytest.raises(RuntimeInputError) as error:
        validate_runtime_input(
            runtime_parameters={"model": RETIRED_MODEL},
            input_substitutions=[
                InputSubstitution(
                    input_parameter_name="model",
                    step_manifest=manifest,
                    manifest_property="model_version",
                )
            ],
        )

    # then
    assert "was discontinued by Anthropic" in str(error.value.inner_error)


def test_run_requests_the_successor_of_a_discontinued_model(
    retired_model: None,
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when: `run()` receives the retired value, fixed or delivered by a selector
    (result,) = _run_block(
        client,
        model_version=RETIRED_MODEL,
        on_selected_model_discontinuation="substitute_with_successor",
    )

    # then
    assert result["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [SERVED_MODEL]


def test_run_raises_under_raise_error_for_a_model_produced_by_another_step(
    retired_model: None,
) -> None:
    # given: a `$steps` selector value is not covered by input validation
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="was discontinued by Anthropic"):
        _run_block(
            client,
            model_version=RETIRED_MODEL,
            on_selected_model_discontinuation="raise_error",
        )

    # then: the step failed before any request was sent
    assert client.posts == []


def test_run_logs_the_substitution_once_across_calls(
    retired_model: None, caplog: pytest.LogCaptureFixture
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            _run_block(client, model_version=RETIRED_MODEL)

    # then
    assert [record.getMessage() for record in caplog.records] == [
        f"Model {RETIRED_MODEL} was discontinued by Anthropic; "
        f"running its successor {SERVED_MODEL}."
    ]
