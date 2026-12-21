"""Tests for the Google Gemini v7 block.

The block is a full copy of v6 plus ``on_selected_model_discontinuation``, so
this file covers the whole module on its own: manifest, prompt builders, image
preparation, both request paths, ``run()`` wiring and model discontinuation.

Decoding of model answers is shared code tested in
``common/test_vlm_decoding.py``; here only its wiring into ``run()`` is checked.
"""

import base64
import json
import logging
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest
import requests
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import model_discontinuation
from roboflow_workflows.core_steps.common.model_discontinuation import ModelTransition
from roboflow_workflows.core_steps.common.vlm_decoding import (
    build_object_detection_prompt,
)
from roboflow_workflows.core_steps.common.vlm_decoding.argon_segmentation import (
    ARGON_SEGMENTATION_PROMPT,
    ARGON_SEGMENTATION_SCHEMA,
)
from roboflow_workflows.core_steps.common.vlm_decoding.keypoint_detection import (
    build_keypoint_detection_prompt,
    build_keypoint_response_schema,
    resolve_keypoint_skeletons,
)
from roboflow_workflows.core_steps.loader import KINDS_SERIALIZERS
from roboflow_workflows.core_steps.models.foundation.google_gemini import v7
from roboflow_workflows.core_steps.models.foundation.google_gemini.v7 import (
    MODEL_ALIASES,
    PROMPT_BUILDERS,
    SEGMENTATION_MODEL_IDS,
    BlockManifest,
    GoogleGeminiBlockV7,
    execute_gemini_request,
    google_api_key_safe_raise_for_status,
    run_gemini_prompting,
)
from roboflow_workflows.errors import ModelDiscontinuationError, RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.v1.compiler.entities import InputSubstitution
from roboflow_workflows.execution_engine.v1.executor.runtime_input_validator import (
    validate_runtime_input,
)

from tests.unit_tests.core_steps._vlm_prediction_readers import (
    detection_boxes,
    detection_class_names,
)
from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

BLOCK_TYPE = "roboflow_core/google_gemini@v7"
REQUESTS_POST = (
    "roboflow_workflows.core_steps.models.foundation.google_gemini.v7.requests.post"
)

# Accepts `thinking_level` (low, medium, high) and native code execution;
# `temperature` is not sent to it.
THINKING_MODEL = "gemini-3.1-pro-preview"
# Has no `thinking_level` and no native code execution; accepts `temperature`.
TEMPERATURE_MODEL = "gemini-2.5-flash"
# One of the models that run instance segmentation.
SEGMENTATION_MODEL = "gemini-4-argon"

# Two models the block offers. The discontinuation tests pretend Google
# retired the first one and replaced it with the second.
# `thinking_level`: minimal, low, medium, high.
RETIRED_MODEL = "gemini-3.5-flash"
# `thinking_level`: low, medium, high. Does not run instance segmentation.
SERVED_MODEL = "gemini-3.7-flash"

KEYPOINT_SCHEMA = {
    "plate": {
        "keypoints": ["TL", "TR", "BR", "BL"],
        "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
    }
}
PLAIN_TEXT_CONFIG = {"response_mime_type": "text/plain", "candidate_count": 1}
JSON_CONFIG = {"response_mime_type": "application/json", "candidate_count": 1}

PROMPT = {
    "contents": {"parts": [{"text": "Hello"}], "role": "user"},
    "generationConfig": PLAIN_TEXT_CONFIG,
}
GEMINI_RESPONSE = {
    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}],
    "usageMetadata": {
        "promptTokenCount": 11,
        "candidatesTokenCount": 5,
        "thoughtsTokenCount": 2,
    },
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


def _build_prompt(task_type: str, **overrides: Any) -> dict:
    arguments = {
        "base64_image": "BASE64",
        "prompt": "what is it?",
        "output_structure": {"color": "color of the object"},
        "classes": ["cat", "dog"],
        "model_version": THINKING_MODEL,
        "temperature": None,
        "thinking_level": None,
        "max_tokens": None,
        "keypoint_skeletons": None,
    }
    arguments.update(overrides)

    return PROMPT_BUILDERS[task_type](**arguments)


def _image_part(mime_type: str = "image/jpeg") -> dict:
    return {"inline_data": {"mime_type": mime_type, "data": "BASE64"}}


def _answer(text: str) -> dict:
    """Gemini response whose only candidate answers with ``text``."""
    return {
        **GEMINI_RESPONSE,
        "candidates": [
            {"finishReason": "STOP", "content": {"parts": [{"text": text}]}}
        ],
    }


def _prompt_with_managed_key(client: RecordingPlatformClient, **overrides: Any) -> list:
    """Build the prompt for one image and send it through the Roboflow proxy.

    The request the block sent is in ``client.posts``.
    """
    arguments = {
        "roboflow_api_key": "workspace-key",
        "images": [_workflow_image(width=64, height=32).to_inference_format()],
        "task_type": "caption",
        "prompt": None,
        "output_structure": None,
        "classes": None,
        "google_api_key": "rf_key:account",
        "model_version": THINKING_MODEL,
        "max_tokens": None,
        "temperature": None,
        "thinking_level": None,
        "google_code_execution": None,
        "max_concurrent_requests": 1,
        "reference_examples": None,
        "reference_parts_cache": None,
        "keypoint_schema": None,
    }
    arguments.update(overrides)

    return run_gemini_prompting(platform_client=client, **arguments)


def _uploaded_image(client: RecordingPlatformClient) -> tuple:
    """Return the MIME type and the decoded pixels of the image the block sent."""
    image_part, _ = client.posts[0]["payload"]["contents"]["parts"]
    image_bytes = base64.b64decode(image_part["inline_data"]["data"])
    pixels = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    return image_part["inline_data"]["mime_type"], image_bytes, pixels


def _request_with_own_key(response_data: dict) -> tuple:
    """Run a request with the user's Google key against a mocked HTTP call.

    Returns the block's result and the mocked ``requests.post``.
    """
    with patch(REQUESTS_POST) as post:
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = response_data
        result = execute_gemini_request(
            roboflow_api_key=None,
            platform_client=MagicMock(),
            google_api_key="google-key",
            prompt=PROMPT,
            model_version=THINKING_MODEL,
        )

    return result, post


def _reference_example() -> dict:
    """One labeled 200x100 example image with a single `cat` box."""
    _, encoded_image = cv2.imencode(".png", np.full((100, 200, 3), 255, dtype=np.uint8))

    return {
        "image": {
            "type": "base64",
            "value": base64.b64encode(encoded_image.tobytes()).decode("ascii"),
        },
        "annotations": [{"x": 50, "y": 50, "width": 40, "height": 20, "class": "cat"}],
    }


def _keypoint_instances(predictions: Any) -> List[dict]:
    """Serialise keypoint predictions, whichever representation carries them."""
    serializer = KINDS_SERIALIZERS[KEYPOINT_DETECTION_PREDICTION_KIND.name]

    return serializer(predictions)["predictions"]


def _run_block(
    client: RecordingPlatformClient,
    *,
    task_type: str = "caption",
    classes: Optional[List[str]] = None,
    keypoint_schema: Optional[dict] = None,
    image: Optional[WorkflowImageData] = None,
    model_version: str = THINKING_MODEL,
    thinking_level: Optional[str] = None,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    block = GoogleGeminiBlockV7(api_key="workspace-key", platform_client=client)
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
        thinking_level=thinking_level,
        google_code_execution=None,
        max_concurrent_requests=1,
        api_key="rf_key:account",
        reference_examples=None,
        keypoint_schema=keypoint_schema,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


@pytest.fixture
def retired_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend Google retired RETIRED_MODEL in favour of SERVED_MODEL."""
    monkeypatch.setitem(
        v7.DISCONTINUED_MODEL_TRANSITIONS,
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
    assert manifest.model_version == "gemini-3.1-pro-preview"
    assert manifest.api_key == "rf_key:account"
    assert manifest.thinking_level is None
    assert manifest.google_code_execution is False
    assert manifest.on_selected_model_discontinuation == "substitute_with_successor"


@pytest.mark.parametrize(
    "task_type, missing_field",
    [
        ("unconstrained", "prompt"),
        ("visual-question-answering", "prompt"),
        ("classification", "classes"),
        ("multi-label-classification", "classes"),
        ("object-detection", "classes"),
        ("keypoint-detection", "classes"),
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


def test_manifest_requires_keypoint_schema_for_keypoint_detection() -> None:
    # given
    specification = _specification(task_type="keypoint-detection", classes=["plate"])

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "`keypoint_schema` parameter required" in str(error.value)


def test_manifest_accepts_tasks_that_need_no_extra_field() -> None:
    # when
    manifests = [
        BlockManifest.model_validate(_specification(task_type=task_type, prompt=None))
        for task_type in ("ocr", "caption", "detailed-caption")
    ]

    # then
    assert [m.task_type for m in manifests] == ["ocr", "caption", "detailed-caption"]


@pytest.mark.parametrize("alias, model_id", sorted(MODEL_ALIASES.items()))
def test_manifest_replaces_an_alias_with_the_served_model(
    alias: str, model_id: str
) -> None:
    # when
    manifest = BlockManifest.model_validate(_specification(model_version=alias))

    # then
    assert manifest.model_version == model_id
    assert model_id in v7.MODEL_VERSION_IDS


@pytest.mark.parametrize("alias, model_id", sorted(MODEL_ALIASES.items()))
def test_run_sends_the_served_model_for_an_alias_from_a_selector(
    alias: str, model_id: str
) -> None:
    # given: a value delivered by a selector reaches `run()` as it was provided
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)
    manifest = BlockManifest.model_validate(
        _specification(model_version="$inputs.model")
    )
    (resource,) = manifest.discover_dependent_resources()

    # when
    _run_block(client, model_version=alias)

    # then
    assert [post["payload"]["model"] for post in client.posts] == [model_id]
    assert resource.metadata.model_id_resolver(alias) == model_id


def test_the_helium_id_shipped_in_0_8_2_is_an_alias_of_the_google_id() -> None:
    assert MODEL_ALIASES["gemini-4-helium"] == "gemini-helium"
    assert "gemini-4-helium" not in v7.SELECTABLE_MODEL_VERSIONS


def test_manifest_accepts_a_thinking_level_the_model_supports() -> None:
    # given
    specification = _specification(model_version=THINKING_MODEL, thinking_level="high")

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.thinking_level == "high"


@pytest.mark.parametrize(
    "model_version, thinking_level, expected_message",
    [
        (
            THINKING_MODEL,
            "minimal",
            "supports thinking_level values ['low', 'medium', 'high'], got 'minimal'",
        ),
        (TEMPERATURE_MODEL, "low", "does not support configurable thinking_level"),
    ],
)
def test_manifest_rejects_a_thinking_level_the_model_does_not_support(
    model_version: str, thinking_level: str, expected_message: str
) -> None:
    # given
    specification = _specification(
        model_version=model_version, thinking_level=thinking_level
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert expected_message in str(error.value)


def test_manifest_leaves_the_thinking_level_unchecked_for_a_model_selector() -> None:
    # given
    specification = _specification(model_version="$inputs.model", thinking_level="max")

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.thinking_level == "max"


@pytest.mark.parametrize("model_version", sorted(SEGMENTATION_MODEL_IDS))
def test_manifest_accepts_instance_segmentation_for_gemini_4_models(
    model_version: str,
) -> None:
    # given
    specification = _specification(
        task_type="instance-segmentation",
        prompt=None,
        classes=["cat"],
        model_version=model_version,
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.model_version == model_version


def test_manifest_rejects_instance_segmentation_for_other_models() -> None:
    # given
    specification = _specification(
        task_type="instance-segmentation",
        prompt=None,
        classes=["cat"],
        model_version=THINKING_MODEL,
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "Instance segmentation is not supported for this model" in str(error.value)


def test_manifest_rejects_code_execution_for_keypoint_detection() -> None:
    # given
    specification = _specification(
        task_type="keypoint-detection",
        prompt=None,
        classes=["plate"],
        keypoint_schema=KEYPOINT_SCHEMA,
        google_code_execution=True,
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "`google_code_execution` is not supported for task" in str(error.value)


def test_manifest_rejects_reference_examples_for_a_task_without_boxes() -> None:
    # given
    specification = _specification(
        task_type="classification",
        prompt=None,
        classes=["cat", "dog"],
        reference_examples=[_reference_example()],
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "`reference_examples` are only supported for the" in str(error.value)


def test_manifest_rejects_a_model_the_block_never_offered() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(model_version="gemini-1.0-pro"))


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


def test_actual_outputs_narrow_predictions_for_segmentation_and_keypoints() -> None:
    # given
    segmentation_manifest = BlockManifest.model_validate(
        _specification(
            task_type="instance-segmentation",
            prompt=None,
            classes=["cat"],
            model_version=SEGMENTATION_MODEL,
        )
    )
    keypoint_manifest = BlockManifest.model_validate(
        _specification(
            task_type="keypoint-detection",
            prompt=None,
            classes=["plate"],
            keypoint_schema=KEYPOINT_SCHEMA,
        )
    )

    # when
    segmentation_outputs = segmentation_manifest.get_actual_outputs()
    keypoint_outputs = keypoint_manifest.get_actual_outputs()

    # then
    segmentation_kinds = {o.name: o.kind for o in segmentation_outputs}
    keypoint_kinds = {o.name: o.kind for o in keypoint_outputs}
    assert list(segmentation_kinds) == [
        "output",
        "classes",
        "input_tokens",
        "output_tokens",
        "predictions",
        "error_status",
        "inference_id",
    ]
    assert segmentation_kinds["predictions"] == [
        RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
        INSTANCE_SEGMENTATION_PREDICTION_KIND,
    ]
    assert keypoint_kinds["predictions"] == [KEYPOINT_DETECTION_PREDICTION_KIND]


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------


def test_unconstrained_prompt_sends_the_user_prompt_without_system_prompt() -> None:
    # when
    request = _build_prompt("unconstrained", prompt="what is it?")

    # then
    assert request == {
        "contents": {"parts": [_image_part(), {"text": "what is it?"}], "role": "user"},
        "generationConfig": PLAIN_TEXT_CONFIG,
    }


def test_ocr_prompt_asks_to_read_the_text() -> None:
    # when
    request = _build_prompt("ocr")

    # then
    system_prompt = request["systemInstruction"]["parts"][0]["text"]
    assert system_prompt.startswith("You act as OCR model.")
    assert request["contents"]["parts"] == [_image_part(), {"text": "Read the text"}]
    assert request["generationConfig"] == PLAIN_TEXT_CONFIG


def test_vqa_prompt_sends_the_question() -> None:
    # when
    request = _build_prompt("visual-question-answering", prompt="how many cats?")

    # then
    system_prompt = request["systemInstruction"]["parts"][0]["text"]
    assert system_prompt.startswith("You act as Visual Question Answering model.")
    assert request["contents"]["parts"] == [
        _image_part(),
        {"text": "Question: how many cats?"},
    ]


def test_caption_prompt_asks_for_a_short_caption() -> None:
    # when
    request = _build_prompt("caption")

    # then
    system_prompt = request["systemInstruction"]["parts"][0]["text"]
    assert system_prompt.endswith("Caption should be short.")
    assert request["contents"]["parts"] == [
        _image_part(),
        {"text": "Caption the image"},
    ]


def test_detailed_caption_prompt_asks_for_an_extensive_caption() -> None:
    # when
    request = _build_prompt("detailed-caption")

    # then
    system_prompt = request["systemInstruction"]["parts"][0]["text"]
    assert system_prompt.endswith("Caption should be extensive.")
    assert request["contents"]["parts"] == [
        _image_part(),
        {"text": "Caption the image"},
    ]


def test_classification_prompt_lists_the_classes_and_asks_for_json() -> None:
    # when
    request = _build_prompt("classification", classes=["cat", "dog"])

    # then
    system_prompt = request["systemInstruction"]["parts"][0]["text"]
    assert '{"class_name": "class-name", "confidence": 0.4}' in system_prompt
    assert request["contents"]["parts"] == [
        _image_part(),
        {"text": "List of all classes to be recognised by model: cat, dog"},
    ]
    assert request["generationConfig"] == JSON_CONFIG


def test_multi_label_classification_prompt_asks_for_a_list_of_classes() -> None:
    # when
    request = _build_prompt("multi-label-classification", classes=["cat", "dog"])

    # then
    system_prompt = request["systemInstruction"]["parts"][0]["text"]
    assert '{"predicted_classes": [{"class": "class-name-1"' in system_prompt
    assert request["contents"]["parts"][1]["text"].endswith("model: cat, dog")
    assert request["generationConfig"] == JSON_CONFIG


def test_structured_answering_prompt_serialises_the_output_structure() -> None:
    # when
    request = _build_prompt(
        "structured-answering", output_structure={"color": "color of the object"}
    )

    # then
    system_prompt = request["systemInstruction"]["parts"][0]["text"]
    assert system_prompt.startswith("You are supposed to produce responses in JSON.")
    assert request["contents"]["parts"][1]["text"] == (
        "Specification of requirements regarding output fields: \n"
        '{\n    "color": "color of the object"\n}'
    )
    assert request["generationConfig"] == JSON_CONFIG


def test_object_detection_prompt_uses_the_normalized_yxyx_template() -> None:
    # given
    expected_text = build_object_detection_prompt(
        box_format="yxyx_0_1000", classes=["cat", "dog"]
    )

    # when
    request = _build_prompt("object-detection", classes=["cat", "dog"])

    # then: the answer is constrained to `box_2d` boxes labeled with the classes
    assert "systemInstruction" not in request
    assert request["contents"]["parts"] == [_image_part(), {"text": expected_text}]
    response_schema = request["generationConfig"]["response_schema"]
    assert request["generationConfig"]["response_mime_type"] == "application/json"
    assert response_schema["items"]["required"] == ["box_2d", "label"]
    assert response_schema["items"]["properties"]["label"]["enum"] == ["cat", "dog"]


def test_instance_segmentation_prompt_sends_a_png_and_the_mask_schema() -> None:
    # when
    request = _build_prompt(
        "instance-segmentation", classes=["cat", "dog"], model_version="gemini-4-argon"
    )

    # then
    assert request["contents"]["parts"] == [
        _image_part(mime_type="image/png"),
        {"text": ARGON_SEGMENTATION_PROMPT.format(class_list="cat, dog")},
    ]
    assert request["generationConfig"] == {
        **JSON_CONFIG,
        "response_schema": ARGON_SEGMENTATION_SCHEMA,
    }


def test_keypoint_detection_prompt_constrains_the_answer_to_the_skeletons() -> None:
    # given
    skeletons = resolve_keypoint_skeletons(KEYPOINT_SCHEMA, classes=["plate"])

    # when
    request = _build_prompt(
        "keypoint-detection", classes=["plate"], keypoint_skeletons=skeletons
    )

    # then
    assert request["contents"]["parts"] == [
        _image_part(),
        {"text": build_keypoint_detection_prompt(skeletons)},
    ]
    assert request["generationConfig"] == {
        **JSON_CONFIG,
        "response_schema": build_keypoint_response_schema(skeletons),
    }


def test_prompt_for_a_thinking_model_carries_the_level_and_drops_temperature() -> None:
    # when
    request = _build_prompt(
        "caption",
        model_version=THINKING_MODEL,
        thinking_level="low",
        temperature=0.4,
        max_tokens=200,
    )

    # then
    assert request["generationConfig"] == {
        **PLAIN_TEXT_CONFIG,
        "max_output_tokens": 200,
        "thinking_config": {"thinking_level": "low"},
    }


def test_prompt_for_a_model_without_thinking_levels_carries_temperature() -> None:
    # when
    request = _build_prompt("caption", model_version=TEMPERATURE_MODEL, temperature=0.4)

    # then
    assert request["generationConfig"] == {**PLAIN_TEXT_CONFIG, "temperature": 0.4}


def test_prompt_rejects_a_thinking_level_the_model_does_not_support() -> None:
    # when / then
    with pytest.raises(ValueError, match="does not support configurable"):
        _build_prompt("caption", model_version=TEMPERATURE_MODEL, thinking_level="low")


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------


def test_segmentation_image_is_downscaled_to_1600_pixels_and_sent_as_png() -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)
    image = _workflow_image(width=3200, height=1600)

    # when
    _prompt_with_managed_key(
        client,
        images=[image.to_inference_format()],
        task_type="instance-segmentation",
        classes=["cat"],
        model_version=SEGMENTATION_MODEL,
    )

    # then
    mime_type, image_bytes, pixels = _uploaded_image(client)
    assert mime_type == "image/png"
    assert image_bytes.startswith(b"\x89PNG")
    assert pixels.shape[:2] == (800, 1600)


def test_other_tasks_send_the_image_at_its_original_size_as_jpeg() -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)
    image = _workflow_image(width=3200, height=1600)

    # when
    _prompt_with_managed_key(
        client,
        images=[image.to_inference_format()],
        task_type="object-detection",
        classes=["cat"],
    )

    # then
    mime_type, image_bytes, pixels = _uploaded_image(client)
    assert mime_type == "image/jpeg"
    assert image_bytes.startswith(b"\xff\xd8")
    assert pixels.shape[:2] == (1600, 3200)


# --------------------------------------------------------------------------
# Request through the Roboflow proxy (Roboflow-managed key)
# --------------------------------------------------------------------------


def test_managed_key_request_posts_the_prompt_to_the_gemini_proxy() -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    result = execute_gemini_request(
        roboflow_api_key="workspace-key",
        platform_client=client,
        google_api_key="rf_key:account",
        prompt=PROMPT,
        model_version=THINKING_MODEL,
    )

    # then: output tokens are the answer tokens plus the thinking tokens
    assert result == ("ok", 11, 7)
    assert len(client.posts) == 1
    assert client.posts[0]["endpoint"] == "apiproxy/gemini"
    assert client.posts[0]["api_key"] == "workspace-key"
    assert client.posts[0]["payload"] == {
        "model": THINKING_MODEL,
        "google_api_key": "rf_key:account",
        "contents": PROMPT["contents"],
        "generationConfig": PROMPT["generationConfig"],
    }


def test_managed_key_request_carries_the_generation_controls() -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    results = _prompt_with_managed_key(
        client, model_version=THINKING_MODEL, thinking_level="high", max_tokens=300
    )
    _prompt_with_managed_key(client, model_version=TEMPERATURE_MODEL, temperature=0.4)

    # then
    thinking_payload, temperature_payload = [post["payload"] for post in client.posts]
    assert results == [("ok", 11, 7)]
    assert thinking_payload["model"] == THINKING_MODEL
    assert thinking_payload["generationConfig"] == {
        **PLAIN_TEXT_CONFIG,
        "max_output_tokens": 300,
        "thinking_config": {"thinking_level": "high"},
    }
    assert temperature_payload["model"] == TEMPERATURE_MODEL
    assert temperature_payload["generationConfig"] == {
        **PLAIN_TEXT_CONFIG,
        "temperature": 0.4,
    }


def test_managed_key_request_enables_code_execution_only_where_supported() -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    _prompt_with_managed_key(
        client, model_version=THINKING_MODEL, google_code_execution=True
    )
    _prompt_with_managed_key(
        client, model_version=TEMPERATURE_MODEL, google_code_execution=True
    )
    _prompt_with_managed_key(
        client, model_version=THINKING_MODEL, google_code_execution=False
    )

    # then
    supported, unsupported, disabled = [post["payload"] for post in client.posts]
    assert supported["tools"] == [{"code_execution": {}}]
    assert "tools" not in unsupported
    assert "tools" not in disabled


def test_managed_key_request_returns_the_text_part_of_a_code_execution_answer() -> None:
    # given
    parts = [
        {"executableCode": {"language": "PYTHON", "code": "print(1)"}},
        {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}},
        {"text": "the answer"},
    ]
    response = {"candidates": [{"finishReason": "STOP", "content": {"parts": parts}}]}
    client = RecordingPlatformClient(post_response=response)

    # when
    result = _prompt_with_managed_key(client)

    # then: the response carries no usage, so token counts are unknown
    assert result == [("the answer", None, None)]


@pytest.mark.parametrize(
    "response, expected_message",
    [
        ({}, "returned no response candidates"),
        ({"candidates": []}, "returned no response candidates"),
        (
            {"candidates": [{"finishReason": "MAX_TOKENS"}]},
            "max_tokens limit was reached",
        ),
        ({"candidates": [{"finishReason": "SAFETY"}]}, "finish reason: SAFETY"),
        ({"candidates": [{"finishReason": "STOP"}]}, "Unable to parse Gemini API"),
        (
            {"candidates": [{"finishReason": "STOP", "content": {"parts": []}}]},
            "Unable to parse Gemini API",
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
        _prompt_with_managed_key(client)


def test_managed_key_request_reports_a_proxy_connection_failure() -> None:
    # given
    client = RecordingPlatformClient()
    client.post_mock.side_effect = requests.exceptions.ConnectionError("no route")

    # when / then
    with pytest.raises(RuntimeError, match="Failed to connect to Roboflow proxy"):
        _prompt_with_managed_key(client)


# --------------------------------------------------------------------------
# Request straight to Google (user's own key)
# --------------------------------------------------------------------------


def test_own_key_request_calls_the_google_api_with_the_key_in_a_header() -> None:
    # when
    result, post = _request_with_own_key(GEMINI_RESPONSE)

    # then
    assert result == ("ok", 11, 7)
    post.assert_called_once_with(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{THINKING_MODEL}:generateContent",
        headers={"Content-Type": "application/json", "x-goog-api-key": "google-key"},
        json=PROMPT,
        timeout=120,
    )


def test_own_key_request_raises_for_an_unusable_response() -> None:
    # given
    response_data = {"candidates": [{"finishReason": "RECITATION"}]}

    # when / then
    with pytest.raises(ValueError, match="finish reason: RECITATION"):
        _request_with_own_key(response_data)


def test_own_key_request_raises_the_http_error_google_answered_with() -> None:
    # given
    response = requests.Response()
    response.status_code = 403
    response.url = "https://generativelanguage.googleapis.com/v1beta/models"
    response._content = b'{"error": {"message": "forbidden"}}'

    # when / then
    with patch(REQUESTS_POST, return_value=response):
        with pytest.raises(requests.exceptions.HTTPError, match="403"):
            execute_gemini_request(
                roboflow_api_key=None,
                platform_client=MagicMock(),
                google_api_key="google-key",
                prompt=PROMPT,
                model_version=THINKING_MODEL,
            )


@pytest.mark.parametrize(
    "api_key, redacted_key",
    [
        ("AIzaSyD-secret-key", "AI\\*\\*\\*ey"),
        ("short", "\\*\\*\\*"),
    ],
)
def test_http_error_does_not_reveal_a_google_key_passed_in_the_url(
    api_key: str, redacted_key: str
) -> None:
    # given
    response = requests.Response()
    response.status_code = 400
    response.url = f"https://example.com/models?key={api_key}&alt=json"

    # when
    with pytest.raises(requests.exceptions.HTTPError) as error:
        google_api_key_safe_raise_for_status(response=response)

    # then
    assert api_key not in str(error.value)
    assert error.match(f"key={redacted_key}&alt=json")


def test_successful_response_passes_the_http_status_check() -> None:
    # given
    response = requests.Response()
    response.status_code = 200

    # when
    result = google_api_key_safe_raise_for_status(response=response)

    # then
    assert result is None


# --------------------------------------------------------------------------
# Checks repeated at execution, when selectors are resolved
# --------------------------------------------------------------------------


def test_prompting_rejects_instance_segmentation_for_an_unsupported_model() -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    with pytest.raises(ValueError, match="Instance segmentation is not supported"):
        _prompt_with_managed_key(
            client,
            task_type="instance-segmentation",
            classes=["cat"],
            model_version=THINKING_MODEL,
        )

    # then
    assert client.posts == []


@pytest.mark.parametrize(
    "task_type, model_version, classes",
    [
        ("instance-segmentation", SEGMENTATION_MODEL, ["cat"]),
        ("keypoint-detection", THINKING_MODEL, ["plate"]),
    ],
)
def test_prompting_rejects_code_execution_for_tasks_with_a_response_schema(
    task_type: str, model_version: str, classes: List[str]
) -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    with pytest.raises(ValueError, match="Code execution is not supported"):
        _prompt_with_managed_key(
            client,
            task_type=task_type,
            classes=classes,
            model_version=model_version,
            keypoint_schema=KEYPOINT_SCHEMA,
            google_code_execution=True,
        )

    # then
    assert client.posts == []


def test_prompting_rejects_an_unknown_task() -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when / then
    with pytest.raises(ValueError, match="Task type: pose not supported"):
        _prompt_with_managed_key(client, task_type="pose")


# --------------------------------------------------------------------------
# Reference examples
# --------------------------------------------------------------------------


def test_reference_examples_are_sent_before_the_image_to_label() -> None:
    # given
    client = RecordingPlatformClient(post_response=_answer("[]"))

    # when
    _prompt_with_managed_key(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        reference_examples=[_reference_example()],
    )

    # then
    parts = client.posts[0]["payload"]["contents"]["parts"]
    assert len(parts) == 6
    assert parts[0]["text"].startswith("Reference examples: other images")
    assert parts[1] == {"text": "Reference image 1:"}
    assert parts[2]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[3] == {"text": "Target image:"}
    assert parts[4]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[5]["text"].startswith("Detect all objects in the target image. ")


@pytest.mark.parametrize(
    "obb",
    [
        [[40, 40], [60, 40], [60, 60], [40, 60]],
        [40, 40, 60, 40, 60, 60, 40, 60],
    ],
)
def test_reference_examples_read_the_horizontal_box_of_an_annotation_with_an_extra_obb(
    obb,
) -> None:
    # given: this version never read `obb`, and workflows pin it with that input
    plain_example = _reference_example()
    example_with_obb = _reference_example()
    example_with_obb["annotations"][0]["obb"] = obb
    sent_requests = []

    # when
    for example in (plain_example, example_with_obb):
        client = RecordingPlatformClient(post_response=_answer("[]"))
        _prompt_with_managed_key(
            client,
            task_type="object-detection",
            classes=["cat", "dog"],
            reference_examples=[example],
        )
        sent_requests.append(client.posts[0]["payload"]["contents"]["parts"])

    # then
    assert len(sent_requests[0]) == 6
    assert sent_requests[1] == sent_requests[0]


def test_request_without_reference_examples_holds_the_image_and_the_prompt() -> None:
    # given
    client = RecordingPlatformClient(post_response=_answer("[]"))

    # when
    _prompt_with_managed_key(
        client, task_type="object-detection", classes=["cat"], reference_examples=[]
    )

    # then
    parts = client.posts[0]["payload"]["contents"]["parts"]
    assert len(parts) == 2
    assert parts[0]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[1]["text"].startswith("Detect all objects in this image. ")


# --------------------------------------------------------------------------
# run(): wiring of the request and the shared decoders
# --------------------------------------------------------------------------


def test_run_decodes_detections_into_pixels_of_the_original_image() -> None:
    # given: Gemini answers with [y_min, x_min, y_max, x_max] normalized to
    # 0-1000, so on an 800x400 image x scales by 0.8 and y by 0.4
    answer = '[{"box_2d": [250, 100, 750, 500], "label": "cat"}]'
    client = RecordingPlatformClient(post_response=_answer(answer))

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=800, height=400),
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
    assert detection_boxes(result["predictions"]) == [[80.0, 100.0, 400.0, 300.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


def test_run_decodes_a_segmentation_answer_with_the_mask_decoder() -> None:
    # given: one rectangle of [y, x] vertices normalized to 0-1000
    answer = json.dumps(
        [
            {
                "label": "cat",
                "box_2d": [0, 0, 1000, 1000],
                "mask": [
                    {
                        "outer": [[100, 100], [100, 600], [800, 600], [800, 100]],
                        "holes": [],
                    }
                ],
            }
        ]
    )
    client = RecordingPlatformClient(post_response=_answer(answer))

    # when
    (result,) = _run_block(
        client,
        task_type="instance-segmentation",
        classes=["cat"],
        image=_workflow_image(width=200, height=100),
        model_version=SEGMENTATION_MODEL,
    )

    # then: the box is the extent of the mask on the 200x100 image
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[20.0, 10.0, 121.0, 81.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


def test_run_decodes_a_keypoint_answer_with_the_keypoint_decoder() -> None:
    # given: boxes and points are normalized to 0-1000, as for detection
    answer = json.dumps(
        {
            "plate": [
                {
                    "box_2d": [250, 100, 750, 500],
                    "keypoints": {
                        "TL": {"point": [250, 100], "occluded": False},
                        "TR": {"point": [250, 500], "occluded": False},
                        "BR": {"point": [750, 500], "occluded": False},
                        "BL": {"point": [750, 100], "occluded": False},
                    },
                }
            ]
        }
    )
    client = RecordingPlatformClient(post_response=_answer(answer))

    # when
    (result,) = _run_block(
        client,
        task_type="keypoint-detection",
        classes=["plate"],
        keypoint_schema=KEYPOINT_SCHEMA,
        image=_workflow_image(width=800, height=400),
    )

    # then
    assert result["error_status"] is False
    (plate,) = _keypoint_instances(result["predictions"])
    assert plate["class"] == "plate"
    assert (plate["x"], plate["y"], plate["width"], plate["height"]) == (
        240.0,
        200.0,
        320.0,
        200.0,
    )
    assert [keypoint["class"] for keypoint in plate["keypoints"]] == [
        "TL",
        "TR",
        "BR",
        "BL",
    ]


# --------------------------------------------------------------------------
# Dependent resources
# --------------------------------------------------------------------------


def test_fixed_model_is_reported_as_a_google_model() -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version=TEMPERATURE_MODEL)
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.metadata.provider == "google"
    assert resource.metadata.model_id == TEMPERATURE_MODEL


# --------------------------------------------------------------------------
# Model discontinuation
#
# The mechanism is shared code tested in `common/test_model_discontinuation.py`.
# These tests cover this block's table, defaults and wiring. The table ships
# empty, so the `retired_model` fixture pretends Google retired a model.
# --------------------------------------------------------------------------


def _settings_rejected_without_naming_the_discontinuation(
    retired_model: str,
) -> List[tuple]:
    """List the (task, thinking level) pairs a retired model fails plainly on.

    Every task the block supports is tried with the fields it requires and with
    every thinking level, unset included. A pair is listed when the manifest
    rejects it with an error that does not say the model was discontinued.
    """
    rejected_settings = []
    for task_type in v7.SUPPORTED_TASK_TYPES_LIST:
        for thinking_level in [None, *v7.THINKING_LEVEL_VALUES]:
            specification = _specification(
                model_version=retired_model,
                task_type=task_type,
                prompt="describe the image",
                classes=["plate"],
                output_structure={"color": "color of the object"},
                keypoint_schema=KEYPOINT_SCHEMA,
                thinking_level=thinking_level,
            )
            try:
                BlockManifest.model_validate(specification)
            except ValidationError as error:
                if "was discontinued" not in str(error):
                    rejected_settings.append((task_type, thinking_level))

    return rejected_settings


def test_every_default_model_is_served() -> None:
    # when
    default_model = BlockManifest.model_fields["model_version"].default

    # then: a default must never be a discontinued model
    assert default_model in v7.MODEL_VERSION_IDS


def test_every_transition_points_at_a_served_model() -> None:
    # then: a successor is never a retired model, so there is no chain to follow
    for retired_model, transition in v7.DISCONTINUED_MODEL_TRANSITIONS.items():
        assert retired_model not in v7.MODEL_VERSION_IDS
        assert transition.successor in v7.MODEL_VERSION_IDS


def test_every_transition_yields_settings_the_successor_accepts() -> None:
    # then: with a retired model, every task and thinking level either
    # compiles or is refused as discontinued; any other error means the
    # transition needs `adapt_parameters`
    for retired_model in v7.DISCONTINUED_MODEL_TRANSITIONS:
        assert (
            _settings_rejected_without_naming_the_discontinuation(retired_model) == []
        ), retired_model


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
    assert resource.metadata.model_id == SERVED_MODEL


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
    assert f"Model `{RETIRED_MODEL}` was discontinued by Google" in str(error.value)
    assert f"its successor is `{SERVED_MODEL}`" in str(error.value)


def test_manifest_rejects_a_task_the_transition_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: a successor that, unlike the retired model, cannot segment
    def refuse_instance_segmentation(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters["task_type"] == "instance-segmentation":
            raise ModelDiscontinuationError(
                f"Model `{SEGMENTATION_MODEL}` was discontinued by Google. Its "
                f"successor `{SERVED_MODEL}` does not support instance segmentation."
            )
        return parameters

    monkeypatch.setitem(
        v7.DISCONTINUED_MODEL_TRANSITIONS,
        SEGMENTATION_MODEL,
        ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=refuse_instance_segmentation
        ),
    )

    # when
    caption_manifest = BlockManifest.model_validate(
        _specification(model_version=SEGMENTATION_MODEL, task_type="caption")
    )
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(
            _specification(
                model_version=SEGMENTATION_MODEL,
                task_type="instance-segmentation",
                classes=["cat"],
            )
        )

    # then
    assert caption_manifest.model_version == SEGMENTATION_MODEL
    assert f"Model `{SEGMENTATION_MODEL}` was discontinued by Google" in str(
        error.value
    )
    assert "does not support instance segmentation" in str(error.value)


def test_manifest_rejects_a_task_the_transition_does_not_adapt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: the same retirement, declared without `adapt_parameters`
    monkeypatch.setitem(
        v7.DISCONTINUED_MODEL_TRANSITIONS,
        SEGMENTATION_MODEL,
        ModelTransition(successor=SERVED_MODEL),
    )
    specification = _specification(
        model_version=SEGMENTATION_MODEL,
        task_type="instance-segmentation",
        classes=["cat"],
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)
    rejected_settings = _settings_rejected_without_naming_the_discontinuation(
        SEGMENTATION_MODEL
    )

    # then: the block's own error about the successor, which says nothing
    # about the discontinuation. This is the failure that
    # `test_every_transition_yields_settings_the_successor_accepts` reports
    # to the maintainer who retires a model.
    assert "Instance segmentation is not supported for this model" in str(error.value)
    assert "was discontinued" not in str(error.value)
    assert ("instance-segmentation", None) in rejected_settings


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
    assert resource.metadata.model_id_resolver(SERVED_MODEL) == SERVED_MODEL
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
    assert resource.metadata.model_id_resolver(SERVED_MODEL) == SERVED_MODEL
    assert resource.metadata.model_id_resolver(RETIRED_MODEL) == SERVED_MODEL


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
    assert "was discontinued by Google" in str(error.value.inner_error)


def test_run_requests_the_successor_of_a_discontinued_model(
    retired_model: None,
) -> None:
    # given
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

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
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    with pytest.raises(ValueError, match="was discontinued by Google"):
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
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            _run_block(client, model_version=RETIRED_MODEL)

    # then
    assert [record.getMessage() for record in caplog.records] == [
        f"Model {RETIRED_MODEL} was discontinued by Google; "
        f"running its successor {SERVED_MODEL}."
    ]


def test_run_passes_a_model_value_that_is_not_a_string_to_the_request() -> None:
    # given: a `$steps` selector can deliver any value, a list included
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    (result,) = _run_block(client, model_version=["x"])

    # then: the transition lookup let the value through; the block sent it to
    # the proxy as it is, the same as the v6 block does
    assert result["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [["x"]]


def test_fixed_thinking_level_is_adapted_for_the_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: `minimal` suits the retired model but not its successor
    def replace_minimal_with_low(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters.get("thinking_level") == "minimal":
            return {**parameters, "thinking_level": "low"}
        return parameters

    monkeypatch.setitem(
        v7.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=replace_minimal_with_low
        ),
    )
    specification = _specification(
        model_version=RETIRED_MODEL, thinking_level="minimal"
    )
    client = RecordingPlatformClient(post_response=GEMINI_RESPONSE)

    # when
    manifest = BlockManifest.model_validate(specification)
    _run_block(client, model_version=RETIRED_MODEL, thinking_level="minimal")

    # then: the saved values are not rewritten; `run()` adapts them
    assert manifest.model_version == RETIRED_MODEL
    assert manifest.thinking_level == "minimal"
    (post,) = client.posts
    assert post["payload"]["model"] == SERVED_MODEL
    assert post["payload"]["generationConfig"]["thinking_config"] == {
        "thinking_level": "low"
    }


HELIUM_MODEL = "gemini-helium"


def test_helium_is_the_first_listed_model() -> None:
    assert v7.MODEL_VERSION_IDS[0] == HELIUM_MODEL
    assert v7.MODEL_VERSION_IDS[1] == "gemini-4-hydrogen"
    assert v7.MODEL_VERSION_METADATA[HELIUM_MODEL]["name"] == "Gemini 4 Helium"
    assert HELIUM_MODEL in v7.SELECTABLE_MODEL_VERSIONS
    assert HELIUM_MODEL in v7.MODELS_SUPPORTING_THINKING_LEVEL
    assert HELIUM_MODEL not in v7.MODELS_SUPPORTING_NATIVE_CODE_EXECUTION


@pytest.mark.parametrize("level", ["low", "medium", "high", "xhigh", "max"])
def test_helium_accepts_its_thinking_levels(level: str) -> None:
    manifest = BlockManifest.model_validate(
        _specification(model_version=HELIUM_MODEL, thinking_level=level)
    )

    assert manifest.thinking_level == level


def test_helium_rejects_minimal_thinking_level() -> None:
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(
            _specification(model_version=HELIUM_MODEL, thinking_level="minimal")
        )


def test_helium_supports_instance_segmentation() -> None:
    manifest = BlockManifest.model_validate(
        _specification(
            task_type="instance-segmentation",
            prompt=None,
            classes=["cat"],
            model_version=HELIUM_MODEL,
        )
    )
    outputs = {output.name: output.kind for output in manifest.get_actual_outputs()}
    assert outputs["predictions"] == [
        RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
        INSTANCE_SEGMENTATION_PREDICTION_KIND,
    ]
    image = _workflow_image(width=2400, height=1200)
    with patch(
        "roboflow_workflows.core_steps.models.foundation.google_gemini.v7"
        ".execute_gemini_requests",
        return_value=[],
    ) as execute:
        run_gemini_prompting(
            roboflow_api_key=None,
            platform_client=None,
            images=[image.to_inference_format()],
            task_type="instance-segmentation",
            prompt=None,
            output_structure=None,
            classes=["cat"],
            google_api_key="key",
            model_version=HELIUM_MODEL,
            max_tokens=32768,
            temperature=0,
            thinking_level="low",
            google_code_execution=False,
            max_concurrent_requests=1,
        )
    (prompt,) = execute.call_args.kwargs["gemini_prompts"]
    assert "response_schema" in prompt["generationConfig"]
