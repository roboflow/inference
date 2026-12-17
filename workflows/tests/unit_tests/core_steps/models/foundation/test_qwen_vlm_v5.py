"""Tests for the Qwen VLM v5 block.

The block is a full copy of v4 plus ``on_selected_model_discontinuation``, so
this file covers the whole module on its own: manifest, prompt builders, image
preparation, the request handed to the Roboflow proxy, ``run()`` wiring on both
backends and model discontinuation.

Sending the request is shared code (``common/openrouter.py``) and decoding of
model answers is shared code (``common/test_vlm_decoding.py``); here only what
the block hands to them, and their wiring into ``run()``, is checked.
"""

import base64
import logging
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import model_discontinuation
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.model_discontinuation import ModelTransition
from roboflow_workflows.core_steps.common.vlm_decoding import (
    build_object_detection_prompt,
)
from roboflow_workflows.core_steps.models.foundation.qwen_vlm import v5
from roboflow_workflows.core_steps.models.foundation.qwen_vlm.v5 import (
    QWEN_PROMPT_BUILDERS,
    BlockManifest,
    QwenVlmBlockV5,
    _build_native_prompt,
    _coerce_native_response,
    encode_image_for_qwen_openrouter,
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
)
from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

BLOCK_TYPE = "roboflow_core/qwen_vlm@v5"

# Native backend: the default model (supports thinking) and its Roboflow id.
NATIVE_MODEL = "Qwen 3.5 VL 2B"
NATIVE_MODEL_ID = "qwen3_5-2b"
FINE_TUNED_LABEL = "Fine-tuned model"

# OpenRouter backend: the default model and its OpenRouter slug.
OPENROUTER_MODEL = "Qwen 3.7 Plus"
OPENROUTER_MODEL_SLUG = "qwen/qwen3.7-plus"
# Rejects disabled reasoning.
MODEL_REQUIRING_REASONING = "Qwen 3.8 Max"
# Supports xhigh but not medium.
MODEL_WITH_XHIGH_REASONING = "Qwen 4 Max"

# Two models the OpenRouter backend offers. The discontinuation tests pretend
# OpenRouter retired the first one and replaced it with the second.
RETIRED_MODEL = "Qwen 3.5 Plus 02-15"
RETIRED_MODEL_SLUG = "qwen/qwen3.5-plus-02-15"
SERVED_MODEL = "Qwen 3.6 Plus"
SERVED_MODEL_SLUG = "qwen/qwen3.6-plus"

PROXY_RESPONSE = {
    "choices": [{"message": {"content": "ok", "reasoning": "thought"}}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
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


def _workflow_image(width: int, height: int) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        numpy_image=np.zeros((height, width, 3), dtype=np.uint8),
    )


def _build_prompt(task_type: str, **overrides: Any) -> List[dict]:
    arguments = {
        "base64_image": "BASE64",
        "prompt": "what is it?",
        "classes": ["cat", "dog"],
        "output_structure": {"color": "color of the object"},
    }
    arguments.update(overrides)

    return QWEN_PROMPT_BUILDERS[task_type](**arguments)


def _single_user_message(text: str) -> List[dict]:
    """The only message shape the block sends: image first, then the text."""
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,BASE64"},
                },
                {"type": "text", "text": text},
            ],
        }
    ]


def _proxy_response(content: str) -> dict:
    return {
        "choices": [{"message": {"content": content, "reasoning": "thought"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def _run_block(
    client: RecordingPlatformClient,
    *,
    backend: str = "openrouter",
    openrouter_model_version: str = OPENROUTER_MODEL,
    task_type: str = "caption",
    classes: Optional[List[str]] = None,
    image: Optional[WorkflowImageData] = None,
    reasoning_effort: str = "none",
    privacy_level: str = "deny",
    max_tokens: Optional[int] = 2048,
    temperature: Optional[float] = None,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    """Run the block on the OpenRouter backend with the Roboflow-managed key."""
    block = QwenVlmBlockV5(
        model_manager=None,
        api_key="workspace-key",
        step_execution_mode=StepExecutionMode.LOCAL,
        platform_client=client,
    )
    image = image if image is not None else _workflow_image(width=64, height=64)
    results = block.run(
        images=Batch.init(content=[image], indices=[(0,)]),
        backend=backend,
        model_version=NATIVE_MODEL,
        fine_tuned_model_id=None,
        openrouter_model_version=openrouter_model_version,
        task_type=task_type,
        prompt=None,
        enable_thinking=False,
        reasoning_effort=reasoning_effort,
        output_structure=None,
        classes=classes,
        api_key="rf_key:account",
        privacy_level=privacy_level,
        max_tokens=max_tokens,
        temperature=temperature,
        max_concurrent_requests=1,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


def _run_native_block(
    model_manager: MagicMock,
    *,
    model_version: str = NATIVE_MODEL,
    fine_tuned_model_id: Optional[str] = None,
    openrouter_model_version: str = OPENROUTER_MODEL,
    task_type: str = "caption",
    classes: Optional[List[str]] = None,
    image: Optional[WorkflowImageData] = None,
    enable_thinking: bool = False,
    max_tokens: Optional[int] = 2048,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    """Run the block on the native backend, in-process, on a mocked model manager."""
    block = QwenVlmBlockV5(
        model_manager=model_manager,
        api_key="workspace-key",
        step_execution_mode=StepExecutionMode.LOCAL,
        platform_client=RecordingPlatformClient(),
    )
    image = image if image is not None else _workflow_image(width=64, height=64)
    results = block.run(
        images=Batch.init(content=[image], indices=[(0,)]),
        backend="native",
        model_version=model_version,
        fine_tuned_model_id=fine_tuned_model_id,
        openrouter_model_version=openrouter_model_version,
        task_type=task_type,
        prompt=None,
        enable_thinking=enable_thinking,
        reasoning_effort="none",
        output_structure=None,
        classes=classes,
        api_key="rf_key:account",
        privacy_level="deny",
        max_tokens=max_tokens,
        temperature=None,
        max_concurrent_requests=1,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


@pytest.fixture
def retired_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend OpenRouter retired RETIRED_MODEL in favour of SERVED_MODEL."""
    monkeypatch.setitem(
        v5.DISCONTINUED_MODEL_TRANSITIONS,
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
    assert manifest.backend == "native"
    assert manifest.model_version == NATIVE_MODEL
    assert manifest.fine_tuned_model_id is None
    assert manifest.openrouter_model_version == OPENROUTER_MODEL
    assert manifest.enable_thinking is False
    assert manifest.reasoning_effort == "none"
    assert manifest.max_tokens == 2048
    assert manifest.temperature is None
    assert manifest.api_key == "rf_key:account"
    assert manifest.privacy_level == "deny"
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


def test_manifest_accepts_the_native_and_the_openrouter_backend() -> None:
    # when
    native = BlockManifest.model_validate(_specification(backend="native"))
    openrouter = BlockManifest.model_validate(_specification(backend="openrouter"))

    # then
    assert (native.backend, openrouter.backend) == ("native", "openrouter")


def test_manifest_rejects_an_unknown_backend() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(backend="dashscope"))


def test_manifest_requires_fine_tuned_model_id_for_the_fine_tuned_label() -> None:
    # given
    specification = _specification(backend="native", model_version=FINE_TUNED_LABEL)

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "`fine_tuned_model_id` is required" in str(error.value)


def test_manifest_accepts_the_fine_tuned_label_with_a_model_id() -> None:
    # given
    specification = _specification(
        backend="native",
        model_version=FINE_TUNED_LABEL,
        fine_tuned_model_id="my-workspace/3",
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.model_version == FINE_TUNED_LABEL
    assert manifest.fine_tuned_model_id == "my-workspace/3"


def test_manifest_resets_a_stale_fine_tuned_label_on_the_openrouter_backend() -> None:
    # given: the native picker was left on the fine-tuned label before the
    # user switched the backend
    specification = _specification(backend="openrouter", model_version=FINE_TUNED_LABEL)

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.model_version == NATIVE_MODEL


@pytest.mark.parametrize(
    "openrouter_model_version, reasoning_effort",
    [
        (OPENROUTER_MODEL, "xhigh"),
        (MODEL_WITH_XHIGH_REASONING, "medium"),
        ("Qwen 4 35B A3B", "medium"),
    ],
)
def test_manifest_rejects_a_reasoning_level_the_openrouter_model_lacks(
    openrouter_model_version: str, reasoning_effort: str
) -> None:
    # given
    specification = _specification(
        backend="openrouter",
        openrouter_model_version=openrouter_model_version,
        reasoning_effort=reasoning_effort,
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "supports reasoning_effort values" in str(error.value)


def test_manifest_accepts_a_reasoning_level_the_openrouter_model_supports() -> None:
    # given
    specification = _specification(
        backend="openrouter",
        openrouter_model_version=MODEL_WITH_XHIGH_REASONING,
        reasoning_effort="xhigh",
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.reasoning_effort == "xhigh"


def test_manifest_does_not_check_the_reasoning_level_on_the_native_backend() -> None:
    # given: `xhigh` is not supported by the selected OpenRouter model, but
    # the native backend does not use `reasoning_effort`
    specification = _specification(
        backend="native",
        openrouter_model_version=OPENROUTER_MODEL,
        reasoning_effort="xhigh",
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.reasoning_effort == "xhigh"


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_manifest_rejects_temperature_outside_zero_to_two(temperature: float) -> None:
    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(_specification(temperature=temperature))

    # then
    assert "'temperature' parameter required to be in range" in str(error.value)


def test_manifest_rejects_an_openrouter_model_the_block_never_offered() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(
            _specification(backend="openrouter", openrouter_model_version="Qwen 9")
        )


def test_manifest_rejects_an_openrouter_model_as_the_native_model() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(
            _specification(backend="native", model_version=OPENROUTER_MODEL)
        )


# --------------------------------------------------------------------------
# Prompt builders (OpenRouter backend)
# --------------------------------------------------------------------------


def test_unconstrained_prompt_sends_the_user_prompt_after_the_image() -> None:
    # when
    messages = _build_prompt("unconstrained", prompt="what is it?")

    # then: one user message, no system role
    assert messages == _single_user_message("what is it?")


def test_ocr_prompt_asks_for_the_recognised_text_only() -> None:
    # when
    messages = _build_prompt("ocr")

    # then
    assert messages == _single_user_message(
        "You act as OCR model. Your task is to read text from the image and "
        "return it in paragraphs representing the structure of texts in the "
        "image. You should only return recognised text, nothing else."
    )


def test_vqa_prompt_appends_the_question_to_the_task_description() -> None:
    # when
    (message,) = _build_prompt("visual-question-answering", prompt="how many cats?")

    # then
    image_part, text_part = message["content"]
    assert message["role"] == "user"
    assert image_part["type"] == "image_url"
    assert text_part["text"].startswith("You act as Visual Question Answering model.")
    assert text_part["text"].endswith("\n\nQuestion: how many cats?")


def test_caption_prompt_asks_for_a_short_caption() -> None:
    # when
    messages = _build_prompt("caption")

    # then
    assert messages == _single_user_message(
        "You act as image caption model. Your task is to provide description "
        "of the image. Caption should be short."
    )


def test_detailed_caption_prompt_asks_for_an_extensive_caption() -> None:
    # when
    messages = _build_prompt("detailed-caption")

    # then
    assert messages == _single_user_message(
        "You act as image caption model. Your task is to provide description "
        "of the image. Caption should be extensive."
    )


def test_classification_prompt_lists_the_classes_and_the_answer_structure() -> None:
    # when
    (message,) = _build_prompt("classification", classes=["cat", "dog"])

    # then
    image_part, text_part = message["content"]
    assert message["role"] == "user"
    assert image_part["type"] == "image_url"
    assert '{"class_name": "class-name", "confidence": 0.4}' in text_part["text"]
    assert text_part["text"].endswith(
        "\n\nList of all classes to be recognised by model: cat, dog"
    )


def test_multi_label_classification_prompt_asks_for_a_list_of_classes() -> None:
    # when
    (message,) = _build_prompt("multi-label-classification", classes=["cat", "dog"])

    # then
    image_part, text_part = message["content"]
    assert message["role"] == "user"
    assert image_part["type"] == "image_url"
    assert '{"predicted_classes": [{"class": "class-name-1"' in text_part["text"]
    assert text_part["text"].endswith(
        "\n\nList of all classes to be recognised by model: cat, dog"
    )


def test_structured_answering_prompt_serialises_the_output_structure() -> None:
    # when
    (message,) = _build_prompt(
        "structured-answering", output_structure={"color": "color of the object"}
    )

    # then
    image_part, text_part = message["content"]
    assert message["role"] == "user"
    assert image_part["type"] == "image_url"
    assert text_part["text"].startswith("You are supposed to produce responses in JSON")
    assert text_part["text"].endswith(
        "\n\nSpecification of requirements regarding output fields: \n"
        '{\n    "color": "color of the object"\n}'
    )


def test_object_detection_prompt_uses_the_xyxy_0_1000_template() -> None:
    # given
    expected_text = build_object_detection_prompt(
        box_format="xyxy_0_1000", classes=["cat", "dog"]
    )

    # when
    messages = _build_prompt("object-detection", classes=["cat", "dog"])

    # then
    assert messages == _single_user_message(expected_text)


# --------------------------------------------------------------------------
# Prompt builder (native backend)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_type, expected_user_text, expected_system_text_start",
    [
        ("unconstrained", "what is it?", "You are a Qwen vision-language model"),
        ("ocr", "Extract the text from this image.", "You act as OCR model."),
        (
            "visual-question-answering",
            "Question: what is it?",
            "You act as Visual Question Answering model.",
        ),
        ("caption", "Caption this image.", "You act as image caption model."),
        (
            "detailed-caption",
            "Describe this image in detail.",
            "You act as image caption model.",
        ),
        (
            "classification",
            "List of all classes to be recognised by model: cat, dog",
            "You act as single-class classification model.",
        ),
        (
            "multi-label-classification",
            "List of all classes to be recognised by model: cat, dog",
            "You act as multi-label classification model.",
        ),
        (
            "structured-answering",
            "Specification of requirements regarding output fields: \n"
            '{\n    "color": "color of the object"\n}',
            "You are supposed to produce responses in JSON",
        ),
    ],
)
def test_native_prompt_joins_the_user_text_and_the_task_system_prompt(
    task_type: str, expected_user_text: str, expected_system_text_start: str
) -> None:
    # when
    native_prompt = _build_native_prompt(
        task_type=task_type,
        prompt="what is it?",
        output_structure={"color": "color of the object"},
        classes=["cat", "dog"],
    )

    # then
    user_text, system_text = native_prompt.split("<system_prompt>")
    assert user_text == expected_user_text
    assert system_text.startswith(expected_system_text_start)


def test_native_object_detection_prompt_is_the_xyxy_0_1000_template_alone() -> None:
    # given
    expected_text = build_object_detection_prompt(
        box_format="xyxy_0_1000", classes=["cat", "dog"]
    )

    # when
    native_prompt = _build_native_prompt(
        task_type="object-detection",
        prompt=None,
        output_structure=None,
        classes=["cat", "dog"],
    )

    # then: the system half stays empty
    assert native_prompt == expected_text + "<system_prompt>"


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------


def test_image_above_the_payload_limit_is_downscaled_to_a_jpeg_that_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: a noisy 400x200 image whose JPEG does not fit a 20 kB limit
    payload_limit = 20_000
    noise = np.random.default_rng(seed=0).integers(0, 256, size=(200, 400, 3))
    image = noise.astype(np.uint8)
    assert len(encode_image_for_qwen_openrouter(image)) > payload_limit
    monkeypatch.setattr(v5, "OPENROUTER_MAX_BASE64_BYTES", payload_limit)

    # when
    encoded_image = encode_image_for_qwen_openrouter(image)

    # then
    jpeg_bytes = base64.b64decode(encoded_image)
    decoded_image = cv2.imdecode(
        np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    height, width = decoded_image.shape[:2]
    assert jpeg_bytes[:2] == b"\xff\xd8"  # JPEG start-of-image marker
    assert len(encoded_image) <= payload_limit
    assert width < 400 and height < 200
    assert abs(width - 2 * height) <= 1  # aspect ratio is kept


# --------------------------------------------------------------------------
# run(): request handed to the Roboflow proxy (Roboflow-managed key)
# --------------------------------------------------------------------------


def test_run_posts_the_openrouter_slug_of_the_selected_model_to_the_proxy() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, openrouter_model_version=OPENROUTER_MODEL, task_type="caption")

    # then: reasoning is disabled by default
    assert len(client.posts) == 1
    assert client.posts[0]["endpoint"] == "apiproxy/openrouter"
    assert client.posts[0]["api_key"] == "workspace-key"
    payload = dict(client.posts[0]["payload"])
    (message,) = payload.pop("messages")
    assert payload == {
        "openrouter_api_key": "rf_key:account",
        "model": OPENROUTER_MODEL_SLUG,
        "max_tokens": 2048,
        "privacy_level": "deny",
        "reasoning": {"enabled": False},
    }
    assert message["role"] == "user"
    assert [part["type"] for part in message["content"]] == ["image_url", "text"]


def test_qwen4_35b_a3b_forwards_reasoning_precision_and_privacy() -> None:
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    _run_block(
        client,
        openrouter_model_version="Qwen 4 35B A3B",
        reasoning_effort="xhigh",
        privacy_level="zdr",
    )

    payload = client.posts[0]["payload"]
    assert payload["model"] == "qwen/qwen4-35b-a3b"
    assert payload["reasoning"] == {"effort": "xhigh"}
    assert payload["quantizations"] == ["fp8", "bf16", "fp32"]
    assert payload["privacy_level"] == "zdr"


def test_run_forwards_max_tokens_temperature_and_privacy_level() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, max_tokens=8192, temperature=0.4, privacy_level="zdr")

    # then
    payload = client.posts[0]["payload"]
    assert payload["max_tokens"] == 8192
    assert payload["temperature"] == 0.4
    assert payload["privacy_level"] == "zdr"


def test_run_requests_the_default_token_limit_when_max_tokens_is_unset() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, max_tokens=None)

    # then
    assert (
        client.posts[0]["payload"]["max_tokens"]
        == v5.QWEN_OPENROUTER_DEFAULT_MAX_TOKENS
    )


@pytest.mark.parametrize(
    "openrouter_model_version", [OPENROUTER_MODEL, MODEL_REQUIRING_REASONING]
)
def test_run_sends_the_selected_reasoning_effort(
    openrouter_model_version: str,
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(
        client,
        openrouter_model_version=openrouter_model_version,
        reasoning_effort="high",
    )

    # then
    assert client.posts[0]["payload"]["reasoning"] == {"effort": "high"}


def test_run_sends_low_effort_when_reasoning_is_disabled_for_a_model_requiring_it() -> (
    None
):
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(
        client,
        openrouter_model_version=MODEL_REQUIRING_REASONING,
        reasoning_effort="none",
    )

    # then
    payload = client.posts[0]["payload"]
    assert payload["model"] == "qwen/qwen3.8-max"
    assert payload["reasoning"] == {"effort": "low"}


def test_run_raises_for_a_reasoning_level_the_input_model_lacks() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="supports reasoning_effort values"):
        _run_block(
            client,
            openrouter_model_version=OPENROUTER_MODEL,
            reasoning_effort="xhigh",
        )

    # then: the step failed before any request was sent
    assert client.posts == []


@pytest.mark.parametrize("openrouter_model_version", ["Qwen 9", NATIVE_MODEL])
def test_run_raises_for_an_input_model_the_openrouter_backend_never_offered(
    openrouter_model_version: str,
) -> None:
    # given: a made-up label, and a label only the native backend offers
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="Unknown OpenRouter Qwen variant"):
        _run_block(client, openrouter_model_version=openrouter_model_version)

    # then
    assert client.posts == []


def test_run_raises_for_an_unknown_backend() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="Unknown backend: dashscope"):
        _run_block(client, backend="dashscope")

    # then
    assert client.posts == []


# --------------------------------------------------------------------------
# run(): wiring of the request and the shared decoder (OpenRouter backend)
# --------------------------------------------------------------------------


def test_run_decodes_detections_into_pixels_of_the_original_image() -> None:
    # given: Qwen answers on a 0-1000 grid, so on a 2000x1000 image one grid
    # unit is 2 px horizontally and 1 px vertically
    answer = '[{"box_2d": [100, 200, 500, 600], "label": "cat"}]'
    client = RecordingPlatformClient(post_response=_proxy_response(content=answer))

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=2000, height=1000),
    )

    # then
    assert set(result) == {
        "output",
        "classes",
        "thinking",
        "input_tokens",
        "output_tokens",
        "predictions",
        "error_status",
        "inference_id",
    }
    assert result["output"] == answer
    assert result["classes"] == ["cat", "dog"]
    assert result["thinking"] == "thought"
    assert (result["input_tokens"], result["output_tokens"]) == (11, 7)
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[200.0, 200.0, 1000.0, 600.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


# --------------------------------------------------------------------------
# run(): native backend, in-process
# --------------------------------------------------------------------------


def test_native_run_asks_the_model_manager_and_decodes_its_answer() -> None:
    # given: with thinking enabled the model returns the trace and the answer
    answer = '[{"box_2d": [100, 200, 500, 600], "label": "cat"}]'
    model_manager = MagicMock()
    model_manager.run_lmm.return_value = {
        "response": {"thinking": "thought", "answer": answer}
    }

    # when
    (result,) = _run_native_block(
        model_manager,
        model_version=NATIVE_MODEL,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=2000, height=1000),
        enable_thinking=True,
        max_tokens=512,
    )

    # then
    model_manager.add_model.assert_called_once_with(
        model_id=NATIVE_MODEL_ID, api_key="workspace-key"
    )
    request = model_manager.run_lmm.call_args.kwargs
    assert request["model_id"] == NATIVE_MODEL_ID
    assert request["api_key"] == "workspace-key"
    assert request["prompt"] == _build_native_prompt(
        task_type="object-detection",
        prompt=None,
        output_structure=None,
        classes=["cat", "dog"],
    )
    assert request["enable_thinking"] is True
    assert request["max_new_tokens"] == 512
    assert set(result) == {
        "output",
        "classes",
        "thinking",
        "input_tokens",
        "output_tokens",
        "predictions",
        "error_status",
        "inference_id",
    }
    assert result["output"] == answer
    assert result["thinking"] == "thought"
    assert (result["input_tokens"], result["output_tokens"]) == (None, None)
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[200.0, 200.0, 1000.0, 600.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


def test_native_run_loads_the_fine_tuned_model_for_the_fine_tuned_label() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_lmm.return_value = {"response": "a cat"}

    # when
    (result,) = _run_native_block(
        model_manager,
        model_version=FINE_TUNED_LABEL,
        fine_tuned_model_id="my-workspace/3",
    )

    # then
    assert model_manager.run_lmm.call_args.kwargs["model_id"] == "my-workspace/3"
    assert (result["output"], result["thinking"]) == ("a cat", "")


def test_native_run_drops_enable_thinking_for_a_model_without_thinking() -> None:
    # given
    model_manager = MagicMock()
    model_manager.run_lmm.return_value = {"response": "a cat"}

    # when
    _run_native_block(
        model_manager, model_version="Qwen 2.5 VL 7B", enable_thinking=True
    )

    # then
    request = model_manager.run_lmm.call_args.kwargs
    assert request["model_id"] == "qwen25-vl-7b"
    assert request["enable_thinking"] is False


@pytest.mark.parametrize(
    "native_response, expected_output, expected_thinking",
    [
        ("a cat", "a cat", ""),
        ({"thinking": "thought", "answer": "a cat"}, "a cat", "thought"),
        ({"answer": "a cat"}, "a cat", ""),
        ({"thinking": "thought"}, '{"thinking": "thought"}', ""),
        (None, "", ""),
        (["a", "cat"], '["a", "cat"]', ""),
    ],
)
def test_native_response_is_split_into_output_and_thinking(
    native_response: Any, expected_output: str, expected_thinking: str
) -> None:
    # when
    output, thinking = _coerce_native_response(native_response)

    # then
    assert (output, thinking) == (expected_output, expected_thinking)


# --------------------------------------------------------------------------
# Dependent resources
# --------------------------------------------------------------------------


def test_fixed_openrouter_model_is_reported_under_its_openrouter_slug() -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(backend="openrouter", openrouter_model_version="Qwen 3.8 Flash")
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.metadata.provider == "openrouter"
    assert resource.metadata.model_id == "qwen/qwen3.8-flash"


def test_fixed_native_model_is_reported_under_its_roboflow_model_id() -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(backend="native", model_version=NATIVE_MODEL)
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.resource_type.value == "roboflow_platform_model"
    assert resource.metadata.model_id == NATIVE_MODEL_ID


# --------------------------------------------------------------------------
# Model discontinuation (OpenRouter backend)
#
# The mechanism is shared code tested in `common/test_model_discontinuation.py`.
# These tests cover this block's table, defaults and wiring. The table ships
# empty, so the `retired_model` fixture pretends OpenRouter retired a model.
# Only `openrouter_model_version` is covered by the table; the native backend
# ignores it.
# --------------------------------------------------------------------------


def test_every_default_model_is_served() -> None:
    # when
    default_model = BlockManifest.model_fields["openrouter_model_version"].default

    # then: a default must never be a discontinued model
    assert default_model in v5.OPENROUTER_VARIANT_LABELS


def test_every_transition_points_at_a_served_model() -> None:
    # then: a successor is never a retired model, so there is no chain to follow
    for retired_model, transition in v5.DISCONTINUED_MODEL_TRANSITIONS.items():
        assert retired_model not in v5.OPENROUTER_VARIANT_LABELS
        assert transition.successor in v5.OPENROUTER_VARIANT_LABELS


def test_every_transition_yields_settings_the_successor_accepts() -> None:
    # given: every task the OpenRouter backend supports, with the fields each
    # one requires,
    # combined with the default reasoning level (field left out) and every
    # level the field accepts
    reasoning_settings = [{}] + [
        {"reasoning_effort": level} for level in v5.REASONING_EFFORT_OPTIONS
    ]
    specifications = [
        _specification(
            backend="openrouter",
            task_type=task_type,
            prompt="describe the image",
            classes=["cat", "dog"],
            output_structure={"color": "color of the object"},
            **reasoning_setting,
        )
        for task_type in v5.SUPPORTED_TASK_TYPES_LIST
        for reasoning_setting in reasoning_settings
    ]

    # then: a retired model either compiles or is refused as discontinued;
    # any other error means the transition needs `adapt_parameters`
    for retired_model in v5.DISCONTINUED_MODEL_TRANSITIONS:
        for specification in specifications:
            try:
                BlockManifest.model_validate(
                    {**specification, "openrouter_model_version": retired_model}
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
    manifest = BlockManifest.model_validate(
        _specification(backend="openrouter", openrouter_model_version=RETIRED_MODEL)
    )
    (resource,) = manifest.discover_dependent_resources()

    # then: the saved value is not rewritten; `run()` does the swap
    assert manifest.openrouter_model_version == RETIRED_MODEL
    assert resource.metadata.model_id == SERVED_MODEL_SLUG


def test_manifest_rejects_a_fixed_discontinued_model_under_raise_error(
    retired_model: None,
) -> None:
    # given
    specification = _specification(
        backend="openrouter",
        openrouter_model_version=RETIRED_MODEL,
        on_selected_model_discontinuation="raise_error",
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert f"Model `{RETIRED_MODEL}` was discontinued by OpenRouter" in str(error.value)
    assert f"its successor is `{SERVED_MODEL}`" in str(error.value)


def test_manifest_rejects_a_task_the_transition_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: a successor that, unlike the retired model, cannot detect objects
    def refuse_object_detection(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters["task_type"] == "object-detection":
            raise ModelDiscontinuationError(
                f"Model `{RETIRED_MODEL}` was discontinued by OpenRouter. Its "
                f"successor `{SERVED_MODEL}` does not support object detection."
            )
        return parameters

    monkeypatch.setitem(
        v5.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=refuse_object_detection
        ),
    )

    # when
    caption_manifest = BlockManifest.model_validate(
        _specification(
            backend="openrouter",
            openrouter_model_version=RETIRED_MODEL,
            task_type="caption",
        )
    )
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(
            _specification(
                backend="openrouter",
                openrouter_model_version=RETIRED_MODEL,
                task_type="object-detection",
                classes=["cat"],
            )
        )

    # then
    assert caption_manifest.openrouter_model_version == RETIRED_MODEL
    assert "does not support object detection" in str(error.value)


def test_reasoning_level_the_successor_lacks_is_adapted_by_the_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: the retired model accepts `xhigh`, its successor does not, and
    # the transition maps `xhigh` to the successor's highest level
    def replace_xhigh_with_high(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters.get("reasoning_effort") == "xhigh":
            return {**parameters, "reasoning_effort": "high"}
        return parameters

    monkeypatch.setitem(
        v5.DISCONTINUED_MODEL_TRANSITIONS,
        MODEL_WITH_XHIGH_REASONING,
        ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=replace_xhigh_with_high
        ),
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    manifest = BlockManifest.model_validate(
        _specification(
            backend="openrouter",
            openrouter_model_version=MODEL_WITH_XHIGH_REASONING,
            reasoning_effort="xhigh",
        )
    )
    _run_block(
        client,
        openrouter_model_version=MODEL_WITH_XHIGH_REASONING,
        reasoning_effort="xhigh",
    )

    # then: the saved values are kept; the request carries the adapted ones
    assert manifest.openrouter_model_version == MODEL_WITH_XHIGH_REASONING
    assert manifest.reasoning_effort == "xhigh"
    (post,) = client.posts
    assert post["payload"]["model"] == SERVED_MODEL_SLUG
    assert post["payload"]["reasoning"] == {"effort": "high"}


def test_reasoning_level_the_successor_lacks_is_rejected_without_adaptation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: the same retirement, but the transition does not adapt settings
    monkeypatch.setitem(
        v5.DISCONTINUED_MODEL_TRANSITIONS,
        MODEL_WITH_XHIGH_REASONING,
        ModelTransition(successor=SERVED_MODEL),
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(
            _specification(
                backend="openrouter",
                openrouter_model_version=MODEL_WITH_XHIGH_REASONING,
                reasoning_effort="xhigh",
            )
        )

    # then: the plain reasoning-level error of the successor, with no word
    # about the discontinuation. This is the case
    # `test_every_transition_yields_settings_the_successor_accepts` reports.
    assert (
        f"Model {SERVED_MODEL} supports reasoning_effort values "
        "['none', 'low', 'medium', 'high'], got 'xhigh'." in str(error.value)
    )
    assert "was discontinued" not in str(error.value)


def test_manifest_leaves_a_model_selector_untouched(retired_model: None) -> None:
    # given
    specification = _specification(
        backend="openrouter",
        openrouter_model_version="$inputs.model",
        on_selected_model_discontinuation="raise_error",
    )

    # when
    manifest = BlockManifest.model_validate(specification)
    (resource,) = manifest.discover_dependent_resources()

    # then: the selector is reported as it is. Under `raise_error` its
    # resolver names a served model and declares a discontinued one
    # unresolvable, because the step will fail before any request.
    assert manifest.openrouter_model_version == "$inputs.model"
    assert resource.metadata.model_id == "$inputs.model"
    assert resource.metadata.model_id_resolver(SERVED_MODEL) == SERVED_MODEL_SLUG
    assert resource.metadata.model_id_resolver(RETIRED_MODEL) is None


def test_selector_resolver_names_the_successor_of_a_discontinued_model(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(backend="openrouter", openrouter_model_version="$inputs.model")
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.metadata.model_id_resolver(SERVED_MODEL) == SERVED_MODEL_SLUG
    assert resource.metadata.model_id_resolver(RETIRED_MODEL) == SERVED_MODEL_SLUG


def test_discontinued_workflow_input_is_accepted_under_substitution(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(backend="openrouter", openrouter_model_version="$inputs.model")
    )

    # when / then: the engine's input validation does not raise
    validate_runtime_input(
        runtime_parameters={"model": RETIRED_MODEL},
        input_substitutions=[
            InputSubstitution(
                input_parameter_name="model",
                step_manifest=manifest,
                manifest_property="openrouter_model_version",
            )
        ],
    )


def test_discontinued_workflow_input_fails_input_validation_under_raise_error(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(
            backend="openrouter",
            openrouter_model_version="$inputs.model",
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
                    manifest_property="openrouter_model_version",
                )
            ],
        )

    # then
    assert "was discontinued by OpenRouter" in str(error.value.inner_error)


def test_run_requests_the_successor_of_a_discontinued_model(
    retired_model: None,
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when: `run()` receives the retired label, fixed or delivered by a selector
    (result,) = _run_block(
        client,
        openrouter_model_version=RETIRED_MODEL,
        on_selected_model_discontinuation="substitute_with_successor",
    )

    # then: the request carries the successor's OpenRouter slug
    assert result["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [SERVED_MODEL_SLUG]


def test_run_raises_under_raise_error_for_a_model_produced_by_another_step(
    retired_model: None,
) -> None:
    # given: a `$steps` selector value is not covered by input validation
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="was discontinued by OpenRouter"):
        _run_block(
            client,
            openrouter_model_version=RETIRED_MODEL,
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
            _run_block(client, openrouter_model_version=RETIRED_MODEL)

    # then
    assert [record.getMessage() for record in caplog.records] == [
        f"Model {RETIRED_MODEL} was discontinued by OpenRouter; "
        f"running its successor {SERVED_MODEL}."
    ]


def test_native_backend_ignores_the_policy_and_the_transitions(
    retired_model: None,
) -> None:
    # given: the hidden OpenRouter picker still holds a discontinued model
    specification = _specification(
        backend="native",
        openrouter_model_version=RETIRED_MODEL,
        on_selected_model_discontinuation="raise_error",
    )
    model_manager = MagicMock()
    model_manager.run_lmm.return_value = {"response": "a cat"}

    # when
    manifest = BlockManifest.model_validate(specification)
    (result,) = _run_native_block(
        model_manager,
        model_version=NATIVE_MODEL,
        openrouter_model_version=RETIRED_MODEL,
        on_selected_model_discontinuation="raise_error",
    )

    # then: nothing is raised and the stale value is left untouched
    assert manifest.openrouter_model_version == RETIRED_MODEL
    assert result["output"] == "a cat"
    assert model_manager.run_lmm.call_args.kwargs["model_id"] == NATIVE_MODEL_ID
