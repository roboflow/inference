"""Tests for the SpaceXAI (Grok) v4 block.

The block is a full copy of v3 plus ``on_selected_model_discontinuation``, so
this file covers the whole module on its own: manifest, prompt builders, image
preparation, both request paths, ``run()`` wiring and model discontinuation.

Decoding of model answers is shared code tested in
``common/test_vlm_decoding.py``; here only its wiring into ``run()`` is checked.
"""

import base64
import logging
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest
import requests
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import model_discontinuation
from roboflow_workflows.core_steps.common.model_discontinuation import (
    ModelDiscontinuationError,
    ModelTransition,
)
from roboflow_workflows.core_steps.common.vlm_decoding import (
    build_object_detection_prompt,
)
from roboflow_workflows.core_steps.models.foundation.spacexai import v4
from roboflow_workflows.core_steps.models.foundation.spacexai.v4 import (
    PROMPT_BUILDERS,
    BlockManifest,
    SpaceXAIBlockV4,
    encode_image_for_task,
    execute_spacexai_request,
)
from roboflow_workflows.errors import RuntimeInputError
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

BLOCK_TYPE = "roboflow_core/spacexai@v4"
OPENAI_CLIENT = "roboflow_workflows.core_steps.models.foundation.spacexai.v4.OpenAI"

# Accepts every reasoning effort, `xhigh` included.
DEFAULT_MODEL = "grok-4.6"
# Does not accept the `xhigh` reasoning effort.
MODEL_WITHOUT_XHIGH = "grok-4.5"

# Two models the block offers. The discontinuation tests pretend xAI
# retired the first one and replaced it with the second, which - unlike the
# retired one - does not accept the `xhigh` reasoning effort.
RETIRED_MODEL = "grok-4.6"
SERVED_MODEL = "grok-4.5"

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC_BYTES = b"\xff\xd8\xff"

INPUT_CONTENT = [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}]
PROXY_RESPONSE = {
    "status": "completed",
    "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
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


def _noise_image(width: int, height: int) -> np.ndarray:
    random_generator = np.random.default_rng(0)

    return random_generator.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _workflow_image(width: int, height: int) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        numpy_image=_image(width, height),
    )


def _build_prompt(task_type: str, **overrides: Any) -> dict:
    arguments = {
        "base64_image": "BASE64",
        "prompt": "what is it?",
        "classes": ["cat", "dog"],
        "output_structure": {"color": "color of the object"},
        "image_width": 640,
        "image_height": 480,
    }
    arguments.update(overrides)

    return PROMPT_BUILDERS[task_type](**arguments)


def _image_part(media_type: str = "image/jpeg", detail: str = "auto") -> dict:
    return {
        "type": "input_image",
        "image_url": f"data:{media_type};base64,BASE64",
        "detail": detail,
    }


def _text_part(text: str) -> dict:
    return {"type": "input_text", "text": text}


def _request_with_managed_key(
    client: RecordingPlatformClient, **overrides: Any
) -> tuple:
    arguments = {
        "roboflow_api_key": "workspace-key",
        "xai_api_key": "rf_key:account",
        "instructions": None,
        "input_content": INPUT_CONTENT,
        "model_version": DEFAULT_MODEL,
        "reasoning_effort": None,
        "max_tokens": None,
        "temperature": None,
    }
    arguments.update(overrides)

    return execute_spacexai_request(platform_client=client, **arguments)


def _xai_response(status: str = "completed", output_text: str = "ok") -> Mock:
    return Mock(
        status=status,
        output_text=output_text,
        error=None,
        incomplete_details=None,
        usage=Mock(input_tokens=11, output_tokens=7),
    )


def _request_with_own_key(responses: List[Any], **overrides: Any) -> tuple:
    """Run a request with the user's xAI key against a mocked OpenAI client.

    `responses` are returned (or raised, for exceptions) by consecutive calls
    of `client.responses.create`. Returns the block's result, the arguments of
    every such call and the arguments the client was built with.
    """
    arguments = {
        "roboflow_api_key": None,
        "xai_api_key": "xai-test",
        "instructions": None,
        "input_content": INPUT_CONTENT,
        "model_version": DEFAULT_MODEL,
        "reasoning_effort": None,
        "max_tokens": None,
        "temperature": None,
    }
    arguments.update(overrides)
    with patch(OPENAI_CLIENT) as openai_class:
        create = openai_class.return_value.responses.create
        create.side_effect = responses
        result = execute_spacexai_request(platform_client=MagicMock(), **arguments)
        create_arguments = [call.kwargs for call in create.call_args_list]
        client_arguments = openai_class.call_args.kwargs

    return result, create_arguments, client_arguments


def _run_block(
    client: RecordingPlatformClient,
    *,
    task_type: str = "caption",
    classes: Optional[List[str]] = None,
    image: Optional[WorkflowImageData] = None,
    model_version: str = DEFAULT_MODEL,
    reasoning_effort: Optional[str] = None,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    block = SpaceXAIBlockV4(api_key="workspace-key", platform_client=client)
    image = image if image is not None else _workflow_image(width=64, height=64)
    results = block.run(
        images=Batch.init(content=[image], indices=[(0,)]),
        task_type=task_type,
        prompt=None,
        output_structure=None,
        classes=classes,
        model_version=model_version,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        temperature=None,
        max_concurrent_requests=1,
        api_key="rf_key:account",
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


@pytest.fixture
def retired_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend xAI retired RETIRED_MODEL in favour of SERVED_MODEL."""
    monkeypatch.setitem(
        v4.DISCONTINUED_MODEL_TRANSITIONS,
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
    assert manifest.model_version == "grok-4.6"
    assert manifest.api_key == "rf_key:account"
    assert manifest.reasoning_effort is None
    assert manifest.max_tokens is None
    assert manifest.temperature is None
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


def test_manifest_accepts_xhigh_reasoning_effort_for_a_model_supporting_it() -> None:
    # given
    specification = _specification(
        model_version=DEFAULT_MODEL, reasoning_effort="xhigh"
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.reasoning_effort == "xhigh"


def test_manifest_rejects_xhigh_reasoning_effort_for_grok_4_5() -> None:
    # given
    specification = _specification(
        model_version=MODEL_WITHOUT_XHIGH, reasoning_effort="xhigh"
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert (
        "Model grok-4.5 supports reasoning_effort values ['low', 'medium', 'high'], "
        "got 'xhigh'."
    ) in str(error.value)


def test_manifest_rejects_a_model_the_block_never_offered() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(model_version="grok-2"))


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------


def test_unconstrained_prompt_sends_the_user_prompt_without_instructions() -> None:
    # when
    request = _build_prompt("unconstrained", prompt="what is it?")

    # then
    assert request == {
        "input": [
            {"role": "user", "content": [_text_part("what is it?"), _image_part()]}
        ]
    }


def test_ocr_prompt_sends_only_the_image() -> None:
    # when
    request = _build_prompt("ocr")

    # then
    assert request["instructions"].startswith("You act as OCR model.")
    assert request["input"] == [{"role": "user", "content": [_image_part()]}]


def test_vqa_prompt_sends_the_question() -> None:
    # when
    request = _build_prompt("visual-question-answering", prompt="how many cats?")

    # then
    assert request["instructions"].startswith(
        "You act as Visual Question Answering model."
    )
    assert request["input"][0]["content"] == [
        _text_part("Question: how many cats?"),
        _image_part(),
    ]


def test_caption_prompt_asks_for_a_short_caption() -> None:
    # when
    request = _build_prompt("caption")

    # then
    assert request["instructions"].endswith("Caption should be short.")
    assert request["input"] == [{"role": "user", "content": [_image_part()]}]


def test_detailed_caption_prompt_asks_for_an_extensive_caption() -> None:
    # when
    request = _build_prompt("detailed-caption")

    # then
    assert request["instructions"].endswith("Caption should be extensive.")
    assert request["input"] == [{"role": "user", "content": [_image_part()]}]


def test_classification_prompt_lists_the_classes_and_the_answer_structure() -> None:
    # when
    request = _build_prompt("classification", classes=["cat", "dog"])

    # then
    assert '{"class_name": "class-name", "confidence": 0.4}' in request["instructions"]
    assert request["input"][0]["content"] == [
        _text_part("List of all classes to be recognised by model: cat, dog"),
        _image_part(),
    ]


def test_multi_label_classification_prompt_asks_for_a_list_of_classes() -> None:
    # when
    request = _build_prompt("multi-label-classification", classes=["cat", "dog"])

    # then
    assert '{"predicted_classes": [{"class": "class-name-1"' in request["instructions"]
    assert request["input"][0]["content"] == [
        _text_part("List of all classes to be recognised by model: cat, dog"),
        _image_part(),
    ]


def test_structured_answering_prompt_serialises_the_output_structure() -> None:
    # when
    request = _build_prompt(
        "structured-answering", output_structure={"color": "color of the object"}
    )

    # then
    assert request["instructions"].startswith(
        "You are supposed to produce responses in JSON"
    )
    assert request["input"][0]["content"] == [
        _text_part(
            "Specification of requirements regarding output fields: \n"
            '{\n    "color": "color of the object"\n}'
        ),
        _image_part(),
    ]


def test_object_detection_prompt_uses_the_percent_of_image_template() -> None:
    # given
    expected_text = build_object_detection_prompt(
        box_format="xyxy_percent", classes=["cat", "dog"]
    )

    # when
    request = _build_prompt("object-detection", classes=["cat", "dog"])

    # then: no instructions, a high-detail PNG first, the shared prompt second
    assert request == {
        "input": [
            {
                "role": "user",
                "content": [
                    _image_part(media_type="image/png", detail="high"),
                    _text_part(expected_text),
                ],
            }
        ]
    }


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------


def test_detection_image_is_sent_as_lossless_png_at_original_resolution() -> None:
    # given
    image = _noise_image(width=3000, height=2100)

    # when
    encoded_image, width, height = encode_image_for_task(
        image, task_type="object-detection"
    )

    # then
    image_bytes = base64.b64decode(encoded_image)
    decoded_image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert image_bytes.startswith(PNG_MAGIC_BYTES)
    assert (width, height) == (3000, 2100)
    assert np.array_equal(decoded_image, image)


def test_detection_png_uses_the_strongest_compression_to_fit_xai_upload_limit() -> None:
    # given: a smooth gradient, which PNG compresses better at higher levels
    gradient = np.arange(512, dtype=np.uint16) % 256
    image = np.stack([np.tile(gradient, (512, 1)).astype(np.uint8)] * 3, axis=-1)
    _, strongest_compression = cv2.imencode(
        ".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9]
    )
    _, default_compression = cv2.imencode(".png", image)

    # when
    encoded_image, _, _ = encode_image_for_task(image, task_type="object-detection")

    # then
    image_bytes = base64.b64decode(encoded_image)
    assert image_bytes == strongest_compression.tobytes()
    assert len(image_bytes) < len(default_compression.tobytes())


def test_other_tasks_send_the_image_as_jpeg_at_original_resolution() -> None:
    # given
    image = _image(width=3000, height=2100)

    # when
    encoded_image, width, height = encode_image_for_task(image, task_type="caption")

    # then
    assert base64.b64decode(encoded_image).startswith(JPEG_MAGIC_BYTES)
    assert (width, height) == (3000, 2100)


# --------------------------------------------------------------------------
# Request through the Roboflow proxy (Roboflow-managed key)
# --------------------------------------------------------------------------


def test_managed_key_request_posts_the_payload_to_the_xai_proxy() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    result = _request_with_managed_key(client)

    # then
    assert result == ("ok", 11, 7)
    assert len(client.posts) == 1
    assert client.posts[0]["endpoint"] == "apiproxy/xai"
    assert client.posts[0]["api_key"] == "workspace-key"
    assert client.posts[0]["payload"] == {
        "model": DEFAULT_MODEL,
        "input": INPUT_CONTENT,
        "xai_api_key": "rf_key:account",
        "store": False,
    }


def test_managed_key_request_sends_the_optional_controls_when_set() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _request_with_managed_key(
        client,
        instructions="be brief",
        max_tokens=200,
        temperature=0.4,
        reasoning_effort="low",
    )

    # then
    assert client.posts[0]["payload"] == {
        "model": DEFAULT_MODEL,
        "input": INPUT_CONTENT,
        "xai_api_key": "rf_key:account",
        "store": False,
        "instructions": "be brief",
        "max_output_tokens": 200,
        "temperature": 0.4,
        "reasoning": {"effort": "low"},
    }


def test_managed_key_request_returns_no_token_counts_when_usage_is_omitted() -> None:
    # given
    response = {"status": "completed", "output": PROXY_RESPONSE["output"]}
    client = RecordingPlatformClient(post_response=response)

    # when
    result = _request_with_managed_key(client)

    # then
    assert result == ("ok", None, None)


def test_managed_key_request_rejects_an_unsupported_reasoning_effort() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="supports reasoning_effort values"):
        _request_with_managed_key(
            client, model_version=MODEL_WITHOUT_XHIGH, reasoning_effort="xhigh"
        )

    # then: nothing was sent
    assert client.posts == []


def test_managed_key_request_requires_the_roboflow_api_key() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="Roboflow API key is required"):
        _request_with_managed_key(client, roboflow_api_key=None)

    # then
    assert client.posts == []


@pytest.mark.parametrize(
    "response, expected_message",
    [
        (
            {"status": "failed", "error": {"code": "bad_image", "message": "broken"}},
            "xAI API request failed: bad_image: broken",
        ),
        ({"status": "cancelled"}, "xAI API request was cancelled"),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            "max_tokens limit was reached",
        ),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
            "incomplete response. Reason: content_filter",
        ),
        ({"status": "expired"}, "unexpected status: expired"),
        ({"status": "completed", "output": []}, "returned no text content"),
        (
            {"status": "completed", "output": [{"type": "reasoning"}]},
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


def test_managed_key_request_reports_a_proxy_connection_failure() -> None:
    # given
    client = RecordingPlatformClient()
    client.post_mock.side_effect = requests.exceptions.ConnectionError("no route")

    # when / then
    with pytest.raises(RuntimeError, match="Failed to connect to Roboflow proxy"):
        _request_with_managed_key(client)


# --------------------------------------------------------------------------
# Request straight to xAI (user's own key)
# --------------------------------------------------------------------------


def test_own_key_request_calls_the_xai_responses_api() -> None:
    # when
    result, create_arguments, client_arguments = _request_with_own_key(
        [_xai_response()]
    )

    # then
    assert result == ("ok", 11, 7)
    assert client_arguments == {
        "base_url": "https://api.x.ai/v1",
        "api_key": "xai-test",
    }
    assert create_arguments == [
        {"model": DEFAULT_MODEL, "input": INPUT_CONTENT, "store": False}
    ]


def test_own_key_request_sends_the_optional_controls_when_set() -> None:
    # when
    _, create_arguments, _ = _request_with_own_key(
        [_xai_response()],
        instructions="be brief",
        max_tokens=200,
        temperature=0.4,
        reasoning_effort="low",
    )

    # then
    assert create_arguments == [
        {
            "model": DEFAULT_MODEL,
            "input": INPUT_CONTENT,
            "store": False,
            "instructions": "be brief",
            "max_output_tokens": 200,
            "temperature": 0.4,
            "reasoning": {"effort": "low"},
        }
    ]


def test_own_key_request_is_retried_without_reasoning_when_rejected() -> None:
    # given
    rejection = RuntimeError("Unsupported parameter: reasoning")

    # when
    result, create_arguments, _ = _request_with_own_key(
        [rejection, _xai_response()], reasoning_effort="low"
    )

    # then
    assert result == ("ok", 11, 7)
    assert len(create_arguments) == 2
    assert create_arguments[0]["reasoning"] == {"effort": "low"}
    assert create_arguments[1] == {
        "model": DEFAULT_MODEL,
        "input": INPUT_CONTENT,
        "store": False,
    }


@pytest.mark.parametrize(
    "error_message, reasoning_effort",
    [
        # the error is not about the `reasoning` parameter
        ("rate limit exceeded", "low"),
        # `reasoning` was never sent, so there is nothing to retry without
        ("Unsupported parameter: reasoning", None),
    ],
)
def test_own_key_request_is_not_retried_for_any_other_error(
    error_message: str, reasoning_effort: Optional[str]
) -> None:
    # given
    with patch(OPENAI_CLIENT) as openai_class:
        create = openai_class.return_value.responses.create
        create.side_effect = [RuntimeError(error_message), _xai_response()]

        # when
        with pytest.raises(RuntimeError, match=error_message):
            execute_spacexai_request(
                roboflow_api_key=None,
                platform_client=MagicMock(),
                xai_api_key="xai-test",
                instructions=None,
                input_content=INPUT_CONTENT,
                model_version=DEFAULT_MODEL,
                reasoning_effort=reasoning_effort,
                max_tokens=None,
                temperature=None,
            )

    # then
    assert create.call_count == 1


@pytest.mark.parametrize(
    "response, expected_message",
    [
        (
            Mock(status="failed", error=Mock(code="bad_image", message="broken")),
            "xAI API request failed: bad_image: broken",
        ),
        (Mock(status="cancelled"), "xAI API request was cancelled"),
        (
            Mock(
                status="incomplete",
                incomplete_details=Mock(reason="max_output_tokens"),
            ),
            "max_tokens limit was reached",
        ),
        (
            Mock(status="incomplete", incomplete_details=Mock(reason="content_filter")),
            "incomplete response. Reason: content_filter",
        ),
        (Mock(status="expired"), "unexpected status: expired"),
        (_xai_response(output_text=""), "returned no text content"),
    ],
)
def test_own_key_request_raises_for_an_unusable_response(
    response: Mock, expected_message: str
) -> None:
    # when / then
    with pytest.raises(ValueError, match=expected_message):
        _request_with_own_key([response])


# --------------------------------------------------------------------------
# run(): wiring of the request and the shared decoder
# --------------------------------------------------------------------------


def test_run_decodes_detections_into_pixels_of_the_original_image() -> None:
    # given: Grok answers in percent of the image, so on a 200x100 image the
    # box [10, 20, 50, 60] is the pixels [20, 20, 100, 60]
    answer = '[{"label": "cat", "box_2d": [10, 20, 50, 60]}]'
    client = RecordingPlatformClient(
        post_response={
            **PROXY_RESPONSE,
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": answer}],
                }
            ],
        }
    )

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=200, height=100),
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
    assert detection_boxes(result["predictions"]) == [[20.0, 20.0, 100.0, 60.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


# --------------------------------------------------------------------------
# Model discontinuation
#
# The mechanism is shared code tested in `common/test_model_discontinuation.py`.
# These tests cover this block's table, defaults and wiring. The table ships
# empty, so the `retired_model` fixture pretends xAI retired a model.
# --------------------------------------------------------------------------


def test_every_default_model_is_served() -> None:
    # when
    default_model = BlockManifest.model_fields["model_version"].default

    # then: a default must never be a discontinued model
    assert default_model in v4.MODEL_VERSION_IDS


def test_every_transition_points_at_a_served_model() -> None:
    # then: a successor is never a retired model, so there is no chain to follow
    for retired_model, transition in v4.DISCONTINUED_MODEL_TRANSITIONS.items():
        assert retired_model not in v4.MODEL_VERSION_IDS
        assert transition.successor in v4.MODEL_VERSION_IDS


def test_every_transition_yields_settings_the_successor_accepts() -> None:
    # given: every task the block supports, with the fields each one requires,
    # under every reasoning effort and with the effort left unset
    specifications = [
        _specification(
            task_type=task_type,
            prompt="describe the image",
            classes=["cat", "dog"],
            output_structure={"color": "color of the object"},
            reasoning_effort=reasoning_effort,
        )
        for task_type in v4.SUPPORTED_TASK_TYPES_LIST
        for reasoning_effort in [None, *v4.REASONING_EFFORT_VALUES]
    ]

    # then: a retired model either compiles or is refused as discontinued;
    # any other error means the transition needs `adapt_parameters`
    for retired_model in v4.DISCONTINUED_MODEL_TRANSITIONS:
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
    assert resource.metadata.provider == "xai"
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
    assert f"Model `{RETIRED_MODEL}` was discontinued by xAI" in str(error.value)
    assert f"its successor is `{SERVED_MODEL}`" in str(error.value)


def test_manifest_rejects_a_task_the_transition_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: a successor that, unlike the retired model, cannot detect objects
    def refuse_object_detection(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters["task_type"] == "object-detection":
            raise ModelDiscontinuationError(
                f"Model `{RETIRED_MODEL}` was discontinued by xAI. Its "
                f"successor `{SERVED_MODEL}` does not support object detection."
            )
        return parameters

    monkeypatch.setitem(
        v4.DISCONTINUED_MODEL_TRANSITIONS,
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
    assert "was discontinued by xAI" in str(error.value.inner_error)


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
    with pytest.raises(ValueError, match="was discontinued by xAI"):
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
        f"Model {RETIRED_MODEL} was discontinued by xAI; "
        f"running its successor {SERVED_MODEL}."
    ]


def test_run_sends_a_model_value_that_is_not_a_string_as_it_is(
    retired_model: None,
) -> None:
    # given: a `$steps` selector can deliver any value, an unhashable list included
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    (result,) = _run_block(client, model_version=["x"])

    # then: the lookup in the table of retired models does not raise `TypeError`;
    # like v3, the block sends the value and leaves the rejection to xAI
    assert result["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [["x"]]


def test_reasoning_effort_the_successor_rejects_is_adapted_by_the_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: the retired model accepts `xhigh`, its successor does not, and the
    # transition lowers `xhigh` to the highest effort the successor accepts
    assert "xhigh" in v4.MODEL_REASONING_LEVELS[RETIRED_MODEL]
    assert "xhigh" not in v4.MODEL_REASONING_LEVELS[SERVED_MODEL]

    def lower_xhigh_to_high(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters["reasoning_effort"] == "xhigh":
            return {**parameters, "reasoning_effort": "high"}
        return parameters

    monkeypatch.setitem(
        v4.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(successor=SERVED_MODEL, adapt_parameters=lower_xhigh_to_high),
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    manifest = BlockManifest.model_validate(
        _specification(model_version=RETIRED_MODEL, reasoning_effort="xhigh")
    )
    (result,) = _run_block(
        client,
        model_version=manifest.model_version,
        reasoning_effort=manifest.reasoning_effort,
    )

    # then: the saved values are not rewritten; the request carries the
    # successor and the adapted effort
    assert manifest.model_version == RETIRED_MODEL
    assert manifest.reasoning_effort == "xhigh"
    assert result["output"] == "ok"
    assert len(client.posts) == 1
    assert client.posts[0]["payload"]["model"] == SERVED_MODEL
    assert client.posts[0]["payload"]["reasoning"] == {"effort": "high"}


def test_reasoning_effort_the_successor_rejects_fails_without_adapt_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: the same retirement, declared without `adapt_parameters`
    monkeypatch.setitem(
        v4.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(successor=SERVED_MODEL),
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(
            _specification(model_version=RETIRED_MODEL, reasoning_effort="xhigh")
        )

    # then: the plain reasoning-level error of the successor, with no word about
    # the discontinuation. This is the failure that
    # `test_every_transition_yields_settings_the_successor_accepts` reports to
    # the maintainer who retires a model without `adapt_parameters`.
    assert (
        f"Model {SERVED_MODEL} supports reasoning_effort values "
        "['low', 'medium', 'high'], got 'xhigh'."
    ) in str(error.value)
    assert "was discontinued" not in str(error.value)
