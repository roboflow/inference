"""Tests for the OpenAI v8 block.

The block is a full copy of v7 plus ``on_selected_model_discontinuation``, so
this file covers the whole module on its own: manifest, prompt builders, image
preparation, both request paths, ``run()`` wiring and model discontinuation.

Decoding of model answers is shared code tested in
``common/test_vlm_decoding.py``; here only its wiring into ``run()`` is checked.
"""

import base64
import json
import logging
import math
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest
import requests
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import model_discontinuation
from roboflow_workflows.core_steps.common.model_discontinuation import ModelTransition
from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
from roboflow_workflows.core_steps.common.vlm_decoding import (
    build_instance_segmentation_prompt,
    build_object_detection_prompt,
)
from roboflow_workflows.core_steps.common.vlm_decoding.keypoint_detection import (
    ABSOLUTE_XY,
    build_absolute_keypoint_json_schema,
    build_keypoint_detection_prompt,
    resolve_keypoint_skeletons,
)
from roboflow_workflows.core_steps.common.vlm_reference_examples import (
    REFERENCE_ORIENTED_CROPS_INTRO,
)
from roboflow_workflows.core_steps.loader import KINDS_SERIALIZERS
from roboflow_workflows.core_steps.models.foundation.openai import v8
from roboflow_workflows.core_steps.models.foundation.openai.v8 import (
    PROMPT_BUILDERS,
    TASK_DEFAULT_MODELS,
    BlockManifest,
    OpenAIBlockV8,
    constrain_output_labels,
    detection_upload_dimensions,
    encode_image_for_task,
    execute_openai_request,
    get_detection_box_format,
    get_detection_prompt_style,
    serialise_detection_classes,
    validate_output_classes,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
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

BLOCK_TYPE = "roboflow_core/open_ai@v8"
GET_OPENAI_CLIENT = (
    "roboflow_workflows.core_steps.models.foundation.openai.v8._get_openai_client"
)
OPENAI_CLIENT = "roboflow_workflows.core_steps.models.foundation.openai.v8.OpenAI"

# The block default. Detection: normalized 0.0-1.0 named fields.
# `reasoning_effort`: none, low, medium, high.
LEGACY_STYLE_MODEL = "gpt-5.1"
# Detection: absolute pixel `box_2d` boxes enforced by structured outputs.
STRUCTURED_STYLE_MODEL = "gpt-5.2"
# Detection: absolute pixel `box_2d` boxes asked for in plain text.
# Has no `reasoning_effort`.
PLAIN_STYLE_MODEL = "gpt-4.1"

# The block's one real retirement: OpenAI discontinued `gpt-5`, and the block
# runs it on `gpt-5.1` (see `DISCONTINUED_MODEL_TRANSITIONS` in the block).
# `reasoning_effort` it accepted: minimal, low, medium, high.
RETIRED_MODEL = "gpt-5"
# `reasoning_effort`: none, low, medium, high.
SERVED_MODEL = "gpt-5.1"

KEYPOINT_SCHEMA = {
    "plate": {
        "keypoints": ["TL", "TR", "BR", "BL"],
        "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
    }
}

INPUT_CONTENT = [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}]
TEXT_FORMAT = {"format": {"type": "json_schema", "name": "answer"}}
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
        "output_classes": None,
        "image_detail": "high",
        "image_width": 640,
        "image_height": 480,
        "model_version": LEGACY_STYLE_MODEL,
        "keypoint_skeletons": None,
    }
    arguments.update(overrides)

    return PROMPT_BUILDERS[task_type](**arguments)


def _jpeg_part(detail: str = "high") -> dict:
    return {
        "type": "input_image",
        "image_url": "data:image/jpeg;base64,BASE64",
        "detail": detail,
    }


def _png_part() -> dict:
    """Image part of a detection request: PNG, sent without the detail hint."""
    return {"type": "input_image", "image_url": "data:image/png;base64,BASE64"}


def _text_part(text: str) -> dict:
    return {"type": "input_text", "text": text}


def _answer(text: str) -> dict:
    """Responses API response whose only message answers with ``text``."""
    return {
        **PROXY_RESPONSE,
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": text}]}
        ],
    }


def _request_with_managed_key(
    client: RecordingPlatformClient, **overrides: Any
) -> tuple:
    arguments = {
        "roboflow_api_key": "workspace-key",
        "openai_api_key": "rf_key:account",
        "instructions": None,
        "input_content": INPUT_CONTENT,
        "model_version": LEGACY_STYLE_MODEL,
        "reasoning_effort": None,
        "max_tokens": None,
        "temperature": None,
        "text_format": None,
        "service_tier": None,
    }
    arguments.update(overrides)

    return execute_openai_request(platform_client=client, **arguments)


def _openai_response(status: str = "completed", output_text: str = "ok") -> Mock:
    return Mock(
        status=status,
        output_text=output_text,
        error=None,
        incomplete_details=None,
        usage=Mock(input_tokens=11, output_tokens=7),
    )


def _request_with_own_key(response: Mock, **overrides: Any) -> tuple:
    """Run a request with the user's OpenAI key against a mocked SDK client.

    Returns the block's result and the arguments the SDK client was called with.
    """
    arguments = {
        "roboflow_api_key": None,
        "openai_api_key": "sk-test",
        "instructions": None,
        "input_content": INPUT_CONTENT,
        "model_version": LEGACY_STYLE_MODEL,
        "reasoning_effort": None,
        "max_tokens": None,
        "temperature": None,
        "text_format": None,
        "service_tier": None,
    }
    arguments.update(overrides)
    with patch(GET_OPENAI_CLIENT) as get_openai_client:
        sdk_client = get_openai_client.return_value
        sdk_client.responses.create.return_value = response
        result = execute_openai_request(platform_client=MagicMock(), **arguments)
        sdk_arguments = sdk_client.responses.create.call_args.kwargs

    return result, sdk_arguments


def _reference_example(label: str) -> dict:
    """One labeled 200x100 example image with a single box of class ``label``."""
    _, encoded_image = cv2.imencode(".png", np.full((100, 200, 3), 255, dtype=np.uint8))

    return {
        "image": {
            "type": "base64",
            "value": base64.b64encode(encoded_image.tobytes()).decode("ascii"),
        },
        "annotations": [{"x": 50, "y": 50, "width": 40, "height": 20, "class": label}],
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
    output_classes: Optional[List[str]] = None,
    keypoint_schema: Optional[dict] = None,
    class_heading: Optional[dict] = None,
    reference_examples: Optional[List[dict]] = None,
    image: Optional[WorkflowImageData] = None,
    model_version: str = LEGACY_STYLE_MODEL,
    reasoning_effort: Optional[str] = None,
    service_tier: Optional[str] = None,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    block = OpenAIBlockV8(api_key="workspace-key", platform_client=client)
    image = image if image is not None else _workflow_image(width=64, height=64)
    results = block.run(
        images=Batch.init(content=[image], indices=[(0,)]),
        task_type=task_type,
        prompt=None,
        output_structure=None,
        classes=classes,
        model_version=model_version,
        reasoning_effort=reasoning_effort,
        image_detail="auto",
        max_tokens=None,
        temperature=None,
        max_concurrent_requests=1,
        output_classes=output_classes,
        api_key="rf_key:account",
        service_tier=service_tier,
        reference_examples=reference_examples,
        keypoint_schema=keypoint_schema,
        class_heading=class_heading,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


@pytest.fixture
def retired_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mark a test that relies on the block's retirement of RETIRED_MODEL.

    The transition ships in the block, so nothing is patched in. The
    substitution warning is logged once per process; start clean.
    """
    monkeypatch.setattr(model_discontinuation, "_WARNINGS_EMITTED", set())


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------


def test_manifest_parses_minimal_specification_with_defaults() -> None:
    # when
    manifest = BlockManifest.model_validate(_specification())

    # then
    assert manifest.type == BLOCK_TYPE
    assert manifest.model_version == "gpt-5.1"
    assert manifest.api_key == "rf_key:account"
    assert manifest.image_detail == "auto"
    assert manifest.reasoning_effort is None
    assert manifest.service_tier is None
    assert manifest.on_selected_model_discontinuation == "substitute_with_successor"


@pytest.mark.parametrize(
    "task_type, missing_field",
    [
        ("unconstrained", "prompt"),
        ("visual-question-answering", "prompt"),
        ("classification", "classes"),
        ("multi-label-classification", "classes"),
        ("object-detection", "classes"),
        ("instance-segmentation", "classes"),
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


@pytest.mark.parametrize("task_type", ["instance-segmentation", "keypoint-detection"])
def test_manifest_applies_the_task_default_model_when_none_is_selected(
    task_type: str,
) -> None:
    # given
    specification = _specification(
        task_type=task_type,
        prompt=None,
        classes=["plate"],
        keypoint_schema=KEYPOINT_SCHEMA,
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.model_version == "gpt-6-astra"
    assert manifest.model_version == TASK_DEFAULT_MODELS[task_type]


@pytest.mark.parametrize("model_version", [LEGACY_STYLE_MODEL, "$inputs.model"])
def test_manifest_keeps_a_selected_model_for_a_task_with_a_default_model(
    model_version: str,
) -> None:
    # given: the block default and a selector are explicit choices too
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


def test_manifest_accepts_output_classes_paired_with_classes() -> None:
    # given
    specification = _specification(
        task_type="object-detection",
        prompt=None,
        classes=["small household feline", "domestic canine"],
        output_classes=["cat", "dog"],
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.output_classes == ["cat", "dog"]


@pytest.mark.parametrize(
    "task_type, output_classes, expected_message",
    [
        ("classification", ["cat", "dog"], "`output_classes` is only supported for"),
        ("object-detection", ["cat"], "must have the same length as `classes`"),
        ("object-detection", ["cat", " "], "must contain non-empty strings"),
    ],
)
def test_manifest_rejects_unusable_output_classes(
    task_type: str, output_classes: List[str], expected_message: str
) -> None:
    # given
    specification = _specification(
        task_type=task_type,
        prompt=None,
        classes=["small household feline", "domestic canine"],
        output_classes=output_classes,
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert expected_message in str(error.value)


def test_manifest_checks_reference_example_labels_against_output_classes() -> None:
    # given: the examples are labeled with the output labels, not the prompts
    detection = {
        "task_type": "object-detection",
        "prompt": None,
        "classes": ["small household feline"],
        "output_classes": ["cat"],
    }

    # when
    manifest = BlockManifest.model_validate(
        _specification(**detection, reference_examples=[_reference_example("cat")])
    )
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(
            _specification(
                **detection,
                reference_examples=[_reference_example("small household feline")],
            )
        )

    # then
    assert len(manifest.reference_examples) == 1
    assert "['small household feline']" in str(error.value)


def test_manifest_accepts_a_reasoning_effort_the_model_supports() -> None:
    # given
    specification = _specification(
        model_version=LEGACY_STYLE_MODEL, reasoning_effort="high"
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.reasoning_effort == "high"


@pytest.mark.parametrize(
    "model_version, reasoning_effort, expected_message",
    [
        (
            LEGACY_STYLE_MODEL,
            "xhigh",
            "supports reasoning_effort values ['none', 'low', 'medium', 'high'], "
            "got 'xhigh'",
        ),
        (PLAIN_STYLE_MODEL, "low", "does not support configurable reasoning_effort"),
    ],
)
def test_manifest_rejects_a_reasoning_effort_the_model_does_not_support(
    model_version: str, reasoning_effort: str, expected_message: str
) -> None:
    # given
    specification = _specification(
        model_version=model_version, reasoning_effort=reasoning_effort
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert expected_message in str(error.value)


def test_manifest_checks_the_reasoning_effort_against_the_task_default_model() -> None:
    # given: `none` suits the block default (gpt-5.1) but not gpt-6-astra, the
    # model segmentation runs on when none is selected
    specification = _specification(
        task_type="instance-segmentation",
        prompt=None,
        classes=["cat"],
        reasoning_effort="none",
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "Model gpt-6-astra supports reasoning_effort values" in str(error.value)


def test_manifest_leaves_the_reasoning_effort_unchecked_for_a_model_selector() -> None:
    # given
    specification = _specification(
        model_version="$inputs.model", reasoning_effort="max"
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.reasoning_effort == "max"


@pytest.mark.parametrize(
    "service_tier",
    ["auto", "default", "flex", "priority", "ultrafast", "$inputs.service_tier"],
)
def test_manifest_accepts_a_service_tier(service_tier: str) -> None:
    # when
    manifest = BlockManifest.model_validate(_specification(service_tier=service_tier))

    # then
    assert manifest.service_tier == service_tier


@pytest.mark.parametrize(
    "overrides",
    [
        {"service_tier": "turbo"},
        {"image_detail": "medium"},
        {"max_tokens": 15},
        {"temperature": 2.5},
        {"model_version": "gpt-3.5-turbo"},
    ],
)
def test_manifest_rejects_a_value_the_block_never_offered(overrides: dict) -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(**overrides))


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


def test_actual_outputs_narrow_predictions_for_segmentation_and_keypoints() -> None:
    # given
    segmentation_manifest = BlockManifest.model_validate(
        _specification(task_type="instance-segmentation", prompt=None, classes=["cat"])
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
# Output classes: stable labels paired with the visual prompts in `classes`
# --------------------------------------------------------------------------


def test_labels_are_the_classes_when_no_output_classes_are_given() -> None:
    # when
    labels = validate_output_classes(["cat", "dog"], None)
    no_labels = validate_output_classes(None, None)

    # then
    assert labels == ["cat", "dog"]
    assert no_labels is None


def test_labels_are_the_output_classes_when_they_pair_with_classes() -> None:
    # when
    labels = validate_output_classes(["small feline", "canine"], ["cat", "dog"])

    # then
    assert labels == ["cat", "dog"]


@pytest.mark.parametrize(
    "classes, output_classes, expected_message",
    [
        (None, ["cat"], "must have the same length as `classes`"),
        (["small feline", "canine"], ["cat"], "must have the same length as `classes`"),
        (["small feline", "canine"], ["cat", ""], "must contain non-empty strings"),
        (["small feline", "canine"], ["cat", 7], "must contain non-empty strings"),
    ],
)
def test_output_classes_that_do_not_pair_with_classes_are_rejected(
    classes: Optional[List[str]], output_classes: list, expected_message: str
) -> None:
    # when / then
    with pytest.raises(ValueError, match=expected_message):
        validate_output_classes(classes, output_classes)


def test_detection_classes_are_listed_without_descriptions_by_default() -> None:
    # when
    class_list, descriptions = serialise_detection_classes(["cat", "dog"], None)

    # then
    assert (class_list, descriptions) == ("cat, dog", "")


def test_detection_classes_describe_each_output_label_with_its_prompt() -> None:
    # when
    class_list, descriptions = serialise_detection_classes(
        ["small household feline", "domestic canine"], ["cat", "dog"]
    )

    # then
    assert class_list == "cat, dog"
    assert descriptions == (
        ". Use these visual descriptions to identify each label: "
        '[{"label": "cat", "description": "small household feline"}, '
        '{"label": "dog", "description": "domestic canine"}]. '
        "Return the label, never its description."
    )


def test_answer_schema_copy_allows_only_the_output_labels() -> None:
    # given
    shared_format = v8.STRUCTURED_OBJECT_DETECTION_OUTPUT_FORMAT

    # when
    constrained = constrain_output_labels(shared_format, ["cat", "dog", "cat"])

    # then: repeated labels are listed once and the shared schema is untouched
    detection_schema = constrained["format"]["schema"]["properties"]["detections"]
    shared_schema = shared_format["format"]["schema"]["properties"]["detections"]
    assert detection_schema["items"]["properties"]["label"] == {
        "type": "string",
        "enum": ["cat", "dog"],
    }
    assert shared_schema["items"]["properties"]["label"] == {"type": "string"}


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------


def test_unconstrained_prompt_sends_the_user_prompt_without_instructions() -> None:
    # when
    request = _build_prompt("unconstrained", prompt="what is it?")

    # then
    assert request == {
        "input": [
            {"role": "user", "content": [_text_part("what is it?"), _jpeg_part()]}
        ]
    }


def test_ocr_prompt_sends_only_the_image() -> None:
    # when
    request = _build_prompt("ocr")

    # then
    assert request["instructions"].startswith("You act as OCR model.")
    assert request["input"] == [{"role": "user", "content": [_jpeg_part()]}]


def test_vqa_prompt_sends_the_question() -> None:
    # when
    request = _build_prompt("visual-question-answering", prompt="how many cats?")

    # then
    assert request["instructions"].startswith(
        "You act as Visual Question Answering model."
    )
    assert request["input"][0]["content"] == [
        _text_part("Question: how many cats?"),
        _jpeg_part(),
    ]


def test_caption_prompt_asks_for_a_short_caption() -> None:
    # when
    request = _build_prompt("caption")

    # then
    assert request["instructions"].endswith("Caption should be short.")
    assert request["input"] == [{"role": "user", "content": [_jpeg_part()]}]


def test_detailed_caption_prompt_asks_for_an_extensive_caption() -> None:
    # when
    request = _build_prompt("detailed-caption")

    # then
    assert request["instructions"].endswith("Caption should be extensive.")
    assert request["input"] == [{"role": "user", "content": [_jpeg_part()]}]


def test_classification_prompt_lists_the_classes_and_the_answer_structure() -> None:
    # when
    request = _build_prompt("classification", classes=["cat", "dog"])

    # then
    assert '{"class_name": "class-name", "confidence": 0.4}' in request["instructions"]
    assert request["input"][0]["content"] == [
        _text_part("List of all classes to be recognised by model: cat, dog"),
        _jpeg_part(),
    ]


def test_multi_label_classification_prompt_asks_for_a_list_of_classes() -> None:
    # when
    request = _build_prompt("multi-label-classification", classes=["cat", "dog"])

    # then
    assert '{"predicted_classes": [{"class": "class-name-1"' in request["instructions"]
    assert request["input"][0]["content"][0]["text"].endswith("model: cat, dog")
    assert request["input"][0]["content"][1] == _jpeg_part()


def test_structured_answering_prompt_serialises_the_output_structure() -> None:
    # when
    request = _build_prompt(
        "structured-answering", output_structure={"color": "color of the object"}
    )

    # then
    assert request["instructions"].startswith(
        "You are supposed to produce responses in JSON wrapped in Markdown markers"
    )
    assert request["input"][0]["content"] == [
        _text_part(
            "Specification of requirements regarding output fields: \n"
            '{\n    "color": "color of the object"\n}'
        ),
        _jpeg_part(),
    ]


@pytest.mark.parametrize(
    "model_version, expected_style, expected_box_format",
    [
        (LEGACY_STYLE_MODEL, "normalized-legacy", "named_normalized"),
        (STRUCTURED_STYLE_MODEL, "structured-absolute", "xyxy_absolute"),
        (PLAIN_STYLE_MODEL, "plain-absolute", "xyxy_absolute"),
        ("gpt-5.4-nano", "plain-absolute", "xyxy_absolute"),
        ("a-model-released-later", "structured-absolute", "xyxy_absolute"),
    ],
)
def test_detection_prompt_style_and_box_format_follow_the_model(
    model_version: str, expected_style: str, expected_box_format: str
) -> None:
    # when
    style = get_detection_prompt_style(model_version)
    box_format = get_detection_box_format(model_version)

    # then
    assert (style, box_format) == (expected_style, expected_box_format)


def test_object_detection_prompt_for_a_legacy_model_asks_for_normalized_boxes() -> None:
    # when
    request = _build_prompt(
        "object-detection", classes=["cat", "dog"], model_version=LEGACY_STYLE_MODEL
    )

    # then
    assert request == {
        "instructions": v8.NORMALIZED_OBJECT_DETECTION_INSTRUCTIONS,
        "input": [
            {
                "role": "user",
                "content": [
                    _text_part(
                        "List of all classes to be recognised by model: cat, dog"
                    ),
                    _png_part(),
                ],
            }
        ],
    }


def test_object_detection_prompt_for_a_structured_model_enforces_a_schema() -> None:
    # given
    expected_text = v8.STRUCTURED_OBJECT_DETECTION_PROMPT_TEMPLATE.format(
        width=640, height=480, class_list="cat, dog"
    )

    # when
    request = _build_prompt(
        "object-detection",
        classes=["cat", "dog"],
        image_width=640,
        image_height=480,
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    assert request == {
        "input": [
            {"role": "user", "content": [_png_part(), _text_part(expected_text)]}
        ],
        "text": v8.STRUCTURED_OBJECT_DETECTION_OUTPUT_FORMAT,
    }


def test_object_detection_prompt_for_a_plain_model_asks_in_plain_text() -> None:
    # given
    expected_text = build_object_detection_prompt(
        box_format="xyxy_absolute",
        classes=["cat", "dog"],
        upload_width=640,
        upload_height=480,
    )

    # when
    request = _build_prompt(
        "object-detection",
        classes=["cat", "dog"],
        image_width=640,
        image_height=480,
        model_version=PLAIN_STYLE_MODEL,
    )

    # then: no instructions and no structured-output schema
    assert request == {
        "input": [{"role": "user", "content": [_png_part(), _text_part(expected_text)]}]
    }


def test_object_detection_prompt_constrains_labels_to_output_classes() -> None:
    # given
    class_list, descriptions = serialise_detection_classes(
        ["small household feline", "domestic canine"], ["cat", "dog"]
    )
    expected_text = v8.STRUCTURED_OBJECT_DETECTION_PROMPT_TEMPLATE.format(
        width=640, height=480, class_list=class_list
    )

    # when
    request = _build_prompt(
        "object-detection",
        classes=["small household feline", "domestic canine"],
        output_classes=["cat", "dog"],
        image_width=640,
        image_height=480,
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    assert request["input"][0]["content"][1]["text"] == expected_text + descriptions
    assert request["text"] == constrain_output_labels(
        v8.STRUCTURED_OBJECT_DETECTION_OUTPUT_FORMAT, ["cat", "dog"]
    )


def test_instance_segmentation_prompt_enforces_the_polygon_schema() -> None:
    # given
    expected_text = build_instance_segmentation_prompt(
        classes=["cat", "dog"], upload_width=640, upload_height=480
    )

    # when
    request = _build_prompt(
        "instance-segmentation",
        classes=["cat", "dog"],
        image_width=640,
        image_height=480,
        image_detail="high",
    )

    # then
    assert request == {
        "input": [
            {
                "role": "user",
                "content": [_jpeg_part(detail="high"), _text_part(expected_text)],
            }
        ],
        "text": v8.STRUCTURED_INSTANCE_SEGMENTATION_OUTPUT_FORMAT,
    }


def test_keypoint_detection_prompt_enforces_the_skeleton_schema() -> None:
    # given
    skeletons = resolve_keypoint_skeletons(KEYPOINT_SCHEMA, classes=["plate"])
    expected_text = build_keypoint_detection_prompt(
        skeletons, coordinates=ABSOLUTE_XY, upload_width=640, upload_height=480
    )

    # when
    request = _build_prompt(
        "keypoint-detection",
        classes=["plate"],
        keypoint_skeletons=skeletons,
        image_width=640,
        image_height=480,
        image_detail="high",
    )

    # then
    assert request == {
        "input": [
            {
                "role": "user",
                "content": [_jpeg_part(detail="high"), _text_part(expected_text)],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "keypoints",
                "strict": True,
                "schema": build_absolute_keypoint_json_schema(skeletons),
            }
        },
    }


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------


def test_detection_image_is_downscaled_to_2048_pixels_and_sent_as_png() -> None:
    # given
    image = _image(width=4096, height=2048)

    # when
    encoded_image, width, height = encode_image_for_task(
        image, task_type="object-detection"
    )

    # then
    image_bytes = base64.b64decode(encoded_image)
    pixels = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image_bytes.startswith(b"\x89PNG")
    assert (width, height) == (2048, 1024)
    assert pixels.shape[:2] == (1024, 2048)


@pytest.mark.parametrize(
    "task_type", ["caption", "instance-segmentation", "keypoint-detection"]
)
def test_other_tasks_send_the_image_at_its_original_size_as_jpeg(
    task_type: str,
) -> None:
    # given
    image = _image(width=4096, height=2048)

    # when
    encoded_image, width, height = encode_image_for_task(image, task_type=task_type)

    # then
    assert base64.b64decode(encoded_image).startswith(b"\xff\xd8")
    assert (width, height) == (4096, 2048)


@pytest.mark.parametrize(
    "task_type, box_format, expected_dimensions",
    [
        ("object-detection", "xyxy_absolute", (2048, 1024)),
        ("object-detection", "named_normalized", (None, None)),
        ("instance-segmentation", "named_normalized", (4096, 2048)),
        ("keypoint-detection", "named_normalized", (4096, 2048)),
        ("caption", "xyxy_absolute", (None, None)),
    ],
)
def test_decoding_uses_the_dimensions_the_image_was_uploaded_at(
    task_type: str, box_format: str, expected_dimensions: tuple
) -> None:
    # given
    image = _workflow_image(width=4096, height=2048)

    # when
    dimensions = detection_upload_dimensions(
        image=image, task_type=task_type, box_format=box_format
    )

    # then
    assert dimensions == expected_dimensions


# --------------------------------------------------------------------------
# Request through the Roboflow proxy (Roboflow-managed key)
# --------------------------------------------------------------------------


def test_managed_key_request_posts_the_payload_to_the_openai_proxy() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    result = _request_with_managed_key(
        client,
        instructions="be brief",
        text_format=TEXT_FORMAT,
        reasoning_effort="low",
        max_tokens=100,
        temperature=0.4,
        service_tier="flex",
    )

    # then
    assert result == ("ok", 11, 7)
    assert len(client.posts) == 1
    assert client.posts[0]["endpoint"] == "apiproxy/openai/v2"
    assert client.posts[0]["api_key"] == "workspace-key"
    assert client.posts[0]["payload"] == {
        "model": LEGACY_STYLE_MODEL,
        "input": INPUT_CONTENT,
        "openai_api_key": "rf_key:account",
        "instructions": "be brief",
        "text": TEXT_FORMAT,
        "max_output_tokens": 100,
        "temperature": 0.4,
        "service_tier": "flex",
        "reasoning": {"effort": "low"},
    }


def test_managed_key_request_leaves_out_the_controls_that_are_not_set() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _request_with_managed_key(client, openai_api_key="rf_key:user:42")

    # then
    assert client.posts[0]["payload"] == {
        "model": LEGACY_STYLE_MODEL,
        "input": INPUT_CONTENT,
        "openai_api_key": "rf_key:user:42",
    }


def test_managed_key_request_rejects_a_reasoning_effort_the_model_lacks() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="does not support configurable"):
        _request_with_managed_key(
            client, model_version=PLAIN_STYLE_MODEL, reasoning_effort="low"
        )

    # then
    assert client.posts == []


def test_managed_key_request_needs_the_roboflow_api_key() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="Roboflow API key is required"):
        _request_with_managed_key(client, roboflow_api_key=None)

    # then
    assert client.posts == []


def test_managed_key_request_joins_the_text_of_all_message_parts() -> None:
    # given
    response = {
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "the "},
                    {"type": "output_text", "text": "answer"},
                ],
            },
        ],
    }
    client = RecordingPlatformClient(post_response=response)

    # when
    result = _request_with_managed_key(client)

    # then: the response carries no usage, so token counts are unknown
    assert result == ("the answer", None, None)


@pytest.mark.parametrize(
    "response, expected_message",
    [
        (
            {"status": "failed", "error": {"code": "E1", "message": "broken"}},
            "request failed: E1: broken",
        ),
        ({"status": "cancelled"}, "request was cancelled"),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            "max_tokens limit was reached",
        ),
        (
            {"status": "incomplete", "incomplete_details": {"reason": "filter"}},
            "incomplete response. Reason: filter",
        ),
        ({"status": "expired"}, "unexpected status: expired"),
        ({"status": "completed", "output": []}, "returned no text content"),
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
# Request straight to OpenAI (user's own key)
# --------------------------------------------------------------------------


def test_own_key_request_calls_the_responses_api() -> None:
    # when
    result, sdk_arguments = _request_with_own_key(
        _openai_response(),
        instructions="be brief",
        text_format=TEXT_FORMAT,
        reasoning_effort="low",
        max_tokens=100,
        temperature=0.4,
        service_tier="flex",
    )

    # then
    assert result == ("ok", 11, 7)
    assert sdk_arguments == {
        "model": LEGACY_STYLE_MODEL,
        "input": INPUT_CONTENT,
        "instructions": "be brief",
        "text": TEXT_FORMAT,
        "max_output_tokens": 100,
        "temperature": 0.4,
        "service_tier": "flex",
        "reasoning": {"effort": "low"},
    }


def test_own_key_request_leaves_out_the_controls_that_are_not_set() -> None:
    # when
    _, sdk_arguments = _request_with_own_key(_openai_response())

    # then
    assert sdk_arguments == {"model": LEGACY_STYLE_MODEL, "input": INPUT_CONTENT}


def test_own_key_request_reuses_one_sdk_client_per_key() -> None:
    # given
    with patch.dict(v8._openai_client_cache, clear=True):
        with patch(OPENAI_CLIENT) as openai_class:
            openai_class.return_value.responses.create.return_value = _openai_response()

            # when
            for _ in range(2):
                execute_openai_request(
                    roboflow_api_key=None,
                    platform_client=MagicMock(),
                    openai_api_key="sk-test",
                    instructions=None,
                    input_content=INPUT_CONTENT,
                    model_version=LEGACY_STYLE_MODEL,
                    reasoning_effort=None,
                    max_tokens=None,
                    temperature=None,
                    text_format=None,
                    service_tier=None,
                )

    # then
    openai_class.assert_called_once_with(api_key="sk-test")
    assert openai_class.return_value.responses.create.call_count == 2


def test_own_key_request_reports_the_error_of_a_failed_response() -> None:
    # given
    response = _openai_response(status="failed")
    response.error = Mock(code="E1", message="broken")

    # when / then
    with pytest.raises(ValueError, match="request failed: E1: broken"):
        _request_with_own_key(response)


def test_own_key_request_reports_the_reason_of_an_incomplete_response() -> None:
    # given
    response = _openai_response(status="incomplete")
    response.incomplete_details = Mock(reason="max_output_tokens")

    # when / then
    with pytest.raises(ValueError, match="max_tokens limit was reached"):
        _request_with_own_key(response)


@pytest.mark.parametrize(
    "response, expected_message",
    [
        (_openai_response(status="failed"), "request failed: Unknown error"),
        (_openai_response(status="cancelled"), "request was cancelled"),
        (_openai_response(status="incomplete"), "Reason: Unknown reason"),
        (_openai_response(status="expired"), "unexpected status: expired"),
        (_openai_response(output_text=""), "returned no text content"),
    ],
)
def test_own_key_request_raises_for_an_unusable_response(
    response: Mock, expected_message: str
) -> None:
    # when / then
    with pytest.raises(ValueError, match=expected_message):
        _request_with_own_key(response)


# --------------------------------------------------------------------------
# run(): wiring of the request and the shared decoders
# --------------------------------------------------------------------------


def test_run_decodes_normalized_detections_of_a_legacy_style_model() -> None:
    # given: coordinates are fractions of the image, whatever its upload size
    answer = json.dumps(
        {
            "detections": [
                {
                    "x_min": 0.25,
                    "y_min": 0.25,
                    "x_max": 0.5,
                    "y_max": 0.75,
                    "class_name": "cat",
                    "confidence": 0.9,
                }
            ]
        }
    )
    client = RecordingPlatformClient(post_response=_answer(answer))

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=4096, height=2048),
        model_version=LEGACY_STYLE_MODEL,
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
    assert detection_boxes(result["predictions"]) == [[1024.0, 512.0, 2048.0, 1536.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


def test_run_decodes_absolute_detections_into_pixels_of_the_original_image() -> None:
    # given: a 4096x2048 image is uploaded as 2048x1024, so the box the model
    # returns in upload pixels is half the size of the original
    answer = '{"detections": [{"box_2d": [512, 256, 1024, 768], "label": "cat"}]}'
    client = RecordingPlatformClient(post_response=_answer(answer))

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=4096, height=2048),
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    payload = client.posts[0]["payload"]
    assert payload["text"] == v8.STRUCTURED_OBJECT_DETECTION_OUTPUT_FORMAT
    assert "of the 2048x1024 pixel image" in payload["input"][0]["content"][1]["text"]
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[1024.0, 512.0, 2048.0, 1536.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


def test_run_decodes_a_segmentation_answer_at_the_original_resolution() -> None:
    # given: polygon vertices are pixels of the original image, which this
    # task uploads unchanged
    answer = json.dumps(
        {
            "segmentations": [
                {
                    "label": "cat",
                    "polygon": [800, 400, 1600, 400, 1600, 1200, 800, 1200],
                }
            ]
        }
    )
    client = RecordingPlatformClient(post_response=_answer(answer))

    # when
    (result,) = _run_block(
        client,
        task_type="instance-segmentation",
        classes=["cat", "dog"],
        image=_workflow_image(width=3200, height=1600),
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[800.0, 400.0, 1600.0, 1200.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


def test_run_decodes_a_keypoint_answer_at_the_original_resolution() -> None:
    # given
    answer = json.dumps(
        {
            "plate": [
                {
                    "box_2d": [800, 400, 1600, 1200],
                    "keypoints": {
                        "TL": {"x": 800, "y": 400, "occluded": False},
                        "TR": {"x": 1600, "y": 400, "occluded": False},
                        "BR": {"x": 1600, "y": 1200, "occluded": False},
                        "BL": {"x": 800, "y": 1200, "occluded": False},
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
        image=_workflow_image(width=3200, height=1600),
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    assert result["error_status"] is False
    (plate,) = _keypoint_instances(result["predictions"])
    assert plate["class"] == "plate"
    assert (plate["x"], plate["y"], plate["width"], plate["height"]) == (
        1200.0,
        800.0,
        800.0,
        800.0,
    )
    assert [keypoint["class"] for keypoint in plate["keypoints"]] == [
        "TL",
        "TR",
        "BR",
        "BL",
    ]


def test_run_labels_detections_with_the_output_classes() -> None:
    # given
    answer = '{"detections": [{"box_2d": [10, 10, 30, 30], "label": "dog"}]}'
    client = RecordingPlatformClient(post_response=_answer(answer))

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["small household feline", "domestic canine"],
        output_classes=["cat", "dog"],
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    assert result["classes"] == ["cat", "dog"]
    assert detection_class_names(result["predictions"]) == ["dog"]


def test_run_rejects_output_classes_that_do_not_pair_with_classes() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="must have the same length as `classes`"):
        _run_block(
            client,
            task_type="object-detection",
            classes=["small household feline", "domestic canine"],
            output_classes=["cat"],
        )

    # then: the step failed before any request was sent
    assert client.posts == []


def test_run_sends_the_service_tier_with_the_request() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, service_tier="ultrafast")

    # then
    assert [post["payload"]["service_tier"] for post in client.posts] == ["ultrafast"]


def test_run_sends_reference_crops_before_the_image_to_label() -> None:
    # given: the example is labeled with an output class
    client = RecordingPlatformClient(post_response=_answer('{"detections": []}'))

    # when
    _run_block(
        client,
        task_type="object-detection",
        classes=["small household feline", "domestic canine"],
        output_classes=["cat", "dog"],
        reference_examples=[_reference_example("cat")],
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    content = client.posts[0]["payload"]["input"][0]["content"]
    assert len(content) == 6
    assert content[0]["text"].startswith("Reference examples: crops of labeled")
    assert content[1] == _text_part('Examples of "cat":')
    assert content[2]["image_url"].startswith("data:image/jpeg;base64,")
    assert content[3] == _text_part("Target image:")
    assert content[4]["image_url"].startswith("data:image/png;base64,")
    assert content[5]["text"].startswith("Detect all objects in the target image. ")


# --------------------------------------------------------------------------
# Dependent resources
# --------------------------------------------------------------------------


def test_fixed_model_is_reported_as_an_openai_model() -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version=STRUCTURED_STYLE_MODEL)
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.metadata.provider == "openai"
    assert resource.metadata.model_id == STRUCTURED_STYLE_MODEL


# --------------------------------------------------------------------------
# Model discontinuation
#
# The mechanism is shared code tested in `common/test_model_discontinuation.py`.
# These tests cover this block's table, defaults and wiring. The table holds
# one real retirement, RETIRED_MODEL -> SERVED_MODEL, which the tests use.
# --------------------------------------------------------------------------


def test_retired_model_is_no_longer_offered_but_stays_a_valid_value() -> None:
    # when
    schema = BlockManifest.model_json_schema()
    model_schema = schema["properties"]["model_version"]
    accepted_models = [
        model for option in model_schema["anyOf"] for model in option.get("enum", [])
    ]

    # then
    assert RETIRED_MODEL not in v8.MODEL_VERSION_IDS
    assert RETIRED_MODEL in accepted_models
    assert SERVED_MODEL in v8.MODEL_VERSION_IDS


def test_retired_model_is_marked_as_discontinued_in_the_drop_down_metadata() -> None:
    # when
    schema = BlockManifest.model_json_schema()
    metadata = schema["properties"]["model_version"]["values_metadata"]

    # then: it carries the successor's reasoning levels, so the UI offers
    # only values that will be accepted
    assert metadata[RETIRED_MODEL] == {
        "name": "gpt-5 (discontinued)",
        "reasoning_levels": ["none", "low", "medium", "high"],
        "discontinued": True,
        "successor": SERVED_MODEL,
    }


@pytest.mark.parametrize("reasoning_effort", ["xhigh", "max"])
def test_retired_model_refuses_a_reasoning_effort_neither_model_supports(
    reasoning_effort: str,
) -> None:
    # given
    specification = _specification(
        model_version=RETIRED_MODEL, reasoning_effort=reasoning_effort
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert "Model `gpt-5` was discontinued by OpenAI" in str(error.value)
    assert f"does not support reasoning_effort {reasoning_effort!r}" in str(error.value)


def _settings_rejected_without_naming_the_discontinuation(
    retired_model: str,
) -> List[tuple]:
    """List the (task, reasoning effort) pairs a retired model fails plainly on.

    Every task the block supports is tried with the fields it requires and with
    every reasoning effort, unset included. A pair is listed when the manifest
    rejects it with an error that does not say the model was discontinued.
    """
    rejected_settings = []
    for task_type in v8.SUPPORTED_TASK_TYPES_LIST:
        for reasoning_effort in [None, *v8.REASONING_EFFORT_VALUES]:
            specification = _specification(
                model_version=retired_model,
                task_type=task_type,
                prompt="describe the image",
                classes=["plate"],
                output_structure={"color": "color of the object"},
                keypoint_schema=KEYPOINT_SCHEMA,
                reasoning_effort=reasoning_effort,
            )
            try:
                BlockManifest.model_validate(specification)
            except ValidationError as error:
                if "was discontinued" not in str(error):
                    rejected_settings.append((task_type, reasoning_effort))

    return rejected_settings


def test_every_default_model_is_served() -> None:
    # when
    default_model = BlockManifest.model_fields["model_version"].default
    task_default_models = list(TASK_DEFAULT_MODELS.values())

    # then: a default must never be a discontinued model
    assert default_model in v8.MODEL_VERSION_IDS
    for task_default_model in task_default_models:
        assert task_default_model in v8.MODEL_VERSION_IDS


def test_every_transition_points_at_a_served_model() -> None:
    # then: a successor is never a retired model, so there is no chain to follow
    for retired_model, transition in v8.DISCONTINUED_MODEL_TRANSITIONS.items():
        assert retired_model not in v8.MODEL_VERSION_IDS
        assert transition.successor in v8.MODEL_VERSION_IDS


def test_every_transition_yields_settings_the_successor_accepts() -> None:
    # then: with a retired model, every task and reasoning effort either
    # compiles or is refused as discontinued; any other error means the
    # transition needs `adapt_parameters`
    for retired_model in v8.DISCONTINUED_MODEL_TRANSITIONS:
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
    assert f"Model `{RETIRED_MODEL}` was discontinued by OpenAI" in str(error.value)
    assert f"its successor is `{SERVED_MODEL}`" in str(error.value)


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
    assert "was discontinued by OpenAI" in str(error.value.inner_error)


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
    with pytest.raises(ValueError, match="was discontinued by OpenAI"):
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
        f"Model {RETIRED_MODEL} was discontinued by OpenAI; "
        f"running its successor {SERVED_MODEL} "
        "with reasoning_effort 'medium' instead of None."
    ]


def test_run_passes_a_model_value_that_is_not_a_string_to_the_request() -> None:
    # given: a `$steps` selector can deliver any value, a list included
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(TypeError, match="unhashable type: 'list'"):
        _run_block(client, model_version=["x"])

    # then: the transition lookup let the value through and the request was
    # sent. The error comes later, from `get_detection_box_format()`, which
    # uses the model as a dictionary key - the same failure as in the v7 block.
    assert [post["payload"]["model"] for post in client.posts] == [["x"]]


def test_fixed_reasoning_effort_is_adapted_for_the_successor(
    retired_model: None,
) -> None:
    # given: `minimal` suits the retired model but not its successor
    specification = _specification(
        model_version=RETIRED_MODEL, reasoning_effort="minimal"
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    manifest = BlockManifest.model_validate(specification)
    _run_block(client, model_version=RETIRED_MODEL, reasoning_effort="minimal")

    # then: the saved values are not rewritten; `run()` adapts them
    assert manifest.model_version == RETIRED_MODEL
    assert manifest.reasoning_effort == "minimal"
    (post,) = client.posts
    assert post["payload"]["model"] == SERVED_MODEL
    assert post["payload"]["reasoning"] == {"effort": "low"}


def test_unset_reasoning_effort_keeps_the_default_of_the_retired_model(
    retired_model: None,
) -> None:
    # given: with no effort sent, OpenAI used `medium` for the retired model
    # and uses `none` for its successor
    manifest = BlockManifest.model_validate(_specification(model_version=RETIRED_MODEL))
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, model_version=RETIRED_MODEL, reasoning_effort=None)

    # then: the block sends `medium`, so the step keeps reasoning
    assert manifest.reasoning_effort is None
    (post,) = client.posts
    assert post["payload"]["model"] == SERVED_MODEL
    assert post["payload"]["reasoning"] == {"effort": "medium"}


def test_unset_reasoning_effort_of_a_served_model_is_still_not_sent() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, model_version=SERVED_MODEL, reasoning_effort=None)

    # then: only the retired model gets an explicit effort
    (post,) = client.posts
    assert "reasoning" not in post["payload"]


def test_manifest_with_reasoning_effort_from_a_selector_is_accepted(
    retired_model: None,
) -> None:
    # given: the effort has no value yet, so it is neither adapted nor
    # mistaken for an unset one
    specification = _specification(
        model_version=RETIRED_MODEL, reasoning_effort="$inputs.effort"
    )

    # when
    manifest = BlockManifest.model_validate(specification)

    # then
    assert manifest.reasoning_effort == "$inputs.effort"
    assert manifest._effective_model_and_parameters() == (
        SERVED_MODEL,
        {"task_type": manifest.task_type, "reasoning_effort": "$inputs.effort"},
    )


def test_reasoning_effort_from_workflow_input_is_adapted_for_the_successor(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version=RETIRED_MODEL, reasoning_effort="$inputs.effort")
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when: the engine's input validation does not raise, then the step runs
    validate_runtime_input(
        runtime_parameters={"effort": "minimal"},
        input_substitutions=[
            InputSubstitution(
                input_parameter_name="effort",
                step_manifest=manifest,
                manifest_property="reasoning_effort",
            )
        ],
    )
    _run_block(client, model_version=RETIRED_MODEL, reasoning_effort="minimal")

    # then
    (post,) = client.posts
    assert post["payload"]["model"] == SERVED_MODEL
    assert post["payload"]["reasoning"] == {"effort": "low"}


def test_fixed_reasoning_effort_is_adapted_for_a_model_from_workflow_input(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version="$inputs.model", reasoning_effort="minimal")
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when: the engine's input validation does not raise, then the step runs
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
    _run_block(client, model_version=RETIRED_MODEL, reasoning_effort="minimal")

    # then
    (post,) = client.posts
    assert post["payload"]["model"] == SERVED_MODEL
    assert post["payload"]["reasoning"] == {"effort": "low"}


def test_manifest_rejects_a_reasoning_effort_the_transition_does_not_adapt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: the same retirement, declared without `adapt_parameters`
    monkeypatch.setitem(
        v8.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(successor=SERVED_MODEL),
    )
    specification = _specification(
        model_version=RETIRED_MODEL, reasoning_effort="minimal"
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)
    rejected_settings = _settings_rejected_without_naming_the_discontinuation(
        RETIRED_MODEL
    )

    # then: the plain reasoning-level error of the successor, which says
    # nothing about the discontinuation. This is the failure that
    # `test_every_transition_yields_settings_the_successor_accepts` reports
    # to the maintainer who retires a model.
    assert (
        f"Model {SERVED_MODEL} supports reasoning_effort values "
        "['none', 'low', 'medium', 'high'], got 'minimal'"
    ) in str(error.value)
    assert "was discontinued" not in str(error.value)
    assert ("unconstrained", "minimal") in rejected_settings


# --------------------------------------------------------------------------
# Oriented object detection: one rotated rectangle per instance
# --------------------------------------------------------------------------

ORIENTED_ANSWER = json.dumps(
    {
        "oriented_detections": [
            {
                "label": "cat",
                "cx": 1024.0,
                "cy": 512.0,
                "length": 600.0,
                "width": 200.0,
                "angle_deg": 30.0,
            }
        ]
    }
)


@pytest.mark.parametrize(
    "overrides", [{"class_heading": {"cat": "front"}}, {"classes": None}]
)
def test_manifest_rejects_an_invalid_oriented_step(overrides: dict) -> None:
    # given
    arguments = {
        "task_type": "oriented-object-detection",
        "prompt": None,
        "classes": ["cat"],
        **overrides,
    }

    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(**arguments))


def test_manifest_narrows_predictions_to_oriented_detections() -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(
            task_type="oriented-object-detection",
            prompt=None,
            classes=["cat"],
            class_heading={"cat": True},
        )
    )

    # when
    kinds = {o.name: o.kind for o in manifest.get_actual_outputs()}

    # then
    assert kinds["predictions"] == [ORIENTED_OBJECT_DETECTION_PREDICTION_KIND]


def test_run_decodes_oriented_detections_into_original_image_pixels() -> None:
    # given: a 3200x1600 image uploads at 2048x1024, so every length grows by 1.5625
    client = RecordingPlatformClient(post_response=_answer(ORIENTED_ANSWER))

    # when
    (result,) = _run_block(
        client,
        task_type="oriented-object-detection",
        classes=["cat", "dog"],
        class_heading={"cat": True},
        image=_workflow_image(width=3200, height=1600),
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    assert result["error_status"] is False
    native = serialise_native_obb(result["predictions"])
    assert native["class_heading"] == {"cat": True, "dog": False}
    (row,) = native["predictions"]
    assert row["obb"] == pytest.approx([1600.0, 800.0, 937.5, 312.5, math.radians(30)])
    (post,) = client.posts
    image_part, text_part = post["payload"]["input"][0]["content"]
    assert image_part["image_url"].startswith("data:image/png;base64,")
    assert "the image is 2048x1024 pixels" in text_part["text"]
    assert "Classes with a front: cat." in text_part["text"]
    assert post["payload"]["text"]["format"]["name"] == "oriented_detections"


def test_run_sends_upright_reference_crops_before_the_oriented_target() -> None:
    # given
    example = {
        **_reference_example("cat"),
        "annotations": [{"class": "cat", "obb": [100, 50, 60, 20, 0.5]}],
    }
    client = RecordingPlatformClient(
        post_response=_answer('{"oriented_detections": []}')
    )

    # when
    (result,) = _run_block(
        client,
        task_type="oriented-object-detection",
        classes=["cat"],
        reference_examples=[example],
        model_version=STRUCTURED_STYLE_MODEL,
    )

    # then
    assert result["error_status"] is False
    content = client.posts[0]["payload"]["input"][0]["content"]
    assert content[0] == _text_part(REFERENCE_ORIENTED_CROPS_INTRO)
    assert content[1] == _text_part('Examples of "cat":')
    assert content[2]["image_url"].startswith("data:image/jpeg;base64,")
    assert content[3] == _text_part("Target image:")
    assert content[4]["image_url"].startswith("data:image/png;base64,")
    assert len(content) == 6
