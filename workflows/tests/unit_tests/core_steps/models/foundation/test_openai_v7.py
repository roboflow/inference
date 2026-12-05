"""Tests for the OpenAI v7 block (in-block VLM decoding).

The v5/v6 behavior suites live in ``test_openai_v5.py`` and
``test_openai_v6.py``; this file covers the v7 delta: ``predictions`` /
``error_status`` / ``inference_id`` outputs decoded inside the block, for
each of the three per-model detection prompt styles.
"""

import base64
import json
import math
from typing import Dict, List, Optional
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import vlm_reference_examples
from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
from roboflow_workflows.core_steps.common.vlm_decoding.keypoint_detection import (
    ABSOLUTE_XY,
    OCCLUDED_KEYPOINT_CONFIDENCE,
    VISIBLE_KEYPOINT_CONFIDENCE,
    build_absolute_keypoint_json_schema,
    build_keypoint_detection_prompt,
    resolve_keypoint_skeletons,
)
from roboflow_workflows.core_steps.common.vlm_reference_examples import (
    REFERENCE_ORIENTED_CROPS_INTRO,
    REFERENCE_SKELETON_CROPS_INTRO,
    SHARED_REFERENCE_PARTS_CACHE,
    TARGET_IMAGE_INTRO,
    TARGET_ONLY_RULE,
    ReferenceExample,
)
from roboflow_workflows.core_steps.loader import KINDS_SERIALIZERS
from roboflow_workflows.core_steps.models.foundation.openai.v7 import (
    INSTANCE_SEGMENTATION_DEFAULT_MODEL,
    KEYPOINT_DETECTION_DEFAULT_MODEL,
    STRUCTURED_INSTANCE_SEGMENTATION_OUTPUT_FORMAT,
    BlockManifest,
    OpenAIBlockV7,
    _execute_direct_openai_request,
    _execute_proxied_openai_request,
    detection_upload_dimensions,
    encode_image_for_task,
    get_detection_box_format,
    prepare_instance_segmentation_prompt,
    prepare_keypoint_detection_prompt,
    prepare_object_detection_prompt,
    prepare_oriented_object_detection_prompt,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    CLASSIFICATION_PREDICTION_KIND,
    INFERENCE_ID_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)

from tests.unit_tests.core_steps._vlm_prediction_readers import (
    classification_inference_id,
    classification_top_class,
    classification_top_confidence,
    detection_boxes,
    detection_class_ids,
    detection_class_names,
    detection_count,
    detection_inference_ids,
    detection_masks,
    is_detection_prediction,
)
from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

EXECUTE_REQUESTS_SEAM = (
    "roboflow_workflows.core_steps.models.foundation.openai.v7"
    ".execute_openai_requests"
)

# A 3200x1600 image uploads at 2048x1024 for the absolute formats, so both
# payloads below map onto exactly [800, 400, 1600, 1200] original pixels.
DETECTION_IMAGE_WIDTH = 3200
DETECTION_IMAGE_HEIGHT = 1600
PLAIN_ABSOLUTE_OUTPUT = json.dumps([{"box_2d": [512, 256, 1024, 768], "label": "cat"}])
STRUCTURED_ABSOLUTE_OUTPUT = json.dumps(
    {"detections": [{"box_2d": [512, 256, 1024, 768], "label": "cat"}]}
)
NORMALIZED_LEGACY_OUTPUT = json.dumps(
    {
        "detections": [
            {
                "x_min": 0.25,
                "y_min": 0.25,
                "x_max": 0.5,
                "y_max": 0.75,
                "class_name": "cat",
                "confidence": 0.7,
            }
        ]
    }
)
EXPECTED_XYXY = [800.0, 400.0, 1600.0, 1200.0]


@pytest.fixture(autouse=True)
def _empty_reference_parts_cache():
    # Every block instance of the process shares this cache.
    SHARED_REFERENCE_PARTS_CACHE.clear()
    yield
    SHARED_REFERENCE_PARTS_CACHE.clear()


def _build_image(width: int, height: int) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        numpy_image=np.zeros((height, width, 3), dtype=np.uint8),
    )


def _run_block(
    task_type: str,
    raw_output: str,
    image: WorkflowImageData,
    model_version: str = "gpt-5.1",
    classes: Optional[List[str]] = None,
    output_classes: Optional[List[str]] = None,
    prompt: Optional[str] = None,
    keypoint_schema: Optional[dict] = None,
    class_heading: Optional[Dict[str, bool]] = None,
) -> dict:
    block = OpenAIBlockV7(api_key="rf-key")
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute:
        mock_execute.return_value = [(raw_output, 11, 3)]
        results = block.run(
            images=Batch(content=[image], indices=[(0,)]),
            task_type=task_type,
            prompt=prompt,
            output_structure=None,
            classes=classes,
            output_classes=output_classes,
            model_version=model_version,
            reasoning_effort=None,
            image_detail="auto",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="sk-test",
            keypoint_schema=keypoint_schema,
            class_heading=class_heading,
        )
    assert len(results) == 1
    return results[0]


def test_manifest_parsing_for_new_block_type() -> None:
    # given
    raw_manifest = {
        "type": "roboflow_core/open_ai@v7",
        "name": "open_ai",
        "images": "$inputs.image",
        "task_type": "object-detection",
        "classes": ["small household feline", "domestic canine"],
        "output_classes": ["cat", "dog"],
        "api_key": "$inputs.api_key",
    }

    # when
    result = BlockManifest.model_validate(raw_manifest)

    # then
    assert result.type == "roboflow_core/open_ai@v7"
    assert result.task_type == "object-detection"
    assert result.classes == ["small household feline", "domestic canine"]
    assert result.output_classes == ["cat", "dog"]


def test_manifest_rejects_misaligned_output_classes() -> None:
    with pytest.raises(ValueError, match="same length"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "object-detection",
                "classes": ["small household feline", "domestic canine"],
                "output_classes": ["cat"],
            }
        )


def test_manifest_rejects_output_classes_for_unsupported_task() -> None:
    with pytest.raises(ValueError, match="only supported"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "classification",
                "classes": ["cat"],
                "output_classes": ["animal"],
            }
        )


def test_describe_outputs_declares_prediction_outputs() -> None:
    # when
    outputs = {output.name: output.kind for output in BlockManifest.describe_outputs()}

    # then
    assert outputs["predictions"] == [
        OBJECT_DETECTION_PREDICTION_KIND,
        ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
        INSTANCE_SEGMENTATION_PREDICTION_KIND,
        KEYPOINT_DETECTION_PREDICTION_KIND,
        CLASSIFICATION_PREDICTION_KIND,
    ]
    assert outputs["error_status"] == [BOOLEAN_KIND]
    assert outputs["inference_id"] == [INFERENCE_ID_KIND]
    assert "output" in outputs


@pytest.mark.parametrize(
    "task_type, expected_kind",
    [
        ("object-detection", [OBJECT_DETECTION_PREDICTION_KIND]),
        (
            "oriented-object-detection",
            [ORIENTED_OBJECT_DETECTION_PREDICTION_KIND],
        ),
        (
            "instance-segmentation",
            [
                RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
            ],
        ),
        ("classification", [CLASSIFICATION_PREDICTION_KIND]),
        ("multi-label-classification", [CLASSIFICATION_PREDICTION_KIND]),
    ],
)
def test_get_actual_outputs_narrows_predictions(
    task_type: str, expected_kind: list
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "open_ai",
            "images": "$inputs.image",
            "task_type": task_type,
            "classes": ["cat"],
        }
    )

    # when
    outputs = {output.name: output.kind for output in manifest.get_actual_outputs()}

    # then
    assert outputs["predictions"] == expected_kind
    assert "output" in outputs


def test_get_actual_outputs_keeps_union_for_unconstrained_task() -> None:
    # given
    manifest = BlockManifest.model_validate(
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "open_ai",
            "images": "$inputs.image",
            "task_type": "unconstrained",
            "prompt": "what is on the image?",
        }
    )

    # when
    outputs = {output.name: output.kind for output in manifest.get_actual_outputs()}

    # then
    assert outputs["predictions"] == [
        OBJECT_DETECTION_PREDICTION_KIND,
        ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
        INSTANCE_SEGMENTATION_PREDICTION_KIND,
        KEYPOINT_DETECTION_PREDICTION_KIND,
        CLASSIFICATION_PREDICTION_KIND,
    ]
    assert [output.name for output in BlockManifest.describe_outputs()] == list(outputs)


@pytest.mark.parametrize(
    "model_version, expected_format",
    [
        ("gpt-6-astra", "xyxy_absolute"),
        ("gpt-5.6-sol", "xyxy_absolute"),
        ("gpt-4o", "xyxy_absolute"),
        ("gpt-5.1", "named_normalized"),
        ("gpt-5-nano", "named_normalized"),
        ("some-future-model", "xyxy_absolute"),
    ],
)
def test_detection_box_format_follows_prompt_style(
    model_version: str, expected_format: str
) -> None:
    assert get_detection_box_format(model_version) == expected_format


def test_plain_absolute_prompt_keeps_pinned_wording() -> None:
    # when
    prompt = prepare_object_detection_prompt(
        base64_image="base64-image",
        classes=["cat", "dog"],
        image_width=2048,
        image_height=1024,
        model_version="gpt-4o",
    )

    # then
    prompt_text = prompt["input"][0]["content"][1]["text"]
    assert prompt_text == (
        "Detect all objects in this image. "
        "Output a JSON list where each entry contains the 2D bounding box "
        'in the key "box_2d" and the text label in the key "label". '
        'The "box_2d" value must be [x_min, y_min, x_max, y_max]: the '
        "top-left and bottom-right corners in absolute pixel coordinates "
        "of the 2048x1024 pixel image. "
        "Return only the JSON list, with no extra text. "
        "Only use these labels: cat, dog"
    )
    assert "text" not in prompt


def test_structured_absolute_prompt_keeps_json_schema_wrapper() -> None:
    # when
    prompt = prepare_object_detection_prompt(
        base64_image="base64-image",
        classes=["cat", "dog"],
        image_width=2048,
        image_height=1024,
        model_version="gpt-5.6-sol",
    )

    # then
    prompt_text = prompt["input"][0]["content"][1]["text"]
    assert 'Output JSON with the key "detections"' in prompt_text
    assert "of the 2048x1024 pixel image" in prompt_text
    assert prompt["text"]["format"]["name"] == "detections"
    label_schema = prompt["text"]["format"]["schema"]["properties"]["detections"][
        "items"
    ]["properties"]["label"]
    assert label_schema == {"type": "string"}


def test_structured_absolute_prompt_separates_descriptions_from_output_labels() -> None:
    prompt = prepare_object_detection_prompt(
        base64_image="base64-image",
        classes=[
            "Players wearing orange and players wearing black with yellow stripe",
            "Umpire wearing bright blue",
        ],
        output_classes=["Player", "Umpire"],
        image_width=2048,
        image_height=1024,
        model_version="gpt-6-astra",
    )

    prompt_text = prompt["input"][0]["content"][1]["text"]
    assert "Only use these labels: Player, Umpire" in prompt_text
    assert (
        '"label": "Player", "description": "Players wearing orange and players '
        'wearing black with yellow stripe"' in prompt_text
    )
    label_schema = prompt["text"]["format"]["schema"]["properties"]["detections"][
        "items"
    ]["properties"]["label"]
    assert label_schema == {"type": "string", "enum": ["Player", "Umpire"]}

    legacy_prompt = prepare_object_detection_prompt(
        base64_image="base64-image",
        classes=["cat", "dog"],
        image_width=2048,
        image_height=1024,
        model_version="gpt-6-astra",
    )
    legacy_label_schema = legacy_prompt["text"]["format"]["schema"]["properties"][
        "detections"
    ]["items"]["properties"]["label"]
    assert legacy_label_schema == {"type": "string"}


def test_detection_upload_dimensions_only_apply_to_absolute_formats() -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)

    # when / then
    assert detection_upload_dimensions(
        image=image, task_type="object-detection", box_format="xyxy_absolute"
    ) == (2048, 1024)
    assert detection_upload_dimensions(
        image=image, task_type="object-detection", box_format="named_normalized"
    ) == (None, None)
    assert detection_upload_dimensions(
        image=image, task_type="unconstrained", box_format="xyxy_absolute"
    ) == (None, None)
    # Segmentation and keypoints upload the original image, whatever the box format.
    for task_type in ("instance-segmentation", "keypoint-detection"):
        assert detection_upload_dimensions(
            image=image, task_type=task_type, box_format="named_normalized"
        ) == (DETECTION_IMAGE_WIDTH, DETECTION_IMAGE_HEIGHT)


@pytest.mark.parametrize(
    "model_version, raw_output",
    [
        ("gpt-4o", PLAIN_ABSOLUTE_OUTPUT),
        ("gpt-5.6-sol", STRUCTURED_ABSOLUTE_OUTPUT),
        ("gpt-5.1", NORMALIZED_LEGACY_OUTPUT),
    ],
)
def test_run_decodes_object_detection_into_original_image_pixels(
    model_version: str, raw_output: str
) -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)

    # when
    result = _run_block(
        task_type="object-detection",
        raw_output=raw_output,
        image=image,
        model_version=model_version,
        classes=["cat", "dog"],
    )

    # then
    assert result["error_status"] is False
    assert result["output"] == raw_output
    predictions = result["predictions"]
    assert is_detection_prediction(predictions)
    assert detection_count(predictions) == 1
    assert detection_boxes(predictions)[0] == EXPECTED_XYXY
    assert detection_class_ids(predictions) == [0]
    assert detection_class_names(predictions) == ["cat"]
    assert detection_inference_ids(predictions) == [result["inference_id"]]


def test_run_decodes_with_stable_output_classes() -> None:
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)
    raw_output = json.dumps(
        {"detections": [{"box_2d": [512, 256, 1024, 768], "label": "Player"}]}
    )

    result = _run_block(
        task_type="object-detection",
        raw_output=raw_output,
        image=image,
        model_version="gpt-6-astra",
        classes=["Players wearing orange and players wearing black with yellow stripe"],
        output_classes=["Player"],
    )

    assert result["classes"] == ["Player"]
    assert detection_class_ids(result["predictions"]) == [0]
    assert detection_class_names(result["predictions"]) == ["Player"]


def test_run_rejects_misaligned_dynamic_output_classes_before_inference() -> None:
    image = _build_image(width=128, height=64)

    with pytest.raises(ValueError, match="same length"):
        _run_block(
            task_type="object-detection",
            raw_output=STRUCTURED_ABSOLUTE_OUTPUT,
            image=image,
            model_version="gpt-6-astra",
            classes=["cat", "dog"],
            output_classes=["animal"],
        )


def test_run_decodes_classification_output() -> None:
    # given
    image = _build_image(width=128, height=64)
    raw_output = json.dumps({"class_name": "dog", "confidence": 0.7})

    # when
    result = _run_block(
        task_type="classification",
        raw_output=raw_output,
        image=image,
        classes=["cat", "dog"],
    )

    # then
    assert result["error_status"] is False
    assert classification_top_class(result["predictions"]) == "dog"
    assert classification_top_confidence(result["predictions"]) == pytest.approx(0.7)
    assert classification_inference_id(result["predictions"]) == result["inference_id"]


def test_run_returns_no_predictions_for_non_decoding_task() -> None:
    # given
    image = _build_image(width=128, height=64)

    # when
    result = _run_block(
        task_type="unconstrained",
        raw_output="some free-form answer",
        image=image,
        prompt="what is on the image?",
    )

    # then
    assert result["predictions"] is None
    assert result["error_status"] is False
    assert result["output"] == "some free-form answer"
    assert result["inference_id"]


def test_run_reports_error_status_for_unparsable_detection_output() -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)

    # when
    result = _run_block(
        task_type="object-detection",
        raw_output="I am sorry, I cannot help with that.",
        image=image,
        model_version="gpt-4o",
        classes=["cat", "dog"],
    )

    # then
    assert result["error_status"] is True
    assert result["predictions"] is None


# ---------------------------------------------------------------------------
# Instance segmentation
# ---------------------------------------------------------------------------

# Polygon vertices are absolute pixels of the ORIGINAL image (no downscale on
# this path), so the extent box is the polygon's own bounds.
SEGMENTATION_OUTPUT = json.dumps(
    {
        "segmentations": [
            {"label": "cat", "polygon": [800, 400, 1600, 400, 1600, 1200, 800, 1200]}
        ]
    }
)


def _segmentation_manifest(**overrides: object) -> BlockManifest:
    raw_manifest = {
        "type": "roboflow_core/open_ai@v7",
        "name": "open_ai",
        "images": "$inputs.image",
        "task_type": "instance-segmentation",
        "classes": ["cat", "dog"],
    }
    raw_manifest.update(overrides)
    return BlockManifest.model_validate(raw_manifest)


def test_segmentation_task_defaults_model_to_astra_when_unset() -> None:
    manifest = _segmentation_manifest()

    assert (
        manifest.model_version == INSTANCE_SEGMENTATION_DEFAULT_MODEL == "gpt-6-astra"
    )


@pytest.mark.parametrize("model_version", ["gpt-5.6-sol", "$inputs.openai_model"])
def test_segmentation_task_keeps_explicit_model(model_version: str) -> None:
    manifest = _segmentation_manifest(model_version=model_version)

    assert manifest.model_version == model_version


def test_other_tasks_keep_block_default_model() -> None:
    manifest = _segmentation_manifest(task_type="object-detection")

    assert manifest.model_version == "gpt-5.1"


def test_segmentation_task_requires_classes() -> None:
    with pytest.raises(ValueError):
        _segmentation_manifest(classes=None)


def test_instance_segmentation_prompt_enforces_polygon_schema() -> None:
    prompt = prepare_instance_segmentation_prompt(
        base64_image="abc",
        classes=["cat", "dog"],
        image_width=640,
        image_height=480,
        image_detail="high",
    )

    content = prompt["input"][0]["content"]
    assert content[0] == {
        "type": "input_image",
        "image_url": "data:image/jpeg;base64,abc",
        "detail": "high",
    }
    assert content[1]["type"] == "input_text"
    assert "640x480" in content[1]["text"]
    assert content[1]["text"].endswith("Only use these labels: cat, dog")
    assert prompt["text"] is STRUCTURED_INSTANCE_SEGMENTATION_OUTPUT_FORMAT
    schema = prompt["text"]["format"]["schema"]
    assert prompt["text"]["format"]["strict"] is True
    assert schema["required"] == ["segmentations"]
    entry = schema["properties"]["segmentations"]["items"]
    assert entry["required"] == ["label", "polygon"]
    assert entry["properties"]["polygon"] == {
        "type": "array",
        "items": {"type": "integer"},
    }
    assert "instructions" not in prompt


def test_instance_segmentation_prompt_separates_descriptions_from_output_labels() -> (
    None
):
    prompt = prepare_instance_segmentation_prompt(
        base64_image="abc",
        classes=["black piano keys and white piano keys"],
        output_classes=["Piano Key"],
        image_width=640,
        image_height=480,
        image_detail="high",
    )

    prompt_text = prompt["input"][0]["content"][1]["text"]
    assert "Only use these labels: Piano Key" in prompt_text
    assert '"description": "black piano keys and white piano keys"' in prompt_text
    label_schema = prompt["text"]["format"]["schema"]["properties"]["segmentations"][
        "items"
    ]["properties"]["label"]
    assert label_schema == {"type": "string", "enum": ["Piano Key"]}


@pytest.mark.parametrize("task_type", ["instance-segmentation", "keypoint-detection"])
def test_encode_image_for_task_keeps_original_resolution(task_type: str) -> None:
    image = np.zeros((DETECTION_IMAGE_HEIGHT, DETECTION_IMAGE_WIDTH, 3), dtype=np.uint8)

    _, width, height = encode_image_for_task(image, task_type=task_type)
    _, det_width, det_height = encode_image_for_task(
        image, task_type="object-detection"
    )

    assert (width, height) == (DETECTION_IMAGE_WIDTH, DETECTION_IMAGE_HEIGHT)
    assert (det_width, det_height) == (2048, 1024)


@pytest.mark.parametrize("model_version", ["gpt-6-astra", "gpt-5.1", "gpt-4o"])
def test_run_decodes_instance_segmentation_into_masks(model_version: str) -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)

    # when
    result = _run_block(
        task_type="instance-segmentation",
        raw_output=SEGMENTATION_OUTPUT,
        image=image,
        model_version=model_version,
        classes=["cat", "dog"],
    )

    # then
    assert result["error_status"] is False
    assert result["output"] == SEGMENTATION_OUTPUT
    predictions = result["predictions"]
    assert is_detection_prediction(predictions)
    assert detection_count(predictions) == 1
    assert detection_boxes(predictions)[0] == EXPECTED_XYXY
    assert detection_class_ids(predictions) == [0]
    assert detection_class_names(predictions) == ["cat"]
    assert detection_inference_ids(predictions) == [result["inference_id"]]
    masks = detection_masks(predictions)
    assert len(masks) == 1
    assert masks[0].shape == (DETECTION_IMAGE_HEIGHT, DETECTION_IMAGE_WIDTH)
    assert masks[0][800, 1200]
    assert not masks[0][100, 100]


def test_run_reports_error_status_for_unparsable_segmentation_output() -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)

    # when
    result = _run_block(
        task_type="instance-segmentation",
        raw_output="I am sorry, I cannot help with that.",
        image=image,
        model_version="gpt-6-astra",
        classes=["cat", "dog"],
    )

    # then
    assert result["error_status"] is True
    assert result["predictions"] is None


# Keypoint detection
# ---------------------------------------------------------------------------

KEYPOINT_SCHEMA = {
    "plate": {
        "keypoints": ["TL", "TR", "BR", "BL"],
        "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
        "template": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    }
}
# Absolute pixels of the original image, which this task uploads unchanged: the
# plate box is EXPECTED_XYXY, TR is occluded and BR could not be placed.
KEYPOINT_OUTPUT = json.dumps(
    {
        "plate": [
            {
                "box_2d": [800, 400, 1600, 1200],
                "keypoints": {
                    "TL": {"x": 800, "y": 400, "occluded": False},
                    "TR": {"x": 1600, "y": 400, "occluded": True},
                    "BR": None,
                    "BL": {"x": 800, "y": 1200, "occluded": False},
                },
            }
        ]
    }
)


def _keypoint_manifest(**overrides: object) -> BlockManifest:
    raw_manifest = {
        "type": "roboflow_core/open_ai@v7",
        "name": "open_ai",
        "images": "$inputs.image",
        "task_type": "keypoint-detection",
        "classes": ["plate"],
        "keypoint_schema": KEYPOINT_SCHEMA,
    }
    raw_manifest.update(overrides)
    return BlockManifest.model_validate(raw_manifest)


def test_keypoint_task_narrows_predictions_and_defaults_model_to_astra() -> None:
    # when
    manifest = _keypoint_manifest()

    # then
    outputs = {output.name: output.kind for output in manifest.get_actual_outputs()}
    assert outputs["predictions"] == [KEYPOINT_DETECTION_PREDICTION_KIND]
    assert manifest.model_version == KEYPOINT_DETECTION_DEFAULT_MODEL == "gpt-6-astra"
    assert manifest.keypoint_schema["plate"].keypoints == ["TL", "TR", "BR", "BL"]


def test_keypoint_task_accepts_selectors() -> None:
    # when
    manifest = _keypoint_manifest(
        classes="$inputs.classes",
        keypoint_schema="$inputs.keypoint_schema",
        model_version="$inputs.openai_model",
    )

    # then
    assert manifest.keypoint_schema == "$inputs.keypoint_schema"
    assert manifest.model_version == "$inputs.openai_model"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"keypoint_schema": None}, "`keypoint_schema` parameter required"),
        ({"classes": ["plate", "dog"]}, r"no skeleton for classes: \['dog'\]"),
        ({"classes": None}, "`classes` parameter required"),
        ({"output_classes": ["Plate"]}, "`output_classes` is only supported"),
    ],
)
def test_keypoint_task_rejects_an_unusable_setup(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _keypoint_manifest(**overrides)


def test_keypoint_prompt_asks_for_pixels_under_a_strict_schema() -> None:
    # given
    skeletons = resolve_keypoint_skeletons(KEYPOINT_SCHEMA, classes=["plate"])

    # when
    prompt = prepare_keypoint_detection_prompt(
        base64_image="abc",
        keypoint_skeletons=skeletons,
        image_width=640,
        image_height=480,
        image_detail="high",
    )

    # then
    assert prompt["input"][0]["content"] == [
        {
            "type": "input_image",
            "image_url": "data:image/jpeg;base64,abc",
            "detail": "high",
        },
        {
            "type": "input_text",
            "text": build_keypoint_detection_prompt(
                skeletons, coordinates=ABSOLUTE_XY, upload_width=640, upload_height=480
            ),
        },
    ]
    assert prompt["text"] == {
        "format": {
            "type": "json_schema",
            "name": "keypoints",
            "strict": True,
            "schema": build_absolute_keypoint_json_schema(skeletons),
        }
    }
    assert "instructions" not in prompt


def test_run_decodes_keypoint_detection_into_original_image_pixels() -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)
    block = OpenAIBlockV7(api_key="rf-key")

    # when
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute:
        mock_execute.return_value = [(KEYPOINT_OUTPUT, 11, 3)]
        result = block.run(
            images=Batch(content=[image], indices=[(0,)]),
            task_type="keypoint-detection",
            prompt=None,
            output_structure=None,
            classes=["plate"],
            model_version="gpt-6-astra",
            reasoning_effort="low",
            image_detail="high",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="sk-test",
            keypoint_schema=KEYPOINT_SCHEMA,
        )[0]

    # then
    request = mock_execute.call_args.kwargs["openai_prompts"][0]
    prompt_text = request["input"][0]["content"][1]["text"]
    assert "of the 3200x1600 pixel image" in prompt_text
    assert result["error_status"] is False
    serializer = KINDS_SERIALIZERS[KEYPOINT_DETECTION_PREDICTION_KIND.name]
    predictions = serializer(result["predictions"])["predictions"]
    assert len(predictions) == 1
    assert predictions[0]["class"] == "plate"
    assert [
        predictions[0]["x"],
        predictions[0]["y"],
        predictions[0]["width"],
        predictions[0]["height"],
    ] == [1200.0, 800.0, 800.0, 800.0]
    assert predictions[0]["keypoints"] == [
        {
            "class_id": 0,
            "class": "TL",
            "confidence": VISIBLE_KEYPOINT_CONFIDENCE,
            "x": 800.0,
            "y": 400.0,
        },
        {
            "class_id": 1,
            "class": "TR",
            "confidence": OCCLUDED_KEYPOINT_CONFIDENCE,
            "x": 1600.0,
            "y": 400.0,
        },
        {
            "class_id": 3,
            "class": "BL",
            "confidence": VISIBLE_KEYPOINT_CONFIDENCE,
            "x": 800.0,
            "y": 1200.0,
        },
    ]


def _keypoint_reference_example(keypoints: Optional[List[dict]] = None) -> dict:
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".png", image)
    return {
        "image": {
            "type": "base64",
            "value": base64.b64encode(encoded.tobytes()).decode("ascii"),
        },
        "annotations": [
            {
                "x": 50,
                "y": 50,
                "width": 40,
                "height": 20,
                "class": "plate",
                "keypoints": (
                    keypoints
                    if keypoints is not None
                    else [
                        {"class": "TL", "x": 30, "y": 40},
                        {"class": "TR", "x": 70, "y": 40},
                        {"class": "BR", "x": 70, "y": 60, "occluded": True},
                    ]
                ),
            }
        ],
    }


def test_keypoint_task_checks_reference_keypoints_against_the_schema() -> None:
    with pytest.raises(ValueError, match="'center' is not a keypoint of the skeleton"):
        _keypoint_manifest(
            reference_examples=[
                _keypoint_reference_example([{"class": "center", "x": 50, "y": 50}])
            ]
        )


def test_run_sends_skeleton_reference_crops_before_the_keypoint_target() -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)
    block = OpenAIBlockV7(api_key="rf-key")

    # when
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute:
        mock_execute.return_value = [(KEYPOINT_OUTPUT, 11, 3)]
        result = block.run(
            images=Batch(content=[image], indices=[(0,)]),
            task_type="keypoint-detection",
            prompt=None,
            output_structure=None,
            classes=["plate"],
            model_version="gpt-6-astra",
            reasoning_effort="low",
            image_detail="high",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="sk-test",
            keypoint_schema=KEYPOINT_SCHEMA,
            reference_examples=[_keypoint_reference_example()],
        )[0]

    # then
    content = mock_execute.call_args.kwargs["openai_prompts"][0]["input"][0]["content"]
    assert content[0]["text"].startswith(REFERENCE_SKELETON_CROPS_INTRO)
    assert content[0]["text"].endswith(
        'Keypoints of "plate" by number: 1 TL, 2 TR, 3 BR, 4 BL.'
    )
    assert content[1] == {"type": "input_text", "text": 'Examples of "plate":'}
    assert content[2]["image_url"].startswith("data:image/jpeg;base64,")
    assert content[3] == {"type": "input_text", "text": TARGET_IMAGE_INTRO}
    assert content[4]["detail"] == "high"
    assert content[5]["text"].startswith(
        "Find every instance of these classes in the target image"
    )
    assert "of the 3200x1600 pixel image" in content[5]["text"]
    assert content[5]["text"].endswith(TARGET_ONLY_RULE)
    assert len(content) == 6
    assert result["error_status"] is False


def test_run_reports_error_status_for_unparsable_keypoint_output() -> None:
    # when
    result = _run_block(
        task_type="keypoint-detection",
        raw_output="I am sorry, I cannot help with that.",
        image=_build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT),
        model_version="gpt-6-astra",
        classes=["plate"],
        keypoint_schema=KEYPOINT_SCHEMA,
    )

    # then
    assert result["error_status"] is True
    assert result["predictions"] is None


def test_run_rejects_a_resolved_keypoint_schema_without_the_class() -> None:
    with pytest.raises(ValueError, match=r"no skeleton for classes: \['dog'\]"):
        _run_block(
            task_type="keypoint-detection",
            raw_output="{}",
            image=_build_image(
                width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT
            ),
            model_version="gpt-6-astra",
            classes=["dog"],
            keypoint_schema=KEYPOINT_SCHEMA,
        )


@pytest.mark.parametrize("service_tier", ["ultrafast", "flex", "$inputs.service_tier"])
def test_manifest_accepts_service_tier(service_tier: str) -> None:
    raw_manifest = {
        "type": "roboflow_core/open_ai@v7",
        "name": "open_ai",
        "images": "$inputs.image",
        "task_type": "object-detection",
        "classes": ["cat"],
        "service_tier": service_tier,
    }

    assert BlockManifest.model_validate(raw_manifest).service_tier == service_tier


def test_manifest_rejects_unknown_service_tier() -> None:
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "object-detection",
                "classes": ["cat"],
                "service_tier": "turbo",
            }
        )


@pytest.mark.parametrize("service_tier", ["ultrafast", None])
def test_proxied_request_names_the_service_tier_only_when_set(
    service_tier: Optional[str],
) -> None:
    platform_client = RecordingPlatformClient(
        post_response={
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "[]"}]}
            ],
        }
    )

    _execute_proxied_openai_request(
        roboflow_api_key="rf_api_key",
        platform_client=platform_client,
        openai_api_key="rf_key:account",
        instructions=None,
        input_content=[{"role": "user", "content": []}],
        model_version="gpt-6-astra",
        reasoning_effort=None,
        max_tokens=None,
        temperature=None,
        service_tier=service_tier,
    )

    payload = platform_client.posts[0]["payload"]
    assert payload.get("service_tier") == service_tier
    assert ("service_tier" in payload) == (service_tier is not None)


@pytest.mark.parametrize("service_tier", ["flex", None])
@patch("roboflow_workflows.core_steps.models.foundation.openai.v7._get_openai_client")
def test_direct_request_names_the_service_tier_only_when_set(
    mock_get_client: Mock, service_tier: Optional[str]
) -> None:
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status = "completed"
    mock_response.output_text = "[]"
    mock_client.responses.create.return_value = mock_response
    mock_get_client.return_value = mock_client

    _execute_direct_openai_request(
        openai_api_key="sk-test",
        instructions=None,
        input_content=[{"role": "user", "content": []}],
        model_version="gpt-6-astra",
        reasoning_effort=None,
        max_tokens=None,
        temperature=None,
        service_tier=service_tier,
    )

    call_kwargs = mock_client.responses.create.call_args[1]
    assert call_kwargs.get("service_tier") == service_tier
    assert ("service_tier" in call_kwargs) == (service_tier is not None)


def test_run_hands_the_service_tier_to_every_request() -> None:
    block = OpenAIBlockV7(api_key="rf-key")
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute:
        mock_execute.return_value = [(STRUCTURED_ABSOLUTE_OUTPUT, 11, 3)]
        block.run(
            images=Batch(content=[_build_image(width=128, height=64)], indices=[(0,)]),
            task_type="object-detection",
            prompt=None,
            output_structure=None,
            classes=["cat"],
            model_version="gpt-6-astra",
            reasoning_effort=None,
            image_detail="auto",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="rf_key:account",
            service_tier="ultrafast",
        )

    assert mock_execute.call_args[1]["service_tier"] == "ultrafast"


def _reference_example(box_class: str = "cat") -> dict:
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".png", image)
    return {
        "image": {
            "type": "base64",
            "value": base64.b64encode(encoded.tobytes()).decode("ascii"),
        },
        "annotations": [
            {"x": 50, "y": 50, "width": 40, "height": 20, "class": box_class}
        ],
    }


def _run_detection_with_mock(
    reference_examples: Optional[list],
    model_version: str = "gpt-6.1-sol",
    output_classes: Optional[List[str]] = None,
    block: Optional[OpenAIBlockV7] = None,
) -> tuple:
    block = block or OpenAIBlockV7(api_key="rf-key")
    raw_output = (
        NORMALIZED_LEGACY_OUTPUT
        if model_version == "gpt-5.1"
        else STRUCTURED_ABSOLUTE_OUTPUT
    )
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute:
        mock_execute.return_value = [(raw_output, 11, 3)]
        results = block.run(
            images=Batch(
                content=[
                    _build_image(
                        width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT
                    )
                ],
                indices=[(0,)],
            ),
            task_type="object-detection",
            prompt=None,
            output_structure=None,
            classes=["small household feline", "domestic canine"],
            output_classes=output_classes,
            model_version=model_version,
            reasoning_effort=None,
            image_detail="auto",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="rf_key:account",
            reference_examples=reference_examples,
        )
    prompt = mock_execute.call_args[1]["openai_prompts"][0]
    return results[0], prompt


@pytest.mark.parametrize(
    "reference_examples, expected",
    [
        ([_reference_example()], [ReferenceExample(**_reference_example())]),
        ("$inputs.reference_examples", "$inputs.reference_examples"),
    ],
)
def test_manifest_accepts_reference_examples(reference_examples, expected) -> None:
    # when
    result = BlockManifest.model_validate(
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "open_ai",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": ["small household feline", "domestic canine"],
            "output_classes": ["cat", "dog"],
            "reference_examples": reference_examples,
        }
    )

    # then
    assert result.reference_examples == expected


def test_manifest_checks_reference_labels_against_output_classes() -> None:
    with pytest.raises(ValueError, match="small household feline"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "object-detection",
                "classes": ["small household feline", "domestic canine"],
                "output_classes": ["cat", "dog"],
                "reference_examples": [
                    _reference_example(box_class="small household feline")
                ],
            }
        )


def test_manifest_rejects_reference_examples_for_segmentation() -> None:
    with pytest.raises(ValueError, match="only supported for the object-detection"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "instance-segmentation",
                "classes": ["cat"],
                "reference_examples": [_reference_example()],
            }
        )


def test_run_sends_reference_crops_before_the_target() -> None:
    # when
    result, prompt = _run_detection_with_mock(
        [_reference_example()], output_classes=["cat", "dog"]
    )

    # then
    content = prompt["input"][0]["content"]
    assert content[0]["text"].startswith("Reference examples: crops of labeled")
    assert content[1] == {"type": "input_text", "text": 'Examples of "cat":'}
    assert content[2]["image_url"].startswith("data:image/jpeg;base64,")
    assert content[3] == {"type": "input_text", "text": "Target image:"}
    assert content[4]["image_url"].startswith("data:image/png;base64,")
    assert content[5]["text"].startswith("Detect all objects in the target image. ")
    assert content[5]["text"].endswith("return detections for the target image only.")
    assert len(content) == 6
    assert prompt["text"]["format"]["name"] == "detections"
    assert detection_boxes(result["predictions"])[0] == EXPECTED_XYXY


def test_run_adds_reference_crops_to_the_legacy_prompt_style() -> None:
    # when
    _, prompt = _run_detection_with_mock(
        [_reference_example(box_class="small household feline")],
        model_version="gpt-5.1",
    )

    # then
    content = prompt["input"][0]["content"]
    assert content[-3]["text"].startswith("List of all classes to be recognised")
    assert content[-3]["text"].endswith("return detections for the target image only.")
    assert content[-2] == {"type": "input_text", "text": "Target image:"}
    assert content[-1]["type"] == "input_image"
    assert "You act as object-detection model" in prompt["instructions"]


@pytest.mark.parametrize("reference_examples", [None, []])
def test_run_without_reference_examples_keeps_the_request(reference_examples) -> None:
    # when
    _, prompt = _run_detection_with_mock(reference_examples)

    # then
    content = prompt["input"][0]["content"]
    assert len(content) == 2
    assert content[0]["type"] == "input_image"
    assert content[1]["text"].startswith("Detect all objects in this image. ")


def test_run_accepts_a_numpy_reference_image() -> None:
    # given
    pixels = np.full((100, 200, 3), 255, dtype=np.uint8)
    example = {
        **_reference_example(),
        "image": {"type": "numpy_object", "value": pixels},
    }

    # when
    _, prompt = _run_detection_with_mock([example], output_classes=["cat", "dog"])

    # then
    content = prompt["input"][0]["content"]
    assert content[1] == {"type": "input_text", "text": 'Examples of "cat":'}
    assert content[2]["image_url"].startswith("data:image/jpeg;base64,")


def test_reference_images_load_once_for_all_block_instances() -> None:
    # given
    first_block = OpenAIBlockV7(api_key="rf-key")
    second_block = OpenAIBlockV7(api_key="rf-key")
    labels = ["cat", "dog"]

    # when
    with patch.object(
        vlm_reference_examples,
        "load_image",
        side_effect=vlm_reference_examples.load_image,
    ) as load_image:
        prompts = [
            _run_detection_with_mock(
                [_reference_example()], output_classes=labels, block=block
            )[1]
            for block in (first_block, first_block, second_block)
        ]

    # then
    assert load_image.call_count == 1
    first_content = prompts[0]["input"][0]["content"]
    assert prompts[2]["input"][0]["content"][:3] == first_content[:3]


ORIENTED_OUTPUT = json.dumps(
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


def test_manifest_accepts_oriented_object_detection_with_class_heading() -> None:
    # given
    raw_manifest = {
        "type": "roboflow_core/open_ai@v7",
        "name": "open_ai",
        "images": "$inputs.image",
        "task_type": "oriented-object-detection",
        "classes": ["a forklift truck", "a scissor lift"],
        "output_classes": ["forklift", "scissor-lift"],
        "class_heading": {"forklift": True, "scissor-lift": False},
    }

    # when
    result = BlockManifest.model_validate(raw_manifest)

    # then
    assert result.task_type == "oriented-object-detection"
    assert result.output_classes == ["forklift", "scissor-lift"]
    assert result.class_heading == {"forklift": True, "scissor-lift": False}


def test_manifest_accepts_class_heading_from_a_selector() -> None:
    # when
    result = BlockManifest.model_validate(
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "open_ai",
            "images": "$inputs.image",
            "task_type": "oriented-object-detection",
            "classes": "$inputs.classes",
            "class_heading": "$inputs.class_heading",
        }
    )

    # then
    assert result.class_heading == "$inputs.class_heading"


def test_manifest_rejects_a_class_heading_that_is_not_class_to_boolean() -> None:
    with pytest.raises(ValueError):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "oriented-object-detection",
                "classes": ["cat"],
                "class_heading": {"cat": "front"},
            }
        )


def test_manifest_requires_classes_for_oriented_object_detection() -> None:
    with pytest.raises(ValueError, match="`classes` parameter required"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "oriented-object-detection",
            }
        )


def test_oriented_object_detection_prompt_asks_for_strict_structured_rectangles() -> (
    None
):
    # when
    prompt = prepare_oriented_object_detection_prompt(
        base64_image="base64-image",
        classes=["forklift", "scissor-lift"],
        image_width=2048,
        image_height=1024,
        image_detail="high",
        class_heading={"forklift": True, "scissor-lift": False},
    )

    # then
    image_part, text_part = prompt["input"][0]["content"]
    assert image_part == {
        "type": "input_image",
        "image_url": "data:image/png;base64,base64-image",
        "detail": "high",
    }
    assert "the image is 2048x1024 pixels" in text_part["text"]
    assert "Classes with a front: forklift." in text_part["text"]
    assert "Classes without a front: scissor-lift." in text_part["text"]
    output_format = prompt["text"]["format"]
    assert output_format["type"] == "json_schema"
    assert output_format["strict"] is True
    assert output_format["name"] == "oriented_detections"
    item = output_format["schema"]["properties"]["oriented_detections"]["items"]
    assert item["properties"]["label"]["enum"] == ["forklift", "scissor-lift"]


def test_oriented_object_detection_prompt_pairs_visual_prompts_with_output_labels() -> (
    None
):
    # when
    prompt = prepare_oriented_object_detection_prompt(
        base64_image="base64-image",
        classes=["a forklift truck", "a scissor lift"],
        output_classes=["forklift", "scissor-lift"],
        image_width=10,
        image_height=10,
        image_detail="auto",
        class_heading={"forklift": True, "scissor-lift": False},
    )

    # then
    text = prompt["input"][0]["content"][1]["text"]
    assert "Only use these labels: forklift, scissor-lift" in text
    assert "Use these visual descriptions to identify each label" in text
    assert "a forklift truck" in text
    item = prompt["text"]["format"]["schema"]["properties"]["oriented_detections"][
        "items"
    ]
    assert item["properties"]["label"]["enum"] == ["forklift", "scissor-lift"]


@pytest.mark.parametrize("model_version", ["gpt-5.1", "gpt-6-astra"])
def test_oriented_object_detection_uploads_the_downscaled_png_whatever_the_model(
    model_version: str,
) -> None:
    # given
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)

    # when
    encoded, width, height = encode_image_for_task(
        image.numpy_image, task_type="oriented-object-detection"
    )
    upload_dimensions = detection_upload_dimensions(
        image=image,
        task_type="oriented-object-detection",
        box_format=get_detection_box_format(model_version),
    )

    # then
    assert (width, height) == (2048, 1024)
    assert base64.b64decode(encoded)[:8] == b"\x89PNG\r\n\x1a\n"
    assert upload_dimensions == (2048, 1024)


def test_run_decodes_oriented_object_detection_into_original_image_pixels() -> None:
    # given: a 3200x1600 image uploads at 2048x1024, so every length grows by 1.5625
    image = _build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT)

    # when
    result = _run_block(
        task_type="oriented-object-detection",
        raw_output=ORIENTED_OUTPUT,
        image=image,
        classes=["cat"],
        class_heading={"cat": True},
        model_version="gpt-6-astra",
    )

    # then
    assert result["error_status"] is False
    assert result["output"] == ORIENTED_OUTPUT
    native = serialise_native_obb(result["predictions"])
    assert native["class_heading"] == {"cat": True}
    assert native["image"] == {
        "width": DETECTION_IMAGE_WIDTH,
        "height": DETECTION_IMAGE_HEIGHT,
    }
    (row,) = native["predictions"]
    assert row["obb"] == pytest.approx([1600.0, 800.0, 937.5, 312.5, math.radians(30)])
    assert row["class"] == "cat"
    assert row["class_id"] == 0
    assert row["heading"] is True


def test_run_keeps_the_size_of_an_oriented_box_on_a_very_elongated_image() -> None:
    # given: a 10000x100 image uploads at 2048x20, so its axes scale by 4.8828 and
    # 5.0 and a horizontal box has to come back 5000 x 50
    output = json.dumps(
        {
            "oriented_detections": [
                {
                    "label": "cat",
                    "cx": 1024.0,
                    "cy": 10.0,
                    "length": 1024.0,
                    "width": 10.0,
                    "angle_deg": 0.0,
                }
            ]
        }
    )

    # when
    result = _run_block(
        task_type="oriented-object-detection",
        raw_output=output,
        image=_build_image(width=10000, height=100),
        classes=["cat"],
        class_heading={"cat": True},
        model_version="gpt-6-astra",
    )

    # then
    assert result["error_status"] is False
    (row,) = serialise_native_obb(result["predictions"])["predictions"]
    assert row["obb"] == pytest.approx([5000.0, 50.0, 5000.0, 50.0, 0.0])


def test_run_skips_an_oriented_box_that_collapses_and_keeps_the_others() -> None:
    # given: the first entry's length vanishes next to its center of 100
    output = json.dumps(
        {
            "oriented_detections": [
                {
                    "label": "cat",
                    "cx": 100.0,
                    "cy": 50.0,
                    "length": 1e-15,
                    "width": 20.0,
                    "angle_deg": 0.0,
                },
                json.loads(ORIENTED_OUTPUT)["oriented_detections"][0],
            ]
        }
    )

    # when
    result = _run_block(
        task_type="oriented-object-detection",
        raw_output=output,
        image=_build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT),
        classes=["cat"],
        class_heading={"cat": True},
        model_version="gpt-6-astra",
    )

    # then
    assert result["error_status"] is False
    (row,) = serialise_native_obb(result["predictions"])["predictions"]
    assert row["obb"] == pytest.approx([1600.0, 800.0, 937.5, 312.5, math.radians(30)])


def test_run_reports_an_error_when_every_oriented_box_collapses() -> None:
    # given
    output = json.dumps(
        {
            "oriented_detections": [
                {
                    "label": "cat",
                    "cx": 100.0,
                    "cy": 50.0,
                    "length": 1e-15,
                    "width": 20.0,
                    "angle_deg": 0.0,
                }
            ]
        }
    )

    # when
    result = _run_block(
        task_type="oriented-object-detection",
        raw_output=output,
        image=_build_image(width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT),
        classes=["cat"],
        class_heading={"cat": True},
        model_version="gpt-6-astra",
    )

    # then
    assert result["error_status"] is True
    assert result["predictions"] is None


def test_run_prompts_oriented_object_detection_with_the_resolved_class_heading() -> (
    None
):
    # given
    block = OpenAIBlockV7(api_key="rf-key")

    # when
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute:
        mock_execute.return_value = [(ORIENTED_OUTPUT, 11, 3)]
        block.run(
            images=Batch(content=[_build_image(width=64, height=32)], indices=[(0,)]),
            task_type="oriented-object-detection",
            prompt=None,
            output_structure=None,
            classes=["cat", "dog"],
            output_classes=None,
            model_version="gpt-6-astra",
            reasoning_effort=None,
            image_detail="high",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="sk-test",
            class_heading={"cat": True, "unrelated": True},
        )

    # then: names outside `classes` are ignored, missing ones have no front
    (prompt,) = mock_execute.call_args[1]["openai_prompts"]
    text = prompt["input"][0]["content"][1]["text"]
    assert "the image is 64x32 pixels" in text
    assert "Classes with a front: cat." in text
    assert "Classes without a front: dog." in text


def test_run_requires_classes_for_oriented_object_detection() -> None:
    with pytest.raises(ValueError, match="`classes` must be provided"):
        _run_block(
            task_type="oriented-object-detection",
            raw_output=ORIENTED_OUTPUT,
            image=_build_image(width=64, height=64),
            classes=None,
        )


def test_run_reports_an_error_for_an_oriented_answer_in_another_contract() -> None:
    # when
    result = _run_block(
        task_type="oriented-object-detection",
        raw_output=STRUCTURED_ABSOLUTE_OUTPUT,
        image=_build_image(width=64, height=64),
        classes=["cat"],
    )

    # then
    assert result["error_status"] is True
    assert result["predictions"] is None


def _oriented_reference_example(
    box_class: str = "cat", obb: Optional[list] = None
) -> dict:
    return {
        **_reference_example(),
        "annotations": [{"class": box_class, "obb": obb or [100, 50, 60, 20, 0.5]}],
    }


def _run_oriented_with_mock(
    reference_examples: Optional[list],
    class_heading: Optional[dict] = None,
    classes: Optional[List[str]] = None,
    output_classes: Optional[List[str]] = None,
    raw_output: str = ORIENTED_OUTPUT,
) -> tuple:
    block = OpenAIBlockV7(api_key="rf-key")
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute:
        mock_execute.return_value = [(raw_output, 11, 3)]
        results = block.run(
            images=Batch(
                content=[
                    _build_image(
                        width=DETECTION_IMAGE_WIDTH, height=DETECTION_IMAGE_HEIGHT
                    )
                ],
                indices=[(0,)],
            ),
            task_type="oriented-object-detection",
            prompt=None,
            output_structure=None,
            classes=classes or ["cat", "dog"],
            output_classes=output_classes,
            model_version="gpt-6-astra",
            reasoning_effort=None,
            image_detail="high",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="rf_key:account",
            reference_examples=reference_examples,
            class_heading=class_heading,
        )
    prompt = mock_execute.call_args[1]["openai_prompts"][0]
    return results[0], prompt


def test_manifest_accepts_reference_examples_for_oriented_object_detection() -> None:
    # when
    result = BlockManifest.model_validate(
        {
            "type": "roboflow_core/open_ai@v7",
            "name": "open_ai",
            "images": "$inputs.image",
            "task_type": "oriented-object-detection",
            "classes": ["a forklift truck", "a scissor lift"],
            "output_classes": ["forklift", "scissor-lift"],
            "class_heading": {"forklift": True},
            "reference_examples": [_oriented_reference_example(box_class="forklift")],
        }
    )

    # then
    assert result.reference_examples == [
        ReferenceExample(**_oriented_reference_example(box_class="forklift"))
    ]


def test_manifest_checks_oriented_reference_labels_against_output_classes() -> None:
    with pytest.raises(ValueError, match=r"does not have: \['a forklift truck'\]"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "oriented-object-detection",
                "classes": ["a forklift truck", "a scissor lift"],
                "output_classes": ["forklift", "scissor-lift"],
                "reference_examples": [
                    _oriented_reference_example(box_class="a forklift truck")
                ],
            }
        )


def test_manifest_rejects_oriented_reference_examples_without_an_obb() -> None:
    with pytest.raises(ValueError, match="needs an `obb` on every annotation"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v7",
                "name": "open_ai",
                "images": "$inputs.image",
                "task_type": "oriented-object-detection",
                "classes": ["cat", "dog"],
                "reference_examples": [_reference_example()],
            }
        )


def test_run_rejects_resolved_oriented_reference_examples_without_an_obb() -> None:
    with pytest.raises(ValueError, match="needs an `obb` on every annotation"):
        _run_oriented_with_mock([_reference_example()])


def test_run_sends_upright_reference_crops_before_the_oriented_target() -> None:
    # when
    result, prompt = _run_oriented_with_mock(
        [_oriented_reference_example()], class_heading={"cat": True}
    )

    # then
    content = prompt["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": REFERENCE_ORIENTED_CROPS_INTRO}
    assert content[1] == {"type": "input_text", "text": 'Examples of "cat":'}
    assert content[2]["image_url"].startswith("data:image/jpeg;base64,")
    assert content[3] == {"type": "input_text", "text": "Target image:"}
    assert content[4]["image_url"].startswith("data:image/png;base64,")
    assert content[5]["text"].startswith(
        "Detect all objects in the target image and return an oriented bounding box"
    )
    assert content[5]["text"].endswith("return detections for the target image only.")
    assert len(content) == 6
    assert prompt["text"]["format"]["name"] == "oriented_detections"
    assert result["error_status"] is False


@pytest.mark.parametrize(
    "class_heading, crop_is_taller",
    [({"forklift": True}, True), ({"forklift": False}, False), (None, False)],
)
def test_run_turns_the_crops_by_the_front_of_the_output_label(
    class_heading, crop_is_taller
) -> None:
    # given: a box twice as long across as along its heading, so the crop stays tall
    # only for a class with a front
    example = _oriented_reference_example(
        box_class="forklift", obb=[100, 50, 20, 60, 0.0]
    )
    forklift_output = json.dumps(
        {
            "oriented_detections": [
                {
                    "label": "forklift",
                    "cx": 1024.0,
                    "cy": 512.0,
                    "length": 600.0,
                    "width": 200.0,
                    "angle_deg": 30.0,
                }
            ]
        }
    )

    # when
    _, prompt = _run_oriented_with_mock(
        [example],
        class_heading=class_heading,
        classes=["a forklift truck", "a scissor lift"],
        output_classes=["forklift", "scissor-lift"],
        raw_output=forklift_output,
    )

    # then
    crop_url = prompt["input"][0]["content"][2]["image_url"]
    crop = cv2.imdecode(
        np.frombuffer(base64.b64decode(crop_url.split(",", 1)[1]), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert (crop.shape[0] > crop.shape[1]) is crop_is_taller


@pytest.mark.parametrize("reference_examples", [None, []])
def test_run_without_reference_examples_keeps_the_oriented_request(
    reference_examples,
) -> None:
    # when
    _, prompt = _run_oriented_with_mock(reference_examples)

    # then
    content = prompt["input"][0]["content"]
    assert len(content) == 2
    assert content[1]["text"].startswith(
        "Detect all objects in this image and return an oriented bounding box"
    )


def test_manifest_shows_the_reference_examples_for_every_detection_task() -> None:
    # when
    schema = BlockManifest.model_json_schema()

    # then
    relevant_for = schema["properties"]["reference_examples"]["relevant_for"]
    assert set(relevant_for["task_type"]["values"]) == {
        "object-detection",
        "keypoint-detection",
        "oriented-object-detection",
    }
