"""Oriented object detection in the OpenAI v9 block."""

import base64
import json
import math
from typing import Dict, List, Optional
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
from roboflow_workflows.core_steps.common.vlm_reference_examples import (
    REFERENCE_ORIENTED_CROPS_INTRO,
    SHARED_REFERENCE_PARTS_CACHE,
    OrientedReferenceExample,
)
from roboflow_workflows.core_steps.models.foundation.openai.v9 import (
    BlockManifest,
    OpenAIBlockV9,
    detection_upload_dimensions,
    encode_image_for_task,
    get_detection_box_format,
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

EXECUTE_REQUESTS_SEAM = (
    "roboflow_workflows.core_steps.models.foundation.openai.v9"
    ".execute_openai_requests"
)


# A 3200x1600 image uploads at 2048x1024 for the absolute formats, so both
# payloads below map onto exactly [800, 400, 1600, 1200] original pixels.
DETECTION_IMAGE_WIDTH = 3200


DETECTION_IMAGE_HEIGHT = 1600


STRUCTURED_ABSOLUTE_OUTPUT = json.dumps(
    {"detections": [{"box_2d": [512, 256, 1024, 768], "label": "cat"}]}
)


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
    block = OpenAIBlockV9(api_key="rf-key")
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
            "type": "roboflow_core/open_ai@v9",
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
            "type": "roboflow_core/open_ai@v9",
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
        "type": "roboflow_core/open_ai@v9",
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
            "type": "roboflow_core/open_ai@v9",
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
                "type": "roboflow_core/open_ai@v9",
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
                "type": "roboflow_core/open_ai@v9",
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


def test_run_drops_an_oriented_box_outside_the_image_and_keeps_the_others() -> None:
    # given: the first box lies at (3000, 2000) of the 2048x1024 upload, which is
    # (4687.5, 3125) in the 3200x1600 image
    output = json.dumps(
        {
            "oriented_detections": [
                {
                    "label": "cat",
                    "cx": 3000.0,
                    "cy": 2000.0,
                    "length": 600.0,
                    "width": 200.0,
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


def test_run_reports_an_error_when_every_oriented_box_is_outside_the_image() -> None:
    # given
    output = json.dumps(
        {
            "oriented_detections": [
                {
                    "label": "cat",
                    "cx": 3000.0,
                    "cy": 2000.0,
                    "length": 600.0,
                    "width": 200.0,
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
    block = OpenAIBlockV9(api_key="rf-key")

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


LOAD_IMAGE_SEAM = "roboflow_workflows.core_steps.models.foundation.openai.v9.load_image"


def _answer_with_the_middle_of_the_upload(**kwargs) -> list:
    # Answers like a model that boxes the middle of the image it was sent.
    (prompt,) = kwargs["openai_prompts"]
    image_url = prompt["input"][0]["content"][0]["image_url"]
    png = base64.b64decode(image_url.split(",", 1)[1])
    uploaded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    height, width = uploaded.shape[:2]
    answer = {
        "oriented_detections": [
            {
                "label": "cat",
                "cx": width / 2,
                "cy": height / 2,
                "length": 20.0,
                "width": 10.0,
                "angle_deg": 0.0,
            }
        ]
    }

    return [(json.dumps(answer), 11, 3)]


def test_run_uploads_the_pixels_the_workflow_holds_when_a_url_answers_differently() -> (
    None
):
    # given: a URL input whose second fetch answers with a copy twice as large
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        image_reference="https://example.com/camera.jpg",
        numpy_image=np.zeros((100, 200, 3), dtype=np.uint8),
    )
    requested_types = []

    def load_image(value, *args, **kwargs):
        requested_types.append(value["type"])
        if value["type"] == "url":
            return np.zeros((200, 400, 3), dtype=np.uint8), True

        return value["value"], True

    block = OpenAIBlockV9(api_key="rf-key")

    # when
    with patch(
        EXECUTE_REQUESTS_SEAM, side_effect=_answer_with_the_middle_of_the_upload
    ) as mock_execute, patch(LOAD_IMAGE_SEAM, side_effect=load_image):
        (result,) = block.run(
            images=Batch(content=[image], indices=[(0,)]),
            task_type="oriented-object-detection",
            prompt=None,
            output_structure=None,
            classes=["cat"],
            output_classes=None,
            model_version="gpt-6-astra",
            reasoning_effort=None,
            image_detail="auto",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="sk-test",
            class_heading={"cat": True},
        )

    # then: the model was shown the 200x100 frame and its box is in the middle of it
    (prompt,) = mock_execute.call_args[1]["openai_prompts"]
    assert "the image is 200x100 pixels" in prompt["input"][0]["content"][1]["text"]
    assert requested_types == ["numpy_object"]
    assert result["error_status"] is False
    (row,) = serialise_native_obb(result["predictions"])["predictions"]
    assert row["obb"][:2] == pytest.approx([100.0, 50.0])


def test_run_keeps_fetching_a_url_for_the_other_tasks() -> None:
    # given: the request of the existing tasks is not touched by the oriented fix
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        image_reference="https://example.com/camera.jpg",
        numpy_image=np.zeros((100, 200, 3), dtype=np.uint8),
    )
    requested_types = []

    def load_image(value, *args, **kwargs):
        requested_types.append(value["type"])
        return np.zeros((100, 200, 3), dtype=np.uint8), True

    block = OpenAIBlockV9(api_key="rf-key")

    # when
    with patch(EXECUTE_REQUESTS_SEAM) as mock_execute, patch(
        LOAD_IMAGE_SEAM, side_effect=load_image
    ):
        mock_execute.return_value = [(STRUCTURED_ABSOLUTE_OUTPUT, 11, 3)]
        block.run(
            images=Batch(content=[image], indices=[(0,)]),
            task_type="object-detection",
            prompt=None,
            output_structure=None,
            classes=["cat"],
            output_classes=None,
            model_version="gpt-6-astra",
            reasoning_effort=None,
            image_detail="auto",
            max_tokens=None,
            temperature=None,
            max_concurrent_requests=None,
            api_key="sk-test",
        )

    # then
    assert requested_types == ["url"]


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
    block = OpenAIBlockV9(api_key="rf-key")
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
            "type": "roboflow_core/open_ai@v9",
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
        OrientedReferenceExample(**_oriented_reference_example(box_class="forklift"))
    ]


def test_manifest_checks_oriented_reference_labels_against_output_classes() -> None:
    with pytest.raises(ValueError, match=r"does not have: \['a forklift truck'\]"):
        BlockManifest.model_validate(
            {
                "type": "roboflow_core/open_ai@v9",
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
                "type": "roboflow_core/open_ai@v9",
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
