"""Guards that code which only needs an image's size does not copy the pixels of
a tensor-held image to host memory.

These call sites used to read ``image.numpy_image.shape``. On a tensor-born
``WorkflowImageData`` that downloads the whole frame from the device and copies
it once more to reverse the channels, to obtain two integers. They now call
``WorkflowImageData.get_height_and_width()``.

Each case drives a tensor-born image (a CPU tensor, no CUDA needed) through one
of those call sites and asserts that the numpy representation (``_numpy_image``)
is still absent afterwards. The same call is repeated with a numpy-born image of
the same size, and the two results have to agree where they can be compared.

Non-square dimensions are used so a height/width swap would be visible.
"""

from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.utils import (
    empty_detections_with_image_metadata,
)
from roboflow_workflows.core_steps.formatters.vlm_as_classifier import (
    v1 as vlm_as_classifier_v1,
)
from roboflow_workflows.core_steps.formatters.vlm_as_classifier import (
    v2 as vlm_as_classifier_v2,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector import (
    v1 as vlm_as_detector_v1,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector import (
    v2 as vlm_as_detector_v2,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector.anthropic_detection_parsing import (
    parse_anthropic_object_detection_response,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector.gemini_detection_parsing import (
    parse_gemini_object_detection_response,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector.muse_detection_parsing import (
    parse_muse_object_detection_response,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector.openai_detection_parsing import (
    parse_openai_object_detection_response,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector.qwen_detection_parsing import (
    parse_qwen_object_detection_response,
)
from roboflow_workflows.core_steps.formatters.vlm_as_detector.spacexai_detection_parsing import (
    parse_spacexai_object_detection_response,
)
from roboflow_workflows.core_steps.fusion.detections_stitch.v1 import (
    DetectionsStitchBlockV1,
    manage_crops_metadata,
)
from roboflow_workflows.core_steps.integrations.roboflow.visual_search_classifier import (
    v1 as visual_search_classifier_v1,
)
from roboflow_workflows.core_steps.models.foundation.anthropic_claude import (
    v5 as anthropic_claude_v5,
)
from roboflow_workflows.core_steps.models.foundation.anthropic_claude import (
    v6 as anthropic_claude_v6,
)
from roboflow_workflows.core_steps.models.foundation.google_vision_ocr.v1 import (
    _parse_google_vision_response,
)
from roboflow_workflows.core_steps.models.foundation.openai import v7 as openai_v7
from roboflow_workflows.core_steps.models.foundation.openai import v8 as openai_v8
from roboflow_workflows.core_steps.models.foundation.openai import v9 as openai_v9
from roboflow_workflows.core_steps.models.foundation.openai_decisions.v1 import (
    MULTI_LABEL_QUESTION_NAME_TEMPLATE,
    build_multi_label_prediction,
    build_single_label_prediction,
)
from roboflow_workflows.core_steps.models.foundation.seg_preview.v1 import (
    convert_segmentation_response_to_inference_instances_seg_response,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything2.v1 import (
    SegmentAnything2BlockV1,
    convert_sam2_segmentation_response_to_inference_instances_seg_response,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything3 import (
    v1 as segment_anything3_v1,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything3 import (
    v2 as segment_anything3_v2,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything3_interactive.v1 import (
    _convert_rle_segmentation_predictions_to_sv_detections,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video import (
    concept_frame_to_sv_detections,
    masks_to_sv_detections,
)
from roboflow_workflows.core_steps.transformations.geotag_detection.v1 import (
    GeoTagDetectionBlockV1,
)
from roboflow_workflows.execution_engine.constants import (
    IMAGE_DIMENSIONS_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

IMAGE_HEIGHT = 192
IMAGE_WIDTH = 168
CLASSES = ["cat", "dog"]
BOX_2D_ENTRIES = [{"box_2d": [10, 20, 30, 40], "label": "cat"}]
MUSE_ENTRIES = [{"x_min": 10, "y_min": 20, "x_max": 30, "y_max": 40, "label": "cat"}]
FLORENCE_OD = {"bboxes": [[10, 20, 30, 40]], "labels": ["cat"]}
POLYGON_PREDICTIONS = [
    SimpleNamespace(masks=[[[1, 1], [9, 1], [9, 9], [1, 9]]], confidence=0.9)
]
GOOGLE_VISION_RESULT = {
    "textAnnotations": [{"description": "hi", "locale": "en"}],
    "fullTextAnnotation": {
        "pages": [
            {
                "blocks": [
                    {
                        "boundingBox": {
                            "vertices": [
                                {"x": 1, "y": 2},
                                {"x": 10, "y": 2},
                                {"x": 10, "y": 8},
                                {"x": 1, "y": 8},
                            ]
                        },
                        "paragraphs": [
                            {"words": [{"symbols": [{"text": "h"}, {"text": "i"}]}]}
                        ],
                    }
                ]
            }
        ]
    },
}


def _tensor_born_image() -> WorkflowImageData:
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        tensor_image=torch.zeros((3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=torch.uint8),
    )
    assert image._numpy_image is None
    assert image.is_tensor_materialised() is True

    return image


def _numpy_born_image() -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        numpy_image=np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8),
    )


def _crop_detections() -> sv.Detections:
    return sv.Detections(
        xyxy=np.array([[10, 10, 50, 50]]),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
        data={
            "class_name": np.array(["cat"]),
            PARENT_COORDINATES_KEY: np.array([(20, 30)]),
            PARENT_DIMENSIONS_KEY: np.array([(IMAGE_HEIGHT, IMAGE_WIDTH)]),
        },
    )


def _dimensions_of_detections(detections: sv.Detections) -> List[int]:
    if len(detections) == 0:
        return list(detections.metadata[IMAGE_DIMENSIONS_KEY])

    return detections[IMAGE_DIMENSIONS_KEY][0].tolist()


def _dimensions_of_classification(result: Dict[str, Any]) -> List[int]:
    assert result["error_status"] is False
    image_metadata = result["predictions"]["image"]

    return [image_metadata["height"], image_metadata["width"]]


def _dimensions_of_prediction_dict(prediction: Dict[str, Any]) -> List[int]:
    return [prediction["image"]["height"], prediction["image"]["width"]]


def _dimensions_of_response(response: Any) -> List[int]:
    return [response.image.height, response.image.width]


def _reversed(width_and_height: Any) -> List[int]:
    width, height = width_and_height

    return [height, width]


# Each case: (id, call taking the image, reader of [height, width] from the
# result or None when the result does not carry the size).
CASES = [
    (
        "empty_detections_with_image_metadata",
        lambda image: empty_detections_with_image_metadata(image=image),
        _dimensions_of_detections,
    ),
    (
        "vlm_as_classifier_v1_multi_class",
        lambda image: vlm_as_classifier_v1.parse_multi_class_classification_results(
            image=image,
            results={"class_name": "cat", "confidence": 0.9},
            classes=CLASSES,
            inference_id="id",
        ),
        _dimensions_of_classification,
    ),
    (
        "vlm_as_classifier_v1_multi_label",
        lambda image: vlm_as_classifier_v1.parse_multi_label_classification_results(
            image=image,
            results={"predicted_classes": [{"class": "cat", "confidence": 0.8}]},
            classes=CLASSES,
            inference_id="id",
        ),
        _dimensions_of_classification,
    ),
    (
        "vlm_as_classifier_v2_multi_class",
        lambda image: vlm_as_classifier_v2.parse_multi_class_classification_results(
            image=image,
            results={"class_name": "cat", "confidence": 0.9},
            classes=CLASSES,
            inference_id="id",
        ),
        _dimensions_of_classification,
    ),
    (
        "vlm_as_classifier_v2_multi_label",
        lambda image: vlm_as_classifier_v2.parse_multi_label_classification_results(
            image=image,
            results={"predicted_classes": [{"class": "cat", "confidence": 0.8}]},
            classes=CLASSES,
            inference_id="id",
        ),
        _dimensions_of_classification,
    ),
    (
        "anthropic_detection_parsing",
        lambda image: parse_anthropic_object_detection_response(
            image=image, parsed_data=BOX_2D_ENTRIES, classes=CLASSES, inference_id="id"
        ),
        _dimensions_of_detections,
    ),
    (
        "gemini_detection_parsing",
        lambda image: parse_gemini_object_detection_response(
            image=image, parsed_data=BOX_2D_ENTRIES, classes=CLASSES, inference_id="id"
        ),
        _dimensions_of_detections,
    ),
    (
        "muse_detection_parsing",
        lambda image: parse_muse_object_detection_response(
            image=image, parsed_data=MUSE_ENTRIES, classes=CLASSES, inference_id="id"
        ),
        _dimensions_of_detections,
    ),
    (
        "openai_detection_parsing",
        lambda image: parse_openai_object_detection_response(
            image=image, parsed_data=BOX_2D_ENTRIES, classes=CLASSES, inference_id="id"
        ),
        _dimensions_of_detections,
    ),
    (
        "qwen_detection_parsing",
        lambda image: parse_qwen_object_detection_response(
            image=image, parsed_data=BOX_2D_ENTRIES, classes=CLASSES, inference_id="id"
        ),
        _dimensions_of_detections,
    ),
    (
        "spacexai_detection_parsing",
        lambda image: parse_spacexai_object_detection_response(
            image=image, parsed_data=BOX_2D_ENTRIES, classes=CLASSES, inference_id="id"
        ),
        _dimensions_of_detections,
    ),
    (
        "vlm_as_detector_v1_florence2",
        lambda image: vlm_as_detector_v1.parse_florence2_object_detection_response(
            image=image,
            parsed_data=FLORENCE_OD,
            classes=CLASSES,
            inference_id="id",
            florence_task_type="<OD>",
        ),
        _dimensions_of_detections,
    ),
    (
        "vlm_as_detector_v2_florence2",
        lambda image: vlm_as_detector_v2.parse_florence2_object_detection_response(
            image=image,
            parsed_data=FLORENCE_OD,
            classes=CLASSES,
            inference_id="id",
            florence_task_type="<OD>",
        ),
        _dimensions_of_detections,
    ),
    (
        "vlm_as_detector_v2_llm",
        lambda image: vlm_as_detector_v2.parse_llm_object_detection_response(
            image=image,
            parsed_data={
                "detections": [
                    {
                        "x_min": 0.1,
                        "y_min": 0.2,
                        "x_max": 0.3,
                        "y_max": 0.4,
                        "class_name": "cat",
                    }
                ]
            },
            classes=CLASSES,
            inference_id="id",
        ),
        _dimensions_of_detections,
    ),
    (
        "detections_stitch_v1_manage_crops_metadata",
        lambda image: manage_crops_metadata(detections=_crop_detections(), image=image),
        _dimensions_of_detections,
    ),
    (
        "detections_stitch_v1_run",
        lambda image: DetectionsStitchBlockV1().run(
            reference_image=image,
            predictions=[_crop_detections()],
            overlap_filtering_strategy="none",
            iou_threshold=0.3,
        )["predictions"],
        _dimensions_of_detections,
    ),
    (
        "visual_search_classifier_v1",
        lambda image: visual_search_classifier_v1._build_classification_prediction(
            image=image,
            classification={
                "type": "single_label",
                "classes": [{"class": "cat", "class_id": 0}],
            },
            inference_id="id",
            confidence=0.9,
        ),
        _dimensions_of_prediction_dict,
    ),
    (
        "anthropic_claude_v5_detection_upload_dimensions",
        lambda image: anthropic_claude_v5.detection_upload_dimensions(
            image=image, task_type="object-detection"
        ),
        _reversed,
    ),
    (
        "anthropic_claude_v6_detection_upload_dimensions",
        lambda image: anthropic_claude_v6.detection_upload_dimensions(
            image=image, task_type="object-detection"
        ),
        _reversed,
    ),
    (
        "openai_v7_upload_dimensions_for_segmentation",
        lambda image: openai_v7.detection_upload_dimensions(
            image=image,
            task_type=openai_v7.INSTANCE_SEGMENTATION_TASK,
            box_format=openai_v7.ABSOLUTE_BOX_FORMAT,
        ),
        _reversed,
    ),
    (
        "openai_v7_upload_dimensions_for_detection",
        lambda image: openai_v7.detection_upload_dimensions(
            image=image,
            task_type="object-detection",
            box_format=openai_v7.ABSOLUTE_BOX_FORMAT,
        ),
        _reversed,
    ),
    (
        "openai_v8_upload_dimensions_for_segmentation",
        lambda image: openai_v8.detection_upload_dimensions(
            image=image,
            task_type=openai_v8.INSTANCE_SEGMENTATION_TASK,
            box_format=openai_v8.ABSOLUTE_BOX_FORMAT,
        ),
        _reversed,
    ),
    (
        "openai_v8_upload_dimensions_for_detection",
        lambda image: openai_v8.detection_upload_dimensions(
            image=image,
            task_type="object-detection",
            box_format=openai_v8.ABSOLUTE_BOX_FORMAT,
        ),
        _reversed,
    ),
    (
        "openai_v9_upload_dimensions_for_segmentation",
        lambda image: openai_v9.detection_upload_dimensions(
            image=image,
            task_type=openai_v9.INSTANCE_SEGMENTATION_TASK,
            box_format=openai_v9.ABSOLUTE_BOX_FORMAT,
        ),
        _reversed,
    ),
    (
        "openai_v9_upload_dimensions_for_oriented_detection",
        lambda image: openai_v9.detection_upload_dimensions(
            image=image,
            task_type=openai_v9.ORIENTED_OBJECT_DETECTION_TASK,
            box_format=openai_v9.ABSOLUTE_BOX_FORMAT,
        ),
        _reversed,
    ),
    (
        "openai_v9_upload_dimensions_for_detection",
        lambda image: openai_v9.detection_upload_dimensions(
            image=image,
            task_type="object-detection",
            box_format=openai_v9.ABSOLUTE_BOX_FORMAT,
        ),
        _reversed,
    ),
    (
        "google_vision_ocr_v1",
        lambda image: _parse_google_vision_response(
            result=GOOGLE_VISION_RESULT, image=image
        )["predictions"],
        _dimensions_of_detections,
    ),
    (
        "openai_decisions_v1_single_label",
        lambda image: build_single_label_prediction(
            {
                "type": "choice",
                "choice": "cat",
                "probabilities": [
                    {"value": "cat", "probability": 0.9},
                    {"value": "dog", "probability": 0.1},
                ],
            },
            image=image,
            classes=CLASSES,
            inference_id="id",
        ),
        _dimensions_of_prediction_dict,
    ),
    (
        "openai_decisions_v1_multi_label",
        lambda image: build_multi_label_prediction(
            [
                {
                    "name": MULTI_LABEL_QUESTION_NAME_TEMPLATE.format(
                        class_id=class_id
                    ),
                    "type": "predicate",
                    "probability": 0.9,
                }
                for class_id in range(len(CLASSES))
            ],
            image=image,
            classes=CLASSES,
            inference_id="id",
        ),
        _dimensions_of_prediction_dict,
    ),
    (
        "seg_preview_v1",
        lambda image: convert_segmentation_response_to_inference_instances_seg_response(
            segmentation_predictions=POLYGON_PREDICTIONS,
            image=image,
            prompt_class_ids=[],
            prompt_class_names=[],
            prompt_detection_ids=[],
            threshold=0.5,
        ),
        _dimensions_of_response,
    ),
    (
        "segment_anything2_v1",
        lambda image: convert_sam2_segmentation_response_to_inference_instances_seg_response(
            sam2_segmentation_predictions=POLYGON_PREDICTIONS,
            image=image,
            prompt_class_ids=[],
            prompt_class_names=[],
            prompt_detection_ids=[],
            threshold=0.5,
        ),
        _dimensions_of_response,
    ),
    (
        "segment_anything2_v1_remote_response",
        lambda image: SegmentAnything2BlockV1._convert_remote_response_to_inference_response(
            None,
            result={
                "predictions": [
                    {"confidence": 0.9, "masks": [[[1, 1], [9, 1], [9, 9], [1, 9]]]}
                ]
            },
            image=image,
            prompt_class_ids=[],
            prompt_class_names=[],
            prompt_detection_ids=[],
            threshold=0.5,
        ),
        _dimensions_of_response,
    ),
    (
        "segment_anything3_v1",
        lambda image: segment_anything3_v1.convert_sam3_segmentation_response_to_inference_instances_seg_response(
            sam3_segmentation_predictions=POLYGON_PREDICTIONS,
            image=image,
            prompt_class_ids=[],
            prompt_class_names=[],
            prompt_detection_ids=[],
            threshold=0.5,
        ),
        _dimensions_of_response,
    ),
    (
        "segment_anything3_v2",
        lambda image: segment_anything3_v2.convert_sam3_segmentation_response_to_inference_instances_seg_response(
            sam3_segmentation_predictions=POLYGON_PREDICTIONS,
            image=image,
            prompt_class_ids=[],
            prompt_class_names=[],
            prompt_detection_ids=[],
            confidence=0.5,
        ),
        _dimensions_of_response,
    ),
    (
        "segment_anything3_interactive_v1",
        lambda image: _convert_rle_segmentation_predictions_to_sv_detections(
            segmentation_predictions=[],
            image=image,
            prompt_class_ids=[],
            prompt_class_names=[],
            prompt_detection_ids=[],
            threshold=0.5,
        ),
        None,
    ),
    (
        "streaming_video_masks_to_sv_detections",
        lambda image: masks_to_sv_detections(
            masks=np.ones((1, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool),
            obj_ids=np.array([1]),
            image=image,
            obj_id_metadata={},
            threshold=0.0,
        ),
        _dimensions_of_detections,
    ),
    (
        "streaming_video_concept_frame_to_sv_detections",
        lambda image: concept_frame_to_sv_detections(
            masks=np.ones((1, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool),
            object_ids=np.array([1]),
            scores=np.array([0.9]),
            boxes=np.array([[0, 0, IMAGE_WIDTH, IMAGE_HEIGHT]], dtype=float),
            prompt_to_object_ids={"cat": [1]},
            class_names=["cat"],
            image=image,
            threshold=0.0,
        ),
        _dimensions_of_detections,
    ),
    (
        "geotag_detection_v1",
        lambda image: GeoTagDetectionBlockV1().run(
            image=image,
            predictions=sv.Detections.empty(),
            latitude=52.0,
            longitude=21.0,
            altitude=50.0,
        ),
        None,
    ),
]


@pytest.mark.parametrize(
    "call, read_dimensions",
    [pytest.param(call, reader, id=case_id) for case_id, call, reader in CASES],
)
def test_size_read_does_not_materialise_numpy_for_tensor_image(
    call: Callable[[WorkflowImageData], Any],
    read_dimensions: Any,
) -> None:
    # given
    tensor_image = _tensor_born_image()
    numpy_image = _numpy_born_image()

    # when
    tensor_result = call(tensor_image)
    numpy_result = call(numpy_image)

    # then
    assert (
        tensor_image._numpy_image is None
    ), "reading the size must not copy the pixels of a tensor image to host"
    assert tensor_image._base64_image is None
    assert numpy_image._tensor_image is None
    if read_dimensions is not None:
        assert read_dimensions(tensor_result) == read_dimensions(numpy_result)


def test_dimensions_carried_by_results_are_height_then_width() -> None:
    # given
    image = _tensor_born_image()

    # when
    detections = empty_detections_with_image_metadata(image=image)
    upload_width, upload_height = openai_v8.detection_upload_dimensions(
        image=image,
        task_type=openai_v8.INSTANCE_SEGMENTATION_TASK,
        box_format=openai_v8.ABSOLUTE_BOX_FORMAT,
    )

    # then
    assert _dimensions_of_detections(detections) == [IMAGE_HEIGHT, IMAGE_WIDTH]
    assert (upload_width, upload_height) == (IMAGE_WIDTH, IMAGE_HEIGHT)
    assert image._numpy_image is None


def test_create_crop_reads_origin_size_without_materialising_numpy() -> None:
    # given
    origin = _tensor_born_image()
    cropped_image = np.zeros((64, 60, 3), dtype=np.uint8)

    # when
    crop = WorkflowImageData.create_crop(
        origin_image_data=origin,
        crop_identifier="crop",
        cropped_image=cropped_image,
        offset_x=10,
        offset_y=20,
    )

    # then
    origin_coordinates = crop.parent_metadata.origin_coordinates
    assert origin_coordinates.origin_height == IMAGE_HEIGHT
    assert origin_coordinates.origin_width == IMAGE_WIDTH
    assert (origin_coordinates.left_top_x, origin_coordinates.left_top_y) == (10, 20)
    assert crop.numpy_image is cropped_image
    assert origin._numpy_image is None


def test_visual_search_classifier_tensor_block_reads_size_without_numpy() -> None:
    # given
    pytest.importorskip("inference_models")
    from roboflow_workflows.core_steps.integrations.roboflow.visual_search_classifier import (
        v1_tensor as visual_search_classifier_v1_tensor,
    )

    image = _tensor_born_image()

    # when
    prediction = visual_search_classifier_v1_tensor._build_classification_prediction(
        image=image,
        classification={
            "type": "single_label",
            "classes": [{"class": "cat", "class_id": 0}],
        },
        inference_id="id",
        confidence=0.9,
    )

    # then
    dimensions = prediction.images_metadata[0]["image_dimensions"]
    assert list(dimensions) == [IMAGE_HEIGHT, IMAGE_WIDTH]
    assert image._numpy_image is None
