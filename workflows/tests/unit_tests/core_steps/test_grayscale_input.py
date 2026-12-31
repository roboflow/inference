"""Blocks that need three channels must accept a gray image and keep their colors on it.

A gray image is `(H, W)`, or `(H, W, 1)` when it comes from Morphological
Transformation v1. Each block runs in a workflow, so these tests cover the numpy blocks
with `ENABLE_TENSOR_DATA_REPRESENTATION=False` and their tensor siblings with `True`.
"""

from typing import Any

import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.oriented import native_obb_from_inference
from roboflow_workflows.core_steps.visualizations.common.utils import ensure_color_image
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
    classification_dict_to_native,
    sv_detections_to_native,
    sv_detections_to_native_key_point_prediction,
)

pytestmark = pytest.mark.usefixtures("bundled_fonts")

NOISE = np.random.default_rng(0).integers(0, 256, (96, 128), dtype=np.uint8)
GRAY = cv2.normalize(cv2.GaussianBlur(NOISE, (0, 0), 2), None, 0, 255, cv2.NORM_MINMAX)
BGR = cv2.cvtColor(GRAY, cv2.COLOR_GRAY2BGR)
PATCH = np.s_[32:64, 40:72]
POINTS = [[10, 10], [90, 80], [100, 20]]

requires_tensor_mode = pytest.mark.skipif(
    not ENABLE_TENSOR_DATA_REPRESENTATION, reason="requires tensor data representation"
)
GRAY_INPUTS = [
    pytest.param(GRAY, False, id="HW"),
    pytest.param(GRAY[:, :, None], False, id="HW1"),
    pytest.param(GRAY, True, id="tensor", marks=requires_tensor_mode),
]

# block type -> (the output to compare, the block's parameters)
IMAGE = {"image": "$inputs.image"}
IMAGE_AND_PREDICTIONS = {**IMAGE, "predictions": "$inputs.predictions"}
DRAWING_BLOCKS = {
    "background_color_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "background_color_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "bounding_box_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "bounding_box_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "circle_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "color_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "color_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "corner_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "corner_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "crop_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "dot_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "ellipse_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "halo_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "halo_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "heatmap_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "icon_visualization@v1": (
        "image",
        {**IMAGE_AND_PREDICTIONS, "icon": "$inputs.icon"},
    ),
    "label_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "label_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "label_visualization@v3": ("image", IMAGE_AND_PREDICTIONS),
    "mask_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "model_comparison_visualization@v1": (
        "image",
        {
            **IMAGE,
            "predictions_a": "$inputs.predictions",
            "predictions_b": "$inputs.predictions",
        },
    ),
    "model_comparison_visualization@v2": (
        "image",
        {
            **IMAGE,
            "predictions_a": "$inputs.predictions",
            "predictions_b": "$inputs.predictions",
        },
    ),
    "polygon_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "polygon_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "rich_label_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "rich_label_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "trace_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "triangle_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
}
OTHER_BLOCKS = {
    "classification_label_visualization@v1": (
        "image",
        {**IMAGE, "predictions": "$steps.classification.output"},
    ),
    "convert_grayscale@v1": ("image", IMAGE),
    "dominant_color@v1": ("rgb_color", IMAGE),
    "dynamic_crop@v1": ("crops", {**IMAGE_AND_PREDICTIONS, "mask_opacity": 0.5}),
    "dynamic_crop@v2": ("crops", {**IMAGE_AND_PREDICTIONS, "mask_opacity": 0.5}),
    "grid_visualization@v1": ("image", {"images": ["$inputs.image"]}),
    "keypoint_visualization@v1": (
        "image",
        {**IMAGE, "predictions": "$inputs.keypoints", "annotator_type": "vertex"},
    ),
    "line_counter_visualization@v1": ("image", {**IMAGE, "zone": POINTS[:2]}),
    "morphological_transformation@v1": ("image", IMAGE),
    "oriented_box_visualization@v1": (
        "image",
        {**IMAGE, "predictions": "$inputs.oriented_boxes"},
    ),
    "polygon_zone_visualization@v1": ("image", {**IMAGE, "zone": POINTS}),
    "reference_path_visualization@v1": ("image", {**IMAGE, "reference_path": POINTS}),
    "sift@v1": ("image", IMAGE),
    "sift_comparison@v2": (
        "good_matches_count",
        {"input_1": "$inputs.image", "input_2": "$inputs.image"},
    ),
    "template_matching@v1": ("predictions", {**IMAGE, "template": "$inputs.patch"}),
    "text_display@v1": (
        "image",
        {
            **IMAGE,
            "text": "text",
            "background_color": "#FF0000",
            "background_opacity": 0.5,
        },
    ),
    "trackers_botsort@v1": (
        "tracked_detections",
        {
            **IMAGE,
            "detections": "$inputs.predictions",
            "enable_cmc": True,
            "instant_first_frame_activation": True,
        },
    ),
    "trackers_botsort@v2": (
        "tracked_detections",
        {
            **IMAGE,
            "detections": "$inputs.predictions",
            "enable_cmc": True,
            "instant_first_frame_activation": True,
        },
    ),
}
# These accepted (H, W) already, but not (H, W, 1).
HW_BLOCKS = {
    "blur_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "blur_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "camera_focus@v2": ("image", IMAGE),
    "pixelate_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "pixelate_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
}
BLOCKS = {**DRAWING_BLOCKS, **OTHER_BLOCKS, **HW_BLOCKS}


@pytest.mark.parametrize("pixels, as_tensor", GRAY_INPUTS)
@pytest.mark.parametrize("block", [*DRAWING_BLOCKS, *OTHER_BLOCKS])
def test_gray_image_gives_the_result_of_its_bgr_expansion(
    block: str, pixels: np.ndarray, as_tensor: bool
) -> None:
    # when
    result = _run(block, pixels, as_tensor=as_tensor)

    # then
    expected = _run(block, BGR, as_tensor=as_tensor)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("pixels, as_tensor", GRAY_INPUTS)
@pytest.mark.parametrize("block", DRAWING_BLOCKS)
def test_gray_image_with_nothing_to_draw_becomes_bgr_too(
    block: str, pixels: np.ndarray, as_tensor: bool
) -> None:
    # when
    result = _run(block, pixels, as_tensor=as_tensor, detections_number=0)

    # then - the frames of a video keep one layout, with and without detections
    expected = _run(block, BGR, as_tensor=as_tensor, detections_number=0)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "as_tensor", [False, pytest.param(True, marks=requires_tensor_mode)]
)
def test_gray_icon_gives_the_result_of_its_bgr_expansion(as_tensor: bool) -> None:
    # when
    result = _run("icon_visualization@v1", BGR, as_tensor=as_tensor, icon=GRAY[PATCH])

    # then
    expected = _run("icon_visualization@v1", BGR, as_tensor=as_tensor, icon=BGR[PATCH])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("block", HW_BLOCKS)
def test_trailing_channel_axis_does_not_change_the_result(block: str) -> None:
    # when
    result = _run(block, GRAY[:, :, None])

    # then
    expected = _run(block, GRAY)
    np.testing.assert_array_equal(np.squeeze(result), expected)


@pytest.mark.parametrize("pixels, as_tensor", GRAY_INPUTS)
def test_ensure_color_image_expands_a_copy_of_a_gray_image(
    pixels: np.ndarray, as_tensor: bool
) -> None:
    # given
    image = _image(pixels, as_tensor=as_tensor)

    # when
    result = ensure_color_image(image)

    # then
    assert result.is_tensor_materialised() is as_tensor
    np.testing.assert_array_equal(result.numpy_image, BGR)
    assert image.numpy_image.shape == pixels.shape
    assert not np.shares_memory(result.numpy_image, image.numpy_image)


@pytest.mark.parametrize("as_tensor", [False, True])
def test_ensure_color_image_returns_a_color_image_as_it_is(as_tensor: bool) -> None:
    # given
    image = _image(BGR, as_tensor=as_tensor)

    # when
    result = ensure_color_image(image)

    # then
    assert result is image
    assert image.is_tensor_materialised() is as_tensor


def _run(
    block: str,
    pixels: np.ndarray,
    *,
    as_tensor: bool = False,
    detections_number: int = 1,
    icon: np.ndarray = BGR[PATCH],
) -> Any:
    """Run a workflow with only `block` and return the output that its entry names."""
    output, parameters = BLOCKS[block]
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowImage", "name": "patch"},
            {"type": "WorkflowImage", "name": "icon"},
            {"type": "WorkflowBatchInput", "name": "predictions"},
            {"type": "WorkflowBatchInput", "name": "keypoints"},
            {"type": "WorkflowBatchInput", "name": "classification"},
            {"type": "WorkflowBatchInput", "name": "oriented_boxes"},
        ],
        "steps": [
            {
                # Classification Label takes predictions only from another step
                "type": "roboflow_core/property_definition@v1",
                "name": "classification",
                "data": "$inputs.classification",
                "operations": [],
            },
            {"type": f"roboflow_core/{block}", "name": "block", **parameters},
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": f"$steps.block.{output}",
            }
        ],
    }
    np.random.seed(0)  # Dominant Color picks its first clusters at random
    cv2.setRNGSeed(0)  # and so does the matcher of SIFT Comparison

    engine = ExecutionEngine.init(workflow_definition=definition, init_parameters={})
    try:
        results = engine.run(
            runtime_parameters={
                "image": _image(pixels, as_tensor=as_tensor),
                "patch": _image(pixels[PATCH], as_tensor=as_tensor),
                "icon": _image(icon, as_tensor=as_tensor),
                "predictions": [_predictions(detections_number)],
                "keypoints": [_keypoints()],
                "classification": [_classification()],
                "oriented_boxes": [_oriented_boxes()],
            }
        )
    finally:
        engine.close()

    result = results[0]["result"]
    if isinstance(result, list):
        result = result[0]
    if isinstance(result, WorkflowImageData):
        return result.numpy_image
    if hasattr(result, "xyxy"):
        return torch.as_tensor(result.xyxy).cpu().numpy()
    return result


def _image(pixels: np.ndarray, *, as_tensor: bool) -> WorkflowImageData:
    parent_metadata = ImageParentMetadata(parent_id="image")
    if not as_tensor:
        return WorkflowImageData(
            parent_metadata=parent_metadata, numpy_image=pixels.copy()
        )

    rgb_chw = np.atleast_3d(pixels).transpose(2, 0, 1)[::-1].copy()
    return WorkflowImageData(
        parent_metadata=parent_metadata, tensor_image=torch.from_numpy(rgb_chw)
    )


def _predictions(detections_number: int) -> Any:
    """Detections with masks, in the representation of the mode that is on."""
    mask = cv2.circle(np.zeros_like(GRAY), (50, 50), 18, 1, -1).astype(bool)
    detections = sv.Detections(
        xyxy=np.array([[30, 30, 70, 70]], dtype=np.float32),
        mask=mask[None],
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0]),
        tracker_id=np.array([1]),
        data={
            "class_name": np.array(["thing"]),
            "detection_id": np.array(["thing-1"]),
        },
    )[:detections_number]
    if not ENABLE_TENSOR_DATA_REPRESENTATION:
        return detections

    native_detections = sv_detections_to_native(detections, prefer_rle=False)
    return native_detections


def _keypoints() -> Any:
    """A detection with two keypoints, in the representation of the mode that is on."""
    detections = sv.Detections(
        xyxy=np.array([[30, 30, 70, 70]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0]),
        data={
            "class_name": np.array(["thing"]),
            "detection_id": np.array(["thing-1"]),
            "keypoints_xy": np.array([[[40, 40], [60, 60]]], dtype=np.float32),
            "keypoints_confidence": np.array([[0.9, 0.9]], dtype=np.float32),
            "keypoints_class_id": np.array([[0, 1]]),
            "keypoints_class_name": np.array([["head", "tail"]]),
        },
    )
    if not ENABLE_TENSOR_DATA_REPRESENTATION:
        return detections

    native_keypoints = sv_detections_to_native_key_point_prediction(detections)
    return native_keypoints


def _classification() -> Any:
    """A single-label prediction, in the representation of the mode that is on."""
    prediction = {
        "image": {"width": GRAY.shape[1], "height": GRAY.shape[0]},
        "predictions": [{"class": "thing", "class_id": 0, "confidence": 0.9}],
        "top": "thing",
        "confidence": 0.9,
    }
    if not ENABLE_TENSOR_DATA_REPRESENTATION:
        return prediction

    native_prediction = classification_dict_to_native(
        prediction, block_name="test", value_name="classification"
    )
    return native_prediction


def _oriented_boxes() -> Any:
    """One rotated box with a front edge."""
    detections = native_obb_from_inference(
        {
            "task_type": "oriented-object-detection",
            "class_heading": {"thing": True},
            "image": {"width": GRAY.shape[1], "height": GRAY.shape[0]},
            "predictions": [
                {
                    "class": "thing",
                    "class_id": 0,
                    "confidence": 0.9,
                    "heading": True,
                    "detection_id": "thing-1",
                    "obb": [60.0, 50.0, 40.0, 20.0, 0.5],
                }
            ],
        }
    )
    return detections
