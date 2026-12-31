"""Blocks that need three channels must also accept a gray image.

A gray image is `(H, W)`, or `(H, W, 1)` when it comes from Morphological
Transformation v1. Each block runs in a workflow, so these tests cover the numpy blocks
with `ENABLE_TENSOR_DATA_REPRESENTATION=False` and their tensor siblings with `True`.
"""

from datetime import datetime
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.visualizations.common.utils import ensure_color_image
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import StepExecutionError
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
    sv_detections_to_native,
)

from inference_models import AutoModel, VideoSampling

pytestmark = pytest.mark.usefixtures("bundled_fonts")

NOISE = np.random.default_rng(0).integers(0, 256, (96, 128), dtype=np.uint8)
GRAY = cv2.normalize(cv2.GaussianBlur(NOISE, (0, 0), 2), None, 0, 255, cv2.NORM_MINMAX)
BGR = cv2.cvtColor(GRAY, cv2.COLOR_GRAY2BGR)
PATCH = np.s_[32:64, 40:72]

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
    "crop_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "halo_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "halo_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
    "heatmap_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "icon_visualization@v1": (
        "image",
        {**IMAGE_AND_PREDICTIONS, "icon": "$inputs.icon"},
    ),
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
    "rich_label_visualization@v1": ("image", IMAGE_AND_PREDICTIONS),
    "rich_label_visualization@v2": ("image", IMAGE_AND_PREDICTIONS),
}
OTHER_BLOCKS = {
    "convert_grayscale@v1": ("image", IMAGE),
    "dominant_color@v1": ("rgb_color", IMAGE),
    "dynamic_crop@v1": ("crops", {**IMAGE_AND_PREDICTIONS, "mask_opacity": 0.5}),
    "dynamic_crop@v2": ("crops", {**IMAGE_AND_PREDICTIONS, "mask_opacity": 0.5}),
    "grid_visualization@v1": ("image", {"images": ["$inputs.image"]}),
    "morphological_transformation@v1": ("image", IMAGE),
    "sift@v1": ("image", IMAGE),
    "sift_comparison@v2": (
        "good_matches_count",
        {"input_1": "$inputs.image", "input_2": "$inputs.image"},
    ),
    "template_matching@v1": ("predictions", {**IMAGE, "template": "$inputs.patch"}),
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
    "text_display@v1": ("image", {**IMAGE, "text": "text", "background_opacity": 0.5}),
}
BLOCKS = {**DRAWING_BLOCKS, **OTHER_BLOCKS, **HW_BLOCKS}

# model block -> its parameters
CLASS_NAMES = {"class_names": ["thing"]}
POINTS = {"points": [{"x": 50, "y": 50, "positive": True}]}
VIDEO_TRACKERS = {
    "segment_anything_2_video@v1": {"boxes": "$inputs.predictions"},
    "sam3_video@v1": CLASS_NAMES,
    "sam3_video@v1 visual": {**POINTS, "tracking_mode": "visual"},
}
# The numpy versions of these leave the loading of the image to the models provider.
SAM3_BLOCKS = {
    "sam3@v1": CLASS_NAMES,
    "sam3@v2": CLASS_NAMES,
    "sam3@v3": CLASS_NAMES,
    "sam3_interactive@v1": POINTS,
}
ACTION_RECOGNITION = {"model_id": "some/1", "stride_seconds": 1}
ACTION_RECOGNITION_BLOCKS = {
    "roboflow_action_recognition_model@v1": ACTION_RECOGNITION,
    "roboflow_action_recognition_model@v2": ACTION_RECOGNITION,
}
MODEL_BLOCKS = {**VIDEO_TRACKERS, **SAM3_BLOCKS, **ACTION_RECOGNITION_BLOCKS}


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
@pytest.mark.parametrize(
    "block",
    [
        *VIDEO_TRACKERS,
        *[pytest.param(block, marks=requires_tensor_mode) for block in SAM3_BLOCKS],
    ],
)
def test_segmentation_model_receives_a_gray_image_as_rgb(
    block: str, pixels: np.ndarray, as_tensor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # when
    model = _run_with_fake_model(
        block, pixels, as_tensor=as_tensor, monkeypatch=monkeypatch
    )

    # then - with three equal channels, RGB and BGR are the same
    np.testing.assert_array_equal(model.frames, [BGR, BGR])


@pytest.mark.parametrize("pixels", [GRAY, GRAY[:, :, None]], ids=["HW", "HW1"])
@pytest.mark.parametrize("block", ACTION_RECOGNITION_BLOCKS)
def test_action_recognition_model_receives_a_gray_image_as_rgb(
    block: str, pixels: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    # when
    model = _run_with_fake_model(block, pixels, monkeypatch=monkeypatch)

    # then
    np.testing.assert_array_equal(model.frames, [BGR, BGR])


@requires_tensor_mode
@pytest.mark.parametrize("block", ACTION_RECOGNITION_BLOCKS)
def test_action_recognition_refuses_a_gray_tensor(
    block: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(StepExecutionError, match="expects a CHW RGB frame tensor"):
        _run_with_fake_model(block, GRAY, as_tensor=True, monkeypatch=monkeypatch)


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
        ],
        "steps": [{"type": f"roboflow_core/{block}", "name": "block", **parameters}],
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


class _FakeModel:
    """Stand-in for the model of each block: keeps its input frames, finds nothing."""

    class_names = ["thing"]
    video_sampling = VideoSampling(window_seconds=2, sample_fps=1, min_frames=1)
    supports_confidence = False
    supports_observed_duration = False

    def __init__(self) -> None:
        self.frames: List[np.ndarray] = []
        self._tracks_concepts = False

    def prompt(self, image: Any, text: Any = None, **_: Any) -> Any:
        self._tracks_concepts = text is not None

        return self.track(image)

    def track(self, image: Any, **_: Any) -> Any:
        self._keep([image])
        masks = np.zeros((0, *GRAY.shape), dtype=bool)
        object_ids = np.zeros(0, dtype=np.int64)
        if not self._tracks_concepts:
            return masks, object_ids, {}

        return SimpleNamespace(
            masks=masks,
            object_ids=object_ids,
            scores=np.zeros(0, dtype=np.float32),
            boxes=np.zeros((0, 4), dtype=np.float32),
            prompt_to_object_ids={},
            state_dict={},
        )

    def segment(self, model_id: str, images: List[Any], **kwargs: Any) -> List[Any]:
        self._keep(images)
        if "prompts" in kwargs:
            return [[]]

        return [
            SimpleNamespace(masks=torch.zeros(0, *GRAY.shape), scores=torch.zeros(0))
        ]

    def infer(self, frames: List[Any], **_: Any) -> List[Any]:
        self._keep(frames)

        return []

    def _keep(self, frames: List[Any]) -> None:
        for frame in frames:
            if isinstance(frame, torch.Tensor):
                frame = frame.permute(1, 2, 0).cpu().numpy()
            self.frames.append(frame)


def _run_with_fake_model(
    block: str,
    pixels: np.ndarray,
    *,
    as_tensor: bool = False,
    monkeypatch: pytest.MonkeyPatch,
) -> _FakeModel:
    """Run a workflow with only `block` on two video frames and return its model."""
    step = {
        "type": f"roboflow_core/{block.split()[0]}",
        "name": "block",
        "images": "$inputs.image",
        **MODEL_BLOCKS[block],
    }
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowBatchInput", "name": "predictions"},
        ],
        "steps": [step],
        "outputs": [
            {"type": "JsonField", "name": "result", "selector": "$steps.block.*"}
        ],
    }
    frames = [
        WorkflowImageData.copy_and_replace(
            origin_image_data=_image(pixels, as_tensor=as_tensor),
            video_metadata=VideoMetadata(
                video_identifier="video",
                frame_number=frame_number,
                frame_timestamp=datetime(2026, 1, 1),
                fps=1,
            ),
        )
        for frame_number in range(2)
    ]

    model = _FakeModel()
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda **_: model)
    model_manager = MagicMock()
    model_manager.load_action_recognition_model.return_value = model
    model_manager.run_tensor_native_inference.side_effect = model.segment

    engine = ExecutionEngine.init(
        workflow_definition=definition,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    try:
        engine.run(
            runtime_parameters={"image": frames, "predictions": [_predictions(1)] * 2}
        )
    finally:
        engine.close()

    return model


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
        data={
            "class_name": np.array(["thing"]),
            "detection_id": np.array(["thing-1"]),
        },
    )[:detections_number]
    if not ENABLE_TENSOR_DATA_REPRESENTATION:
        return detections

    native_detections = sv_detections_to_native(detections, prefer_rle=False)
    return native_detections
