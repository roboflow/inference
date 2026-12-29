"""Tests for tracked Dynamic Crop video metadata preservation and variable-size AR windows."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.models.roboflow.action_recognition.remote import (
    encode_window,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v1 import (
    ActionRecognitionModelBlockV1,
    _pad_frames_to_uniform_size,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v1 import (
    crop_image as crop_image_numpy,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v1_tensor import (
    crop_image as crop_image_tensor,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)

from inference_models import VideoSampling
from inference_models.models.base.object_detection import Detections


def _make_video_image(
    *,
    pixels: np.ndarray,
    frame_number: int,
    fps: float = 8.0,
    total_frames: int = 9,
    video_identifier: str = "camera",
    materialize_tensor: bool = False,
) -> WorkflowImageData:
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=f"frame-{frame_number}"),
        numpy_image=pixels,
        video_metadata=VideoMetadata(
            video_identifier=video_identifier,
            frame_number=frame_number,
            fps=fps,
            frame_timestamp=datetime(2026, 1, 1),
            comes_from_video_file=True,
            total_frames=total_frames,
        ),
    )
    if materialize_tensor:
        _ = image.tensor_image

    return image


def test_dynamic_crop_numpy_preserves_video_metadata_for_tracked_detections() -> None:
    pixels = np.full((64, 64, 3), 42, dtype=np.uint8)
    image = _make_video_image(pixels=pixels, frame_number=7, fps=24.0, total_frames=100)
    detections = sv.Detections(
        xyxy=np.array([[0, 0, 20, 20], [30, 30, 50, 50]], dtype=np.float64),
        class_id=np.array([0, 0]),
        confidence=np.array([0.9, 0.8], dtype=np.float64),
        tracker_id=np.array([0, 12]),
        data={"detection_id": np.array(["det-a", "det-b"])},
    )

    crops = crop_image_numpy(
        image=image,
        detections=detections,
        mask_opacity=0.0,
        background_color=(0, 0, 0),
    )

    assert len(crops) == 2
    for crop_entry, expected_track in zip(crops, (0, 12), strict=True):
        crop = crop_entry["crops"]
        assert crop.has_video_metadata()
        assert (
            crop.video_metadata.video_identifier
            == f"camera | crop: track:{expected_track}"
        )
        assert crop.video_metadata.frame_number == 7
        assert crop.video_metadata.fps == 24.0
        assert crop.video_metadata.comes_from_video_file is True
        assert crop.video_metadata.total_frames == 100


def test_dynamic_crop_numpy_keeps_default_metadata_when_tracker_id_missing_or_nan() -> (
    None
):
    pixels = np.full((64, 64, 3), 42, dtype=np.uint8)
    image = _make_video_image(pixels=pixels, frame_number=7, fps=24.0, total_frames=100)
    detections = sv.Detections(
        xyxy=np.array([[0, 0, 20, 20], [30, 30, 50, 50]], dtype=np.float64),
        class_id=np.array([0, 0]),
        confidence=np.array([0.9, 0.8], dtype=np.float64),
        tracker_id=np.array([np.nan, None], dtype=object),
        data={"detection_id": np.array(["det-a", "det-b"])},
    )

    crops = crop_image_numpy(
        image=image,
        detections=detections,
        mask_opacity=0.0,
        background_color=(0, 0, 0),
    )

    for crop_entry in crops:
        crop = crop_entry["crops"]
        assert not crop.has_video_metadata()
        assert (crop.video_metadata.frame_number, crop.video_metadata.fps) == (0, 30)


@pytest.mark.parametrize("materialize_tensor", [False, True])
def test_dynamic_crop_tensor_preserves_video_metadata_for_tracked_detections(
    materialize_tensor: bool,
) -> None:
    pixels = np.full((64, 64, 3), 55, dtype=np.uint8)
    image = _make_video_image(
        pixels=pixels,
        frame_number=5,
        fps=15.0,
        total_frames=50,
        materialize_tensor=materialize_tensor,
    )
    detections = Detections(
        xyxy=torch.tensor([[0.0, 0.0, 20.0, 20.0], [20.0, 20.0, 40.0, 40.0]]),
        class_id=torch.tensor([0, 0]),
        confidence=torch.tensor([0.9, 0.8]),
        bboxes_metadata=[
            {"detection_id": "det-0", "tracker_id": 0},
            {"detection_id": "det-1", "tracker_id": None},
        ],
    )

    crops = crop_image_tensor(
        image=image,
        predictions=detections,
        mask_opacity=0.0,
        background_color=(0, 0, 0),
    )

    tracked_crop = crops[0]["crops"]
    untracked_crop = crops[1]["crops"]
    assert tracked_crop.is_tensor_materialised() == materialize_tensor
    assert tracked_crop.has_video_metadata()
    assert tracked_crop.video_metadata.video_identifier == "camera | crop: track:0"
    assert tracked_crop.video_metadata.frame_number == 5
    assert tracked_crop.video_metadata.fps == 15.0
    assert not untracked_crop.has_video_metadata()


def test_pad_frames_to_uniform_size_is_noop_when_sizes_match() -> None:
    frames = [
        np.full((16, 16, 3), 10, dtype=np.uint8),
        np.full((16, 16, 3), 20, dtype=np.uint8),
    ]

    result = _pad_frames_to_uniform_size(frames)

    assert result is frames


def test_pad_frames_to_uniform_size_numpy_center_pads_to_even_max() -> None:
    small = np.full((11, 15, 3), 77, dtype=np.uint8)
    large = np.full((17, 20, 3), 99, dtype=np.uint8)

    result = ActionRecognitionModelBlockV1._prepare_frames_for_model([small, large])

    assert [frame.shape for frame in result] == [(18, 20, 3), (18, 20, 3)]
    assert np.all(result[0][3:14, 2:17] == 77)
    assert np.all(result[0][:3, :] == 0)
    assert np.all(result[1][0:17, 0:20] == 99)
    assert encode_window(result, fps=4.0)


def test_pad_frames_to_uniform_size_tensor_center_pads_to_even_max() -> None:
    small = torch.full((3, 12, 16), 33, dtype=torch.uint8)
    large = torch.full((3, 15, 20), 66, dtype=torch.uint8)

    result = ActionRecognitionModelBlockV1._prepare_frames_for_model([small, large])

    assert [tuple(frame.shape) for frame in result] == [(3, 16, 20), (3, 16, 20)]
    assert torch.all(result[0][:, 2:14, 2:18] == 33)
    assert torch.all(result[0][:, :2, :] == 0)
    assert torch.all(result[1][:, 0:15, 0:20] == 66)
    assert encode_window(result, fps=4.0)


@pytest.mark.parametrize("tracker", ["trackers_bytetrack@v1", "byte_tracker@v3"])
def test_tracked_dynamic_crop_into_action_recognition_v2_isolates_tracks(
    tracker: str,
) -> None:
    model = SimpleNamespace(
        video_sampling=VideoSampling(
            window_seconds=1, sample_fps=4, min_frames=4, max_frames=4
        ),
        supports_observed_duration=False,
        supports_confidence=False,
        infer=Mock(return_value=[]),
    )
    provider = SimpleNamespace(load_action_recognition_model=Mock(return_value=model))
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "boxes",
                "kind": ["object_detection_prediction"],
                "dimensionality": 1,
            },
        ],
        "steps": [
            {
                "type": f"roboflow_core/{tracker}",
                "name": "tracks",
                "image": "$inputs.image",
                "detections": "$inputs.boxes",
                "minimum_consecutive_frames": 1,
            },
            {
                "type": "roboflow_core/dynamic_crop@v2",
                "name": "crop",
                "images": "$inputs.image",
                "predictions": "$steps.tracks.tracked_detections",
            },
            {
                "type": "roboflow_core/roboflow_action_recognition_model@v2",
                "name": "ar",
                "images": "$steps.crop.crops",
                "model_id": "gaits/1",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.ar.predictions",
            },
        ],
    }

    engine = ExecutionEngine.init(
        workflow_definition=definition,
        init_parameters={"workflows_core.model_manager": provider},
    )
    try:
        for number in range(1, 10):
            pixels = np.zeros((32, 96, 3), dtype=np.uint8)
            pixels[:, :, 0] = number
            pixels[:, :48, 2], pixels[:, 48:, 2] = 24, 72
            image = _make_video_image(
                pixels=pixels,
                frame_number=number,
                fps=8.0,
                total_frames=9,
                materialize_tensor=ENABLE_TENSOR_DATA_REPRESENTATION,
            )
            boxes = [
                {
                    "x": x,
                    "y": 16,
                    "width": 15 if number < 5 else 20,
                    "height": 16,
                    "confidence": 0.95,
                    "class_id": 0,
                    "detection_id": f"{number}-{x}",
                    "class": "horse",
                }
                for x in ((24, 72) if number < 5 else (72, 24))
            ]
            detections = {"image": {"width": 96, "height": 32}, "predictions": boxes}
            result = engine.run(
                runtime_parameters={"image": [image], "boxes": [detections]}
            )[0]
            for crop, output in zip(
                result["crops"], result["predictions"], strict=True
            ):
                assert crop.has_video_metadata()
                assert " | crop: track:" in crop.video_metadata.video_identifier
                assert not output.error_status
    finally:
        engine.close()

    assert model.infer.call_count == 2
    clips = [call.kwargs["frames"] for call in model.infer.call_args_list]
    subject_markers = []
    for clip in clips:
        assert len(clip) == 4
        if isinstance(clip[0], np.ndarray):
            assert all(frame.shape == (16, 20, 3) for frame in clip)
            # Center pixel always belongs to the subject (not padding).
            markers = [int(frame[8, 10, 0]) for frame in clip]
        else:
            assert all(tuple(frame.shape) == (3, 16, 20) for frame in clip)
            markers = [int(frame[0, 8, 10]) for frame in clip]
        assert len(set(markers)) == 1
        subject_markers.append(markers[0])
        assert encode_window(clip, fps=4.0)

    assert sorted(subject_markers) == [24, 72]
