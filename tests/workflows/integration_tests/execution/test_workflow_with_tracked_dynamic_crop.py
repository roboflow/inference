"""Tests for tracked Dynamic Crop video metadata preservation and variable-size AR windows."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from roboflow_workflows.core_steps.models.roboflow.action_recognition.remote import (
    encode_window,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)

from inference_models import ActionRecognitionPrediction, VideoSampling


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


@pytest.mark.parametrize("tracker", ["trackers_bytetrack@v1", "byte_tracker@v3"])
@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_only_v3_builds_a_window_for_each_tracked_object(
    tracker: str, version: str
) -> None:
    model = SimpleNamespace(
        video_sampling=VideoSampling(
            window_seconds=1, sample_fps=4, min_frames=4, max_frames=4
        ),
        supports_observed_duration=False,
        supports_confidence=False,
        infer=Mock(return_value=[ActionRecognitionPrediction(0, 1, "walk")]),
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
                "type": f"roboflow_core/dynamic_crop@{version}",
                "name": "crop",
                "images": "$inputs.image",
                "predictions": "$steps.tracks.tracked_detections",
            },
            {
                "type": f"roboflow_core/roboflow_action_recognition_model@{version}",
                "name": "ar",
                "images": "$steps.crop.crops",
                "model_id": "gaits/1",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"},
            {"type": "JsonField", "name": "actions", "selector": "$steps.ar.*"},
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
            for crop, output in zip(result["crops"], result["actions"], strict=True):
                if version != "v3":
                    assert not crop.has_video_metadata()
                    assert "completed_actions" not in output
                    continue

                assert " | crop: track:" in crop.video_metadata.video_identifier
                assert not output["predictions"].error_status
                if number == 9:
                    # Each track reaches the file end with one successful window.
                    assert [e.class_name for e in output["completed_actions"]] == [
                        "walk"
                    ]
                    assert output["completed_actions"] == output["new_actions"]
    finally:
        engine.close()

    if version != "v3":
        model.infer.assert_not_called()
        return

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
