"""Trace visualization keeps one trajectory history per video.

Trackers number their tracks per video, so two videos handled by one block
instance (a multi-camera job) reuse the same tracker ids. The trajectories of
one video must never be continued with points from another.
"""

from datetime import datetime
from typing import List, Tuple

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.tensor_native import (
    attach_native_detection_metadata,
)
from roboflow_workflows.core_steps.visualizations.trace import v1 as trace_v1
from roboflow_workflows.core_steps.visualizations.trace import (
    v1_tensor as trace_v1_tensor,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)

from inference_models.models.base.object_detection import Detections

SCENE_H, SCENE_W = 240, 320
BOX_HALF_SIZE = 5
TRACKER_ID = 1

# The same tracker id moves along the top of one video and along the bottom of
# the other.
PATHS = {
    "camera_a": [(20, 30), (60, 30), (100, 30), (140, 30)],
    "camera_b": [(300, 200), (260, 200), (220, 200), (180, 200)],
}

BLOCK_MODULES = pytest.mark.parametrize(
    "block_module", [trace_v1, trace_v1_tensor], ids=["numpy", "tensor"]
)


def _frame(video_id: str, frame_number: int) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=video_id),
        numpy_image=np.zeros((SCENE_H, SCENE_W, 3), dtype=np.uint8),
        video_metadata=VideoMetadata(
            video_identifier=video_id,
            frame_number=frame_number,
            frame_timestamp=datetime(2026, 1, 1),
            fps=30,
        ),
    )


def _still_image(parent_id: str) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=parent_id),
        numpy_image=np.zeros((SCENE_H, SCENE_W, 3), dtype=np.uint8),
    )


def _tracked_box(block_module, image: WorkflowImageData, center: Tuple[int, int]):
    x, y = center
    xyxy = [x - BOX_HALF_SIZE, y - BOX_HALF_SIZE, x + BOX_HALF_SIZE, y + BOX_HALF_SIZE]
    if block_module is trace_v1:
        return sv.Detections(
            xyxy=np.array([xyxy], dtype=np.float32),
            class_id=np.array([0]),
            confidence=np.array([0.9], dtype=np.float32),
            tracker_id=np.array([TRACKER_ID]),
        )
    detections = attach_native_detection_metadata(
        detections=Detections(
            xyxy=torch.tensor([xyxy], dtype=torch.float32),
            class_id=torch.tensor([0], dtype=torch.long),
            confidence=torch.tensor([0.9], dtype=torch.float32),
            image_metadata=None,
            bboxes_metadata=None,
        ),
        image=image,
        class_names={0: "person"},
        prediction_type="object-detection",
    )
    detections.bboxes_metadata[0]["tracker_id"] = TRACKER_ID
    return detections


def _draw(block, block_module, image: WorkflowImageData, center: Tuple[int, int]):
    result = block.run(
        image=image,
        predictions=_tracked_box(block_module, image, center),
        copy_image=True,
        color_palette="DEFAULT",
        palette_size=10,
        custom_colors=None,
        color_axis="TRACK",
        position="CENTER",
        trace_length=30,
        thickness=2,
    )
    return result["image"].numpy_image


def _draw_video_alone(block_module, video_id: str) -> List[np.ndarray]:
    block = block_module.TraceVisualizationBlockV1()
    return [
        _draw(block, block_module, _frame(video_id, number), center)
        for number, center in enumerate(PATHS[video_id])
    ]


@BLOCK_MODULES
def test_videos_sharing_a_tracker_id_keep_their_own_traces(block_module) -> None:
    # given
    alone = {video_id: _draw_video_alone(block_module, video_id) for video_id in PATHS}
    block = block_module.TraceVisualizationBlockV1()

    # when: one block instance receives the frames of both videos in turn
    interleaved = {video_id: [] for video_id in PATHS}
    for number in range(len(PATHS["camera_a"])):
        for video_id, path in PATHS.items():
            interleaved[video_id].append(
                _draw(block, block_module, _frame(video_id, number), path[number])
            )

    # then: each video is drawn exactly as if the block had seen only that video
    for video_id in PATHS:
        for number, (expected, actual) in enumerate(
            zip(alone[video_id], interleaved[video_id])
        ):
            assert np.array_equal(expected, actual), (video_id, number)
    # and the trace of a video stays in its own half of the frame
    assert interleaved["camera_a"][-1][SCENE_H // 2 :].sum() == 0
    assert interleaved["camera_b"][-1][: SCENE_H // 2].sum() == 0


@BLOCK_MODULES
def test_trace_of_one_video_grows_across_frames(block_module) -> None:
    # when
    frames = _draw_video_alone(block_module, "camera_a")

    # then: nothing to connect on the first frame, a longer line on each later one
    drawn_pixels = [int((frame.sum(axis=2) > 0).sum()) for frame in frames]
    assert drawn_pixels[0] == 0
    assert drawn_pixels[1] > 0
    assert drawn_pixels[1] < drawn_pixels[2] < drawn_pixels[3]


@BLOCK_MODULES
def test_still_images_of_one_input_share_a_history(block_module) -> None:
    # given: without video metadata the video identifier is the input's name
    block = block_module.TraceVisualizationBlockV1()
    path = PATHS["camera_a"]

    # when
    frames = [
        _draw(block, block_module, _still_image("image"), center) for center in path
    ]

    # then: successive requests still build a trace, as before
    assert (frames[0].sum(axis=2) > 0).sum() == 0
    assert (frames[-1].sum(axis=2) > 0).sum() > 0
