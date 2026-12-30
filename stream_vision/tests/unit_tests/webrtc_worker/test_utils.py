from types import SimpleNamespace

import numpy as np
import pytest
from av import VideoFrame
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from streamvision.webrtc_worker.utils import process_frame

COLOR = np.random.default_rng(0).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
GRAY = COLOR[:, :, 0]


@pytest.mark.parametrize(
    "image, expected",
    [
        (COLOR, COLOR),
        (GRAY, np.dstack([GRAY] * 3)),
        (GRAY[:, :, np.newaxis], np.dstack([GRAY] * 3)),
    ],
    ids=["color", "grayscale", "single_channel"],
)
def test_process_frame_renders_workflow_image(
    image: np.ndarray, expected: np.ndarray
) -> None:
    # given
    output = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"), numpy_image=image
    )
    pipeline = SimpleNamespace(_on_video_frame=lambda frames: [{"image": output}])

    # when
    _, frame, errors = process_frame(
        frame=VideoFrame.from_ndarray(np.zeros_like(COLOR), format="bgr24"),
        frame_id=1,
        declared_fps=30.0,
        measured_fps=30.0,
        comes_from_video_file=False,
        inference_pipeline=pipeline,
        stream_output="image",
    )

    # then
    assert errors == []
    np.testing.assert_array_equal(frame.to_ndarray(format="bgr24"), expected)
