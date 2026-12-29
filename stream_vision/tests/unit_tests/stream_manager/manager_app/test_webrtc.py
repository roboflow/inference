import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from av import VideoFrame
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from streamvision.stream_manager.manager_app.webrtc import (
    VideoTransformTrack,
    get_frame_from_workflow_output,
)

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
def test_track_streams_workflow_image(image: np.ndarray, expected: np.ndarray) -> None:
    # given
    output = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"), numpy_image=image
    )
    np_frame = get_frame_from_workflow_output(
        workflow_output={"image": output}, frame_output_key="image"
    )

    async def receive() -> VideoFrame:
        track = VideoTransformTrack(
            to_inference_queue=MagicMock(),
            from_inference_queue=SimpleNamespace(
                async_get=AsyncMock(return_value=np_frame)
            ),
            asyncio_loop=asyncio.get_running_loop(),
            fps_probe_frames=1,
        )
        received = await track.recv()

        return received

    # when
    frame = asyncio.run(receive())

    # then
    np.testing.assert_array_equal(frame.to_ndarray(format="bgr24"), expected)
