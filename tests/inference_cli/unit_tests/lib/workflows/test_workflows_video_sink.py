from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import supervision as sv

from inference_cli.lib.workflows.video_adapter import WorkflowsVideoSink
from inference_sdk.http.utils.encoding import numpy_array_to_base64_jpeg


@pytest.mark.parametrize(
    "image_sizes, expected_size",
    [
        pytest.param([(64, 48)] * 3, (64, 48), id="same-as-source"),
        pytest.param([(32, 24)] * 3, (32, 24), id="cropped"),
        pytest.param([(128, 48)] * 3, (128, 48), id="stitched"),
        pytest.param([(32, 24), (64, 48), (16, 40)], (32, 24), id="changing"),
    ],
)
def test_workflows_video_sink_saves_every_image_in_size_of_the_first_one(
    tmp_path: Path,
    image_sizes: List[Tuple[int, int]],
    expected_size: Tuple[int, int],
) -> None:
    # given
    sink = WorkflowsVideoSink(
        source_video_info=sv.VideoInfo(width=64, height=48, fps=20),
        output_directory=str(tmp_path),
    )

    # when
    for width, height in image_sizes:
        image = np.full((height, width, 3), 127, dtype=np.uint8)
        serialised_image = {
            "type": "base64",
            "value": numpy_array_to_base64_jpeg(image=image),
        }
        sink.on_prediction(predictions={"image": serialised_image}, video_frames=None)
    video_path = sink.release()["image"]

    # then
    frames = list(sv.get_video_frames_generator(source_path=video_path))
    assert [(frame.shape[1], frame.shape[0]) for frame in frames] == [expected_size] * 3
    assert sv.VideoInfo.from_video_path(video_path=video_path).fps == 20
