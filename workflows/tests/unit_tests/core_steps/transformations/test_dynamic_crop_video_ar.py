"""Window preparation for Action Recognition Model versions."""

import numpy as np
import pytest
import torch
from roboflow_workflows.core_steps.models.roboflow.action_recognition.remote import (
    encode_window,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v1 import (
    ActionRecognitionModelBlockV1,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v2 import (
    ActionRecognitionModelBlockV2,
)
from roboflow_workflows.core_steps.models.roboflow.action_recognition.v3 import (
    ActionRecognitionModelBlockV3,
)


@pytest.mark.parametrize(
    "block", [ActionRecognitionModelBlockV1, ActionRecognitionModelBlockV2]
)
@pytest.mark.parametrize("tensor", [False, True])
def test_legacy_blocks_leave_variable_sizes_unchanged(block, tensor):
    frames = [np.full((12, width, 3), 77, dtype=np.uint8) for width in (15, 20)]
    if tensor:
        frames = [torch.from_numpy(frame).permute(2, 0, 1) for frame in frames]

    result = block._prepare_frames_for_model(frames)

    assert result is frames
    assert [frame.shape[-1 if tensor else 1] for frame in result] == [15, 20]


def test_pad_frames_to_uniform_size_is_noop_when_sizes_match() -> None:
    frames = [
        np.full((16, 16, 3), 10, dtype=np.uint8),
        np.full((16, 16, 3), 20, dtype=np.uint8),
    ]

    result = ActionRecognitionModelBlockV3._prepare_frames_for_model(frames)

    assert result is frames


def test_pad_frames_to_uniform_size_numpy_center_pads_to_even_max() -> None:
    small = np.full((11, 15, 3), 77, dtype=np.uint8)
    large = np.full((17, 20, 3), 99, dtype=np.uint8)

    result = ActionRecognitionModelBlockV3._prepare_frames_for_model([small, large])

    assert [frame.shape for frame in result] == [(18, 20, 3), (18, 20, 3)]
    assert np.all(result[0][3:14, 2:17] == 77)
    assert np.all(result[0][:3, :] == 0)
    assert np.all(result[1][0:17, 0:20] == 99)
    assert encode_window(result, fps=4.0)


def test_pad_frames_to_uniform_size_tensor_center_pads_to_even_max() -> None:
    small = torch.full((3, 12, 16), 33, dtype=torch.uint8)
    large = torch.full((3, 15, 20), 66, dtype=torch.uint8)

    result = ActionRecognitionModelBlockV3._prepare_frames_for_model([small, large])

    assert [tuple(frame.shape) for frame in result] == [(3, 16, 20), (3, 16, 20)]
    assert torch.all(result[0][:, 2:14, 2:18] == 33)
    assert torch.all(result[0][:, :2, :] == 0)
    assert torch.all(result[1][:, 0:15, 0:20] == 66)
    assert encode_window(result, fps=4.0)


def test_mixed_window_normalizes_before_padding_without_changing_buffered_frames():
    first = torch.full((3, 10, 8), 42, dtype=torch.uint8)
    second = np.full((16, 20, 3), 255, dtype=np.uint8)

    result = ActionRecognitionModelBlockV3._prepare_frames_for_model([first, second])

    assert all(isinstance(frame, np.ndarray) for frame in result)
    assert np.all(result[0][3:13, 6:14] == 42)
    assert np.count_nonzero(result[0]) == first.numel()
    assert result[1] is second
    assert first.shape == (3, 10, 8)
