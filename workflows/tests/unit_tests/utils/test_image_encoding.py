import cv2
import numpy as np
import pytest
from roboflow_workflows.utils.image_encoding import (
    convert_bgr_image_to_gray,
    drop_single_channel_axis,
)


def test_convert_bgr_image_to_gray_matches_opencv() -> None:
    # given
    image = np.random.default_rng(0).integers(0, 256, (12, 17, 3), dtype=np.uint8)

    # when
    result = convert_bgr_image_to_gray(image)

    # then
    assert np.array_equal(result, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


@pytest.mark.parametrize("shape", [(12, 17), (12, 17, 1)])
def test_convert_bgr_image_to_gray_copies_a_gray_image(shape: tuple) -> None:
    # given
    image = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)

    # when
    result = convert_bgr_image_to_gray(image)

    # then
    assert np.array_equal(result, image.reshape(12, 17))
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(
    "shape, expected_shape",
    [((12, 17), (12, 17)), ((12, 17, 1), (12, 17)), ((12, 17, 3), (12, 17, 3))],
)
def test_drop_single_channel_axis_returns_a_view(
    shape: tuple, expected_shape: tuple
) -> None:
    # given
    image = np.zeros(shape, dtype=np.uint8)

    # when
    result = drop_single_channel_axis(image)

    # then
    assert result.shape == expected_shape
    assert np.shares_memory(result, image)
