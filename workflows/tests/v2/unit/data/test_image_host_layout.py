"""OpenCV image boundaries retain exact pixels without sharing mutable storage."""

import numpy as np
import pytest
import torch
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND


@pytest.mark.parametrize("shape", [(3, 5), (3, 5, 3), (1, 1, 3)])
@pytest.mark.parametrize("reverse", [False, True])
def test_bgr_and_rgb_have_the_same_owned_tensor_and_png_roundtrip(shape, reverse):
    bgr = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    if reverse:
        bgr = bgr[:, ::-1]
    expected = bgr.copy()
    rgb = bgr[..., ::-1].copy() if bgr.ndim == 3 else bgr.copy()
    image = ImageData.from_numpy_bgr(bgr, image_id="test")
    reference = ImageData.from_numpy_rgb(rgb)
    bgr.fill(0)
    rgb.fill(0)

    assert image.tensor_image.is_contiguous()
    assert torch.equal(image.tensor_image, reference.tensor_image)
    output = image.to_numpy_bgr()
    np.testing.assert_array_equal(output, expected)
    output.fill(0)
    restored = IMAGE_KIND.to_payload(IMAGE_KIND.to_serialized(image))
    assert restored.image_id == "test"
    np.testing.assert_array_equal(restored.to_numpy_bgr(), expected)


def test_strided_color_tensor_is_merged_in_bgr_order():
    pixels = torch.arange(90, dtype=torch.uint8).reshape(3, 5, 6)[:, :, ::2]
    image = ImageData.from_tensor(pixels)
    expected = pixels.permute(1, 2, 0).numpy()[:, :, ::-1]

    np.testing.assert_array_equal(image.to_numpy_bgr(), expected)


def test_bare_color_array_warns_about_the_rgb_bgr_migration():
    with pytest.warns(UserWarning, match="from_numpy_bgr"):
        IMAGE_KIND.to_payload(np.zeros((2, 3, 3), dtype=np.uint8))
