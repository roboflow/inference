"""Oriented detections on a gray image: the versions that need three channels.

A gray image is `(H, W)`, or `(H, W, 1)` when it comes from Morphological
Transformation v1. The earlier versions of these blocks accept both.
"""

from typing import Any

import numpy as np
import pytest

from .oriented_inputs import (
    block_module,
    make_block,
    noise,
    oriented,
    pixels_of,
    run_block,
    workflow_image,
)

pytestmark = pytest.mark.usefixtures("bundled_fonts")

GRAY = noise()[:, :, 0].copy()
BGR = np.stack([GRAY] * 3, axis=2)
ORIENTED = {"predictions": oriented}
ORIENTED_PAIR = {"predictions_a": oriented, "predictions_b": oriented}
# These draw in colour: a gray image becomes a BGR one.
COLOUR_BLOCKS = {
    "visualizations.background_color.v2": ORIENTED,
    "visualizations.bounding_box.v2": ORIENTED,
    "visualizations.color.v2": ORIENTED,
    "visualizations.corner.v2": ORIENTED,
    "visualizations.label.v3": ORIENTED,
    "visualizations.model_comparison.v2": ORIENTED_PAIR,
    "visualizations.rich_label.v2": ORIENTED,
}
# These keep the layout of a gray image.
GRAY_BLOCKS = {
    "visualizations.blur.v2": ORIENTED,
    "visualizations.pixelate.v2": ORIENTED,
}


def _draw(path: str, pixels: np.ndarray, **parameters: Any) -> np.ndarray:
    inputs = {**COLOUR_BLOCKS, **GRAY_BLOCKS}[path]
    result = run_block(
        make_block(block_module(path)),
        image=workflow_image(pixels),
        **{name: build() for name, build in inputs.items()},
        **parameters,
    )
    return pixels_of(result)


@pytest.mark.parametrize("pixels", [GRAY, GRAY[:, :, None]], ids=["HW", "HW1"])
@pytest.mark.parametrize("path", COLOUR_BLOCKS)
def test_gray_image_gives_the_result_of_its_bgr_expansion(
    path: str, pixels: np.ndarray
) -> None:
    # when
    result = _draw(path, pixels)

    # then
    expected = _draw(path, BGR)
    assert not np.array_equal(expected, BGR)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("pixels", [GRAY, GRAY[:, :, None]], ids=["HW", "HW1"])
@pytest.mark.parametrize("path", GRAY_BLOCKS)
def test_gray_image_is_drawn_on_as_one_channel(path: str, pixels: np.ndarray) -> None:
    # when
    result = _draw(path, pixels)

    # then
    expected = _draw(path, BGR)[:, :, 0]
    assert not np.array_equal(expected, GRAY)
    np.testing.assert_array_equal(np.squeeze(result), expected)
