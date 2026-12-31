"""Oriented detections on a gray image: the versions that need three channels.

A gray image is `(H, W)`, or `(H, W, 1)` when it comes from Morphological
Transformation v1. The earlier versions of these blocks accept both.
"""

from typing import Any

import cv2
import numpy as np
import pytest

from .oriented_inputs import (
    INSIDE,
    OUTSIDE_IN_BOUNDS,
    TILTED,
    TILTED_FOOTPRINT,
    at,
    block_module,
    count_within,
    make_block,
    noise,
    oriented,
    oriented_payload,
    pixels_of,
    run_block,
    run_workflow,
    upright,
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
    "visualizations.model_comparison.v2": ORIENTED_PAIR,
    "visualizations.rich_label.v2": ORIENTED,
}
# These keep the layout of a gray image.
GRAY_BLOCKS = {
    "visualizations.blur.v2": ORIENTED,
    "visualizations.pixelate.v2": ORIENTED,
}
# Color v2 fills in colour and writes the fill back as gray: the output has the
# layout of the input, as version 1 of the block returns it.
COLOR_V2 = "visualizations.color.v2"
GRAY_LAYOUTS = [
    pytest.param(GRAY, id="HW"),
    pytest.param(GRAY[:, :, None], id="HW1"),
]


def _draw(path: str, pixels: np.ndarray, **parameters: Any) -> np.ndarray:
    inputs = {**COLOUR_BLOCKS, **GRAY_BLOCKS, COLOR_V2: ORIENTED}[path]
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


@pytest.mark.parametrize("pixels", GRAY_LAYOUTS)
def test_color_v2_fills_the_tilted_box_in_gray(pixels: np.ndarray) -> None:
    # when
    result = _draw(COLOR_V2, pixels)

    # then - the gray conversion of the fill of the BGR expansion
    expected = cv2.cvtColor(_draw(COLOR_V2, BGR), cv2.COLOR_BGR2GRAY)
    assert result.shape == pixels.shape
    assert result.dtype == pixels.dtype
    np.testing.assert_array_equal(np.squeeze(result), expected)
    filled = np.squeeze(result) != GRAY
    assert count_within(filled.sum(), TILTED_FOOTPRINT)
    assert at(filled, INSIDE) == [True] * len(INSIDE)
    assert at(filled, OUTSIDE_IN_BOUNDS) == [False] * len(OUTSIDE_IN_BOUNDS)


@pytest.mark.parametrize("copy_image", [True, False])
def test_color_v2_gives_the_same_pixels_with_a_trailing_channel_axis(
    copy_image: bool,
) -> None:
    # given
    block = make_block(block_module(COLOR_V2))
    image = workflow_image(GRAY[:, :, None])

    # when
    result = pixels_of(
        run_block(block, image=image, predictions=oriented(), copy_image=copy_image)
    )

    # then
    expected = _draw(COLOR_V2, GRAY, copy_image=copy_image)
    assert not np.array_equal(expected, GRAY)
    assert result.shape == (*GRAY.shape, 1)
    np.testing.assert_array_equal(result[:, :, 0], expected)
    # Without a copy the block draws into the input image.
    np.testing.assert_array_equal(
        image.numpy_image, GRAY[:, :, None] if copy_image else result
    )


@pytest.mark.parametrize("pixels", GRAY_LAYOUTS)
def test_color_v2_returns_the_layout_that_version_1_returns_for_a_gray_image(
    pixels: np.ndarray,
) -> None:
    # given - version 1, with the predictions it accepts
    previous = run_block(
        make_block(block_module("visualizations.color.v1")),
        image=workflow_image(pixels),
        predictions=upright(),
    )

    # when
    result = _draw(COLOR_V2, pixels)

    # then
    assert result.shape == pixels_of(previous).shape == pixels.shape
    assert result.dtype == pixels_of(previous).dtype


@pytest.mark.parametrize("pixels", GRAY_LAYOUTS)
def test_color_v2_fills_the_tilted_box_on_a_gray_image_in_a_workflow(
    pixels: np.ndarray,
) -> None:
    # when
    result = run_workflow(
        step={
            "type": "roboflow_core/color_visualization@v2",
            "image": "$inputs.image",
            "predictions": "$inputs.predictions",
        },
        predictions_inputs={"predictions": oriented_payload(TILTED)},
        pixels=pixels,
    )

    # then
    np.testing.assert_array_equal(np.squeeze(result), _draw(COLOR_V2, GRAY))
