"""Pixel-level regression tests for video sink mosaics."""

import numpy as np
import pytest
from streamvision.stream.support.images import create_tiles, letterbox_image


@pytest.mark.parametrize("margin", [0, 3])
def test_tiles_preserve_padding_and_margins_in_partial_grid(margin):
    images = [
        np.full((3, 7, 3), 17, dtype=np.uint8),
        np.full((6, 3, 3), 39, dtype=np.uint8),
        np.full((3, 7, 3), 8, dtype=np.uint8)[:, ::-1],
    ]
    padding = (5, 8, 12)
    border = (0, 255, 32)
    result = create_tiles(
        images,
        grid_size=(3, 2),
        single_tile_size=(7, 3),
        tile_padding_color=padding,
        tile_margin=margin,
        tile_margin_color=border,
    )

    expected = np.empty((9 + 2 * margin, 14 + margin, 3), dtype=np.uint8)
    expected[:] = border
    for index in range(6):
        row, col = divmod(index, 2)
        y = row * (3 + margin)
        x = col * (7 + margin)
        expected[y : y + 3, x : x + 7] = (
            letterbox_image(images[index], desired_size=(7, 3), color=padding)
            if index < len(images)
            else padding
        )

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_tiles_preserve_letterbox_rounding_for_equal_sizes():
    frame = np.full((7, 29, 3), 17, dtype=np.uint8)
    tile = letterbox_image(frame, desired_size=(29, 7))
    result = create_tiles([frame, frame], tile_margin=0)

    np.testing.assert_array_equal(result, np.concatenate([tile, tile], axis=1))
    assert not np.shares_memory(frame, result)


def test_equal_size_tiles_are_independent_of_the_inputs():
    frame = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    original = frame.copy()
    result = create_tiles([frame, frame[:, ::-1]], tile_margin=0)

    np.testing.assert_array_equal(
        result, np.concatenate([original, original[:, ::-1]], axis=1)
    )
    np.testing.assert_array_equal(frame, original)
    assert not np.shares_memory(frame, result)


def test_single_tile_preserves_grayscale_shape():
    frame = np.arange(35, dtype=np.uint8).reshape(5, 7)
    result = create_tiles([frame])

    np.testing.assert_array_equal(result, frame)
    assert not np.shares_memory(frame, result)


def test_grid_rejects_overflow():
    frame = np.zeros((5, 7, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="cannot fit"):
        create_tiles([frame, frame], grid_size=(1, 1))
