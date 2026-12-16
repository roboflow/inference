"""Image tiling and letterboxing used by the visualisation sinks.

Adapted from `inference.core.utils.drawing.create_tiles` and the
`np.ndarray` path of `letterbox_image` / `resize_image_keeping_aspect_ratio`
from `inference.core.utils.preprocess`. The sinks materialise tensor frames to
CPU pixels before drawing, so only arrays reach these helpers; any other image
type is rejected with the same error the legacy helpers raise when
`USE_PYTORCH_FOR_PREPROCESSING` is off. Their tensor path stays in
`inference.core.utils.preprocess`.
"""

import math
from functools import partial
from typing import Callable, List, Literal, Optional, Tuple

import cv2
import numpy as np

MAX_COLUMNS_FOR_SINGLE_ROW_GRID = 3


def create_tiles(
    images: List[np.ndarray],
    grid_size: Optional[Tuple[Optional[int], Optional[int]]] = None,
    single_tile_size: Optional[Tuple[int, int]] = None,
    tile_scaling: Literal["min", "max", "avg"] = "avg",
    tile_padding_color: Tuple[int, int, int] = (0, 0, 0),
    tile_margin: int = 15,
    tile_margin_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Arrange video frames in a row-major grid with letterboxed tiles.

    Args:
        images: Frames in display order.
        grid_size: Optional row and column counts, inferred when omitted.
        single_tile_size: Target width and height of each tile.
        tile_scaling: How to infer tile dimensions from the frames.
        tile_padding_color: BGR color for letterboxing and unused tiles.
        tile_margin: Pixel gap between adjacent tiles.
        tile_margin_color: BGR color of the gaps.

    Returns:
        A new uint8 image containing the grid.

    Raises:
        ValueError: If the images are empty or the grid or margin is invalid.
    """
    if len(images) == 0:
        raise ValueError("Could not create image tiles from empty list of images.")

    if single_tile_size is None:
        single_tile_size = _aggregate_images_shape(images=images, mode=tile_scaling)

    rows, columns = _establish_grid_size(images=images, grid_size=grid_size)
    if rows < 1 or columns < 1 or len(images) > rows * columns:
        raise ValueError(
            f"Grid of size: {(rows, columns)} cannot fit {len(images)} images."
        )

    if tile_margin < 0:
        raise ValueError("Tile margin must be non-negative.")

    width, height = single_tile_size
    if rows == columns == 1:
        tile = letterbox_image(
            images[0], desired_size=single_tile_size, color=tile_padding_color
        )
        result = tile.astype(np.uint8)
        return result

    # Write each region once, avoiding float64 padding and full-row temporaries.
    # Match the height truncation in resize_image_keeping_aspect_ratio even
    # when a floating-point round trip would lose one row.
    exact_fit = int(width / (width / height)) == height
    row_stride = height + tile_margin
    col_stride = width + tile_margin
    grid = np.empty(
        (rows * row_stride - tile_margin, columns * col_stride - tile_margin, 3),
        dtype=np.uint8,
    )
    for row in range(rows):
        y = row * row_stride
        if row:
            grid[y - tile_margin : y] = tile_margin_color

        for col in range(columns):
            x = col * col_stride
            if col:
                grid[y : y + height, x - tile_margin : x] = tile_margin_color

            index = row * columns + col
            cell = grid[y : y + height, x : x + width]
            if index >= len(images):
                cell[:] = tile_padding_color
                continue

            image = images[index]
            if (
                exact_fit
                and isinstance(image, np.ndarray)
                and image.shape == cell.shape
            ):
                cell[:] = image
            else:
                cell[:] = letterbox_image(
                    image, desired_size=single_tile_size, color=tile_padding_color
                )

    return grid


def _calculate_aggregated_images_shape(
    images: List[np.ndarray], aggregator: Callable[[List[int]], float]
) -> Tuple[int, int]:
    height = round(aggregator([i.shape[0] for i in images]))
    width = round(aggregator([i.shape[1] for i in images]))
    return width, height


SHAPE_AGGREGATION_FUN = {
    "min": partial(_calculate_aggregated_images_shape, aggregator=np.min),
    "max": partial(_calculate_aggregated_images_shape, aggregator=np.max),
    "avg": partial(_calculate_aggregated_images_shape, aggregator=np.average),
}


def _aggregate_images_shape(
    images: List[np.ndarray], mode: Literal["min", "max", "avg"]
) -> Tuple[int, int]:
    if mode not in SHAPE_AGGREGATION_FUN:
        raise ValueError(
            f"Could not aggregate images shape - provided unknown mode: {mode}. "
            f"Supported modes: {list(SHAPE_AGGREGATION_FUN.keys())}."
        )
    return SHAPE_AGGREGATION_FUN[mode](images)


def _establish_grid_size(
    images: List[np.ndarray], grid_size: Optional[Tuple[Optional[int], Optional[int]]]
) -> Tuple[int, int]:
    if grid_size is None or all(e is None for e in grid_size):
        return _negotiate_grid_size(images=images)
    if grid_size[0] is None:
        return math.ceil(len(images) / grid_size[1]), grid_size[1]
    if grid_size[1] is None:
        return grid_size[0], math.ceil(len(images) / grid_size[0])
    return grid_size


def _negotiate_grid_size(images: List[np.ndarray]) -> Tuple[int, int]:
    if len(images) <= MAX_COLUMNS_FOR_SINGLE_ROW_GRID:
        return 1, len(images)
    nearest_sqrt = math.ceil(np.sqrt(len(images)))
    proposed_columns = nearest_sqrt
    proposed_rows = nearest_sqrt
    while proposed_columns * (proposed_rows - 1) >= len(images):
        proposed_rows -= 1
    return proposed_rows, proposed_columns


def letterbox_image(
    image: np.ndarray,
    desired_size: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    Resize and pad image to fit the desired size, preserving its aspect ratio.

    Parameters:
    - image: numpy array representing the image.
    - desired_size: tuple (width, height) representing the target dimensions.
    - color: tuple (B, G, R) representing the color to pad with.

    Returns:
    - letterboxed image.
    """
    resized_img = resize_image_keeping_aspect_ratio(
        image=image,
        desired_size=desired_size,
    )
    new_height, new_width = resized_img.shape[:2]
    top_padding = (desired_size[1] - new_height) // 2
    bottom_padding = desired_size[1] - new_height - top_padding
    left_padding = (desired_size[0] - new_width) // 2
    right_padding = desired_size[0] - new_width - left_padding
    return cv2.copyMakeBorder(
        resized_img,
        top_padding,
        bottom_padding,
        left_padding,
        right_padding,
        cv2.BORDER_CONSTANT,
        value=color,
    )


def resize_image_keeping_aspect_ratio(
    image: np.ndarray,
    desired_size: Tuple[int, int],
) -> np.ndarray:
    """
    Resize reserving its aspect ratio.

    Parameters:
    - image: numpy array representing the image.
    - desired_size: tuple (width, height) representing the target dimensions.
    """
    if not isinstance(image, np.ndarray):
        raise ValueError(
            f"Received an image of unknown type, {type(image)}; "
            "This is most likely a bug. Contact Roboflow team through github issues "
            "(https://github.com/roboflow/inference/issues) providing full context of the problem"
        )
    img_ratio = image.shape[1] / image.shape[0]
    desired_ratio = desired_size[0] / desired_size[1]

    # Determine the new dimensions
    if img_ratio >= desired_ratio:
        # Resize by width
        new_width = desired_size[0]
        new_height = int(desired_size[0] / img_ratio)
    else:
        # Resize by height
        new_height = desired_size[1]
        new_width = int(desired_size[1] * img_ratio)

    # Resize the image to new dimensions
    return cv2.resize(image, (new_width, new_height))
