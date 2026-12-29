from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


class _ResizeScale(float):
    """Keep the numeric loader contract and carry the geometry of this image.

    The rounded output size and nominal ratio cannot identify the source size.
    RequestData keeps the scale with its image, outside the HTTP payload.
    """

    original_size: Tuple[int, int]
    axis_scales: Tuple[float, float]

    def __new__(
        cls,
        ratio: float,
        original_size: Tuple[int, int],
        axis_scales: Tuple[float, float],
    ) -> "_ResizeScale":
        scale = super().__new__(cls, ratio)
        scale.original_size = original_size
        scale.axis_scales = axis_scales
        return scale

    def __getnewargs__(self) -> Tuple[float, Tuple[int, int], Tuple[float, float]]:
        return float(self), self.original_size, self.axis_scales


def resize_opencv_image(
    image: np.ndarray,
    max_height: Optional[int],
    max_width: Optional[int],
) -> Tuple[np.ndarray, Optional[float]]:
    """Resize an OpenCV image.

    Args:
        image: The image to resize.
        max_height: The maximum height of the image.
        max_width: The maximum width of the image.

    Returns:
        The resized image and the scaling factor.
    """
    if max_width is None or max_height is None:
        return image, None
    height, width = image.shape[:2]
    scaling_ratio = determine_scaling_aspect_ratio(
        image_height=height,
        image_width=width,
        max_height=max_height,
        max_width=max_width,
    )
    if scaling_ratio is None:
        return image, None
    resized_image = cv2.resize(
        src=image, dsize=None, fx=scaling_ratio, fy=scaling_ratio
    )
    # With dsize=None OpenCV samples using fx and fy even when a side rounds.
    scale = _ResizeScale(
        ratio=scaling_ratio,
        original_size=(width, height),
        axis_scales=(scaling_ratio, scaling_ratio),
    )
    return resized_image, scale


def resize_pillow_image(
    image: Image.Image,
    max_height: Optional[int],
    max_width: Optional[int],
) -> Tuple[Image.Image, Optional[float]]:
    """Resize a Pillow image while preserving palette colors and alpha.

    Args:
        image (Image.Image): The image to resize.
        max_height (Optional[int]): The maximum height of the image.
        max_width (Optional[int]): The maximum width of the image.

    Returns:
        Tuple[Image.Image, Optional[float]]: The resized image and scaling factor,
            or the original image and None when downsizing is unnecessary.
            Resized PA images use RGBA so resampling operates on colors rather
            than palette indices.
    """
    if max_width is None or max_height is None:
        return image, None
    width, height = image.size
    scaling_ratio = determine_scaling_aspect_ratio(
        image_height=height,
        image_width=width,
        max_height=max_height,
        max_width=max_width,
    )
    if scaling_ratio is None:
        return image, None
    new_width = round(scaling_ratio * width)
    new_height = round(scaling_ratio * height)
    if image.mode == "PA":
        # Expand the palette before resampling; RGBA also preserves alpha handling.
        image = image.convert("RGBA")

    resized_image = image.resize(size=(new_width, new_height))

    # Pillow instead maps the whole image into the explicit integer size.
    scale = _ResizeScale(
        ratio=scaling_ratio,
        original_size=(width, height),
        axis_scales=(new_width / width, new_height / height),
    )
    return resized_image, scale


def determine_scaling_aspect_ratio(
    image_height: int,
    image_width: int,
    max_height: int,
    max_width: int,
) -> Optional[float]:
    """Determine the scaling aspect ratio.

    Args:
        image_height: The height of the image.
        image_width: The width of the image.
        max_height: The maximum height of the image.
        max_width: The maximum width of the image.

    Returns:
        The scaling aspect ratio.
    """
    height_scaling_ratio = max_height / image_height
    width_scaling_ratio = max_width / image_width
    min_scaling_ratio = min(height_scaling_ratio, width_scaling_ratio)
    return min_scaling_ratio if min_scaling_ratio < 1.0 else None
