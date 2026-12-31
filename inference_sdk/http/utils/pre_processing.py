from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from inference_sdk.http.entities import ResizeScale


def resize_opencv_image(
    image: np.ndarray,
    max_height: Optional[int],
    max_width: Optional[int],
) -> Tuple[np.ndarray, Optional[ResizeScale]]:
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
    # OpenCV reads native byte order. Keep 16-bit precision during interpolation.
    if image.dtype.type is np.uint16 and not image.dtype.isnative:
        image = image.astype(np.uint16)
    resized_image = cv2.resize(
        src=image, dsize=None, fx=scaling_ratio, fy=scaling_ratio
    )
    # With dsize=None OpenCV samples by fx and fy, even when a side rounds.
    # Unlike resize_pillow_image, the rounded extent does not set the scale.
    scale = ResizeScale(
        ratio=scaling_ratio,
        original_size=(width, height),
        axis_scales=(scaling_ratio, scaling_ratio),
    )
    return resized_image, scale


def resize_pillow_image(
    image: Image.Image,
    max_height: Optional[int],
    max_width: Optional[int],
) -> Tuple[Image.Image, Optional[ResizeScale]]:
    """Resize a Pillow image while preserving palette colors and alpha.

    Args:
        image (Image.Image): The image to resize.
        max_height (Optional[int]): The maximum height of the image.
        max_width (Optional[int]): The maximum width of the image.

    Returns:
        Tuple[Image.Image, Optional[ResizeScale]]: The resized image and scaling factor,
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

    # Pillow maps the whole source into the explicit integer size, so rounding
    # can change either axis scale. Compare resize_opencv_image, which uses fx/fy.
    scale = ResizeScale(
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
