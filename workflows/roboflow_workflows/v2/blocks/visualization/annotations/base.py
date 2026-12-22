"""What every annotation block's ``run`` shares: a fresh canvas and the result.

Blocks run once per image on the image's device. The canvas is a contiguous
copy of the input queued on the caller's current stream; nothing here waits
for the device or changes streams. The input image is never written.
"""

from typing import Any, Dict

import torch
from roboflow_workflows.v2.data.image import ImageData


def canvas_of(image: ImageData, *, block: str) -> torch.Tensor:
    """Return a contiguous 3-channel copy of an image's pixels to draw on.

    A grayscale image (1 channel, for example from ``convert_grayscale``) is
    expanded to 3 equal channels in the same single copy, so colored
    annotations can be drawn on it. The result image is then RGB.

    Args:
        image: The block's input image.
        block: Block type for the error message.

    Returns:
        New ``(3, H, W)`` uint8 tensor on the image's device.

    Raises:
        ValueError: When the image has neither 1 nor 3 channels.
    """
    if image.channels == 1:
        canvas = image.tensor_image.expand(3, -1, -1).contiguous()

        return canvas

    if image.channels != 3:
        raise ValueError(
            f"{block} draws on 1-channel grayscale or 3-channel RGB images, "
            f"got {image!r}"
        )

    canvas = image.tensor_image.clone(memory_format=torch.contiguous_format)

    return canvas


def annotated(image: ImageData, canvas: torch.Tensor) -> Dict[str, Any]:
    """Return the block result: ``canvas`` as a new image like ``image``."""
    result = {"image": image.with_pixels(canvas)}

    return result
