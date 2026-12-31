from typing import Any

import numpy as np
from pycocotools import mask as mask_utils


def serialize_remote_masks(masks: Any) -> Any:
    """Send RLE even with older SDKs. The server interprets nested lists as polygons."""
    if not isinstance(masks, list):
        return masks
    result = []
    for mask in masks:
        if isinstance(mask, np.ndarray):
            mask = mask_utils.encode(np.asfortranarray(mask > 0, dtype=np.uint8))
            mask["counts"] = mask["counts"].decode("ascii")
        result.append(mask)
    return result
