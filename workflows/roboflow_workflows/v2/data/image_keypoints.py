"""Image feature points in image-local pixel coordinates."""

import math
import struct
from typing import Any, Mapping

import torch
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.kinds import Kind
from roboflow_workflows.v2.data.predictions import TENSOR_KIND

KEYPOINT_COLUMNS = ("x", "y", "size", "angle", "response", "octave", "class_id")


def _validate(payload: Any) -> bool:
    if (
        not isinstance(payload, torch.Tensor)
        or payload.ndim != 2
        or payload.shape[1] != len(KEYPOINT_COLUMNS)
        or payload.dtype != torch.float32
        or payload.layout != torch.strided
    ):
        raise ContractError("image_keypoints requires a float32 tensor of shape (N, 7)")

    return True


def _legacy_row(point: Mapping[str, Any]) -> tuple:
    try:
        xy = point["pt"]
        if not isinstance(xy, (tuple, list)) or len(xy) != 2:
            raise ContractError("Expected image keypoint pt to contain x and y")
        row = (*xy, *(point[key] for key in KEYPOINT_COLUMNS[2:]))
    except (KeyError, TypeError) as error:
        raise ContractError("Incomplete image keypoint dictionary") from error
    if not all(
        type(v) in (float, int) and abs(v) <= torch.finfo(torch.float32).max
        for v in row
    ):
        raise ContractError("Image keypoints must contain finite numeric values")
    if any(int(v) != v or not -(2**31) <= v < 2**31 for v in row[-2:]):
        raise ContractError("Expected signed 32-bit octave and class_id integers")

    if any(struct.unpack("f", struct.pack("f", v))[0] != v for v in row[-2:]):
        raise ContractError("The octave and class_id must fit exactly in float32")

    return row


def _deserialize(value: Any) -> torch.Tensor:
    if isinstance(value, list) and (not value or isinstance(value[0], Mapping)):
        rows = [_legacy_row(point) for point in value]
        result = torch.tensor(rows, dtype=torch.float32).reshape(
            -1, len(KEYPOINT_COLUMNS)
        )
    else:
        result = TENSOR_KIND.to_payload(value)
    _validate(result)

    return result


def _serialize(payload: torch.Tensor) -> dict:
    _validate(payload)
    return TENSOR_KIND.to_serialized(payload)


def image_keypoints_to_v1(payload: torch.Tensor) -> list[dict]:
    """Export image feature points as V1 OpenCV keypoint dictionaries.

    Args:
        payload: An image_keypoints tensor from SIFT or SIFT Comparison.

    Returns:
        One dictionary per row, with a pixel pair in pt.

    Raises:
        ContractError: If a row cannot be represented as a V1 keypoint.
    """
    _validate(payload)
    result = []
    for x, y, size, angle, response, octave, class_id in payload.tolist():
        if not octave.is_integer() or not class_id.is_integer():
            raise ContractError("Expected integer octave and class_id")
        if not all(math.isfinite(v) for v in (x, y, size, angle, response)):
            raise ContractError("Expected finite keypoint values")
        result.append(
            {
                "pt": (x, y),
                "size": size,
                "angle": angle,
                "response": response,
                "octave": int(octave),
                "class_id": int(class_id),
            }
        )

    return result


IMAGE_KEYPOINTS_KIND = Kind(
    name="image_keypoints",
    description="Image-local float32 feature points of shape (N, 7) with x, y, size, angle, response, octave and class_id.",
    validate=_validate,
    deserialize=_deserialize,
    serialize=_serialize,
)
