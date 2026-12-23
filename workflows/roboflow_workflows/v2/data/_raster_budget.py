"""Bounds for rasters materialized from caller-supplied dimensions."""

from numbers import Integral
from typing import Any

from roboflow_workflows.v2.data.errors import ContractError

MAX_IMAGE_PIXELS = 64 * 1024 * 1024
MAX_MASK_PIXELS = 256 * 1024 * 1024
# Root placement builds coordinate arrays per axis before allocating pixels.
# A thin or empty canvas must not allow an arbitrarily large linear array.
MAX_IMAGE_SIDE = 65536
MAX_MASK_SIDE = MAX_IMAGE_SIDE


def check_image_size(height: int, width: int, *, name: str, count: int = 1) -> None:
    """Bound one output canvas or a set of equally sized image copies.

    Args:
        height: Height in pixels.
        width: Width in pixels.
        name: Operation for diagnostics.
        count: Number of images allocated together.

    Raises:
        ContractError: If a dimension or aggregate allocation exceeds the budget.
    """
    if (
        min(height, width) < 1
        or max(height, width) > MAX_IMAGE_SIDE
        or count * int(height) * int(width) > MAX_IMAGE_PIXELS
    ):
        raise ContractError(
            f"{name} requested {count} image(s) of size {width}x{height}. "
            f"Limits are {MAX_IMAGE_SIDE} per side and {MAX_IMAGE_PIXELS} total pixels."
        )


def check_mask_size(size: Any, *, name: str, rows: int = 1) -> None:
    """Check dimensions and the total size of a dense mask allocation.

    Args:
        size: Canvas dimensions in (height, width) order.
        name: Field name for diagnostics.
        rows: Number of masks that would be materialized together.

    Raises:
        ContractError: If a dimension is invalid or the allocation is too large.
    """
    if not (
        isinstance(size, (tuple, list))
        and len(size) == 2
        and all(
            isinstance(axis, Integral) and not isinstance(axis, bool) and axis >= 0
            for axis in size
        )
    ):
        raise ContractError(f"{name} must be (height, width) integers, got {size!r}")

    height, width = map(int, size)
    pixels = height * width
    if max(height, width) > MAX_MASK_SIDE or pixels > MAX_IMAGE_PIXELS:
        raise ContractError(
            f"{name} exceeds the limit of {MAX_MASK_SIDE} per side or "
            f"{MAX_IMAGE_PIXELS} pixels per mask"
        )

    if rows * pixels > MAX_MASK_PIXELS:
        raise ContractError(
            f"{name} with {rows} rows exceeds the limit of "
            f"{MAX_MASK_PIXELS} pixels per mask stack"
        )
