"""Immutable pixel coordinates for workflow inputs and block outputs."""

import math
from typing import Any, Mapping

from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.kinds import Kind


def _point(value: Any) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ContractError("A point requires two coordinates [x, y]")
    if not all(type(v) in (float, int) for v in value):
        raise ContractError("Point coordinates must be numbers")
    try:
        x, y = float(value[0]), float(value[1])
    except OverflowError as error:
        raise ContractError("Point coordinates must be finite") from error
    if not math.isfinite(x) or not math.isfinite(y):
        raise ContractError("Point coordinates must be finite")

    return x, y


def _zone(value: Any) -> tuple:
    if not isinstance(value, (tuple, list)) or len(value) < 3:
        raise ContractError("A zone requires at least three points of one polygon")

    return tuple(_point(point) for point in value)


def parse_labeled_points(value: Any, *, block: str = "labeled_points") -> tuple:
    """Parse SAM point labels without imposing image-specific bounds.

    Args:
        value: Sequence of coordinate pairs, labeled triples or point objects.
        block: Diagnostic owner.

    Returns:
        Immutable triples of x, y and a foreground flag.

    Raises:
        ContractError: If any coordinate, shape or label is invalid.
    """
    if not isinstance(value, (list, tuple)):
        raise ContractError(
            f"{block}: points must be a list of points, got {type(value).__name__}"
        )

    return tuple(_labeled_point(point, block=block) for point in value)


def _labeled_point(point: Any, *, block: str) -> tuple[float, float, bool]:
    if isinstance(point, Mapping):
        if not {"x", "y"} <= set(point) <= {"x", "y", "positive"}:
            raise ContractError(
                f"{block}: a point object has the keys x, y and optionally positive, got {point!r}"
            )
        coords = point["x"], point["y"]
        positive = point.get("positive", True)
    elif isinstance(point, (list, tuple)) and len(point) in (2, 3):
        coords = point[:2]
        positive = point[2] if len(point) == 3 else True
    else:
        raise ContractError(
            f"{block}: a point is an {{x, y, positive}} object or an [x, y] or [x, y, positive] list, got {point!r}"
        )
    if not all(type(v) in (float, int) for v in coords):
        raise ContractError(f"{block}: point coordinates are numbers, got {point!r}")
    try:
        x, y = _point(coords)
    except ContractError as error:
        raise ContractError(
            f"{block}: point coordinates are finite numbers, got {point!r}"
        ) from error
    if not (isinstance(positive, bool) or type(positive) is int and positive in (0, 1)):
        raise ContractError(
            f"{block}: a point's positive label is true, false, 1 or 0, got {point!r}"
        )

    return x, y, bool(positive)


def _check_point(point: Any) -> bool:
    if not isinstance(point, tuple):
        return False
    _point(point)

    return True


def _check_zone(zone: Any) -> bool:
    return (
        isinstance(zone, tuple)
        and len(zone) >= 3
        and all(_check_point(p) for p in zone)
    )


def _check_labeled_points(points: Any) -> bool:
    return isinstance(points, tuple) and all(
        isinstance(p, tuple)
        and len(p) == 3
        and _check_point(p[:2])
        and isinstance(p[2], bool)
        for p in points
    )


def _serialize_points(points: tuple) -> list:
    return [list(point) for point in points]


POINT_KIND = Kind(
    name="point",
    description="A finite pixel coordinate pair (x, y).",
    validate=_check_point,
    deserialize=_point,
    serialize=list,
)
ZONE_KIND = Kind(
    name="zone",
    description="One polygon of at least three pixel coordinate pairs.",
    validate=_check_zone,
    deserialize=_zone,
    serialize=_serialize_points,
)
LABELED_POINTS_KIND = Kind(
    name="labeled_points",
    description="Pixel coordinate pairs with positive or negative labels.",
    validate=_check_labeled_points,
    deserialize=parse_labeled_points,
    serialize=_serialize_points,
)
GEOMETRY_KINDS = (POINT_KIND, ZONE_KIND, LABELED_POINTS_KIND)
