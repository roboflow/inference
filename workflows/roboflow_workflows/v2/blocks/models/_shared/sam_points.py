"""Parse SAM prompts before applying the model-specific image bounds."""

import math
from typing import Any, List, Mapping, Optional, Sequence, Tuple

POINT_KEYS = frozenset({"x", "y", "positive"})


def labeled_points(
    points: Optional[Sequence[Any]], *, block: str
) -> List[Tuple[float, float, bool]]:
    """The step's points as ``(x, y, positive)``; empty for ``None`` or ``[]``.

    A point is ``{"x", "y", "positive"}`` (``positive`` optional) or an
    ``[x, y]`` / ``[x, y, positive]`` list. Coordinates are finite numbers;
    ``positive`` is a bool or the integer 1 or 0, and defaults to true.
    """
    if points is None:
        return []

    if not isinstance(points, (list, tuple)):
        raise ValueError(
            f"{block}: points must be a list of points, got {type(points).__name__}"
        )

    parsed = [_labeled_point(point, block=block) for point in points]

    return parsed


def _labeled_point(point: Any, *, block: str) -> Tuple[float, float, bool]:
    if isinstance(point, Mapping):
        if not {"x", "y"} <= set(point) <= POINT_KEYS:
            raise ValueError(
                f"{block}: a point object has the keys x, y and optionally "
                f"positive, got {point!r}"
            )
        x, y, positive = point["x"], point["y"], point.get("positive", True)
    elif isinstance(point, (list, tuple)) and len(point) in (2, 3):
        x, y = point[0], point[1]
        positive = point[2] if len(point) == 3 else True
    else:
        raise ValueError(
            f"{block}: a point is an {{x, y, positive}} object or an [x, y] or "
            f"[x, y, positive] list, got {point!r}"
        )

    for value in (x, y):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{block}: point coordinates are numbers, got {point!r}")
        if not math.isfinite(value):
            raise ValueError(
                f"{block}: point coordinates are finite numbers, got {point!r}"
            )

    # 1 == True in Python, so check the type before the value.
    is_label = isinstance(positive, bool) or (
        type(positive) is int and positive in (0, 1)
    )
    if not is_label:
        raise ValueError(
            f"{block}: a point's positive label is true, false, 1 or 0, got "
            f"{point!r}"
        )

    parsed = (float(x), float(y), bool(positive))

    return parsed
