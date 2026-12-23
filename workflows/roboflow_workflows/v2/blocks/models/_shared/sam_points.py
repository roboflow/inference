"""Parse SAM prompts before applying the model-specific image bounds."""

from typing import Any, List, Optional, Sequence, Tuple

from roboflow_workflows.v2.data.geometry_kinds import parse_labeled_points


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

    parsed = list(parse_labeled_points(points, block=block))

    return parsed
