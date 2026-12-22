"""Per-row metadata helpers shared by geometry, queries and coordinate transforms."""

from typing import Any, Dict, Optional

# V1 host copies become stale after tensor rows change.
HOST_MIRROR_KEYS = ("_host_xyxy", "_host_class_id", "_host_confidence")


def without_host_mirrors(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a copy of one row's metadata without stale host mirrors.

    Args:
        row: Row metadata, or ``None``.

    Returns:
        A new dict; empty for ``None``.
    """
    cleaned = {
        key: value for key, value in (row or {}).items() if key not in HOST_MIRROR_KEYS
    }

    return cleaned
