"""Validate ready values without copying payloads or waiting for deferred work."""

import inspect
from collections.abc import Mapping
from concurrent.futures import Future
from typing import Any

from roboflow_workflows.v2.data.batch import Batch


class PayloadDepthError(ValueError):
    """A container exceeds the supported nesting depth at a ready boundary."""


class ResultWrapper:
    """Expose the payload of an engine result separately from its indices."""

    def result_payload(self) -> Any:
        """Return the value or tuple of values carried by this wrapper."""
        raise NotImplementedError


def require_ready(value: Any) -> None:
    """Reject deferred work anywhere in supported payload containers.

    Args:
        value: A workflow input, event payload or execution result.

    Raises:
        TypeError: A future or awaitable was supplied, even if complete.
        PayloadDepthError: More than 100 nested containers were supplied.
    """
    seen = {}
    invalid = None

    def visit(item: Any, depth: int) -> None:
        nonlocal invalid
        if item is None or type(item) in (str, bytes, int, float, bool):
            return
        if isinstance(item, Future) or inspect.isawaitable(item):
            invalid = type(item).__name__
            if (
                inspect.iscoroutine(item)
                and inspect.getcoroutinestate(item) == inspect.CORO_CREATED
            ):
                item.close()
            return
        if id(item) in seen:
            return
        if isinstance(item, Batch):
            children = item.content
        elif isinstance(item, Mapping):
            children = (child for pair in item.items() for child in pair)
        elif isinstance(item, (list, tuple, set, frozenset)):
            children = item
        elif isinstance(item, ResultWrapper):
            children = (item.result_payload(),)
        else:
            return
        if depth >= 100:
            raise PayloadDepthError("payload nesting depth exceeds 100 containers")
        seen[id(item)] = item
        for child in children:
            visit(child, depth + 1)

    try:
        visit(value, 0)
    finally:
        seen.clear()
        value = None
    if invalid is not None:
        raise TypeError(
            f"values must be ready, got {invalid}. Futures and awaitables are unsupported"
        )
