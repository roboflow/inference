"""The status a failed call's usage rows report when its error carries none."""

import contextvars
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

# Gives the status a failed call's row reports when its error carries none of its
# own; bound by `failure_status_reported_by`.
_FAILURE_STATUS: contextvars.ContextVar[
    Optional[Callable[[BaseException], Optional[int]]]
] = contextvars.ContextVar("failure_status", default=None)


@contextmanager
def failure_status_reported_by(
    status_of: Callable[[BaseException], Optional[int]],
) -> Iterator[None]:
    """Report the status ``status_of`` gives on failed rows recorded inside.

    A route binds the function that tells which server error it answers an
    error with around the calls whose rows should report it, so the platform
    can leave a server error out of billing, as on the legacy server. An error
    with a status of its own keeps it, and an image that cannot be loaded keeps
    none.

    Args:
        status_of: Status to report for an error, or None to report none.

    Yields:
        Nothing.
    """
    token = _FAILURE_STATUS.set(status_of)
    try:
        yield
    finally:
        _FAILURE_STATUS.reset(token)


def reported_failure_status(error: BaseException) -> Optional[int]:
    """Status the bound route function gives ``error``.

    Args:
        error: What the call raised.

    Returns:
        The status, or None when no route binds a function or it gives none.
    """
    status_of = _FAILURE_STATUS.get()
    if status_of is None:
        return None

    return status_of(error)
