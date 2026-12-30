"""Host output delivery for source, operator and reaction output groups.

Count calls independently of recording and workflow execution. The caller
owns callback ordering. Reaction callbacks report exceptions after their
lock is released so an execution observer can safely take its own lock.
"""

import inspect
import threading
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Union

from roboflow_workflows.v2.engine.errors import (
    ActiveRunError,
    ContractError,
    WorkflowExecutionError,
)
from roboflow_workflows.v2.engine.execution.outputs import GroupResult
from roboflow_workflows.v2.engine.pipelining.stages import RunAborted

if TYPE_CHECKING:
    from roboflow_workflows.v2.engine.plan import ExecutionObserver


@dataclass(frozen=True)
class OutputHandler:
    """A synchronous host callback with an explicit delivery failure policy.

    Args:
        callback: Called once for each result of the registered output group.
        on_error: "fail" ends the run on a callback exception, like a plain
            callback. "continue" reports the failure and allows later
            deliveries. A failed call may already have had effects.
            No call is retried. Cancellation, workflow failures and invalid
            callback contracts always propagate.
    """

    callback: Callable[[GroupResult], None]
    on_error: Literal["fail", "continue"] = "fail"

    def __post_init__(self) -> None:
        if self.on_error not in ("fail", "continue"):
            raise ContractError("OutputHandler.on_error must be 'fail' or 'continue'")
        if not callable(self.callback):
            raise ContractError("OutputHandler.callback must be callable")


GroupHandler = Union[Callable[[GroupResult], None], OutputHandler]


@dataclass
class DeliveryCounters:
    """Host callback attempts per group. An in-flight attempt has no outcome yet."""

    attempted: int = 0
    succeeded: int = 0
    failed: int = 0


class DeliveryFailure(Exception):
    """Carry a failed call across the reaction callback lock."""

    def __init__(
        self,
        result: GroupResult,
        error: BaseException,
        *,
        recoverable: bool,
        where: Mapping[str, Any],
    ):
        super().__init__("Host callback failed")
        self.run_id = result.run_id
        self.group = result.group
        self.source = result.source
        self.pulse = result.pulse
        self.error = error
        self.recoverable = recoverable
        self.where = where

    def report(self, observer: "ExecutionObserver") -> None:
        """Notify once, propagating fatal callback or observer failures."""
        try:
            hook = getattr(observer, "on_delivery_failed", None)
            if hook is not None:
                hook(
                    run_id=self.run_id,
                    group=self.group,
                    source=self.source,
                    pulse=self.pulse,
                    error=self.error,
                )
        except BaseException as raised:
            raise ActiveRunError(
                f"on_delivery_failed raised {type(raised).__name__}: {raised}",
                stage="observer",
                group=self.group,
                **self.where,
            ) from raised
        if not self.recoverable:
            raise ActiveRunError(
                f"handler raised {type(self.error).__name__}: {self.error}",
                stage="handler",
                group=self.group,
                **self.where,
            ) from self.error


class Deliveries:
    """Run-local totals by group name across graph updates."""

    def __init__(self, names: Iterable[str]):
        self._lock = threading.Lock()
        self._counts = {name: DeliveryCounters() for name in names}

    def register(self, names: Iterable[str]) -> None:
        """Keep earlier totals and initialize counters for newly registered groups."""
        with self._lock:
            for name in names:
                self._counts.setdefault(name, DeliveryCounters())

    def snapshot(self) -> Mapping[str, DeliveryCounters]:
        """Copy the totals without retaining any results or exceptions."""
        with self._lock:
            counts = {name: replace(item) for name, item in self._counts.items()}

        return counts

    def call(
        self, handler: GroupHandler, result: GroupResult, *, where: Mapping[str, Any]
    ) -> None:
        """Count and call one host callback. The caller reports DeliveryFailure."""
        callback = handler.callback if isinstance(handler, OutputHandler) else handler
        with self._lock:
            counters = self._counts[result.group]
            counters.attempted += 1
        try:
            returned = callback(result)
        except BaseException as error:
            with self._lock:
                counters.failed += 1
            if isinstance(error, RunAborted):
                raise
            recoverable = (
                isinstance(handler, OutputHandler)
                and handler.on_error == "continue"
                and isinstance(error, Exception)
                and not isinstance(
                    error, (CancelledError, ContractError, WorkflowExecutionError)
                )
            )
            raise DeliveryFailure(
                result, error, recoverable=recoverable, where=where
            ) from error

        if inspect.isawaitable(returned) or inspect.isasyncgen(returned):
            with self._lock:
                counters.failed += 1
            if inspect.iscoroutine(returned):
                returned.close()
            raise ActiveRunError(
                "handler returned an awaitable; active runs call synchronous "
                "handlers only and never await their results",
                stage="handler",
                group=result.group,
                **where,
            )
        with self._lock:
            counters.succeeded += 1
