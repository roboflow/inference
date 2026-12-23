"""Private processing state. The executor serializes access to a step's partitions.

A binding lasts for one logical call. Persistent objects are decoded on first
use and written via compare-and-set on success. Native objects survive until
discard or close. Neither backend operations nor application callbacks run
under the registry lock.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Optional

from roboflow_workflows.v2.engine.context import get_execution_context
from roboflow_workflows.v2.engine.state.codec import (
    decode_value,
    encode_value,
    processing_storage_key,
    validate_name,
)
from roboflow_workflows.v2.engine.state.errors import (
    StateBackendError,
    StateRestoreError,
    StateScopeError,
    StateValueError,
)
from roboflow_workflows.v2.engine.processing import (
    StateOnError,
    StatePartition,
    StateStorage,
    StorageFailure,
)

if TYPE_CHECKING:
    from roboflow_workflows.v2.engine.context import ExecutionContext
    from roboflow_workflows.v2.engine.plan import PlannedStep
    from roboflow_workflows.v2.engine.state.api import ManagedState

Path = tuple[str, ...]
Index = tuple[int, ...]
Partition = tuple
_EMPTY = object()
_binding: ContextVar[Optional[_Call]] = ContextVar("processing_state", default=None)


def current(
    managed_state: ManagedState,
    *,
    index: Optional[Index],
    source_id: Optional[str],
    max_sources: Optional[int],
) -> Any:
    """Resolve the current logical call without granting access to another service."""
    call = _binding.get()
    if call is None or call.finished or call.owner.service is not managed_state:
        raise StateScopeError(
            "managed_state.current() requires a running stateful step"
        )

    if get_execution_context() is not call.context:
        raise StateScopeError("The current execution context does not own this state")

    return call.borrow(index=index, source_id=source_id, max_sources=max_sources)


def _source(source_id: Optional[str], index: Index) -> Partition:
    if source_id is not None:
        return ("source", validate_name(source_id, what="source id"))
    if index:
        return ("index", index[0])

    return ("default",)


def _close(value: Any) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


@dataclass(slots=True)
class _Slot:
    key: Optional[str]
    local: Any = _EMPTY
    fallback: bool = False
    persisted: bool = False
    source_id: Optional[str] = None


@dataclass(slots=True)
class _Borrow:
    slot: _Slot
    value: Any
    expected: Optional[str]


class ProcessingState:
    """Session or invocation owner of the private state of a workflow graph."""

    def __init__(
        self,
        managed_state: ManagedState,
        *,
        on_storage_failure: StorageFailure = StorageFailure.FAIL,
        prefix: Path = (),
        diagnostic: Optional[Callable[[Path, str, Optional[str]], None]] = None,
    ):
        self.service = managed_state
        self.prefix = tuple(prefix)
        self.policy = StorageFailure(on_storage_failure)
        self.diagnostic = diagnostic
        self._lock = threading.Lock()
        self._slots: dict[Path, dict[Partition, _Slot]] = {}
        self._closed = False

    def storage_key(
        self,
        step_path: Path,
        source_id: Optional[str] = None,
        *,
        index: Optional[Index] = None,
    ) -> str:
        """Return the backend key for diagnostics. Omit both selectors for global."""
        partition = (
            ()
            if source_id is None and index is None
            else _source(source_id, index or ())
        )

        return processing_storage_key(
            self.service.namespace, self.prefix + step_path, partition
        )

    @contextmanager
    def call(self, step: PlannedStep, context: ExecutionContext) -> Iterator[_Call]:
        """Bind one running step lazily and apply its outcome on exit."""
        call = _Call(self, step, context)
        token = _binding.set(call)
        try:
            yield call
        except BaseException:
            call.failed()
            raise
        finally:
            _binding.reset(token)
            call.finish()

    def _slot(
        self,
        path: Path,
        partition: Partition,
        *,
        persistent: bool,
        max_sources: Optional[int],
    ) -> _Slot:
        # Ordered access protects existing slots. Registration across distinct
        # partitions still needs an atomic capacity check and insertion.
        slots = self._slots.get(path)
        if slots is not None and partition in slots:
            return slots[partition]

        with self._lock:
            if self._closed:
                raise StateScopeError("Processing state has closed")
            slots = self._slots.setdefault(path, {})
            if partition in slots:
                return slots[partition]
            if (
                max_sources is not None
                and partition[:1] == ("source",)
                and sum(key[:1] == ("source",) for key in slots) >= max_sources
            ):
                raise OverflowError(f"{path!r}: max_sources={max_sources} is full")
            key = (
                processing_storage_key(
                    self.service.namespace, self.prefix + path, partition
                )
                if persistent
                else None
            )
            slot = slots[partition] = _Slot(
                key, source_id=partition[1] if partition[:1] == ("source",) else None
            )

        return slot

    def _forget(self, path: Path, partition: Partition, slot: _Slot) -> None:
        with self._lock:
            slots = self._slots.get(path)
            if slots and slots.get(partition) is slot:
                del slots[partition]

    def _restart(self, path: Path, slot: _Slot, reason: str) -> None:
        slot.fallback = True
        if self.diagnostic is not None:
            self.diagnostic(path, reason, slot.source_id)

    def discard(self, step_path: Path) -> None:
        """Forget all partitions touched by a step, including persistent records."""
        self.retire((step_path,))

    def retire(self, paths: Iterable[Path]) -> None:
        """Discard the named steps after execution has quiesced."""
        with self._lock:
            retired = [self._slots.pop(path, {}) for path in paths]
        self._release(retired, delete=True)

    def close(self) -> None:
        """Release local objects without erasing any external records."""
        with self._lock:
            self._closed = True
            retired = list(self._slots.values())
            self._slots.clear()
        self._release(retired, delete=False)

    def _release(self, retired, *, delete: bool) -> None:
        error = None
        for slots in retired:
            for slot in slots.values():
                try:
                    if slot.local is not _EMPTY:
                        _close(slot.local)
                    if delete and slot.key is not None and not slot.fallback:
                        self.service.backend.delete(slot.key)
                except Exception as exc:
                    if error is None:
                        error = exc
        if error is not None:
            raise error


class _Call:
    def __init__(
        self, owner: ProcessingState, step: PlannedStep, context: ExecutionContext
    ):
        self.owner = owner
        self.context = context
        self.path = context.step_path
        self.selected = step.selected
        self.requests: dict[Partition, _Borrow] = {}
        self.members: dict[Index, set[Partition]] = {}
        self.failures: set[Partition] = set()
        self.all_failed = False
        self.finished = False

    def failed(self, index: Optional[Index] = None) -> None:
        """Mark touched partitions of a failed member, or the whole call."""
        if index is None:
            self.all_failed = True
        else:
            self.failures.update(self.members.get(tuple(index), ()))
            # One global object may have been used by every member.
            if () in self.requests:
                self.failures.add(())

    def borrow(self, *, index, source_id, max_sources):
        requirements = self.selected.state_requirements
        if requirements is None:
            raise StateScopeError("This implementation has no state requirements")
        if max_sources is not None and (
            type(max_sources) is not int or max_sources < 1
        ):
            raise StateValueError("max_sources must be a positive integer")
        if index is not None:
            index = tuple(index)
            if index not in self.context.indices:
                raise StateScopeError("index is outside this call")
        if requirements.partition is StatePartition.GLOBAL:
            partition = ()
        else:
            if index is None:
                if self.context.batched or len(self.context.indices) != 1:
                    raise StateScopeError("source state requires an index in a batch")
                index = self.context.indices[0]
            if source_id is None:
                sample = self.context.sample_at(index)
                source_id = None if sample is None else sample.source_id
            partition = _source(source_id, index)

        if index is not None and self.context.batched:
            self.members.setdefault(index, set()).add(partition)
        if partition not in self.requests:
            slot = self.owner._slot(
                self.path,
                partition,
                persistent=self.selected.state_storage is StateStorage.PERSISTENT,
                max_sources=max_sources,
            )
            if slot.local is not _EMPTY:
                self.requests[partition] = _Borrow(slot, slot.local, None)
                return slot.local
            try:
                rep = requirements.representation(self.selected.state_storage)
                self.requests[partition] = self._load(slot, rep)
            except BaseException:
                if not slot.fallback and not slot.persisted:
                    self.owner._forget(self.path, partition, slot)
                raise

        return self.requests[partition].value

    def _load(self, slot, rep) -> _Borrow:
        if slot.key is not None and not slot.fallback:
            try:
                raw = self.owner.service.backend.get(slot.key)
            except StateBackendError:
                if self.owner.policy is StorageFailure.FAIL:
                    raise
                self.owner._restart(self.path, slot, "read_failed")
            else:
                if raw is None:
                    if slot.persisted:
                        slot.persisted = False
                        if self.owner.diagnostic is not None:
                            self.owner.diagnostic(
                                self.path, "record_missing", slot.source_id
                            )

                    return _Borrow(slot, rep.factory(), None)
                record = decode_value(raw)
                if (
                    not isinstance(record, dict)
                    or set(record) != {"schema_version", "value"}
                    or type(record["schema_version"]) is not int
                    or record["schema_version"] != rep.schema_version
                ):
                    raise StateRestoreError(
                        "Invalid processing state record or incompatible schema version"
                    )
                value = rep.deserialize(record["value"])
                slot.persisted = True

                return _Borrow(slot, value, raw)

        if slot.local is _EMPTY:
            if slot.fallback:
                rep = self.selected.state_requirements.representation(
                    StateStorage.NATIVE
                )
            slot.local = rep.factory()

        return _Borrow(slot, slot.local, None)

    def finish(self) -> None:
        """Complete the logical call exactly once, including exceptional exits."""
        if self.finished:
            return
        self.finished = True
        if not self.requests or (
            not self.all_failed
            and not self.failures
            and self.selected.state_storage is StateStorage.NATIVE
        ):
            return
        error = None
        for partition, request in self.requests.items():
            try:
                self._finish_one(partition, request)
            except Exception as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def _finish_one(self, partition, request) -> None:
        slot = request.slot
        requirements = self.selected.state_requirements
        failed = self.all_failed or partition in self.failures
        discard = failed and requirements.on_error is StateOnError.DISCARD
        if slot.key is None or slot.fallback:
            if discard:
                slot.local = _EMPTY
                if not slot.fallback:
                    self.owner._forget(self.path, partition, slot)
                _close(request.value)
                self._notify_discard(slot)
            return
        try:
            if failed and not discard:
                return
            encoded = None
            if not discard:
                rep = requirements.representation(self.selected.state_storage)
                encoded = encode_value(
                    {
                        "schema_version": rep.schema_version,
                        "value": rep.serialize(request.value),
                    }
                )
            try:
                applied = self.owner.service.backend.compare_and_set(
                    slot.key, request.expected, encoded
                )
            except StateBackendError:
                if self.owner.policy is StorageFailure.FAIL:
                    raise
                self.owner._restart(self.path, slot, "write_failed")
                return
            if not applied:
                raise StateBackendError("Concurrent processing state update")
            slot.persisted = not discard
            if discard:
                self.owner._forget(self.path, partition, slot)
                self._notify_discard(slot)
        finally:
            _close(request.value)

    def _notify_discard(self, slot) -> None:
        if self.owner.diagnostic is not None:
            self.owner.diagnostic(self.path, "call_failed", slot.source_id)
