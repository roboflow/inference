"""Private and portable state across logical calls and invocation lifetimes."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from types import SimpleNamespace

import pytest
from roboflow_workflows.v2.data.batch import SampleContext
from roboflow_workflows.v2.engine.context import ExecutionContext, use_execution_context
from roboflow_workflows.v2.engine.state.api import ManagedState
from roboflow_workflows.v2.engine.state.codec import decode_value, machine_storage_key
from roboflow_workflows.v2.engine.state.errors import (
    StateBackendError,
    StateRestoreError,
    StateScopeError,
    StateValueError,
)
from roboflow_workflows.v2.engine.state.local import ProcessingState
from roboflow_workflows.v2.engine.state.memory import InMemoryStateBackend
from roboflow_workflows.v2.engine.processing import (
    NativeState,
    SerializableState,
    StateOnError,
    StatePartition,
    StateRequirements,
    StorageFailure,
)


@contextmanager
def _call(owner, step, context):
    with use_execution_context(context), owner.call(step, context) as call:
        yield call


def _step(rep, *, partition=StatePartition.SOURCE, policy=StateOnError.DISCARD):
    req = StateRequirements(partition, (rep,), on_error=policy)
    return SimpleNamespace(
        selected=SimpleNamespace(state_requirements=req, state_storage=rep.storage)
    )


def _context(*indices, path=("count",), source=None):
    return ExecutionContext(
        path,
        "custom/count",
        "session",
        run_id="run",
        indices=indices or ((),),
        batched=len(indices) > 1,
        call_scope=(
            SimpleNamespace(sample_at=lambda index: SampleContext(source))
            if source
            else None
        ),
    )


def _representation(version=1):
    return SerializableState(list, list, list, schema_version=version)


def test_portable_invocations_isolate_cached_scopes_views_and_machine_seeds():
    base = ManagedState()
    view = base.with_defaults(global_={"x": 4}, source={"y": 2})
    cached = view.global_
    camera = view.for_source("a")
    key = machine_storage_key(base.namespace, None, "door")
    assert cached.incr("x") == 5
    assert camera.incr("y") == 3
    view.initialize_machine_once(key, "outside")
    original = base.backend
    with view.invocation():
        assert base.backend is view.backend and base.backend is not original
        assert base.global_.incr("x") == 5
        assert cached.get("x") == 5
        assert camera.incr("y") == 3
        assert camera.delete("y")
        assert camera.get("y") is None
        base.initialize_machine_once(key, "inside")
        assert decode_value(view.backend.get(key))["state"] == "inside"
        with base.invocation():
            assert cached.get("x") == 4 and camera.get("y") == 2
            assert view.backend.get(key) is None
        assert camera.get("y") is None
        assert cached.incr("x") == 6
    assert base.backend is original
    assert cached.get("x") == 5 and camera.get("y") == 3
    assert decode_value(base.backend.get(key))["state"] == "outside"


def test_overlapping_invocations_do_not_see_each_others_mutations():
    state = ManagedState()
    cached = state.global_
    ready = threading.Barrier(2)

    def run(value):
        with state.invocation():
            assert cached.set("x", value, only_if_absent=True)
            ready.wait(timeout=5)
            return cached.get("x")

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, [1, 2])) == [1, 2]
    assert cached.get("x") is None


def test_private_state_is_lazy_contextual_partitioned_and_bounded():
    state = ManagedState()
    owner = ProcessingState(state)
    step = _step(NativeState(list))
    with pytest.raises(StateScopeError):
        state.current()
    with _call(owner, step, _context((0,), (1,), source="camera")):
        saved = copy_context()
        with use_execution_context(_context(path=("nested",))):
            with pytest.raises(StateScopeError, match="does not own"):
                state.current(index=(0,))
        with pytest.raises(StateScopeError):
            state.current()
        with pytest.raises(StateScopeError):
            ManagedState().current(index=(0,))
        state.current(index=(0,)).append("shared")
        assert state.current(index=(1,)) == ["shared"]
        assert state.current(index=(1,), source_id="legacy") == []
        with pytest.raises(OverflowError, match="max_sources=2"):
            state.current(index=(1,), source_id="new", max_sources=2)
    with pytest.raises(StateScopeError):
        saved.run(state.current, index=(0,))
    with _call(owner, step, _context((0, 0), (0, 1), (1, 0))):
        state.current(index=(0, 0), max_sources=1).append(1)
        assert state.current(index=(0, 1), max_sources=1) == [1]
        assert state.current(index=(1, 0), max_sources=1) == []
    with _call(owner, step, _context(path=("other",), source="camera")):
        assert state.current() == []


@pytest.mark.parametrize("rep", [NativeState(list), _representation()])
def test_mixed_failure_discards_only_affected_source(rep):
    state = ManagedState()
    owner = ProcessingState(state)
    step = _step(rep)
    context = _context((0,), (1,))
    with _call(owner, step, context) as call:
        for index in context.indices:
            state.current(index=index).append(1)
        call.failed((1,))
    with _call(owner, step, context):
        assert state.current(index=(0,)) == [1]
        assert state.current(index=(1,)) == []


def test_native_close_discard_and_preserve_are_exactly_once():
    state = ManagedState()
    owner = ProcessingState(state)
    closed = []

    class Counter:
        def close(self):
            closed.append(self)

    step = _step(NativeState(Counter), policy=StateOnError.PRESERVE)
    with pytest.raises(RuntimeError, match="failure"), _call(owner, step, _context()):
        first = state.current()
        raise RuntimeError("failure")
    with _call(owner, step, _context()):
        assert first is state.current()
    owner.discard(("count",))
    assert closed == [first]
    with _call(owner, step, _context()):
        second = state.current()
    owner.close()
    owner.close()
    assert closed == [first, second]


def test_persistent_state_restore_version_conflict_and_retirement():
    backend = InMemoryStateBackend()
    service = ManagedState(backend, namespace="line")
    owner = ProcessingState(service, prefix=("handler",))
    step = _step(_representation(), partition=StatePartition.GLOBAL)
    key = owner.storage_key(("count",))
    with _call(owner, step, _context()):
        service.current().append(1)
        assert backend.get(key) is None
    assert decode_value(backend.get(key)) == {"schema_version": 1, "value": [1]}
    owner.close()
    other = ManagedState(backend, namespace="line")
    reader = ProcessingState(other, prefix=("handler",))
    assert ProcessingState(other).storage_key(("count",)) != key
    with (
        pytest.raises(StateRestoreError),
        _call(
            reader,
            _step(_representation(2), partition=StatePartition.GLOBAL),
            _context(),
        ),
    ):
        other.current()
    with _call(reader, step, _context()):
        assert other.current() == [1]
    reader.retire([("count",)])
    assert backend.get(key) is None


def test_stale_compare_and_set_does_not_overwrite_newer_record():
    state = ManagedState()
    a, b = ProcessingState(state), ProcessingState(state)
    step = _step(_representation())
    with (
        pytest.raises(StateBackendError, match="Concurrent"),
        _call(a, step, _context()),
    ):
        state.current().append("stale")
        with _call(b, step, _context()):
            state.current().append("new")
    with _call(b, step, _context()):
        assert state.current() == ["new"]


@pytest.mark.parametrize("operation", ["get", "compare_and_set"])
def test_restart_local_is_opt_in_diagnostic_and_sticky(operation, monkeypatch):
    state = ManagedState()
    events = []

    def fail(*args):
        raise StateBackendError("unavailable")

    monkeypatch.setattr(state.backend, operation, fail)
    step = _step(_representation())
    step.selected.state_requirements = StateRequirements(
        StatePartition.SOURCE, (_representation(), NativeState(lambda: ["local"]))
    )
    with (
        pytest.raises(StateBackendError),
        _call(ProcessingState(state), step, _context()),
    ):
        state.current()
    owner = ProcessingState(
        state,
        on_storage_failure=StorageFailure.RESTART_LOCAL,
        diagnostic=lambda *event: events.append(event),
    )
    with _call(owner, step, _context()):
        state.current().append(1)
    monkeypatch.undo()
    with _call(owner, step, _context()):
        assert state.current() == (["local", 1] if operation == "get" else ["local"])
        state.current().append(2)
    with _call(owner, step, _context()):
        assert state.current()[-1] == 2
    assert state.backend.get(owner.storage_key(("count",), index=())) is None
    assert events == [
        (("count",), "read_failed" if operation == "get" else "write_failed", None)
    ]


def test_serialization_error_is_never_an_outage():
    state = ManagedState()
    owner = ProcessingState(state, on_storage_failure=StorageFailure.RESTART_LOCAL)
    step = _step(_representation())
    with pytest.raises(StateValueError), _call(owner, step, _context()):
        state.current().append(object())


@pytest.mark.parametrize("rep", [NativeState(list), _representation()])
def test_global_partition_failure_reports_loss_without_credential_values(rep):
    events = []
    service = ManagedState()
    owner = ProcessingState(service, diagnostic=lambda *event: events.append(event))
    step = _step(rep, partition=StatePartition.GLOBAL)
    context = _context((0,), (1,))
    with _call(owner, step, context) as call:
        service.current().append("private value")
        call.failed((1,))
    assert events == [(("count",), "call_failed", None)]
    with _call(owner, step, context):
        assert service.current() == []


def test_missing_global_record_after_restore_is_distinct_from_explicit_discard():
    service = ManagedState()
    step = _step(_representation(), partition=StatePartition.GLOBAL)
    events = []
    first = ProcessingState(service)
    with _call(first, step, _context()):
        service.current().append(1)
    first.close()

    owner = ProcessingState(service, diagnostic=lambda *event: events.append(event))
    with _call(owner, step, _context()):
        assert service.current() == [1]

    assert service.backend.delete(owner.storage_key(("count",)))
    with _call(owner, step, _context()):
        assert service.current() == []

    owner.discard(("count",))
    with _call(owner, step, _context()):
        assert service.current() == []

    assert events == [(("count",), "record_missing", None)]
    owner.close()
    service.close()
