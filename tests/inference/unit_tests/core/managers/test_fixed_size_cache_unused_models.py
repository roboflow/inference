import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from inference.core.exceptions import InferenceModelNotFound
from inference.core.managers.base import ModelManager
from inference.core.managers.decorators import fixed_size_cache
from inference.core.managers.decorators.fixed_size_cache import WithFixedSizeCache


class _FakeRegistry:
    """Model registry of fake models. The load of `slow_id` waits until the test ends it."""

    def __init__(self, slow_id: str = "") -> None:
        self.slow_id = slow_id
        self.slow_load_started = threading.Event()
        self.end_slow_load = threading.Event()

    def get_model(self, model_id: str, api_key: str, **kwargs):
        registry = self

        def build(**init_kwargs):
            if model_id == registry.slow_id:
                registry.slow_load_started.set()
                assert registry.end_slow_load.wait(timeout=10)
            model = MagicMock(name=model_id)
            model.infer_from_request.return_value = f"answer of {model_id}"
            return model

        return build


def _request() -> MagicMock:
    return MagicMock(disable_model_monitoring=True)


def _wait_until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true in time"
        time.sleep(0.01)


@pytest.fixture
def memory_pressure():
    """The memory check of the cache always says "pressure", as on a GPU above the threshold."""
    with patch.object(fixed_size_cache, "MEMORY_FREE_THRESHOLD", 0.5), patch.object(
        WithFixedSizeCache, "memory_pressure_detected", return_value=True
    ):
        yield


def test_a_model_that_another_request_loads_is_not_evicted_before_its_first_use(
    memory_pressure,
) -> None:
    # given: one warm model, and a request that loads a slow model
    registry = _FakeRegistry(slow_id="slow/1")
    model_manager = ModelManager(model_registry=registry)
    model_manager._models = {"warm/1": MagicMock()}
    cache = WithFixedSizeCache(model_manager, max_size=4)
    removals = []
    remove = model_manager.remove

    def recording_remove(model_id, *args, **kwargs):
        removals.append(model_id)
        return remove(model_id, *args, **kwargs)

    model_manager.remove = recording_remove
    outcome = {}

    def first_request() -> None:
        try:
            cache.add_model("slow/1", api_key="key")
            outcome["answer"] = cache.infer_from_request_sync("slow/1", _request())
        except Exception as error:  # the HTTP layer turns this into a 503
            outcome["error"] = error

    first = threading.Thread(target=first_request)
    first.start()
    assert registry.slow_load_started.wait(timeout=10)

    # when: a second request adds another model while the slow load runs
    second = threading.Thread(target=lambda: cache.add_model("other/1", api_key="key"))
    second.start()
    _wait_until(lambda: "slow/1" in removals or not second.is_alive())
    registry.end_slow_load.set()
    first.join(timeout=20)
    second.join(timeout=20)

    # then: the first request uses the model that it loaded
    assert not first.is_alive() and not second.is_alive()
    assert "error" not in outcome, f"first request failed: {outcome.get('error')!r}"
    assert outcome["answer"] == "answer of slow/1"
    assert "slow/1" not in removals
    assert "other/1" in model_manager


def test_a_loaded_model_is_not_evicted_by_another_add_before_its_first_use(
    memory_pressure,
) -> None:
    # given
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    cache.add_model("first/1", api_key="key")

    # when: another request adds a model before the first request uses its model
    cache.add_model("second/1", api_key="key")

    # then
    assert cache.infer_from_request_sync("first/1", _request()) == "answer of first/1"


def test_after_its_first_use_a_model_can_be_evicted_again(memory_pressure) -> None:
    # given
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    cache.add_model("first/1", api_key="key")
    cache.infer_from_request_sync("first/1", _request())

    # when
    cache.add_model("second/1", api_key="key")

    # then
    assert "first/1" not in model_manager
    with pytest.raises(InferenceModelNotFound):
        cache.infer_from_request_sync("first/1", _request())


def test_an_unused_model_can_be_evicted_after_the_grace_period(memory_pressure) -> None:
    # given
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    now = [1000.0]
    with patch.object(
        fixed_size_cache, "NEW_MODEL_EVICTION_GRACE_SECONDS", 10.0
    ), patch.object(fixed_size_cache, "monotonic", side_effect=lambda: now[0]):
        cache.add_model("first/1", api_key="key")

        # when: the grace period ends and the model was never used
        now[0] += 10.5
        cache.add_model("second/1", api_key="key")

    # then
    assert "first/1" not in model_manager
    assert "second/1" in model_manager


def test_a_grace_period_of_zero_keeps_the_eviction_of_unused_models(
    memory_pressure,
) -> None:
    # given
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    with patch.object(fixed_size_cache, "NEW_MODEL_EVICTION_GRACE_SECONDS", 0.0):
        cache.add_model("first/1", api_key="key")

        # when
        cache.add_model("second/1", api_key="key")

    # then: the earlier behaviour
    assert "first/1" not in model_manager
    with pytest.raises(InferenceModelNotFound):
        cache.infer_from_request_sync("first/1", _request())


def test_a_failed_load_does_not_keep_its_model_id_protected(memory_pressure) -> None:
    # given: a load that fails
    registry = _FakeRegistry()
    model_manager = ModelManager(model_registry=registry)
    cache = WithFixedSizeCache(model_manager, max_size=4)
    with patch.object(registry, "get_model", side_effect=RuntimeError("load failed")):
        with pytest.raises(RuntimeError):
            cache.add_model("broken/1", api_key="key")

    # then
    assert not cache._protected_from_eviction("broken/1")
    assert "broken/1" not in cache._key_queue


def test_without_memory_pressure_the_count_limit_keeps_the_newest_model() -> None:
    # given: a full cache of four used models
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    for i in range(4):
        cache.add_model(f"used/{i}", api_key="key")
        cache.infer_from_request_sync(f"used/{i}", _request())

    # when
    cache.add_model("new/1", api_key="key")

    # then: the least recently used ones go, and the new model is used
    assert "new/1" in model_manager
    assert "used/0" not in model_manager
    assert cache.infer_from_request_sync("new/1", _request()) == "answer of new/1"


@pytest.mark.parametrize("max_size", [2, 8])
def test_models_that_are_added_and_never_used_do_not_exceed_the_count_limit(
    max_size: int,
) -> None:
    # given
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=max_size)
    loaded_counts = []

    # when: models are only added, as with POST /model/add
    for i in range(20):
        cache.add_model(f"unused/{i}", api_key="key")
        loaded_counts.append(len(cache))

    # then: the oldest ones go, and the newest ones stay usable
    assert max(loaded_counts) == max_size
    newest = [f"unused/{i}" for i in range(20 - max_size, 20)]
    assert sorted(cache.keys()) == sorted(newest)
    assert set(cache._unused_until) == set(newest)
    assert (
        cache.infer_from_request_sync("unused/19", _request()) == "answer of unused/19"
    )


def test_with_a_limit_of_one_the_newest_unused_model_is_kept() -> None:
    # given: room for one model, which its request did not use yet
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=1)

    # when
    for i in range(5):
        cache.add_model(f"unused/{i}", api_key="key")

    # then: one model above the limit, and no more
    assert sorted(cache.keys()) == ["unused/3", "unused/4"]


def test_a_full_cache_does_not_evict_loading_or_pinned_models() -> None:
    # given: a full cache with a pinned, a loading and two unused models
    registry = _FakeRegistry(slow_id="slow/1")
    model_manager = ModelManager(model_registry=registry)
    cache = WithFixedSizeCache(model_manager, max_size=3)
    cache.add_model("pinned/1", api_key="key")
    cache.pin_model("pinned/1")
    slow = threading.Thread(target=lambda: cache.add_model("slow/1", api_key="key"))
    slow.start()
    try:
        assert registry.slow_load_started.wait(timeout=10)
        cache.add_model("unused/1", api_key="key")
        cache.add_model("unused/2", api_key="key")

        # when
        cache.add_model("new/1", api_key="key")
    finally:
        registry.end_slow_load.set()
        slow.join(timeout=20)

    # then: only the oldest unused model is gone
    assert not slow.is_alive()
    assert sorted(cache.keys()) == ["new/1", "pinned/1", "slow/1", "unused/2"]


def test_a_model_removed_during_its_load_leaves_no_protection_record() -> None:
    # given: a slow load
    registry = _FakeRegistry(slow_id="slow/1")
    model_manager = ModelManager(model_registry=registry)
    cache = WithFixedSizeCache(model_manager, max_size=4)
    removal_started = threading.Event()
    remove = model_manager.remove

    def recording_remove(model_id, *args, **kwargs):
        removal_started.set()
        return remove(model_id, *args, **kwargs)

    model_manager.remove = recording_remove
    load = threading.Thread(target=lambda: cache.add_model("slow/1", api_key="key"))
    load.start()
    assert registry.slow_load_started.wait(timeout=10)

    # when: the model is removed before its load ends
    removal = threading.Thread(target=lambda: cache.remove("slow/1"))
    removal.start()
    assert removal_started.wait(timeout=10)
    registry.end_slow_load.set()
    load.join(timeout=20)
    removal.join(timeout=20)

    # then
    assert not load.is_alive() and not removal.is_alive()
    assert "slow/1" not in cache
    assert "slow/1" not in cache._unused_until


class _InterleavingLock:
    """Lock that lets another request act each time the thread under test holds no cache lock."""

    def __init__(self, lock, interleave) -> None:
        self._lock = lock
        self._interleave = interleave

    def acquire(self, *args, **kwargs) -> bool:
        return self._lock.acquire(*args, **kwargs)

    def release(self) -> None:
        self._lock.release()
        self._interleave()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args) -> None:
        self.release()


def _interleave_with(cache: WithFixedSizeCache, action) -> None:
    acting = []

    def interleave() -> None:
        if acting or cache._queue_lock.locked() or cache._protection_lock.locked():
            return
        acting.append(True)
        try:
            action()
        finally:
            acting.pop()

    cache._queue_lock = _InterleavingLock(cache._queue_lock, interleave)
    cache._protection_lock = _InterleavingLock(cache._protection_lock, interleave)


def test_a_second_add_of_an_unused_model_leaves_no_gap_in_its_protection(
    memory_pressure,
) -> None:
    # given: a loaded model that waits for its first use
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    cache.add_model("first/1", api_key="key")
    others = iter(range(100))
    _interleave_with(
        cache, lambda: cache.add_model(f"other/{next(others)}", api_key="key")
    )

    # when: other requests evict between the steps of a second add of the model
    cache.add_model("first/1", api_key="key")

    # then
    assert next(others) > 0
    assert "first/1" in model_manager


def test_a_model_removed_during_its_second_add_leaves_no_protection_record() -> None:
    # given
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    cache.add_model("first/1", api_key="key")
    _interleave_with(cache, lambda: "first/1" in cache and cache.remove("first/1"))

    # when
    cache.add_model("first/1", api_key="key")

    # then
    assert "first/1" not in cache
    assert "first/1" not in cache._unused_until


def test_a_removal_does_not_end_the_protection_of_a_model_loaded_again(
    memory_pressure,
) -> None:
    # given: another request loads the model again before its removal returns
    model_manager = ModelManager(model_registry=_FakeRegistry())
    cache = WithFixedSizeCache(model_manager, max_size=4)
    cache.add_model("first/1", api_key="key")
    remove = model_manager.remove

    def remove_then_load_again(model_id, *args, **kwargs):
        model_manager.remove = remove
        remove(model_id, *args, **kwargs)
        cache.add_model(model_id, api_key="key")

    model_manager.remove = remove_then_load_again
    cache.remove("first/1")

    # when
    cache.add_model("other/1", api_key="key")

    # then
    assert cache.infer_from_request_sync("first/1", _request()) == "answer of first/1"


def test_a_model_is_protected_when_its_load_ends_during_a_slow_eviction() -> None:
    # given: an eviction that holds the queue lock for longer than a load waits for it
    registry = _FakeRegistry(slow_id="slow/1")
    model_manager = ModelManager(model_registry=registry)
    cache = WithFixedSizeCache(model_manager, max_size=4)
    load = threading.Thread(target=lambda: cache.add_model("slow/1", api_key="key"))
    load.start()
    assert registry.slow_load_started.wait(timeout=10)

    # when
    with patch.object(fixed_size_cache, "HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT", 0.05):
        with cache._queue_lock:
            registry.end_slow_load.set()
            load.join(timeout=20)

    # then: the load did not wait for the eviction, and its model is protected
    assert not load.is_alive()
    assert cache._protected_from_eviction("slow/1")
    cache.remove("slow/1")
    assert "slow/1" not in cache._unused_until
