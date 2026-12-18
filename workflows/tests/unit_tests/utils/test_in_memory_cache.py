import time
from unittest import mock

from roboflow_workflows.utils.in_memory_cache import (
    _SWEEP_EVERY_WRITES,
    InMemoryWorkflowsCache,
)


def test_expired_entries_are_dropped_on_write_without_being_read() -> None:
    cache = InMemoryWorkflowsCache()
    for key in ("a", "b"):
        cache.set(key=key, value=key, expire=0.01)
    time.sleep(0.05)
    for index in range(_SWEEP_EVERY_WRITES):
        cache.set(key=f"k{index}", value=index)
    assert "a" not in cache._values
    assert "b" not in cache._values
    assert cache._deadlines == {}


def test_live_and_ttl_free_entries_survive_many_unrelated_writes() -> None:
    cache = InMemoryWorkflowsCache()
    cache.set(key="quota", value=1, expire=3600)
    cache.set(key="report", value=2)
    cache.set(key="stale", value=3, expire=0.01)
    time.sleep(0.05)
    for index in range(_SWEEP_EVERY_WRITES * 3):
        cache.set(key=f"k{index}", value=index)
    assert cache.get("quota") == 1
    assert cache.get("report") == 2
    assert "stale" not in cache._values
    assert cache.get("k0") == 0


def test_sweep_runs_once_per_sweep_interval() -> None:
    cache = InMemoryWorkflowsCache()
    with mock.patch.object(cache, "_drop_expired", wraps=cache._drop_expired) as sweep:
        for index in range(_SWEEP_EVERY_WRITES * 3):
            cache.set(key=f"k{index}", value=index)
    assert sweep.call_count == 3
