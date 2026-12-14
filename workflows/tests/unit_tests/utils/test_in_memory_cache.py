import time

from roboflow_workflows.utils.in_memory_cache import (
    _SWEEP_EVERY_WRITES,
    InMemoryWorkflowsCache,
)


def test_get_returns_none_for_a_missing_key() -> None:
    assert InMemoryWorkflowsCache().get("nope") is None


def test_set_then_get_round_trips() -> None:
    cache = InMemoryWorkflowsCache()
    cache.set(key="k", value={"a": 1})
    assert cache.get("k") == {"a": 1}


def test_an_expired_value_is_gone_on_read() -> None:
    cache = InMemoryWorkflowsCache()
    cache.set(key="k", value="v", expire=0.01)
    time.sleep(0.05)
    assert cache.get("k") is None


def test_falsy_expire_means_no_expiry() -> None:
    cache = InMemoryWorkflowsCache()
    cache.set(key="zero", value=1, expire=0)
    cache.set(key="none", value=2, expire=None)
    time.sleep(0.05)
    assert cache.get("zero") == 1
    assert cache.get("none") == 2


def test_overwriting_clears_a_previous_deadline() -> None:
    cache = InMemoryWorkflowsCache()
    cache.set(key="k", value="old", expire=0.01)
    cache.set(key="k", value="new")
    time.sleep(0.05)
    assert cache.get("k") == "new"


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
