"""Verify renewal against Redis deadlines without waiting for wall-clock expiry."""

import pytest

from roboflow_workflows.v2.engine.state import StateOverflowError, StateTypeError
from roboflow_workflows.v2.engine.state.redis import ExpirationPolicy, RedisStateBackend


@pytest.mark.parametrize("ttl", [0, -1, True, 1.5, "60", 2**53])
def test_invalid_ttl(ttl):
    with pytest.raises(ValueError, match="ttl_seconds"):
        RedisStateBackend("redis://localhost", ttl_seconds=ttl)


@pytest.mark.parametrize("policy", list(ExpirationPolicy))
def test_redis_renewal(redis_server, namespace, policy):
    backend = RedisStateBackend(
        redis_server.url, ttl_seconds=600, expiration_policy=policy
    )
    admin = redis_server.admin()
    key = namespace
    try:
        assert backend.get(key) is None
        assert admin.ttl(key) == -2
        assert backend.set(key, "1", only_if_absent=True)
        assert 590 <= admin.ttl(key) <= 600
        admin.expire(key, 60)
        assert not backend.set(key, "2", only_if_absent=True)
        assert not backend.compare_and_set(key, "2", "3")
        assert 0 < admin.ttl(key) <= 60
        assert backend.get(key) == "1"
        if policy is ExpirationPolicy.AFTER_ACCESS:
            assert 590 <= admin.ttl(key) <= 600
        else:
            assert 0 < admin.ttl(key) <= 60

        admin.expire(key, 60)
        assert backend.set(key, str(2**53), only_if_absent=False)
        assert 590 <= admin.ttl(key) <= 600
        admin.expire(key, 60)
        assert backend.incr(key, 1) == 2**53 + 1
        assert 590 <= admin.ttl(key) <= 600
        admin.expire(key, 60)
        assert backend.compare_and_set(key, str(2**53 + 1), "ok")
        assert 590 <= admin.ttl(key) <= 600
        admin.expire(key, 60)
        with pytest.raises(StateTypeError):
            backend.incr(key, 1)
        assert 0 < admin.ttl(key) <= 60
        assert backend.compare_and_set(key, "ok", None)
        assert admin.ttl(key) == -2
        assert backend.incr(key, 2**63 - 1) == 2**63 - 1
        assert 590 <= admin.ttl(key) <= 600
        admin.expire(key, 60)
        with pytest.raises(StateOverflowError):
            backend.incr(key, 1)
        assert 0 < admin.ttl(key) <= 60
    finally:
        backend.close()


def test_expiration_disabled_by_default(redis_server, namespace):
    backend = RedisStateBackend(redis_server.url)
    try:
        assert backend.compare_and_set(namespace, None, "1")
        assert backend.incr(namespace, 1) == 2
        assert redis_server.admin().ttl(namespace) == -1
    finally:
        backend.close()
