import asyncio

import pytest

import inference_server.auth as auth_mod
from inference_server.errors import AuthBackendUnavailable
from tests.unit_tests.test_error_classification import _FakeResp

FAIL_TTL_S = 30
VALID_TTL_S = 3600


class ScriptedSession:
    def __init__(self, responder):
        self.requests = []
        self._responder = responder

    def get(self, url, **kwargs):
        self.requests.append(kwargs["params"]["api_key"])
        outcome = self._responder(kwargs["params"]["api_key"])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(auth_mod.time, "monotonic", fake)
    return fake


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(auth_mod, "_cache", {})
    monkeypatch.setattr(auth_mod, "_inflight", {})
    monkeypatch.setattr(auth_mod, "_CACHE_FAIL_TTL_S", FAIL_TTL_S)
    monkeypatch.setattr(auth_mod, "_CACHE_TTL_S", VALID_TTL_S)
    monkeypatch.setattr(auth_mod, "_MAX_CACHE_SIZE", 10000)


def _install(monkeypatch, responder):
    session = ScriptedSession(responder)
    monkeypatch.setattr(auth_mod, "_get_session", lambda: session)
    return session


def _reject(_key):
    return _FakeResp(401)


async def _validate_many(keys):
    return [await auth_mod.validate_api_key(k) for k in keys]


def test_repeated_invalid_key_reaches_upstream_once(monkeypatch, clock):
    session = _install(monkeypatch, _reject)

    results = asyncio.run(_validate_many(["bad"] * 25))

    assert results == [(False, None)] * 25
    assert session.requests == ["bad"]


def test_invalid_key_is_checked_again_after_the_ttl(monkeypatch, clock):
    session = _install(monkeypatch, _reject)
    asyncio.run(_validate_many(["bad"]))

    clock.now += FAIL_TTL_S - 1
    asyncio.run(_validate_many(["bad"]))
    assert session.requests == ["bad"]

    clock.now += 2
    asyncio.run(_validate_many(["bad"]))
    assert session.requests == ["bad", "bad"]


@pytest.mark.parametrize(
    "outcome",
    [_FakeResp(500), _FakeResp(503), _FakeResp(429), RuntimeError("boom")],
)
def test_backend_failures_are_not_cached(monkeypatch, clock, outcome):
    session = _install(monkeypatch, lambda _key: outcome)

    for _ in range(3):
        with pytest.raises(AuthBackendUnavailable):
            asyncio.run(auth_mod.validate_api_key("k"))

    assert session.requests == ["k", "k", "k"]
    assert auth_mod._cache == {}


def test_distinct_invalid_keys_stay_within_the_cache_bound(monkeypatch, clock):
    monkeypatch.setattr(auth_mod, "_MAX_CACHE_SIZE", 50)
    _install(monkeypatch, _reject)

    asyncio.run(_validate_many([f"bad-{i}" for i in range(500)]))

    assert len(auth_mod._cache) <= 51


def test_spray_of_invalid_keys_does_not_evict_valid_keys(monkeypatch, clock):
    monkeypatch.setattr(auth_mod, "_MAX_CACHE_SIZE", 50)
    session = _install(
        monkeypatch,
        lambda key: (
            _FakeResp(200, {"workspace": "ws"}) if key == "good" else _reject(key)
        ),
    )
    asyncio.run(_validate_many(["good"]))

    asyncio.run(_validate_many([f"bad-{i}" for i in range(500)]))
    result = asyncio.run(_validate_many(["good"]))

    assert result == [(True, "ws")]
    assert session.requests.count("good") == 1


def test_valid_key_keeps_its_own_ttl(monkeypatch, clock):
    session = _install(monkeypatch, lambda _key: _FakeResp(200, {"workspace": "ws"}))
    asyncio.run(_validate_many(["good"]))

    clock.now += FAIL_TTL_S + 1
    assert asyncio.run(_validate_many(["good"])) == [(True, "ws")]
    assert session.requests == ["good"]

    clock.now += VALID_TTL_S
    asyncio.run(_validate_many(["good"]))
    assert session.requests == ["good", "good"]


def test_cache_holds_hashes_not_raw_keys(monkeypatch, clock):
    _install(monkeypatch, _reject)

    asyncio.run(_validate_many(["super-secret-key"]))

    assert list(auth_mod._cache) == [auth_mod._key_hash("super-secret-key")]
    assert all("super-secret-key" not in k for k in auth_mod._cache)
