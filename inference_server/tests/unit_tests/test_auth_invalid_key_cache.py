import asyncio

import pytest

import inference_server.auth as auth_mod

FAIL_TTL_S = 30
VALID_TTL_S = 3600


class _FakeResp:
    def __init__(self, status, data=None):
        self.status = status
        self._data = data or {}

    async def __aenter__(self):
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._data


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


def test_invalid_key_is_checked_again_after_the_ttl(monkeypatch, clock):
    session = _install(monkeypatch, _reject)
    asyncio.run(_validate_many(["bad"]))

    clock.now += FAIL_TTL_S - 1
    asyncio.run(_validate_many(["bad"]))
    assert session.requests == ["bad"]

    clock.now += 2
    asyncio.run(_validate_many(["bad"]))
    assert session.requests == ["bad", "bad"]


def test_spray_of_invalid_keys_does_not_evict_a_freshly_cached_valid_key(
    monkeypatch, clock
):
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
