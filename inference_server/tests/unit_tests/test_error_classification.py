"""Theme 7: auth transport failures, middleware path/scope handling,
shared bearer extraction."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import aiohttp
import pytest

import inference_server.auth as auth_mod
from inference_server.app import _AuthMiddleware
from inference_server.auth import extract_bearer, validate_api_key
from inference_server.errors import AuthBackendUnavailable


class TestExtractBearer:
    def test_canonical(self):
        assert extract_bearer("Bearer abc123") == "abc123"

    def test_case_insensitive_scheme(self):
        assert extract_bearer("bearer abc123") == "abc123"
        assert extract_bearer("BEARER abc123") == "abc123"

    def test_other_scheme_rejected(self):
        assert extract_bearer("Token abc123") == ""
        assert extract_bearer("") == ""


class _FakeResp:
    def __init__(self, status: int, data: dict | None = None):
        self.status = status
        self._data = data or {}

    async def __aenter__(self):
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._data


class _FakeSession:
    def __init__(self, resp: _FakeResp):
        self._resp = resp
        self.calls = 0

    def get(self, *a, **k):
        self.calls += 1
        return self._resp


def _fresh_auth_state(monkeypatch):
    monkeypatch.setattr(auth_mod, "_cache", {})
    monkeypatch.setattr(auth_mod, "_inflight", {}, raising=False)


class TestAuthBackendFailure:
    def test_network_error_raises_and_caches_nothing(self, monkeypatch):
        _fresh_auth_state(monkeypatch)

        class _BoomSession:
            def get(self, *a, **k):
                raise OSError("connection refused")

        monkeypatch.setattr(auth_mod, "_get_session", lambda: _BoomSession())
        with pytest.raises(AuthBackendUnavailable):
            asyncio.run(validate_api_key("some-key"))
        assert auth_mod._cache == {}  # no negative-cache poisoning

    def test_upstream_5xx_raises_unavailable_and_caches_nothing(self, monkeypatch):
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(500))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)
        with pytest.raises(AuthBackendUnavailable):
            asyncio.run(validate_api_key("some-key"))
        assert auth_mod._cache == {}

    def test_upstream_429_raises_unavailable_and_caches_nothing(self, monkeypatch):
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(429))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)
        with pytest.raises(AuthBackendUnavailable):
            asyncio.run(validate_api_key("some-key"))
        assert auth_mod._cache == {}

    def test_upstream_401_negative_cached(self, monkeypatch):
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(401))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)
        valid, ws = asyncio.run(validate_api_key("bad-key"))
        assert (valid, ws) == (False, None)
        assert len(auth_mod._cache) == 1


class TestAuthBackendFailureStatus:
    """The status of each failure matches what the legacy server answers."""

    @pytest.mark.parametrize(
        "status,expected",
        [
            (500, 502),
            (503, 502),
            (400, 502),
            (408, 502),
            (409, 502),
            (410, 502),
            (429, 502),
            (307, 502),
        ],
    )
    def test_unusable_answer_is_502(self, monkeypatch, status, expected):
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(status))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)
        monkeypatch.setattr(
            auth_mod,
            "_lookup_request",
            lambda key, gateway: ("http://api", {"allow_redirects": False}, False),
        )
        with pytest.raises(AuthBackendUnavailable) as raised:
            asyncio.run(validate_api_key("some-key"))
        assert raised.value.status_code == expected

    @pytest.mark.parametrize(
        "error,expected",
        [
            (asyncio.TimeoutError(), 504),
            (aiohttp.ServerTimeoutError("slow"), 504),
            (aiohttp.ClientConnectionError("refused"), 503),
            (ConnectionRefusedError("refused"), 503),
            (ValueError("not json"), 502),
        ],
    )
    def test_transport_failure_status(self, monkeypatch, error, expected):
        _fresh_auth_state(monkeypatch)

        class _FailingSession:
            def get(self, *a, **k):
                raise error

        monkeypatch.setattr(auth_mod, "_get_session", lambda: _FailingSession())
        with pytest.raises(AuthBackendUnavailable) as raised:
            asyncio.run(validate_api_key("some-key"))
        assert raised.value.status_code == expected
        assert auth_mod._cache == {}

    @pytest.mark.parametrize("status", [401, 402, 403, 404, 423])
    def test_key_refusal_is_cached_as_an_invalid_key(self, monkeypatch, status):
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(status))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)

        results = [asyncio.run(validate_api_key("refused-key")) for _ in range(2)]

        assert results == [(False, None), (False, None)]
        assert session.calls == 1

    @pytest.mark.parametrize("status", [400, 408, 409, 429])
    def test_retryable_answer_is_not_cached_as_an_invalid_key(
        self, monkeypatch, status
    ):
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(status))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)

        for _ in range(2):
            with pytest.raises(AuthBackendUnavailable):
                asyncio.run(validate_api_key("valid-key"))

        # The second call asks the API again instead of answering 401 from cache.
        assert session.calls == 2
        assert auth_mod._cache == {}

    @pytest.mark.parametrize("status", [201, 204, 301, 302, 304, 307])
    def test_other_non_200_answer_is_502_and_not_cached(self, monkeypatch, status):
        # With redirects followed (no secret sent, or through the secure
        # gateway), a 3xx still arrives when it names no Location, and a 304
        # is never followed.
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(status))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)

        for _ in range(2):
            with pytest.raises(AuthBackendUnavailable) as raised:
                asyncio.run(validate_api_key("valid-key"))
            assert raised.value.status_code == 502

        assert session.calls == 2
        assert auth_mod._cache == {}

    @pytest.mark.parametrize("payload", [None, ["workspace"], "workspace"])
    def test_body_that_is_not_an_object_is_502(self, monkeypatch, payload):
        _fresh_auth_state(monkeypatch)

        class _PayloadResp(_FakeResp):
            async def json(self):
                return payload

        session = _FakeSession(_PayloadResp(200))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)

        with pytest.raises(AuthBackendUnavailable) as raised:
            asyncio.run(validate_api_key("some-key"))

        assert raised.value.status_code == 502
        assert auth_mod._cache == {}


class TestAuthCacheBehavior:
    def test_concurrent_validations_share_one_upstream_call(self, monkeypatch):
        _fresh_auth_state(monkeypatch)
        session = _FakeSession(_FakeResp(200, {"workspace": "ws1"}))
        monkeypatch.setattr(auth_mod, "_get_session", lambda: session)

        async def go():
            return await asyncio.gather(validate_api_key("k1"), validate_api_key("k1"))

        results = asyncio.run(go())
        assert results == [(True, "ws1"), (True, "ws1")]
        assert session.calls == 1

    def test_cache_overflow_evicts_oldest_not_all(self, monkeypatch):
        _fresh_auth_state(monkeypatch)
        monkeypatch.setattr(auth_mod, "_MAX_CACHE_SIZE", 3)
        now = time.monotonic()
        for i in range(4):
            auth_mod._cache[f"h{i}"] = auth_mod._CacheEntry(
                expires_at=now + 100 + i, valid=True, workspace_id=f"w{i}"
            )
        auth_mod._enforce_cache_limit()
        assert len(auth_mod._cache) == 3
        assert "h0" not in auth_mod._cache  # oldest-expiring evicted
        assert {"h1", "h2", "h3"} <= set(auth_mod._cache)


def _run_middleware(scope, validate=None):
    """Drive _AuthMiddleware with a fake downstream app; returns sent messages
    and whether downstream ran."""
    sent: list[dict] = []
    state = {"downstream": False}

    async def downstream(scope, receive, send):
        state["downstream"] = True

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    mw = _AuthMiddleware(downstream)
    ctx = (
        patch("inference_server.app.validate_api_key", new=validate)
        if validate is not None
        else patch(
            "inference_server.app.validate_api_key",
            new=lambda token: _never_called(),
        )
    )
    with ctx:
        asyncio.run(mw(scope, receive, send))
    return sent, state["downstream"]


def _never_called():
    raise AssertionError("validate_api_key should not be called")


def _http_scope(path, headers=(), method="GET"):
    return {"type": "http", "path": path, "method": method, "headers": list(headers)}


class TestAuthMiddleware:
    def test_root_path_skips_auth(self):
        sent, downstream = _run_middleware(_http_scope("/"))
        assert downstream is True

    def test_websocket_scope_rejected(self):
        sent, downstream = _run_middleware({"type": "websocket", "path": "/ws"})
        assert downstream is False
        assert sent[0]["type"] == "websocket.close"

    def test_auth_backend_outage_returns_503_not_403(self):
        async def _unavailable(token):
            raise AuthBackendUnavailable("api down")

        sent, downstream = _run_middleware(
            _http_scope(
                "/v2/models/infer", [(b"authorization", b"Bearer k")], method="POST"
            ),
            validate=_unavailable,
        )
        assert downstream is False
        start = [m for m in sent if m["type"] == "http.response.start"][0]
        assert start["status"] == 503

    def test_lowercase_bearer_accepted(self):
        async def _ok(token):
            assert token == "k"
            return True, "ws"

        sent, downstream = _run_middleware(
            _http_scope(
                "/v2/models/infer", [(b"authorization", b"bearer k")], method="POST"
            ),
            validate=_ok,
        )
        assert downstream is True


class TestControlPlaneGate:
    def test_control_route_403_when_disabled(self):
        sent, downstream = _run_middleware(
            _http_scope("/v2/models", [(b"authorization", b"Bearer k")])
        )
        assert downstream is False
        start = [m for m in sent if m["type"] == "http.response.start"][0]
        assert start["status"] == 403

    def test_unload_all_403_when_disabled(self):
        sent, downstream = _run_middleware(
            _http_scope(
                "/v2/models", [(b"authorization", b"Bearer k")], method="DELETE"
            )
        )
        assert downstream is False
        start = [m for m in sent if m["type"] == "http.response.start"][0]
        assert start["status"] == 403

    def test_control_route_passes_when_enabled(self, monkeypatch):
        import inference_server.app as app_mod

        monkeypatch.setattr(app_mod._cfg, "ENABLE_CONTROL_PLANE_ROUTES", True)

        async def _ok(token):
            return True, "ws"

        sent, downstream = _run_middleware(
            _http_scope("/v2/models", [(b"authorization", b"Bearer k")]),
            validate=_ok,
        )
        assert downstream is True

    def test_infer_not_gated(self):
        async def _ok(token):
            return True, "ws"

        sent, downstream = _run_middleware(
            _http_scope(
                "/v2/models/infer", [(b"authorization", b"Bearer k")], method="POST"
            ),
            validate=_ok,
        )
        assert downstream is True
