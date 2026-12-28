"""API key validation against Roboflow API with in-memory TTL cache.

Calls ``GET {API_BASE_URL}/?api_key=...&nocache=true`` to verify the key
and retrieve the workspace ID.

Environment variables::

    API_BASE_URL        Base URL (default: https://api.roboflow.com).
                            Set to https://api.roboflow.one for staging.
    AUTH_CACHE_TTL_S        Cache TTL for successful auth (default: 3600).
    AUTH_CACHE_FAIL_TTL_S   Cache TTL for failed auth (default: 60).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp
from yarl import URL

from inference_server import configuration, platform_http
from inference_server.errors import AuthBackendUnavailable

logger = logging.getLogger(__name__)


def extract_bearer(value: str) -> str:
    """Case-insensitive Bearer-token extraction (RFC 7235: scheme is
    case-insensitive). Single source for all four call sites."""
    if value[:7].lower() == "bearer ":
        return value[7:].strip()
    return ""


API_BASE_URL = configuration.API_BASE_URL
_CACHE_TTL_S = configuration.AUTH_CACHE_TTL_S
_CACHE_FAIL_TTL_S = configuration.AUTH_CACHE_FAIL_TTL_S
_MAX_CACHE_SIZE = configuration.AUTH_CACHE_MAX_SIZE
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=10)
_WRAPPED_KEY_PREFIX = "gateway:"


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    expires_at: float
    valid: bool
    workspace_id: Optional[str] = None


_cache: dict[str, _CacheEntry] = {}
_inflight: dict[str, asyncio.Task] = {}
_session: Optional[aiohttp.ClientSession] = None


def _key_hash(api_key: str) -> str:
    """SHA-256 of raw key — avoids storing plaintext in memory."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def _get_session() -> aiohttp.ClientSession:
    """Reuse a single aiohttp session per worker process.
    Safe: only called from async code on a single event loop thread.
    """
    global _session
    if _session is None or _session.closed:
        connector = None
        if not configuration.ROBOFLOW_API_VERIFY_SSL:
            connector = aiohttp.TCPConnector(ssl=False)
        _session = aiohttp.ClientSession(
            timeout=_REQUEST_TIMEOUT, trust_env=True, connector=connector
        )
    return _session


def _enforce_cache_limit() -> None:
    """Evict entries when cache exceeds max size to prevent memory DoS.

    Strategy: purge expired entries first; if still over limit, evict the
    oldest-expiring entries (drops short-TTL failures before valid keys).
    Never clears wholesale — a token-spray attack must not flush valid keys.
    """
    if len(_cache) <= _MAX_CACHE_SIZE:
        return
    now = time.monotonic()
    expired_keys = [k for k, v in _cache.items() if v.expires_at <= now]
    for k in expired_keys:
        del _cache[k]
    overflow = len(_cache) - _MAX_CACHE_SIZE
    if overflow > 0:
        oldest = sorted(_cache, key=lambda k: _cache[k].expires_at)[:overflow]
        for k in oldest:
            del _cache[k]


async def close_session() -> None:
    global _session
    session, _session = _session, None
    if session is not None and not session.closed:
        await session.close()


def _lookup_request(
    api_key: str, through_secure_gateway: bool
) -> tuple[Any, dict[str, Any], bool]:
    base_url = f"{API_BASE_URL}/"
    params = {"api_key": api_key, "nocache": "true"}
    direct_kwargs: dict[str, Any] = {"params": params}
    secret_headers = platform_http.internal_service_secret_headers(direct_to_api=True)
    if secret_headers:
        direct_kwargs["headers"] = secret_headers
        # A redirect would carry the secret to whatever host it names.
        direct_kwargs["allow_redirects"] = False
    direct_request = (base_url, direct_kwargs, False)
    if not through_secure_gateway:
        return direct_request

    direct_url = platform_http._add_params_to_url(base_url, list(params.items()))
    wrapped_url = platform_http.wrap_url(direct_url)
    if wrapped_url == direct_url:
        return direct_request

    return URL(wrapped_url, encoded=True), {}, True


async def validate_api_key(
    api_key: str, *, through_secure_gateway: bool = False
) -> tuple[bool, Optional[str]]:
    """Validate api_key against Roboflow API.

    ``through_secure_gateway`` sends the lookup through ``SECURE_GATEWAY`` when
    one is configured; the default is the direct call.

    Returns:
        (True, workspace_id) on success.
        (False, None) on rejection (bad key).

    Raises:
        AuthBackendUnavailable: Roboflow API unreachable (transport failure)
            or answering 5xx/429. NOT cached — a brief outage must not
            hard-fail keys for the negative-cache TTL, and must surface as
            503, never 403.

    Results are cached in-memory with TTL. Concurrent misses on the same key
    share a single upstream request (single-flight).
    """
    url, request_kwargs, wrapped = _lookup_request(api_key, through_secure_gateway)
    key_hash = _key_hash(api_key)
    if wrapped:
        key_hash = f"{_WRAPPED_KEY_PREFIX}{key_hash}"
    entry = _cache.get(key_hash)
    if entry is not None and entry.expires_at > time.monotonic():
        return entry.valid, entry.workspace_id

    task = _inflight.get(key_hash)
    if task is None:
        task = asyncio.ensure_future(_validate_uncached(url, request_kwargs, key_hash))
        _inflight[key_hash] = task
        task.add_done_callback(lambda _: _inflight.pop(key_hash, None))
    return await asyncio.shield(task)


# Statuses with which the Roboflow API refuses a key or its workspace: the
# legacy server has a handler of its own for each (roboflow_api.py,
# DEFAULT_ERROR_HANDLERS) and never retries them.
KEY_REFUSAL_STATUSES = frozenset({401, 402, 403, 404, 423})


async def _validate_uncached(
    url: Any,
    request_kwargs: dict[str, Any],
    key_hash: str,
) -> tuple[bool, Optional[str]]:
    try:
        session = _get_session()
        async with session.get(url, **request_kwargs) as resp:
            # Only a refusal of the key is cached as an invalid key. Any other
            # 4xx (400, 408, 409, 429, ...) or 5xx is a fault of this call to
            # the API, answered 502 like the legacy server does.
            if resp.status >= 500 or (
                400 <= resp.status < 500 and resp.status not in KEY_REFUSAL_STATUSES
            ):
                raise AuthBackendUnavailable(
                    f"auth backend returned status {resp.status}", status_code=502
                )
            redirects_off = request_kwargs.get("allow_redirects") is False
            if redirects_off and 300 <= resp.status < 400:
                # A 3xx is a backend problem, not a rejected key.
                logger.warning("Auth validation got redirect status %s", resp.status)
                raise AuthBackendUnavailable(
                    f"auth backend returned status {resp.status}", status_code=502
                )
            if resp.status != 200:
                return _store(key_hash, valid=False)

            data = await resp.json()
            workspace_id = data.get("workspace")
            if not workspace_id:
                return _store(key_hash, valid=False)
            return _store(key_hash, valid=True, workspace_id=workspace_id)

    except AuthBackendUnavailable:
        raise
    except Exception as exc:
        logger.warning("Auth validation failed (network error): %s", type(exc).__name__)
        raise AuthBackendUnavailable(
            type(exc).__name__, status_code=_unavailable_status(exc)
        ) from None


def _unavailable_status(error: Exception) -> int:
    """Map a failed key lookup to the status the legacy server answers with.

    Args:
        error: Exception raised while calling the Roboflow API.

    Returns:
        504 on a timeout, 503 when the API cannot be reached, else 502.
    """
    # aiohttp.ServerTimeoutError is also a ClientConnectionError: check it first.
    if isinstance(error, asyncio.TimeoutError):
        return 504
    if isinstance(error, (aiohttp.ClientConnectionError, ConnectionError)):
        return 503
    return 502


def _store(
    key_hash: str, valid: bool, workspace_id: Optional[str] = None
) -> tuple[bool, Optional[str]]:
    _enforce_cache_limit()
    ttl = _CACHE_TTL_S if valid else _CACHE_FAIL_TTL_S
    _cache[key_hash] = _CacheEntry(
        expires_at=time.monotonic() + ttl,
        valid=valid,
        workspace_id=workspace_id,
    )
    return valid, workspace_id
