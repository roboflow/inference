"""Fetch an image from an HTTP(S) URL with destination, size and time limits."""

from __future__ import annotations

import asyncio
import functools
import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import SplitResult, urljoin, urlsplit

import aiohttp
import idna
import tldextract
from aiohttp.abc import AbstractResolver
from fastapi import Response
from yarl import URL

from inference_server import configuration
from inference_server.errors import error_response
from inference_server.framework.input_parsers.image_limits import too_many_images

logger = logging.getLogger(__name__)

URL_FETCH_TIMEOUT_S = 10
URL_FETCH_MAX_BYTES = 50 * 1024 * 1024  # 50 MB
_CHUNK_BYTES = 64 * 1024
_MAX_HEADER_LINE_BYTES = 64 * 1024
_REDIRECT_STATUSES = frozenset((301, 302, 303, 307, 308))
_CONTROL_OR_SPACE = re.compile(r"[\x00-\x20\x7f]")
_AUTHORITY = re.compile(r"[^/?#]*")
_HAS_AUTHORITY = re.compile(r"(?:[A-Za-z][A-Za-z0-9+.-]*:)?//")
_extract_domain = tldextract.TLDExtract(suffix_list_urls=())


@dataclass(frozen=True)
class DestinationPolicy:
    """Destination rules of a caller that checks the URL it passes itself.

    With a policy the scheme, host and list rules of this module are not
    applied, and the address check is not skipped for an allow-listed host.

    Attributes:
        validate_redirect: Called with every redirect target; returns
            ``(url_to_fetch, None)`` or ``(None, error)``. ``None`` follows
            redirects without checking their URL.
    """

    validate_redirect: Optional[
        Callable[[str], tuple[Optional[str], Optional[Response]]]
    ] = None


def _is_redirect(resp, destination_policy: Optional[DestinationPolicy]) -> bool:
    if resp.status not in _REDIRECT_STATUSES:
        return False
    if destination_policy is None:
        return True
    if "location" not in resp.headers:
        return False

    return bool(resp.headers["location"]) or (
        destination_policy.validate_redirect is not None
    )


def _fetch_attempts(destination_policy: Optional[DestinationPolicy]) -> int:
    redirects = configuration.MAX_IMAGE_URL_REDIRECTS
    if destination_policy is not None and destination_policy.validate_redirect is None:
        redirects = max(redirects, 0)

    return redirects + 1


async def fetch_images_from_urls(
    urls: list[str],
    *,
    destination_policy: Optional[DestinationPolicy] = None,
) -> tuple[Optional[list[bytes]], Optional[Response]]:
    """Fetch all URLs concurrently under a shared aggregate byte budget.

    Returns (images, None) or (None, error).
    """
    limit_error = too_many_images(len(urls))
    if limit_error is not None:
        return None, limit_error
    budget = {"left": configuration.MAX_BODY_BYTES}
    results = await asyncio.gather(
        *(
            fetch_image_from_url(
                u, _budget=budget, destination_policy=destination_policy
            )
            for u in urls
        )
    )
    images: list[bytes] = []
    for data, err in results:
        if err is not None:
            return None, err
        images.append(data)
    return images, None


async def resolve_host(host: str) -> list[str]:
    """Resolve a hostname to its literal addresses (monkeypatched in tests)."""
    infos = await asyncio.get_running_loop().getaddrinfo(
        host, None, type=socket.SOCK_STREAM
    )
    return [info[4][0] for info in infos]


def _is_global_address(literal: str) -> bool:
    try:
        address = ipaddress.ip_address(literal)
    except ValueError:
        return False
    if (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    ):
        return False
    # IPv4-mapped / 6to4 / Teredo hide a v4 address inside a v6 one.
    mapped = getattr(address, "ipv4_mapped", None) or getattr(
        address, "sixtofour", None
    )
    if mapped is not None and not _is_global_address(str(mapped)):
        return False
    return bool(address.is_global)


class _PinnedResolver(AbstractResolver):
    """Resolve a host only to the addresses this fetch already validated.

    aiohttp resolves again when it connects, so a hostile DNS server can answer
    with a global address for the check and an internal one for the connection.
    Serving the recorded answer closes that window; a host nothing validated
    fails to resolve.
    """

    def __init__(self, pinned: dict[str, list[str]]) -> None:
        self._pinned = pinned

    async def resolve(
        self, host: str, port: int = 0, family: int = socket.AF_INET
    ) -> list[dict]:
        addresses = self._pinned.get(_normalise_host(host))
        if not addresses:
            raise OSError(f"host {host!r} was not validated for this fetch")
        return [
            {
                "hostname": host,
                "host": literal,
                "port": port,
                "family": socket.AF_INET6 if ":" in literal else socket.AF_INET,
                "proto": 0,
                "flags": 0,
            }
            for literal in addresses
        ]

    async def close(self) -> None:
        return None


def _forbidden() -> Response:
    return error_response(403, "URL_DESTINATION_FORBIDDEN", "image URL destination")


def _malformed() -> Response:
    return error_response(400, "INVALID_URL", "image URL is malformed")


def _normalise_host(host: str) -> Optional[str]:
    try:
        if not host.isascii():
            host = idna.uts46_remap(host, std3_rules=False)
        host = host.lower().rstrip(".")
        if host.isascii():
            host = host.encode("idna").decode("ascii")
        else:
            try:
                host = idna.encode(host).decode("ascii")
            except idna.IDNAError:
                host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return None
    if "%" in host or _CONTROL_OR_SPACE.search(host):
        return None
    return _canonical_ip_literal(host)


def _canonical_ip_literal(host: str) -> Optional[str]:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        try:
            socket.inet_aton(host)
        except OSError:
            return host
        # A spelling the OS resolver reads as an IPv4 address, e.g. 0x08.8.8.8.
        return None
    return str(getattr(address, "ipv4_mapped", None) or address)


@functools.lru_cache(maxsize=8)
def _normalised_hosts(hosts: frozenset[str]) -> frozenset[str]:
    return frozenset(_normalise_host(host) or host for host in hosts)


def _check_sendable_credentials(url: URL) -> None:
    user = url.user or ""
    if ":" in user:
        raise ValueError("user name contains a colon")
    f"{user}:{url.password or ''}".encode("latin-1")


def _has_unsafe_authority(url: str) -> bool:
    # urlsplit drops tabs and newlines, so look at the authority as written.
    return bool(_CONTROL_OR_SPACE.search(_AUTHORITY.match(url.partition("//")[2])[0]))


def _redirect_target(current: str, location: str) -> str:
    if _HAS_AUTHORITY.match(location) and _has_unsafe_authority(location):
        raise ValueError("redirect authority contains a control character or space")
    return urljoin(current, location)


def _split_url(url: str) -> tuple[Optional[SplitResult], Optional[str]]:
    if _has_unsafe_authority(url):
        return None, None
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError for a malformed port
        client_url = URL(url)
        if parts.username is not None:
            _check_sendable_credentials(client_url)
    except ValueError:
        return None, None
    return parts, _normalise_host(parts.hostname or "")


async def _ensure_destination_allowed(
    url: str,
    *,
    destination_policy: Optional[DestinationPolicy] = None,
) -> tuple[Optional[tuple[str, list[str]]], Optional[Response]]:
    """Validate a URL's scheme and destination.

    Returns ``((host, addresses), None)`` — the addresses the connection must
    be pinned to — or ``(None, error)``.
    """
    if destination_policy is not None:
        parts, host = _split_url(url)
        if host is None:
            return None, _malformed()
        if parts.scheme not in ("http", "https") or not host:
            return None, error_response(
                502, "URL_FETCH_FAILED", "fetching image URL failed"
            )

        return await _resolve_destination(
            host, skip_address_check=configuration.ALLOW_URL_TO_NON_GLOBAL_ADDRESSES
        )

    if not url.startswith(("http://", "https://")):
        return None, error_response(
            400, "INVALID_URL", "image URL must start with http:// or https://"
        )
    parts, host = _split_url(url)
    if host is None:
        return None, _malformed()
    if not host:
        return None, error_response(400, "INVALID_URL", "image URL has no host")
    if parts.scheme != "https" and not configuration.ALLOW_NON_HTTPS_URL_INPUT:
        return None, error_response(
            400, "INVALID_URL", "image URL must start with https://"
        )
    if (
        not _extract_domain(f"[{host}]" if ":" in host else host).fqdn
        and not configuration.ALLOW_URL_INPUT_WITHOUT_FQDN
    ):
        return None, error_response(
            400, "INVALID_URL", "image URL host must be a domain name"
        )

    blocked = configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT
    if blocked and host in _normalised_hosts(blocked):
        return None, _forbidden()

    allowed = configuration.WHITELISTED_DESTINATIONS_FOR_URL_INPUT
    if allowed is not None and host not in _normalised_hosts(allowed):
        return None, _forbidden()
    # An operator allowlist entry and the non-global opt-in skip the address
    # check — never the pinning.
    skip_address_check = (
        allowed is not None or configuration.ALLOW_URL_TO_NON_GLOBAL_ADDRESSES
    )

    return await _resolve_destination(host, skip_address_check=skip_address_check)


async def _resolve_destination(
    host: str, *, skip_address_check: bool
) -> tuple[Optional[tuple[str, list[str]]], Optional[Response]]:
    try:
        addresses = await resolve_host(host)
    except (socket.gaierror, OSError) as exc:
        logger.warning("Resolving image URL host failed: %s", exc)
        addresses = []
    if not addresses:
        return None, error_response(
            502, "URL_FETCH_FAILED", "fetching image URL failed"
        )
    if not skip_address_check and not all(_is_global_address(a) for a in addresses):
        # Loopback / RFC1918 / link-local (169.254.169.254) / reserved.
        return None, _forbidden()
    return (host, addresses), None


async def fetch_image_from_url(
    url: str,
    _budget: Optional[dict] = None,
    *,
    destination_policy: Optional[DestinationPolicy] = None,
) -> tuple[Optional[bytes], Optional[Response]]:
    """Fetch image bytes from a URL. Returns (bytes, None) or (None, error).

    Redirects are followed manually so every hop passes the same destination
    check; the body is read in chunks and both the per-fetch cap and the shared
    ``_budget`` are enforced while streaming, so a response without
    Content-Length cannot buffer unbounded before the check.

    Every hop's connection is pinned to the addresses its check validated, so
    the connect cannot land somewhere the check never saw.
    """
    if configuration.OFFLINE_MODE or not configuration.ALLOW_URL_INPUT:
        return None, error_response(
            403,
            "URL_INPUT_DISABLED",
            "loading images from URLs is disabled on this server",
        )

    timeout = aiohttp.ClientTimeout(total=URL_FETCH_TIMEOUT_S)
    current = url
    pinned: dict[str, list[str]] = {}
    try:
        connector = aiohttp.TCPConnector(
            resolver=_PinnedResolver(pinned), use_dns_cache=False
        )
        async with asyncio.timeout(URL_FETCH_TIMEOUT_S), aiohttp.ClientSession(
            timeout=timeout,
            connector=connector,
            max_line_size=_MAX_HEADER_LINE_BYTES,
            max_field_size=_MAX_HEADER_LINE_BYTES,
        ) as session:
            for _ in range(_fetch_attempts(destination_policy)):
                validated, destination_error = await _ensure_destination_allowed(
                    current, destination_policy=destination_policy
                )
                if destination_error is not None:
                    destination_error.failed_url = current
                    return None, destination_error
                host, addresses = validated
                pinned[host] = addresses
                async with session.get(current, allow_redirects=False) as resp:
                    location = resp.headers.get("location")
                    if _is_redirect(resp, destination_policy):
                        if not location:
                            return None, error_response(
                                502,
                                "URL_FETCH_FAILED",
                                "fetching image URL failed",
                            )
                        try:
                            current = _redirect_target(current, location)
                        except ValueError:
                            return None, _malformed()
                        if (
                            destination_policy is not None
                            and destination_policy.validate_redirect is not None
                        ):
                            current, redirect_error = (
                                destination_policy.validate_redirect(current)
                            )
                            if redirect_error is not None:
                                return None, redirect_error
                        continue
                    if resp.status != 200 and (
                        destination_policy is None or resp.status >= 400
                    ):
                        status_error = error_response(
                            502,
                            "URL_FETCH_FAILED",
                            f"fetching image URL returned status {resp.status}",
                        )
                        status_error.failed_url = current
                        status_error.upstream_status = resp.status
                        status_error.upstream_reason = resp.reason
                        return None, status_error
                    content_length = resp.content_length or 0
                    if content_length > URL_FETCH_MAX_BYTES:
                        return None, error_response(
                            413,
                            "URL_IMAGE_TOO_LARGE",
                            f"image at URL exceeds {URL_FETCH_MAX_BYTES // (1024*1024)}MB limit",
                        )
                    data = bytearray()
                    async for chunk in resp.content.iter_chunked(_CHUNK_BYTES):
                        data.extend(chunk)
                        if len(data) > URL_FETCH_MAX_BYTES:
                            return None, error_response(
                                413,
                                "URL_IMAGE_TOO_LARGE",
                                f"image at URL exceeds {URL_FETCH_MAX_BYTES // (1024*1024)}MB limit",
                            )
                        if _budget is not None:
                            _budget["left"] -= len(chunk)
                            if _budget["left"] < 0:
                                return None, error_response(
                                    413,
                                    "PAYLOAD_TOO_LARGE",
                                    "combined size of images at URLs exceeds "
                                    f"{configuration.MAX_BODY_BYTES} byte limit",
                                )
                    return bytes(data), None
            return None, error_response(
                502, "URL_FETCH_FAILED", "too many redirects fetching image URL"
            )
    except asyncio.TimeoutError:
        return None, error_response(
            504,
            "URL_FETCH_TIMEOUT",
            f"fetching image URL timed out after {URL_FETCH_TIMEOUT_S}s",
        )
    except aiohttp.ClientError as exc:
        logger.warning("Fetching image URL failed: %s", exc)
        return None, error_response(
            502, "URL_FETCH_FAILED", f"fetching image URL failed"
        )


_SINK_CHUNK_BYTES = 1024 * 1024


async def fetch_to_sink(
    url: str,
    *,
    sink: Callable[[bytes], object],
    max_bytes: Optional[int],
    timeout_s: Optional[float],
    destination_policy: Optional[DestinationPolicy] = None,
) -> Optional[Response]:
    """Stream the body at ``url`` into ``sink`` one chunk at a time.

    Runs the URL-input gate, the per-hop destination check, the manual
    redirect walk and the pinned connection of :func:`fetch_image_from_url`,
    but never holds the body: each chunk goes to ``sink`` as it arrives.
    ``max_bytes`` caps what reaches the sink, checked before every write;
    ``timeout_s`` bounds the connection and then each read, not the whole
    download, which the cap bounds.

    Args:
        url: Address of the body to stream.
        sink: Called with each non-empty chunk, in order.
        max_bytes: Most bytes the sink may receive; ``None`` lifts the cap.
        timeout_s: Seconds allowed for the connection and for each read;
            ``None`` waits without limit.
        destination_policy: Rules of a caller that checks the URL itself.

    Returns:
        ``None`` once the whole body reached the sink, or the error response.
    """
    if configuration.OFFLINE_MODE or not configuration.ALLOW_URL_INPUT:
        return error_response(
            403,
            "URL_INPUT_DISABLED",
            "loading content from URLs is disabled on this server",
        )

    timeout = aiohttp.ClientTimeout(
        total=None, sock_connect=timeout_s, sock_read=timeout_s
    )
    current = url
    pinned: dict[str, list[str]] = {}
    try:
        connector = aiohttp.TCPConnector(
            resolver=_PinnedResolver(pinned), use_dns_cache=False
        )
        async with aiohttp.ClientSession(
            timeout=timeout,
            connector=connector,
            max_line_size=_MAX_HEADER_LINE_BYTES,
            max_field_size=_MAX_HEADER_LINE_BYTES,
        ) as session:
            for _ in range(_fetch_attempts(destination_policy)):
                validated, destination_error = await _ensure_destination_allowed(
                    current, destination_policy=destination_policy
                )
                if destination_error is not None:
                    destination_error.failed_url = current
                    return destination_error
                host, addresses = validated
                pinned[host] = addresses
                async with session.get(current, allow_redirects=False) as resp:
                    location = resp.headers.get("location")
                    if _is_redirect(resp, destination_policy):
                        if not location:
                            return error_response(
                                502, "URL_FETCH_FAILED", "fetching URL failed"
                            )
                        try:
                            current = _redirect_target(current, location)
                        except ValueError:
                            return _malformed()
                        if (
                            destination_policy is not None
                            and destination_policy.validate_redirect is not None
                        ):
                            current, redirect_error = (
                                destination_policy.validate_redirect(current)
                            )
                            if redirect_error is not None:
                                return redirect_error
                        continue
                    if resp.status != 200 and (
                        destination_policy is None or resp.status >= 400
                    ):
                        return error_response(
                            502,
                            "URL_FETCH_FAILED",
                            f"fetching URL returned status {resp.status}",
                        )
                    content_length = resp.content_length or 0
                    if max_bytes is not None and content_length > max_bytes:
                        return _content_too_large(max_bytes)
                    total = 0
                    async for chunk in resp.content.iter_chunked(_SINK_CHUNK_BYTES):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if max_bytes is not None and total > max_bytes:
                            return _content_too_large(max_bytes)
                        sink(chunk)
                    return None
            return error_response(
                502, "URL_FETCH_FAILED", "too many redirects fetching URL"
            )
    except asyncio.TimeoutError:
        return error_response(
            504, "URL_FETCH_TIMEOUT", f"fetching URL timed out after {timeout_s}s"
        )
    except aiohttp.ClientError as exc:
        logger.warning("Fetching URL failed: %s", exc)
        return error_response(502, "URL_FETCH_FAILED", "fetching URL failed")


def _content_too_large(max_bytes: int) -> Response:
    return error_response(
        413, "URL_CONTENT_TOO_LARGE", f"content at URL exceeds {max_bytes} byte limit"
    )
