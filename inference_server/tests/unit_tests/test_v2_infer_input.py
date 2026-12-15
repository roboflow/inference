"""Unit tests for v2 infer input extraction (multipart, JSON+base64, raw, batch)."""

from __future__ import annotations

import asyncio
import base64

import pytest

# Minimal JPEG (smallest valid JPEG — JFIF header + EOI)
_JPEG = bytes(
    [
        0xFF,
        0xD8,
        0xFF,
        0xE0,
        0x00,
        0x10,
        0x4A,
        0x46,
        0x49,
        0x46,
        0x00,
        0x01,
        0x01,
        0x00,
        0x00,
        0x01,
        0x00,
        0x01,
        0x00,
        0x00,
        0xFF,
        0xD9,
    ]
)


class _FakeUploadFile:
    def __init__(self, data: bytes):
        self._data = data

    async def read(self) -> bytes:
        return self._data


class _FakeRequest:
    def __init__(
        self, content_type: str = "", body: bytes = b"", form_data=None, json_body=None
    ):
        self.headers = {"content-type": content_type}
        self._body = body
        self._form_data = form_data
        self._json_body = json_body

    async def form(self):
        return self._form_data or _FakeFormData({})

    async def json(self):
        if self._json_body is not None:
            return self._json_body
        raise ValueError("no json")

    async def stream(self):
        if self._body:
            yield self._body


class _FakeFormData(dict):
    def multi_items(self):
        for k, v in self.items():
            if isinstance(v, list):
                for item in v:
                    yield k, item
            else:
                yield k, v


@pytest.fixture(autouse=True)
def _non_global_url_destinations_refused(monkeypatch):
    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_TO_NON_GLOBAL_ADDRESSES", False
    )


# ---------------------------------------------------------------------------
# Single-image tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_raw_body():
    from inference_server.framework.input_parsers import extract_images_and_params

    req = _FakeRequest(content_type="image/jpeg", body=_JPEG)
    imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 1
    assert imgs[0] == _JPEG
    assert params == {}


@pytest.mark.asyncio
async def test_multipart_form_single():
    from inference_server.framework.input_parsers import extract_images_and_params

    form = _FakeFormData({"image": _FakeUploadFile(_JPEG), "confidence": "0.5"})
    req = _FakeRequest(content_type="multipart/form-data", form_data=form)
    imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 1
    assert imgs[0] == _JPEG
    assert params["confidence"] == "0.5"


@pytest.mark.asyncio
async def test_multipart_form_with_inputs_json():
    from inference_server.framework.input_parsers import extract_images_and_params

    form = _FakeFormData(
        {
            "image": _FakeUploadFile(_JPEG),
            "inputs": '{"confidence": 0.3, "iou": 0.5}',
        }
    )
    req = _FakeRequest(content_type="multipart/form-data", form_data=form)
    imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 1
    assert params["confidence"] == 0.3
    assert params["iou"] == 0.5


@pytest.mark.asyncio
async def test_multipart_form_missing_image_passes_through_params():
    # Zero image parts is legal at the extractor layer (params-only requests);
    # each handler-family parser enforces its own image requirement.
    from inference_server.framework.input_parsers import extract_images_and_params

    form = _FakeFormData({"confidence": "0.5"})
    req = _FakeRequest(content_type="multipart/form-data", form_data=form)
    imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert imgs == []
    assert params["confidence"] == "0.5"


@pytest.mark.asyncio
async def test_json_base64_single():
    from inference_server.framework.input_parsers import extract_images_and_params

    b64 = base64.b64encode(_JPEG).decode()
    body = {"inputs": {"image": {"type": "base64", "value": b64}, "confidence": 0.5}}
    req = _FakeRequest(content_type="application/json", json_body=body)
    imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 1
    assert imgs[0] == _JPEG
    assert params["confidence"] == 0.5


@pytest.mark.asyncio
async def test_json_missing_image():
    from inference_server.framework.input_parsers import extract_images_and_params

    body = {"inputs": {"confidence": 0.5}}
    req = _FakeRequest(content_type="application/json", json_body=body)
    imgs, params, err = await extract_images_and_params(req)
    assert err is not None
    assert err.status_code == 400


@pytest.mark.asyncio
async def test_json_invalid_base64():
    from inference_server.framework.input_parsers import extract_images_and_params

    body = {
        "inputs": {"image": {"type": "base64", "value": "!!!===not valid base64===!!!"}}
    }
    req = _FakeRequest(content_type="application/json", json_body=body)
    imgs, params, err = await extract_images_and_params(req)
    # base64.b64decode is lenient — no crash is the requirement
    assert err is None or err.status_code == 400


# ---------------------------------------------------------------------------
# Batch tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multipart_form_batch():
    from inference_server.framework.input_parsers import extract_images_and_params

    jpeg2 = _JPEG + b"\x00"  # slightly different
    form = _FakeFormData({"image": [_FakeUploadFile(_JPEG), _FakeUploadFile(jpeg2)]})
    req = _FakeRequest(content_type="multipart/form-data", form_data=form)
    imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 2
    assert imgs[0] == _JPEG
    assert imgs[1] == jpeg2


@pytest.mark.asyncio
async def test_json_base64_batch():
    from inference_server.framework.input_parsers import extract_images_and_params

    b64 = base64.b64encode(_JPEG).decode()
    body = {
        "inputs": {
            "image": [
                {"type": "base64", "value": b64},
                {"type": "base64", "value": b64},
            ]
        }
    }
    req = _FakeRequest(content_type="application/json", json_body=body)
    imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 2


# ---------------------------------------------------------------------------
# URL fetch tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_image_from_url_invalid_scheme():
    from inference_server.framework.input_parsers import fetch_image_from_url

    _, err = await fetch_image_from_url("ftp://example.com/image.jpg")
    assert err is not None
    assert err.status_code == 400


@pytest.mark.asyncio
async def test_fetch_image_from_url_bad_domain(monkeypatch):
    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    _, err = await fetch_image_from_url(
        "https://this-domain-does-not-exist-12345.invalid/img.jpg"
    )
    assert err is not None
    assert err.status_code in (502, 504)


class _FakeContent:
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    def iter_chunked(self, size: int):
        return self._aiter()

    async def _aiter(self):
        for chunk in self._chunks:
            yield chunk


class _FakeResp:
    def __init__(
        self, chunks: list[bytes], content_length=None, status=200, headers=None
    ):
        self.status = status
        self.reason = None
        self.content_length = content_length
        self.content = _FakeContent(chunks)
        self.headers = headers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _FakeSession:
    def __init__(self, resp, redirects=None):
        self._resp = resp
        self._redirects = dict(redirects or {})
        self.requested: list[str] = []

    def get(self, url, allow_redirects=True):
        self.requested.append(url)
        location = self._redirects.get(url)
        if location is not None:
            return _FakeResp([], status=302, headers={"location": location})
        return self._resp

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


def _patch_public_dns(addresses=("93.184.216.34",)):
    from unittest.mock import patch

    async def _resolve(host: str):
        return list(addresses)

    return patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host", _resolve
    )


def _patch_http(chunks: list[bytes], content_length=None, redirects=None):
    """Patch aiohttp AND DNS: every unit test here must stay off the network."""
    import contextlib
    from unittest.mock import patch

    resp = _FakeResp(chunks, content_length=content_length)
    session = _FakeSession(resp, redirects=redirects)

    @contextlib.contextmanager
    def _both():
        with _patch_public_dns(), patch(
            "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
            return_value=session,
        ):
            yield session

    return _both()


@pytest.mark.asyncio
async def test_fetch_image_from_url_chunked_over_cap_413():
    """No Content-Length on the response: cap must fire while streaming."""
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"x" * 8] * 10), patch(
        "inference_server.framework.input_parsers.url_fetch.URL_FETCH_MAX_BYTES", 16
    ):
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
    assert data is None
    assert err.status_code == 413


@pytest.mark.asyncio
async def test_fetch_image_from_url_status_failure_carries_the_upstream_answer():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    resp = _FakeResp([], status=404)
    resp.reason = "Not Found"
    with _patch_public_dns(), patch(
        "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
        return_value=_FakeSession(resp),
    ):
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
    assert data is None
    assert (
        err.status_code,
        err.failed_url,
        err.upstream_status,
        err.upstream_reason,
    ) == (502, "https://example.com/img.jpg", 404, "Not Found")


@pytest.mark.asyncio
async def test_fetch_images_from_urls_too_many_urls_400():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_images_from_urls

    with patch(
        "inference_server.configuration.MAX_IMAGES_PER_REQUEST",
        2,
    ):
        images, err = await fetch_images_from_urls(
            ["https://e.com/1.jpg", "https://e.com/2.jpg", "https://e.com/3.jpg"]
        )
    assert images is None
    assert err.status_code == 400


@pytest.mark.asyncio
async def test_fetch_images_from_urls_aggregate_over_budget_413():
    """Each URL is under the per-fetch cap but the sum exceeds the budget."""
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_images_from_urls

    with _patch_http([b"x" * 8]), patch(
        "inference_server.framework.input_parsers.url_fetch.configuration.MAX_BODY_BYTES",
        20,
    ):
        images, err = await fetch_images_from_urls(
            ["https://e.com/1.jpg", "https://e.com/2.jpg", "https://e.com/3.jpg"]
        )
    assert images is None
    assert err.status_code == 413


@pytest.mark.asyncio
async def test_fetch_images_from_urls_under_limits_ok():
    from inference_server.framework.input_parsers import fetch_images_from_urls

    with _patch_http([b"x" * 8]):
        images, err = await fetch_images_from_urls(
            ["https://e.com/1.jpg", "https://e.com/2.jpg"]
        )
    assert err is None
    assert images == [b"x" * 8, b"x" * 8]


# ---------------------------------------------------------------------------
# URL destination guarding (SSRF)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.9.9",
        "192.168.0.5",
        "169.254.169.254",  # cloud instance metadata
        "0.0.0.0",
        "::1",
        "fd00::1",
        "::ffff:127.0.0.1",  # IPv4-mapped loopback
    ],
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_rejects_non_global_destination(
    monkeypatch, address
):
    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    with _patch_public_dns((address,)):
        data, err = await fetch_image_from_url("https://internal.example/img.jpg")
    assert data is None
    assert err.status_code == 403


@pytest.mark.asyncio
async def test_fetch_image_from_url_rejects_when_any_address_is_internal(monkeypatch):
    """Split-horizon DNS answers must not slip through on one public entry."""
    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    with _patch_public_dns(("93.184.216.34", "127.0.0.1")):
        data, err = await fetch_image_from_url("https://mixed.example/img.jpg")
    assert data is None
    assert err.status_code == 403


@pytest.mark.asyncio
async def test_fetch_image_from_url_allows_public_destination():
    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"x" * 8]):
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
    assert err is None
    assert data == b"x" * 8


@pytest.mark.parametrize(
    "url,description",
    [
        ("http://example.com/img.jpg", "image URL must start with https://"),
        ("http://169.254.169.254/latest", "image URL must start with https://"),
        ("https://93.184.216.34/img.jpg", "image URL host must be a domain name"),
        ("https://localhost/img.jpg", "image URL host must be a domain name"),
    ],
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_refuses_non_https_and_bare_host_urls(
    url, description
):
    import json

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"x" * 8]) as session:
        data, err = await fetch_image_from_url(url)

    assert data is None
    assert err.status_code == 400
    assert json.loads(err.body) == {
        "error_code": "INVALID_URL",
        "description": description,
    }
    assert session.requested == []


@pytest.mark.parametrize(
    "url",
    ["http://example.com/img.jpg", "https://93.184.216.34/img.jpg"],
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_fetches_non_https_and_bare_ip_urls_when_allowed(
    monkeypatch, url
):
    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_NON_HTTPS_URL_INPUT", True
    )
    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    with _patch_http([b"x" * 8]) as session:
        data, err = await fetch_image_from_url(url)

    assert err is None
    assert data == b"x" * 8
    assert session.requested == [url]


@pytest.mark.asyncio
async def test_fetch_image_from_url_refuses_a_redirect_to_non_https():
    from inference_server.framework.input_parsers import fetch_image_from_url

    redirects = {"https://example.com/img.jpg": "http://example.com/img.jpg"}
    with _patch_http([b"x" * 8], redirects=redirects) as session:
        data, err = await fetch_image_from_url("https://example.com/img.jpg")

    assert data is None
    assert err.status_code == 400
    assert session.requested == ["https://example.com/img.jpg"]


@pytest.mark.asyncio
async def test_fetch_image_from_url_validates_hops_whatever_the_redirect_setting(
    monkeypatch,
):
    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.VALIDATE_IMAGE_URL_REDIRECTS", False
    )
    monkeypatch.setattr(
        "inference_server.configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({"blocked.example.com"}),
    )
    redirects = {"https://example.com/img.jpg": "https://blocked.example.com/img.jpg"}

    with _patch_http([b"x" * 8], redirects=redirects) as session:
        data, err = await fetch_image_from_url("https://example.com/img.jpg")

    assert data is None
    assert err.status_code == 403
    assert session.requested == ["https://example.com/img.jpg"]


@pytest.mark.asyncio
async def test_fetch_image_from_url_revalidates_redirect_hops(monkeypatch):
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_NON_HTTPS_URL_INPUT", True
    )
    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    async def _resolve(host: str):
        return ["127.0.0.1"] if host == "metadata.internal" else ["93.184.216.34"]

    resp = _FakeResp([b"secret"])
    session = _FakeSession(
        resp,
        redirects={"https://example.com/img.jpg": "http://metadata.internal/creds"},
    )
    with patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host", _resolve
    ), patch(
        "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
        return_value=session,
    ):
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
    assert data is None
    assert err.status_code == 403
    # The internal URL was never requested.
    assert session.requested == ["https://example.com/img.jpg"]


@pytest.mark.asyncio
async def test_fetch_image_from_url_follows_allowed_redirect():
    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http(
        [b"ok"],
        redirects={"https://example.com/img.jpg": "https://cdn.example.com/img.jpg"},
    ) as session:
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
    assert err is None
    assert data == b"ok"
    assert session.requested == [
        "https://example.com/img.jpg",
        "https://cdn.example.com/img.jpg",
    ]


@pytest.mark.asyncio
async def test_fetch_image_from_url_bounds_redirect_chain():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    hops = {
        f"https://example.com/{i}": f"https://example.com/{i + 1}" for i in range(50)
    }
    with _patch_http([b"ok"], redirects=hops), patch(
        "inference_server.configuration.MAX_IMAGE_URL_REDIRECTS", 2
    ) as _:
        data, err = await fetch_image_from_url("https://example.com/0")
    assert data is None
    assert err.status_code == 502


@pytest.mark.asyncio
async def test_fetch_image_from_url_allowlist_permits_internal_host(monkeypatch):
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    with _patch_http([b"ok"]), patch(
        "inference_server.configuration.WHITELISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({"images.internal"}),
    ):
        data, err = await fetch_image_from_url("https://images.internal/img.jpg")
    assert err is None
    assert data == b"ok"


@pytest.mark.asyncio
async def test_fetch_image_from_url_allowlist_rejects_other_hosts():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"ok"]), patch(
        "inference_server.configuration.WHITELISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({"images.internal"}),
    ):
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
    assert data is None
    assert err.status_code == 403


@pytest.mark.asyncio
async def test_fetch_image_from_url_blocklist_rejects_public_host():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"ok"]), patch(
        "inference_server.configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({"example.com"}),
    ):
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
    assert data is None
    assert err.status_code == 403


@pytest.mark.asyncio
async def test_fetch_image_from_url_non_global_opt_in(monkeypatch):
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_NON_HTTPS_URL_INPUT", True
    )
    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    with _patch_http([b"ok"]), patch(
        "inference_server.configuration.ALLOW_URL_TO_NON_GLOBAL_ADDRESSES", True
    ), _patch_public_dns(("127.0.0.1",)):
        data, err = await fetch_image_from_url("http://localhost/img.jpg")
    assert err is None
    assert data == b"ok"


@pytest.mark.asyncio
async def test_fetch_images_from_urls_allow_url_input_disabled():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_images_from_urls

    async def _resolve_should_not_reach(host: str):
        raise AssertionError("must not resolve")

    with patch("inference_server.configuration.ALLOW_URL_INPUT", False), patch(
        "inference_server.configuration.OFFLINE_MODE", False
    ), patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host",
        _resolve_should_not_reach,
    ):
        images, err = await fetch_images_from_urls(["https://example.com/a.jpg"])
    assert images is None
    assert err is not None
    assert err.status_code == 403


@pytest.mark.asyncio
async def test_fetch_images_from_urls_offline_mode_enabled():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_images_from_urls

    async def _resolve_should_not_reach(host: str):
        raise AssertionError("must not resolve")

    with patch("inference_server.configuration.OFFLINE_MODE", True), patch(
        "inference_server.configuration.ALLOW_URL_INPUT", True
    ), patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host",
        _resolve_should_not_reach,
    ):
        images, err = await fetch_images_from_urls(["https://example.com/a.jpg"])
    assert images is None
    assert err is not None
    assert err.status_code == 403


class _SlowResp(_FakeResp):
    def __init__(self, delay_s: float, location=None):
        super().__init__(
            [b"ok"],
            status=302 if location else 200,
            headers={"location": location} if location else None,
        )
        self._delay_s = delay_s

    async def __aenter__(self):
        await asyncio.sleep(self._delay_s)
        return self


class _SlowHopsSession(_FakeSession):
    def __init__(self, redirects: dict, delay_s: float):
        super().__init__(None, redirects=redirects)
        self._delay_s = delay_s

    def get(self, url, allow_redirects=True):
        self.requested.append(url)
        return _SlowResp(self._delay_s, location=self._redirects.get(url))


@pytest.mark.parametrize(
    "dns_delay_s,http_delay_s", [(0.4, 0.0), (0.0, 0.4), (0.2, 0.2)]
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_one_deadline_covers_dns_and_every_hop(
    monkeypatch, dns_delay_s, http_delay_s
):
    import json
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    async def _slow_resolve(host: str):
        await asyncio.sleep(dns_delay_s)
        return ["93.184.216.34"]

    monkeypatch.setattr(
        "inference_server.framework.input_parsers.url_fetch.URL_FETCH_TIMEOUT_S", 1.0
    )
    session = _SlowHopsSession(
        {
            "https://example.com/0": "https://example.com/1",
            "https://example.com/1": "https://example.com/2",
        },
        http_delay_s,
    )
    with patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host",
        _slow_resolve,
    ), patch(
        "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
        return_value=session,
    ):
        data, err = await fetch_image_from_url("https://example.com/0")

    assert data is None
    assert err.status_code == 504
    assert json.loads(err.body) == {
        "error_code": "URL_FETCH_TIMEOUT",
        "description": "fetching image URL timed out after 1.0s",
    }


_MALFORMED_URLS = [
    "https://[",
    "http://[::1/img.jpg",
    "https://example.com:abc/img.jpg",
    "https://a..example.com/img.jpg",
    f"https://{'a' * 64}.example.com/img.jpg",
    "http://8.8.8.8\x00.example.com/img.jpg",
    "https://8.8.8.8\x00.example.com/img.jpg",
    "https://exa\x01mple.com/img.jpg",
    "https://example.com\x7f/img.jpg",
    "https://exa\tmple.com/img.jpg",
    "https://exa\nmple.com/img.jpg",
    "https://exa mple.com/img.jpg",
    "https://exa\u00a0mple.com/img.jpg",
    "https://example.com\u00ad/img.jpg",
]


@pytest.mark.parametrize("url", _MALFORMED_URLS)
@pytest.mark.asyncio
async def test_fetch_image_from_url_refuses_a_malformed_url_as_invalid(
    monkeypatch, url
):
    import json

    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_NON_HTTPS_URL_INPUT", True
    )
    with _patch_http([b"ok"]) as session:
        data, err = await fetch_image_from_url(url)

    assert data is None
    assert err.status_code == 400
    assert json.loads(err.body)["error_code"] == "INVALID_URL"
    assert session.requested == []


@pytest.mark.parametrize("location", _MALFORMED_URLS)
@pytest.mark.asyncio
async def test_fetch_image_from_url_refuses_a_malformed_redirect_as_invalid(
    monkeypatch, location
):
    import json

    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_NON_HTTPS_URL_INPUT", True
    )
    with _patch_http(
        [b"ok"], redirects={"https://example.com/img.jpg": location}
    ) as session:
        data, err = await fetch_image_from_url("https://example.com/img.jpg")

    assert data is None
    assert err.status_code == 400
    assert json.loads(err.body)["error_code"] == "INVALID_URL"
    assert session.requested == ["https://example.com/img.jpg"]


@pytest.mark.parametrize("location", _MALFORMED_URLS)
@pytest.mark.asyncio
async def test_fetch_to_sink_refuses_a_malformed_redirect_as_invalid(location):
    import json

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_http(
        [b"ok"], redirects={"https://example.com/clip.mp4": location}
    ) as session:
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error.status_code == 400
    assert json.loads(error.body)["error_code"] == "INVALID_URL"
    assert session.requested == ["https://example.com/clip.mp4"]
    assert received == []


@pytest.mark.parametrize(
    "location", ["/a//b c.jpg", "/r?u=//x y", "//example.com/a b.jpg"]
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_follows_a_redirect_with_a_space_after_a_double_slash(
    location,
):
    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"ok"], redirects={"https://example.com/img.jpg": location}):
        data, err = await fetch_image_from_url("https://example.com/img.jpg")

    assert err is None
    assert data == b"ok"


@pytest.mark.parametrize("host", ["i\u2764.ws", "\u2603.net"])
@pytest.mark.asyncio
async def test_fetch_image_from_url_fetches_a_host_only_idna2003_encodes(host):
    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"ok"]):
        data, err = await fetch_image_from_url(f"https://{host}/img.jpg")

    assert err is None
    assert data == b"ok"


_EQUIVALENT_HOSTS = [
    ("example.com", "example.com."),
    ("example.com.", "example.com"),
    ("exämple.com", "xn--exmple-cua.com"),
    ("xn--exmple-cua.com", "exämple.com"),
    ("EXÄMPLE.com.", "xn--exmple-cua.com"),
    ("xn--strae-oqa.de", "straße.de"),
    ("example.com\u3002", "example.com"),
    ("example.com\uff0e", "example.com"),
    ("example.com\uff61", "example.com"),
    ("example.com", "example.com\u3002"),
    ("example.com", "example.com\uff0e"),
    ("example.com", "example.com\uff61"),
    ("example.com..", "example.com"),
    ("example.com", "example.com.."),
]


@pytest.mark.parametrize("listed,requested", _EQUIVALENT_HOSTS)
@pytest.mark.asyncio
async def test_fetch_image_from_url_blocklist_matches_equivalent_host_forms(
    listed, requested
):
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"ok"]) as session, patch(
        "inference_server.configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({listed.lower()}),
    ):
        data, err = await fetch_image_from_url(f"https://{requested}/img.jpg")
    assert data is None
    assert err.status_code == 403
    assert session.requested == []


@pytest.mark.parametrize("listed,requested", _EQUIVALENT_HOSTS)
@pytest.mark.asyncio
async def test_fetch_image_from_url_allowlist_matches_equivalent_host_forms(
    listed, requested
):
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"ok"]), patch(
        "inference_server.configuration.WHITELISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({listed.lower()}),
    ):
        data, err = await fetch_image_from_url(f"https://{requested}/img.jpg")
    assert err is None
    assert data == b"ok"


@pytest.mark.parametrize(
    "url,connect_host",
    [
        ("https://example.com./img.jpg", "example.com."),
        ("https://exämple.com/img.jpg", "xn--exmple-cua.com"),
        ("https://straße.de/img.jpg", "xn--strae-oqa.de"),
    ],
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_pins_the_host_aiohttp_connects_to(
    url, connect_host
):
    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_pinning([["93.184.216.34"], ["169.254.169.254"]]) as captured:
        data, err = await fetch_image_from_url(url)
        assert err is None
        resolved = await captured["resolver"].resolve(connect_host, 443)

    assert [entry["host"] for entry in resolved] == ["93.184.216.34"]


@pytest.mark.parametrize(
    "host",
    [
        "example.com",
        "EXAMPLE.com",
        "example.com.",
        "example.com..",
        "example.com\u3002",
        "example.com\uff0e",
        "example.com\uff61",
        "example.com\u3002.",
        "\uff45\uff58\uff41\uff4d\uff50\uff4c\uff45.com",
        "exämple.com",
        "EXÄMPLE.com\u3002",
        "xn--exmple-cua.com",
        "straße.de",
        "2606:4700:4700:0:0:0:0:1111",
        "2606:4700:4700::ABCD",
        "::ffff:808:808",
        "8.8.8.8",
    ],
)
def test_host_normalisation_is_idempotent(host):
    from inference_server.framework.input_parsers.url_fetch import _normalise_host

    once = _normalise_host(host)

    assert once is not None
    assert once.isascii()
    assert _normalise_host(once) == once


@pytest.mark.parametrize(
    "host",
    ["example.com\u3002", "example.com\uff0e", "example.com\uff61", "example.com.."],
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_pins_the_validated_key_for_separator_forms(host):
    from unittest.mock import patch

    from yarl import URL

    from inference_server.framework.input_parsers import fetch_image_from_url

    url = f"https://{host}/img.jpg"
    resolved_hosts = []

    async def _resolve(name: str):
        resolved_hosts.append(name)
        return ["93.184.216.34"]

    with _patch_pinning([]) as captured, patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host", _resolve
    ):
        data, err = await fetch_image_from_url(url)
        assert err is None
        resolved = await captured["resolver"].resolve(URL(url).raw_host, 443)

    assert resolved_hosts == ["example.com"]
    assert [entry["host"] for entry in resolved] == ["93.184.216.34"]


_EQUIVALENT_IP_HOSTS = [
    ("2606:4700:4700::1111", "[2606:4700:4700:0:0:0:0:1111]"),
    ("2606:4700:4700:0:0:0:0:1111", "[2606:4700:4700::1111]"),
    ("2606:4700:4700::1111", "[2606:4700:4700:0000::1111]"),
    ("2606:4700:4700::abcd", "[2606:4700:4700::ABCD]"),
    ("8.8.8.8", "[::ffff:8.8.8.8]"),
    ("8.8.8.8", "[::ffff:808:808]"),
    ("::ffff:8.8.8.8", "8.8.8.8"),
]


@pytest.mark.parametrize("listed,requested", _EQUIVALENT_IP_HOSTS)
@pytest.mark.parametrize("via_redirect", [False, True])
@pytest.mark.asyncio
async def test_blocklist_matches_equivalent_ip_literal_spellings(
    monkeypatch, listed, requested, via_redirect
):
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )
    target = f"https://{requested}/img.jpg"
    first = "https://example.com/img.jpg" if via_redirect else target
    received, sink = _sink()
    with _patch_http([b"ok"], redirects={first: target} if via_redirect else {}), patch(
        "inference_server.configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({listed}),
    ):
        data, image_error = await fetch_image_from_url(first)
        sink_error = await fetch_to_sink(
            first, sink=sink, max_bytes=None, timeout_s=None
        )

    assert data is None
    assert received == []
    assert image_error.status_code == 403
    assert sink_error.status_code == 403


@pytest.mark.parametrize("listed,requested", _EQUIVALENT_IP_HOSTS)
@pytest.mark.asyncio
async def test_allowlist_matches_equivalent_ip_literal_spellings(
    monkeypatch, listed, requested
):
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )
    with _patch_http([b"ok"]), patch(
        "inference_server.configuration.WHITELISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({listed}),
    ):
        data, err = await fetch_image_from_url(f"https://{requested}/img.jpg")

    assert err is None
    assert data == b"ok"


_NON_CANONICAL_IPV4_HOSTS = [
    "0x08.8.8.8",
    "134744072",
    "010.8.8.8",
    "8.8.8",
    "0x8080808",
]


@pytest.mark.parametrize("host", _NON_CANONICAL_IPV4_HOSTS)
@pytest.mark.parametrize("via_redirect", [False, True])
@pytest.mark.asyncio
async def test_non_canonical_ipv4_spelling_is_refused_as_invalid(
    monkeypatch, host, via_redirect
):
    import json
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )
    target = f"https://{host}/img.jpg"
    first = "https://example.com/img.jpg" if via_redirect else target
    received, sink = _sink()
    with _patch_http([b"ok"], redirects={first: target} if via_redirect else {}), patch(
        "inference_server.configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({"8.8.8.8"}),
    ):
        data, image_error = await fetch_image_from_url(first)
        sink_error = await fetch_to_sink(
            first, sink=sink, max_bytes=None, timeout_s=None
        )

    assert data is None
    assert received == []
    for error in (image_error, sink_error):
        assert error.status_code == 400
        assert json.loads(error.body)["error_code"] == "INVALID_URL"


_SCOPED_IPV6_HOSTS = [
    "[2606:4700:4700::1111%0]",
    "[2606:4700:4700::1111%25eth0]",
    "[2606:4700:4700::1111%25]",
]


@pytest.mark.parametrize("host", _SCOPED_IPV6_HOSTS)
@pytest.mark.parametrize("via_redirect", [False, True])
@pytest.mark.asyncio
async def test_scoped_ipv6_literal_is_refused_as_invalid(
    monkeypatch, host, via_redirect
):
    import json
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )
    target = f"https://{host}/img.jpg"
    first = "https://example.com/img.jpg" if via_redirect else target
    received, sink = _sink()
    with _patch_http([b"ok"], redirects={first: target} if via_redirect else {}), patch(
        "inference_server.configuration.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({"2606:4700:4700::1111"}),
    ):
        data, image_error = await fetch_image_from_url(first)
        sink_error = await fetch_to_sink(
            first, sink=sink, max_bytes=None, timeout_s=None
        )

    assert data is None
    assert received == []
    for error in (image_error, sink_error):
        assert error.status_code == 400
        assert json.loads(error.body)["error_code"] == "INVALID_URL"


_UNSENDABLE_CREDENTIALS = [
    "https://%E2%98%83@example.com/img.jpg",
    "https://u%3Ap@example.com/img.jpg",
]


@pytest.mark.parametrize("url", _UNSENDABLE_CREDENTIALS)
@pytest.mark.asyncio
async def test_fetch_image_from_url_refuses_unsendable_credentials_as_invalid(url):
    import json

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_public_dns():
        data, err = await fetch_image_from_url(url)

    assert data is None
    assert err.status_code == 400
    assert json.loads(err.body)["error_code"] == "INVALID_URL"


@pytest.mark.parametrize("url", _UNSENDABLE_CREDENTIALS)
@pytest.mark.asyncio
async def test_fetch_to_sink_refuses_unsendable_credentials_as_invalid(url):
    import json

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_public_dns():
        error = await fetch_to_sink(url, sink=sink, max_bytes=None, timeout_s=None)

    assert error.status_code == 400
    assert json.loads(error.body)["error_code"] == "INVALID_URL"
    assert received == []


@pytest.mark.parametrize("location", _UNSENDABLE_CREDENTIALS)
@pytest.mark.asyncio
async def test_redirect_to_unsendable_credentials_is_refused_as_invalid(location):
    import json

    from inference_server.framework.input_parsers import fetch_image_from_url
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    redirects = {
        "https://example.com/img.jpg": location,
        "https://example.com/clip.mp4": location,
    }
    with _patch_http([b"ok"], redirects=redirects) as session:
        data, image_error = await fetch_image_from_url("https://example.com/img.jpg")
        sink_error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert data is None
    assert received == []
    for error in (image_error, sink_error):
        assert error.status_code == 400
        assert json.loads(error.body)["error_code"] == "INVALID_URL"
    assert session.requested == [
        "https://example.com/img.jpg",
        "https://example.com/clip.mp4",
    ]


@pytest.mark.parametrize(
    "url", ["https://user:pass@example.com/img.jpg", "https://:p@example.com/img.jpg"]
)
@pytest.mark.asyncio
async def test_fetch_image_from_url_fetches_with_sendable_credentials(url):
    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_http([b"ok"]) as session:
        data, err = await fetch_image_from_url(url)

    assert err is None
    assert data == b"ok"
    assert session.requested == [url]


# ---------------------------------------------------------------------------
# DNS rebinding — the connection is pinned to the validated addresses
# ---------------------------------------------------------------------------


def _patch_pinning(answers: list[list[str]], redirects=None):
    """Serve ``answers`` in order to resolve_host and capture the connector."""
    import contextlib
    from unittest.mock import patch

    captured: dict = {}
    session = _FakeSession(_FakeResp([b"ok"]), redirects=redirects)

    async def _resolve(host: str):
        return list(answers.pop(0)) if answers else ["169.254.169.254"]

    def _fake_connector(**kwargs):
        captured.update(kwargs)
        return object()

    @contextlib.contextmanager
    def _all():
        with patch(
            "inference_server.framework.input_parsers.url_fetch.resolve_host", _resolve
        ), patch(
            "inference_server.framework.input_parsers.url_fetch.aiohttp.TCPConnector",
            _fake_connector,
        ), patch(
            "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
            return_value=session,
        ):
            yield captured

    return _all()


@pytest.mark.asyncio
async def test_fetch_image_from_url_pins_validated_addresses():
    """A second, hostile DNS answer must never reach the connection."""
    import socket

    from inference_server.framework.input_parsers import fetch_image_from_url

    with _patch_pinning([["93.184.216.34"], ["169.254.169.254"]]) as captured:
        data, err = await fetch_image_from_url("https://example.com/img.jpg")
        assert err is None
        assert data == b"ok"
        # Nothing but the resolver and the cache switch — no ssl / hostname
        # override that could relax certificate verification.
        assert set(captured) == {"resolver", "use_dns_cache"}
        assert captured["use_dns_cache"] is False
        resolved = await captured["resolver"].resolve("example.com", 443)

    assert [entry["host"] for entry in resolved] == ["93.184.216.34"]
    assert resolved[0]["hostname"] == "example.com"
    assert resolved[0]["port"] == 443
    assert resolved[0]["family"] == socket.AF_INET


@pytest.mark.asyncio
async def test_fetch_image_from_url_pins_allowlisted_host_too(monkeypatch):
    """The allowlist skips the address check, not the pinning."""
    from unittest.mock import patch

    from inference_server.framework.input_parsers import fetch_image_from_url

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    with _patch_pinning([["10.0.0.5"], ["169.254.169.254"]]) as captured, patch(
        "inference_server.configuration.WHITELISTED_DESTINATIONS_FOR_URL_INPUT",
        frozenset({"images.internal"}),
    ):
        data, err = await fetch_image_from_url("https://images.internal/img.jpg")
        assert err is None
        assert data == b"ok"
        resolved = await captured["resolver"].resolve("images.internal", 443)

    assert [entry["host"] for entry in resolved] == ["10.0.0.5"]


@pytest.mark.asyncio
async def test_fetch_to_sink_pins_validated_addresses_across_a_redirect():
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_pinning(
        [["93.184.216.34"], ["93.184.216.35"], ["169.254.169.254"]],
        redirects={"https://example.com/clip.mp4": "https://cdn.example.com/clip.mp4"},
    ) as captured:
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )
        assert error is None
        assert received == [b"ok"]
        assert set(captured) == {"resolver", "use_dns_cache"}
        assert captured["use_dns_cache"] is False
        first = await captured["resolver"].resolve("example.com", 443)
        second = await captured["resolver"].resolve("cdn.example.com", 443)

    assert [entry["host"] for entry in first] == ["93.184.216.34"]
    assert [entry["host"] for entry in second] == ["93.184.216.35"]


@pytest.mark.asyncio
async def test_pinned_resolver_fails_for_unvalidated_host():
    from inference_server.framework.input_parsers.url_fetch import _PinnedResolver

    resolver = _PinnedResolver({"example.com": ["93.184.216.34"]})
    with pytest.raises(OSError):
        await resolver.resolve("metadata.internal", 80)


@pytest.mark.asyncio
async def test_pinned_resolver_reports_ipv6_family():
    import socket

    from inference_server.framework.input_parsers.url_fetch import _PinnedResolver

    resolver = _PinnedResolver({"example.com": ["2606:2800:220:1:248:1893:25c8:1946"]})
    resolved = await resolver.resolve("example.com", 443)
    assert resolved[0]["family"] == socket.AF_INET6


@pytest.mark.asyncio
async def test_ip_literal_url_is_validated_and_bypasses_the_resolver(monkeypatch):
    """aiohttp connects to an IP literal without consulting the resolver, so
    the literal itself must be (and is) validated by the destination check."""
    import aiohttp

    from inference_server.framework.input_parsers import fetch_image_from_url
    from inference_server.framework.input_parsers.url_fetch import _PinnedResolver

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    with _patch_public_dns(("169.254.169.254",)):
        data, err = await fetch_image_from_url("https://169.254.169.254/img.jpg")
    assert data is None
    assert err.status_code == 403

    connector = aiohttp.TCPConnector(resolver=_PinnedResolver({}), use_dns_cache=False)
    try:
        hosts = await connector._resolve_host("93.184.216.34", 443)
    finally:
        await connector.close()
    assert [entry["host"] for entry in hosts] == ["93.184.216.34"]


# ---------------------------------------------------------------------------
# Streaming fetch into a sink
# ---------------------------------------------------------------------------


def _sink():
    received: list[bytes] = []

    return received, received.append


@pytest.mark.asyncio
async def test_fetch_to_sink_streams_every_chunk_in_order():
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_http([b"ab", b"cd", b"", b"e"]):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error is None
    assert received == [b"ab", b"cd", b"e"]


@pytest.mark.asyncio
async def test_fetch_to_sink_stops_at_max_bytes_before_writing_the_chunk():
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_http([b"x" * 8] * 10):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=16, timeout_s=None
        )

    assert error.status_code == 413
    assert b"".join(received) == b"x" * 16


@pytest.mark.asyncio
async def test_fetch_to_sink_accepts_a_body_of_exactly_max_bytes():
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_http([b"x" * 8] * 2):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=16, timeout_s=None
        )

    assert error is None
    assert b"".join(received) == b"x" * 16


@pytest.mark.asyncio
async def test_fetch_to_sink_rejects_a_declared_length_over_max_bytes():
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_http([b"x" * 8], content_length=17):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=16, timeout_s=None
        )

    assert error.status_code == 413
    assert received == []


@pytest.mark.asyncio
async def test_fetch_to_sink_is_uncapped_without_max_bytes():
    from unittest.mock import patch

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_http([b"x" * 8] * 10, content_length=80), patch(
        "inference_server.framework.input_parsers.url_fetch.URL_FETCH_MAX_BYTES", 16
    ):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error is None
    assert len(b"".join(received)) == 80


@pytest.mark.asyncio
async def test_fetch_to_sink_refuses_a_non_global_destination_before_connecting(
    monkeypatch,
):
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    received, sink = _sink()
    with _patch_public_dns(("169.254.169.254",)):
        error = await fetch_to_sink(
            "https://internal.example/clip.mp4",
            sink=sink,
            max_bytes=None,
            timeout_s=None,
        )

    assert error.status_code == 403
    assert received == []


@pytest.mark.asyncio
async def test_fetch_to_sink_refuses_when_url_input_is_disabled():
    from unittest.mock import patch

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    async def _resolve_should_not_reach(host: str):
        raise AssertionError("must not resolve")

    received, sink = _sink()
    with patch("inference_server.configuration.ALLOW_URL_INPUT", False), patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host",
        _resolve_should_not_reach,
    ):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error.status_code == 403
    assert received == []


@pytest.mark.asyncio
async def test_fetch_to_sink_follows_an_allowed_redirect():
    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    with _patch_http(
        [b"ok"],
        redirects={"https://example.com/clip.mp4": "https://cdn.example.com/clip.mp4"},
    ) as session:
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error is None
    assert received == [b"ok"]
    assert session.requested == [
        "https://example.com/clip.mp4",
        "https://cdn.example.com/clip.mp4",
    ]


@pytest.mark.asyncio
async def test_fetch_to_sink_revalidates_every_redirect_hop(monkeypatch):
    from unittest.mock import patch

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_NON_HTTPS_URL_INPUT", True
    )
    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_URL_INPUT_WITHOUT_FQDN", True
    )

    async def _resolve(host: str):
        return ["127.0.0.1"] if host == "metadata.internal" else ["93.184.216.34"]

    received, sink = _sink()
    session = _FakeSession(
        _FakeResp([b"secret"]),
        redirects={"https://example.com/clip.mp4": "http://metadata.internal/creds"},
    )
    with patch(
        "inference_server.framework.input_parsers.url_fetch.resolve_host", _resolve
    ), patch(
        "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
        return_value=session,
    ):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error.status_code == 403
    assert received == []
    assert session.requested == ["https://example.com/clip.mp4"]


@pytest.mark.asyncio
async def test_fetch_to_sink_applies_the_destination_policy_to_redirects():
    from fastapi import Response

    from inference_server.framework.input_parsers.url_fetch import (
        DestinationPolicy,
        fetch_to_sink,
    )

    refused = Response(status_code=400)

    def _validate_redirect(url: str):
        return None, refused

    received, sink = _sink()
    with _patch_http(
        [b"ok"],
        redirects={"https://example.com/clip.mp4": "https://cdn.example.com/clip.mp4"},
    ) as session:
        error = await fetch_to_sink(
            "https://example.com/clip.mp4",
            sink=sink,
            max_bytes=None,
            timeout_s=None,
            destination_policy=DestinationPolicy(validate_redirect=_validate_redirect),
        )

    assert error is refused
    assert received == []
    assert session.requested == ["https://example.com/clip.mp4"]


@pytest.mark.asyncio
async def test_fetch_to_sink_bounds_the_redirect_chain():
    from unittest.mock import patch

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    hops = {
        f"https://example.com/{i}": f"https://example.com/{i + 1}" for i in range(50)
    }
    received, sink = _sink()
    with _patch_http([b"ok"], redirects=hops), patch(
        "inference_server.configuration.MAX_IMAGE_URL_REDIRECTS", 2
    ):
        error = await fetch_to_sink(
            "https://example.com/0", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error.status_code == 502
    assert received == []


@pytest.mark.asyncio
async def test_fetch_to_sink_reports_a_non_200_answer_as_a_failed_fetch():
    from unittest.mock import patch

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    session = _FakeSession(_FakeResp([b"nope"], status=404))
    with _patch_public_dns(), patch(
        "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
        return_value=session,
    ):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=None
        )

    assert error.status_code == 502
    assert received == []


class _StallingContent:
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    def iter_chunked(self, size: int):
        return self._aiter()

    async def _aiter(self):
        for chunk in self._chunks:
            yield chunk
        raise asyncio.TimeoutError()


@pytest.mark.asyncio
async def test_fetch_to_sink_reports_a_stalled_read_as_a_timeout():
    from unittest.mock import patch

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    resp = _FakeResp([])
    resp.content = _StallingContent([b"first"])
    session = _FakeSession(resp)
    with _patch_public_dns(), patch(
        "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
        return_value=session,
    ):
        error = await fetch_to_sink(
            "https://example.com/clip.mp4", sink=sink, max_bytes=None, timeout_s=1.5
        )

    assert error.status_code == 504
    assert received == [b"first"]


@pytest.mark.parametrize(
    "timeout_s,expected",
    [
        (1.5, {"total": None, "sock_connect": 1.5, "sock_read": 1.5}),
        (None, {"total": None}),
    ],
)
@pytest.mark.asyncio
async def test_fetch_to_sink_bounds_each_wait_not_the_whole_download(
    timeout_s, expected
):
    from unittest.mock import patch

    from inference_server.framework.input_parsers.url_fetch import fetch_to_sink

    received, sink = _sink()
    session = _FakeSession(_FakeResp([b"ok"]))
    with _patch_public_dns(), patch(
        "inference_server.framework.input_parsers.url_fetch.aiohttp.ClientSession",
        return_value=session,
    ) as client_session:
        error = await fetch_to_sink(
            "https://example.com/clip.mp4",
            sink=sink,
            max_bytes=None,
            timeout_s=timeout_s,
        )

    assert error is None
    timeout = client_session.call_args.kwargs["timeout"]
    assert timeout.total is None
    assert timeout.sock_connect == expected.get("sock_connect")
    assert timeout.sock_read == expected.get("sock_read")


# ---------------------------------------------------------------------------
# Per-request image count cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_json_base64_rejects_more_images_than_cap():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import extract_images_and_params

    b64 = base64.b64encode(_JPEG).decode()
    body = {"inputs": {"image": [{"type": "base64", "value": b64}] * 4}}
    req = _FakeRequest(content_type="application/json", json_body=body)
    with patch("inference_server.configuration.MAX_IMAGES_PER_REQUEST", 3):
        imgs, params, err = await extract_images_and_params(req)
    assert imgs == []
    assert err.status_code == 400


@pytest.mark.asyncio
async def test_json_base64_allows_images_up_to_cap():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import extract_images_and_params

    b64 = base64.b64encode(_JPEG).decode()
    body = {"inputs": {"image": [{"type": "base64", "value": b64}] * 3}}
    req = _FakeRequest(content_type="application/json", json_body=body)
    with patch("inference_server.configuration.MAX_IMAGES_PER_REQUEST", 3):
        imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 3


@pytest.mark.asyncio
async def test_multipart_rejects_more_images_than_cap():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import extract_images_and_params

    form = _FakeFormData({"image": [_FakeUploadFile(_JPEG)] * 4})
    req = _FakeRequest(content_type="multipart/form-data", form_data=form)
    with patch("inference_server.configuration.MAX_IMAGES_PER_REQUEST", 3):
        imgs, params, err = await extract_images_and_params(req)
    assert imgs == []
    assert err.status_code == 400


@pytest.mark.asyncio
async def test_multipart_allows_images_up_to_cap():
    from unittest.mock import patch

    from inference_server.framework.input_parsers import extract_images_and_params

    form = _FakeFormData({"image": [_FakeUploadFile(_JPEG)] * 3})
    req = _FakeRequest(content_type="multipart/form-data", form_data=form)
    with patch("inference_server.configuration.MAX_IMAGES_PER_REQUEST", 3):
        imgs, params, err = await extract_images_and_params(req)
    assert err is None
    assert len(imgs) == 3


@pytest.mark.asyncio
async def test_multipart_repeated_text_fields_are_collected_into_a_list():
    from inference_server.framework.input_parsers import extract_images_and_params

    form = _FakeFormData(
        {
            "image": _FakeUploadFile(_JPEG),
            "classes": ["cat", "dog"],
            "confidence": "0.5",
        }
    )
    req = _FakeRequest(content_type="multipart/form-data", form_data=form)

    imgs, params, err = await extract_images_and_params(req)

    assert err is None
    assert params["classes"] == ["cat", "dog"]
    assert params["confidence"] == "0.5"
