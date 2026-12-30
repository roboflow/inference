import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
import pytest

from inference_server.framework.input_parsers.url_fetch import (
    DestinationPolicy,
    fetch_image_from_url,
    fetch_to_sink,
)
from tests.unit_tests.legacy.test_url_fetch_translation import _jpeg, _post_urls

HEADER_NAME = b"Content-Security-Policy"


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = self.server.body
        lines = [
            b"Content-Length: %d" % len(body),
            b"Connection: close",
            *self.server.extra_headers,
        ]
        head = b"HTTP/1.1 200 OK\r\n" + b"".join(line + b"\r\n" for line in lines)
        self.wfile.write(head + b"\r\n" + body)

    def log_message(self, *args):
        return None


@pytest.fixture
def origin(monkeypatch):
    configuration = "inference_server.configuration"
    monkeypatch.setattr(f"{configuration}.OFFLINE_MODE", False)
    monkeypatch.setattr(f"{configuration}.ALLOW_URL_INPUT", True)
    monkeypatch.setattr(f"{configuration}.ALLOW_URL_TO_NON_GLOBAL_ADDRESSES", True)
    monkeypatch.setattr(f"{configuration}.ALLOW_NON_HTTPS_URL_INPUT", True)
    monkeypatch.setattr(f"{configuration}.ALLOW_URL_INPUT_WITHOUT_FQDN", True)
    monkeypatch.setattr(f"{configuration}.WHITELISTED_DESTINATIONS_FOR_URL_INPUT", None)
    monkeypatch.setattr(f"{configuration}.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT", None)
    monkeypatch.setattr(f"{configuration}.VALIDATE_IMAGE_URL_REDIRECTS", False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.body = _jpeg()
    server.extra_headers = []
    server.url = f"http://127.0.0.1:{server.server_address[1]}/a.jpg"
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()

    yield server

    server.shutdown()
    server.server_close()
    thread.join()


def _long_header(value_bytes: int) -> bytes:
    return HEADER_NAME + b": " + b"a" * value_bytes


async def _fetch_image(url: str):
    result = await fetch_image_from_url(
        url, destination_policy=DestinationPolicy(validate_redirect=None)
    )

    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("value_bytes", [8191, 10 * 1024, 65000])
async def test_image_whose_response_has_a_long_header_line_is_served(
    origin, value_bytes
):
    origin.extra_headers = [_long_header(value_bytes)]

    data, error = await _fetch_image(origin.url)

    assert error is None
    assert data == origin.body


@pytest.mark.asyncio
async def test_image_whose_response_header_line_exceeds_the_limit_is_refused(origin):
    origin.extra_headers = [_long_header(70000)]

    data, error = await _fetch_image(origin.url)

    assert data is None
    assert error.status_code == 502
    assert error.body == (
        b'{"error_code": "URL_FETCH_FAILED", "description": "fetching image URL failed"}'
    )


@pytest.mark.asyncio
async def test_long_header_line_is_served_by_the_pure_python_parser_too(
    origin, monkeypatch
):
    monkeypatch.setattr(
        aiohttp.client_proto,
        "HttpResponseParser",
        aiohttp.http_parser.HttpResponseParserPy,
    )
    origin.extra_headers = [_long_header(10 * 1024)]

    data, error = await _fetch_image(origin.url)

    assert error is None
    assert data == origin.body


@pytest.mark.asyncio
async def test_clip_whose_response_has_a_long_header_line_is_streamed(origin):
    origin.extra_headers = [_long_header(10 * 1024)]
    received = []

    error = await fetch_to_sink(
        origin.url,
        sink=received.append,
        max_bytes=None,
        timeout_s=5,
        destination_policy=DestinationPolicy(validate_redirect=None),
    )

    assert error is None
    assert b"".join(received) == origin.body


def test_url_image_with_a_long_response_header_line_is_inferred_on_the_route(
    legacy_client, fake_stat, origin
):
    origin.extra_headers = [_long_header(10 * 1024)]

    response = _post_urls(legacy_client, fake_stat, [origin.url])

    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["class"] == "cat"
