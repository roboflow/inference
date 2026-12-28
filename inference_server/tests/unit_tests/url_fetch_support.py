import io

from PIL import Image

from tests.unit_tests.test_v2_infer_input import _FakeResp

PUBLIC_ADDRESS = "93.184.216.34"


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return buffer.getvalue()


class _Session:
    def __init__(self, responses=None, redirects=None, error=None):
        self._responses = dict(responses or {})
        self._redirects = dict(redirects or {})
        self._error = error
        self.requested = []

    def get(self, url, allow_redirects=True):
        self.requested.append(url)
        if self._error is not None:
            raise self._error
        location = self._redirects.get(url)
        if location is not None:
            return _FakeResp([], status=302, headers={"location": location})
        if url in self._responses:
            return self._responses[url]

        return _FakeResp([_jpeg()])

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def _configure(
    monkeypatch,
    *,
    session=None,
    blocked=None,
    allowed=None,
    addresses=None,
    max_redirects=3,
    max_fetch_bytes=None,
    max_body_bytes=None,
    max_images=None,
    offline=False,
    allow_url_input=True,
    allow_non_global=False,
    allow_non_https=False,
    allow_without_fqdn=False,
    validate_redirects=False,
):
    addresses = addresses or {}

    async def _resolve(host):
        return list(addresses.get(host, (PUBLIC_ADDRESS,)))

    configuration = "inference_server.configuration"
    url_fetch = "inference_server.framework.input_parsers.url_fetch"
    monkeypatch.setattr(
        f"{configuration}.BLACKLISTED_DESTINATIONS_FOR_URL_INPUT", blocked
    )
    monkeypatch.setattr(
        f"{configuration}.WHITELISTED_DESTINATIONS_FOR_URL_INPUT", allowed
    )
    monkeypatch.setattr(
        f"{configuration}.ALLOW_URL_TO_NON_GLOBAL_ADDRESSES", allow_non_global
    )
    monkeypatch.setattr(f"{configuration}.ALLOW_NON_HTTPS_URL_INPUT", allow_non_https)
    monkeypatch.setattr(
        f"{configuration}.ALLOW_URL_INPUT_WITHOUT_FQDN", allow_without_fqdn
    )
    monkeypatch.setattr(
        f"{configuration}.VALIDATE_IMAGE_URL_REDIRECTS", validate_redirects
    )
    monkeypatch.setattr(f"{configuration}.MAX_IMAGE_URL_REDIRECTS", max_redirects)
    monkeypatch.setattr(f"{configuration}.OFFLINE_MODE", offline)
    monkeypatch.setattr(f"{configuration}.ALLOW_URL_INPUT", allow_url_input)
    if max_body_bytes is not None:
        monkeypatch.setattr(f"{configuration}.MAX_BODY_BYTES", max_body_bytes)
    if max_images is not None:
        monkeypatch.setattr(f"{configuration}.MAX_IMAGES_PER_REQUEST", max_images)
    if max_fetch_bytes is not None:
        monkeypatch.setattr(f"{url_fetch}.URL_FETCH_MAX_BYTES", max_fetch_bytes)
    monkeypatch.setattr(f"{url_fetch}.resolve_host", _resolve)
    monkeypatch.setattr(
        f"{url_fetch}.aiohttp.ClientSession",
        lambda *args, **kwargs: session if session is not None else _Session(),
    )


REDIRECT_CHAIN = {
    f"https://example.com/{i}": f"https://example.com/{i + 1}" for i in range(9)
}
