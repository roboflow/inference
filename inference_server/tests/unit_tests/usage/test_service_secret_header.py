from types import SimpleNamespace

import pytest
import requests
from inference_models.weights_providers import roboflow as roboflow_provider

from inference_server import configuration
from inference_server.usage import delivery

API_BASE_URL = "https://api.example.com"
SECRET_HEADER = "X-Roboflow-Internal-Service-Secret"


@pytest.fixture
def posts(monkeypatch):
    sent = []

    def _post(url, **kwargs):
        sent.append((url, kwargs))
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(delivery.requests, "post", _post)
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", None)
    monkeypatch.setattr(configuration, "API_BASE_URL", API_BASE_URL)
    monkeypatch.setattr(configuration, "ROBOFLOW_API_EXTRA_HEADERS", None)
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "s3cret")

    return sent


def _post_usage(monkeypatch, url: str) -> None:
    monkeypatch.setattr(configuration, "TELEMETRY_API_USAGE_ENDPOINT_URL", url)
    stub = SimpleNamespace(
        _api_keys_by_hash=lambda: {"hash": "fake-api-key"},
        _note_send_outcome=lambda **_: None,
    )
    gate = delivery._SendGate(lambda: True)
    payload = {"hash": {"model:m/1": {"processed_frames": 1}}}
    delivery.Delivery._post_all(stub, [payload], gate)


def test_usage_post_sends_secret_and_does_not_follow_redirects(posts, monkeypatch):
    _post_usage(monkeypatch, f"{API_BASE_URL}/usage/inference")

    ((_, kwargs),) = posts
    assert kwargs["headers"][SECRET_HEADER] == "s3cret"
    assert kwargs["allow_redirects"] is False


@pytest.mark.parametrize(
    "url",
    [
        "https://telemetry.example/usage/inference",
        f"https://gateway.example/proxy?url={API_BASE_URL}/usage/inference",
        f"{API_BASE_URL}.evil.example/usage/inference",
        f"{API_BASE_URL}:8443/usage/inference",
        "http://api.example.com/usage/inference",
    ],
)
def test_usage_post_to_another_origin_sends_no_secret(posts, monkeypatch, url):
    _post_usage(monkeypatch, url)

    ((_, kwargs),) = posts
    assert SECRET_HEADER not in kwargs["headers"]
    assert kwargs["allow_redirects"] is True


def test_usage_post_through_secure_gateway_sends_no_secret(posts, monkeypatch):
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", "https://gateway.example")

    _post_usage(monkeypatch, f"{API_BASE_URL}/usage/inference")

    ((url, kwargs),) = posts
    assert url.startswith("https://gateway.example/proxy?")
    assert SECRET_HEADER not in kwargs["headers"]


def test_usage_post_without_secret_is_unchanged(posts, monkeypatch):
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", None)

    _post_usage(monkeypatch, f"{API_BASE_URL}/usage/inference")

    ((_, kwargs),) = posts
    assert SECRET_HEADER not in kwargs["headers"]
    assert kwargs["allow_redirects"] is True


@pytest.mark.parametrize("value", ["s3cret\n", " s3cret", "\ts3cret \r\n"])
def test_secret_is_sent_without_surrounding_whitespace(posts, monkeypatch, value):
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", value)

    _post_usage(monkeypatch, f"{API_BASE_URL}/usage/inference")

    ((url, kwargs),) = posts
    assert kwargs["headers"][SECRET_HEADER] == "s3cret"
    requests.Request("POST", url, headers=kwargs["headers"]).prepare()


@pytest.mark.parametrize("value", ["", " ", "\r\n"])
def test_blank_secret_is_not_sent(posts, monkeypatch, value):
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", value)

    _post_usage(monkeypatch, f"{API_BASE_URL}/usage/inference")

    ((_, kwargs),) = posts
    assert SECRET_HEADER not in kwargs["headers"]
    assert kwargs["allow_redirects"] is True


def test_secret_replaces_any_spelling_in_extra_headers(posts, monkeypatch):
    monkeypatch.setattr(
        configuration,
        "ROBOFLOW_API_EXTRA_HEADERS",
        '{"x-roboflow-internal-service-secret": "old", "x-other": "1"}',
    )

    _post_usage(monkeypatch, f"{API_BASE_URL}/usage/inference")

    ((_, kwargs),) = posts
    sent = {
        k: v for k, v in kwargs["headers"].items() if k.lower() == SECRET_HEADER.lower()
    }
    assert sent == {SECRET_HEADER: "s3cret"}
    assert kwargs["headers"]["x-other"] == "1"
