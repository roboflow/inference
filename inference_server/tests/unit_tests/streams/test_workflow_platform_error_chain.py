import traceback
import urllib.parse

import pytest
import requests
from roboflow_workflows.core_steps.sinks.roboflow.asset_library_attributes.v1 import (
    _extract_response_body,
)

from inference_models.weights_providers import roboflow as roboflow_provider
from inference_server import platform_http
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.workflows import host as workflows_host

API_KEY = "sekret-key-0123456789"
SENT_KEYS = [API_KEY, f"ab%26{API_KEY}"]
SERVICE_SECRET = "service-sekret-9876543210"


def _formatted(error: BaseException) -> str:
    return "".join(traceback.format_exception(type(error), error, error.__traceback__))


@pytest.mark.parametrize(
    "raised, cause_type, status_code",
    [
        (requests.exceptions.ReadTimeout, requests.exceptions.Timeout, 504),
        (requests.exceptions.ConnectionError, requests.exceptions.ConnectionError, 503),
        (
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ChunkedEncodingError,
            500,
        ),
    ],
)
@pytest.mark.parametrize("gateway", [None, "https://gateway.example.com"])
@pytest.mark.parametrize("sent_key", SENT_KEYS)
def test_platform_request_failure_chain_carries_no_api_key_and_keeps_cause_type(
    monkeypatch, raised, cause_type, status_code, gateway, sent_key
):
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", gateway)
    url = platform_http.wrap_url(
        f"https://api.roboflow.com/x?api_key={sent_key}"
        f"&service_secret=cd%26{SERVICE_SECRET}&other=1"
    )

    parts = urllib.parse.urlsplit(url)
    message = (
        f"HTTPSConnectionPool(host='{parts.hostname}', port=443): "
        f"Max retries exceeded with url: {parts.path}?{parts.query}"
    )

    def _get(**_):
        raise raised(message)

    monkeypatch.setattr(requests, "get", _get)

    with pytest.raises(LegacyHTTPError) as caught:
        platform_http._platform_request("get", url)

    assert caught.value.status_code == status_code
    assert type(caught.value.__cause__) is raised
    assert isinstance(caught.value.__cause__, cause_type)
    assert API_KEY not in _formatted(caught.value)
    assert SERVICE_SECRET not in _formatted(caught.value)


@pytest.mark.parametrize("status_code", [400, 403, 500])
@pytest.mark.parametrize("gateway", [None, "https://gateway.example.com"])
@pytest.mark.parametrize("sent_key", SENT_KEYS)
def test_platform_http_error_traceback_carries_no_api_key_and_keeps_response_body(
    monkeypatch, status_code, gateway, sent_key
):
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", gateway)
    response = requests.Response()
    response.status_code = status_code
    response.reason = "Error"
    response._content = b'{"detail": "invalid field"}'
    response.url = platform_http.wrap_url(
        f"https://api.roboflow.com/x?api_key={sent_key}"
        f"&service_secret=cd%26{SERVICE_SECRET}&other=1"
    )

    with pytest.raises(Exception) as caught:
        workflows_host._translate_platform_api_errors(
            lambda: workflows_host._api_key_safe_raise_for_status(response)
        )

    assert API_KEY not in _formatted(caught.value)
    assert SERVICE_SECRET not in _formatted(caught.value)
    assert isinstance(caught.value.__cause__, requests.exceptions.HTTPError)
    assert "invalid field" in _extract_response_body(caught.value)
