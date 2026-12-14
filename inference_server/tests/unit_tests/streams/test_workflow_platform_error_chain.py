import traceback

import pytest
import requests
from roboflow_workflows.core_steps.sinks.roboflow.asset_library_attributes.v1 import (
    _extract_response_body,
)

from inference_server import platform_http
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.platform_http import _add_params_to_url
from inference_server.workflows import host as workflows_host

API_KEY = "sekret-key-0123456789"


def _formatted(error: BaseException) -> str:
    return "".join(traceback.format_exception(type(error), error, error.__traceback__))


def _raise_http_error(status_code: int):
    def _call():
        response = requests.Response()
        response.status_code = status_code
        response.url = f"https://api.roboflow.com/x?api_key={API_KEY}&other=1"
        raise requests.exceptions.HTTPError(
            f"{status_code} Error for url: {response.url}", response=response
        )

    return _call


def _raise_json_error():
    def _call():
        raise requests.exceptions.JSONDecodeError(
            f"Expecting value near api_key={API_KEY}", f"api_key={API_KEY}", 0
        )

    return _call


@pytest.mark.parametrize("status_code", [401, 403, 500])
def test_http_error_traceback_carries_no_api_key(status_code):
    with pytest.raises(Exception) as caught:
        workflows_host._translate_platform_api_errors(_raise_http_error(status_code))

    assert API_KEY not in _formatted(caught.value)


def test_http_error_keeps_status_code_in_message():
    with pytest.raises(Exception) as caught:
        workflows_host._translate_platform_api_errors(_raise_http_error(500))

    assert "500" in str(caught.value)


def test_json_decode_error_traceback_carries_no_api_key():
    with pytest.raises(Exception) as caught:
        workflows_host._translate_platform_api_errors(_raise_json_error())

    assert API_KEY not in _formatted(caught.value)


def test_host_shares_the_platform_url_param_builder():
    assert workflows_host._add_params_to_url is _add_params_to_url
    assert (
        workflows_host._add_params_to_url("https://h/p", [("a", "b c"), ("k", "v/w")])
        == "https://h/p?a=b+c&k=v%2Fw"
    )


def test_translated_http_error_still_yields_the_platform_response_body():
    def _call():
        response = requests.Response()
        response.status_code = 400
        response._content = b'{"detail": "invalid field"}'
        response.url = "https://api.roboflow.com/x"
        raise requests.exceptions.HTTPError("400 Error", response=response)

    with pytest.raises(Exception) as caught:
        workflows_host._translate_platform_api_errors(_call)

    assert "invalid field" in _extract_response_body(caught.value)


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
def test_platform_request_failure_chain_carries_no_api_key_and_keeps_cause_type(
    monkeypatch, raised, cause_type, status_code
):
    url = f"https://api.roboflow.com/x?api_key={API_KEY}&other=1"

    def _get(**_):
        raise raised(f"HTTPSConnectionPool: Max retries exceeded with url: {url}")

    monkeypatch.setattr(requests, "get", _get)

    with pytest.raises(LegacyHTTPError) as caught:
        platform_http._platform_request("get", url)

    assert caught.value.status_code == status_code
    assert type(caught.value.__cause__) is raised
    assert isinstance(caught.value.__cause__, cause_type)
    assert API_KEY not in _formatted(caught.value)
