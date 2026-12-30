import base64
import io

import pytest
import requests
from PIL import Image

from inference_server import configuration
from inference_server.hosted import serverless_auth
from inference_server.legacy import bridge as bridge_mod
from inference_server.legacy.errors import LegacyHTTPError
from tests.unit_tests.legacy.conftest import FakeGateway

INTERNAL_ERROR = {"message": "Internal error."}
UNREACHABLE = {"message": "Internal error. Could not connect to Roboflow API."}
OTHER_TRANSPORT_FAILURES = [
    requests.exceptions.TooManyRedirects("Exceeded 30 redirects."),
    requests.exceptions.ContentDecodingError("Received response with bad content"),
]


def _jpeg_b64():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def _raising(error):
    def _get(*args, **kwargs):
        raise error

    return _get


@pytest.fixture(autouse=True)
def _reset_stub_cache():
    bridge_mod._reset_stub_cache_for_tests()
    yield
    bridge_mod._reset_stub_cache_for_tests()


@pytest.fixture(autouse=True)
def _platform_online(monkeypatch):
    monkeypatch.setattr(configuration, "LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(
        configuration, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", False
    )


@pytest.mark.parametrize("error", OTHER_TRANSPORT_FAILURES)
def test_stub_model_lookup_answers_internal_error(legacy_client, monkeypatch, error):
    monkeypatch.setattr(requests, "get", _raising(error))

    response = legacy_client(FakeGateway()).post(
        "/infer/object_detection",
        json={
            "model_id": "ds/0",
            "api_key": "k",
            "image": {"type": "base64", "value": _jpeg_b64()},
        },
    )

    assert response.status_code == 500, response.text
    assert response.json() == INTERNAL_ERROR


@pytest.mark.parametrize("error", OTHER_TRANSPORT_FAILURES)
def test_workflow_definition_fetch_answers_internal_error(
    legacy_client, monkeypatch, error
):
    monkeypatch.setattr(requests, "get", _raising(error))

    response = legacy_client(FakeGateway()).post(
        "/ws/workflows/wf", json={"api_key": "k", "use_cache": False, "inputs": {}}
    )

    assert response.status_code == 500, response.text
    assert response.json() == INTERNAL_ERROR


def test_workflow_definition_fetch_still_answers_unreachable_on_connection_error(
    legacy_client, monkeypatch
):
    monkeypatch.setattr(
        requests, "get", _raising(requests.exceptions.ConnectionError("down"))
    )

    response = legacy_client(FakeGateway()).post(
        "/ws/workflows/wf", json={"api_key": "k", "use_cache": False, "inputs": {}}
    )

    assert response.status_code == 503, response.text
    assert response.json() == UNREACHABLE


@pytest.mark.parametrize("error", OTHER_TRANSPORT_FAILURES)
def test_usage_check_keeps_treating_other_transport_failures_as_unreachable(
    monkeypatch, error
):
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)
    monkeypatch.setattr(requests, "get", _raising(error))

    with pytest.raises(LegacyHTTPError) as raised:
        serverless_auth._usage_check_response(
            "https://api.roboflow.com/serverless/usage-check?api_key=k"
        )

    assert raised.value.status_code == 503
    assert raised.value.message == UNREACHABLE["message"]
