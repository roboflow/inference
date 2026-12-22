from unittest import mock

import pytest
import requests

from inference.core.env import API_BASE_URL
from inference.core.utils import url_utils
from inference.usage_tracking import collector as collector_module
from inference.usage_tracking import utils
from inference.usage_tracking.config import TelemetrySettings
from inference.usage_tracking.payload_helpers import send_usage_payload, sha256_hash
from inference.usage_tracking.plan_details import PlanDetails
from inference.usage_tracking.utils import internal_service_secret_headers

SECRET_HEADER = "X-Roboflow-Internal-Service-Secret"
USAGE_URL = f"{API_BASE_URL}/usage/inference"
PLAN_URL = f"{API_BASE_URL}/usage/plan"
OTHER_URLS = [
    f"https://gateway.example/proxy?url={API_BASE_URL}/usage/inference",
    "https://telemetry.example/usage/inference",
    f"{API_BASE_URL}.example.com/usage/inference",
    f"{API_BASE_URL}:8443/usage/inference",
    f"{API_BASE_URL}/usage/inference".replace("https://", "http://"),
    "http://[invalid/usage/inference",
]


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setattr(utils, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "s3cret")


@pytest.fixture
def no_secret(monkeypatch):
    monkeypatch.setattr(utils, "ROBOFLOW_INTERNAL_SERVICE_SECRET", None)


def _refresh_plan(url: str) -> mock.MagicMock:
    plan_details = PlanDetails(
        api_plan_endpoint_url=url,
        webrtc_plans_endpoint_url=f"{API_BASE_URL}/webrtc_plans",
        sqlite_cache_enabled=False,
    )
    with mock.patch("inference.usage_tracking.plan_details.requests.get") as get_mock:
        get_mock.return_value.status_code = 200
        get_mock.return_value.json.return_value = {"is_enterprise": False}
        plan_details.get_api_key_plan(api_key="fake-api-key")

    return get_mock


def _offload(url: str) -> mock.MagicMock:
    api_key_hash = sha256_hash("fake-api-key")
    collector = mock.MagicMock()
    collector._settings.api_usage_endpoint_url = url
    collector._hashed_api_keys = {"fake-api-key": api_key_hash}
    payload = {api_key_hash: {"model:m/1": {"processed_frames": 1}}}
    with mock.patch(
        "inference.usage_tracking.payload_helpers.requests.post"
    ) as post_mock:
        post_mock.return_value.status_code = 200
        collector_module.UsageCollector._offload_to_api(collector, payloads=[payload])

    return post_mock


def test_secret_header_on_api_origin(secret):
    assert internal_service_secret_headers(USAGE_URL) == {SECRET_HEADER: "s3cret"}


@pytest.mark.parametrize("value", ["s3cret\n", " s3cret", "\ts3cret \r\n"])
@pytest.mark.parametrize("send,url", [(_refresh_plan, PLAN_URL), (_offload, USAGE_URL)])
def test_secret_is_sent_without_surrounding_whitespace(monkeypatch, send, url, value):
    monkeypatch.setattr(utils, "ROBOFLOW_INTERNAL_SERVICE_SECRET", value)

    request_mock = send(url)

    headers = request_mock.call_args.kwargs["headers"]
    assert headers[SECRET_HEADER] == "s3cret"
    requests.Request("GET", url, headers=headers).prepare()


@pytest.mark.parametrize("value", ["", " ", "\r\n"])
def test_no_secret_header_when_secret_is_blank(monkeypatch, value):
    monkeypatch.setattr(utils, "ROBOFLOW_INTERNAL_SERVICE_SECRET", value)

    assert internal_service_secret_headers(USAGE_URL) == {}


@mock.patch("inference.usage_tracking.plan_details.logger")
def test_failed_plan_lookup_does_not_log_the_secret(logger_mock, monkeypatch):
    # requests rejects this value and puts it in the text of the error.
    monkeypatch.setattr(utils, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "s3c\nret")
    plan_details = PlanDetails(
        api_plan_endpoint_url=PLAN_URL,
        webrtc_plans_endpoint_url=f"{API_BASE_URL}/webrtc_plans",
        sqlite_cache_enabled=False,
    )

    plan_details.get_api_key_plan(api_key="fake-api-key")

    calls = [call.args for call in logger_mock.debug.call_args_list]
    log = "\n".join(message % tuple(args) for message, *args in calls)
    assert "InvalidHeader" in log
    assert "s3c" not in log


@pytest.mark.parametrize("url", OTHER_URLS)
def test_no_secret_header_on_another_origin(secret, url):
    assert internal_service_secret_headers(url) == {}


def test_no_secret_header_when_secret_is_unset(no_secret):
    assert internal_service_secret_headers(USAGE_URL) == {}


@pytest.mark.parametrize("send,url", [(_refresh_plan, PLAN_URL), (_offload, USAGE_URL)])
def test_request_sends_secret_and_does_not_follow_redirects(secret, send, url):
    request_mock = send(url)

    request_mock.assert_called_once()
    kwargs = request_mock.call_args.kwargs
    assert kwargs["headers"][SECRET_HEADER] == "s3cret"
    assert kwargs["headers"]["Authorization"] == "Bearer fake-api-key"
    assert kwargs["allow_redirects"] is False


@pytest.mark.parametrize("send", [_refresh_plan, _offload])
def test_request_to_another_origin_sends_no_secret(secret, send):
    request_mock = send("https://telemetry.example/usage")

    kwargs = request_mock.call_args.kwargs
    assert SECRET_HEADER not in kwargs["headers"]
    assert kwargs["allow_redirects"] is True


@pytest.mark.parametrize(
    "send,setting",
    [
        (_refresh_plan, "api_plan_endpoint_url"),
        (_offload, "api_usage_endpoint_url"),
    ],
)
def test_request_through_secure_gateway_sends_no_secret(
    secret, monkeypatch, send, setting
):
    monkeypatch.setattr(url_utils, "SECURE_GATEWAY", "https://gateway.example")
    url = getattr(TelemetrySettings(), setting)

    request_mock = send(url)

    request_mock.assert_called_once()
    assert request_mock.call_args.args[0].startswith("https://gateway.example/proxy?")
    assert SECRET_HEADER not in request_mock.call_args.kwargs["headers"]


@pytest.mark.parametrize("send,url", [(_refresh_plan, PLAN_URL), (_offload, USAGE_URL)])
def test_request_without_secret_is_unchanged(no_secret, send, url):
    request_mock = send(url)

    kwargs = request_mock.call_args.kwargs
    assert SECRET_HEADER not in kwargs["headers"]
    assert kwargs["allow_redirects"] is True


@mock.patch("inference.usage_tracking.payload_helpers.requests.post")
def test_redirect_answer_keeps_the_rows(post_mock):
    post_mock.return_value.status_code = 302

    failed_hashes = send_usage_payload(
        payload={"fake_hash": {"model:m/1": {"processed_frames": 1}}},
        api_usage_endpoint_url=USAGE_URL,
        hashes_to_api_keys={"fake_hash": "fake-api-key"},
        extra_headers={SECRET_HEADER: "s3cret"},
    )

    assert post_mock.call_args.kwargs["allow_redirects"] is False
    assert failed_hashes == {"fake_hash"}
