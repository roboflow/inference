import functools
import logging
import sqlite3
from unittest import mock

import pytest
import requests
import requests_mock

from inference.core import roboflow_api
from inference.core.env import API_BASE_URL
from inference.core.utils import url_utils
from inference.usage_tracking import collector as collector_module
from inference.usage_tracking import utils
from inference.usage_tracking.config import TelemetrySettings
from inference.usage_tracking.payload_helpers import send_usage_payload, sha256_hash
from inference.usage_tracking.plan_details import PlanDetails
from inference.usage_tracking.sqlite_queue import SQLiteQueue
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


def _sqlite_queue() -> SQLiteQueue:
    connection = sqlite3.connect(":memory:")
    queue = SQLiteQueue(sqlite_connection=connection)
    queue.put = functools.partial(queue.put, sqlite_connection=connection)
    queue.empty = functools.partial(queue.empty, sqlite_connection=connection)
    queue.get_nowait = functools.partial(queue.get_nowait, sqlite_connection=connection)
    queue.stored = lambda: [
        text for (text,) in connection.execute("SELECT payload FROM usage")
    ]

    return queue


def _queued_collector(queue: SQLiteQueue, **row_fields: str) -> mock.MagicMock:
    """Collector stub with one row in a real queue and the real flush and send."""
    api_key_hash = sha256_hash("fake-api-key")
    collector = mock.MagicMock()
    collector._settings.api_usage_endpoint_url = USAGE_URL
    collector._hashed_api_keys = {"fake-api-key": api_key_hash}
    collector._plan_details._is_enterprise_col_name = "is_enterprise"
    collector._plan_details.get_api_key_plan.return_value = {"is_enterprise": False}
    collector._enqueue_payload = queue.put
    collector._dump_usage_queue_with_lock = queue.get_nowait
    collector._offload_to_api = functools.partial(
        collector_module.UsageCollector._offload_to_api, collector
    )
    row = {"resource_id": "m/1", "processed_frames": 3, **row_fields}
    queue.put({api_key_hash: {"model:m/1": row}})

    return collector


def _flush(collector: mock.MagicMock) -> None:
    collector_module.UsageCollector._flush_queue(collector)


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


@pytest.mark.parametrize("value", ["s3c\nret", "s3c\r\nX-Injected: 1", "s3c\u4e2d"])
def test_unsendable_secret_does_not_stop_plan_and_usage_requests(
    monkeypatch, caplog, value
):
    # Capture exactly once even if the suite already attaches caplog locally.
    logger = logging.getLogger("inference")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(utils, "ROBOFLOW_INTERNAL_SERVICE_SECRET", value)
    roboflow_api.sendable_service_secret.cache_clear()
    caplog.set_level(logging.DEBUG)
    queue = _sqlite_queue()
    plan_details = PlanDetails(
        api_plan_endpoint_url=PLAN_URL,
        webrtc_plans_endpoint_url=f"{API_BASE_URL}/webrtc_plans",
        sqlite_cache_enabled=False,
    )

    with requests_mock.Mocker() as api:
        api.get(PLAN_URL, json={"is_enterprise": False})
        api.post(USAGE_URL, json={})
        plan = plan_details.get_api_key_plan(api_key="fake-api-key")
        _flush(_queued_collector(queue))

    assert plan["is_enterprise"] is False
    assert queue.empty()
    assert [request.method for request in api.request_history] == ["GET", "POST"]
    for request in api.request_history:
        assert SECRET_HEADER not in request.headers
        assert "X-Injected" not in request.headers
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "s3c" not in caplog.text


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


@pytest.mark.parametrize(
    "answer",
    [
        {"status_code": 307, "headers": {"Location": f"{USAGE_URL}/"}},
        {"status_code": 401},
        {"status_code": 500},
        {"exc": requests.exceptions.ConnectTimeout},
        {"exc": requests.exceptions.ConnectionError},
        {"exc": RuntimeError("unexpected")},
    ],
    ids=[
        "redirect",
        "client-error",
        "server-error",
        "timeout",
        "connection-error",
        "unexpected-error",
    ],
)
@pytest.mark.parametrize(
    "queued_fields",
    [{"api_key_hash": sha256_hash("fake-api-key")}, {"api_key": "fake-api-key"}],
    ids=["row", "row-queued-with-key-by-earlier-version"],
)
def test_refused_row_is_queued_without_the_api_key_and_sent_once_on_retry(
    secret, answer, queued_fields
):
    queue = _sqlite_queue()
    collector = _queued_collector(queue, **queued_fields)

    with requests_mock.Mocker() as api:
        api.post(USAGE_URL, [answer, {"status_code": 200}])
        _flush(collector)
        (stored,) = queue.stored()
        _flush(collector)
        _flush(collector)

    assert "fake-api-key" not in stored
    assert queue.empty()
    refused, accepted = [request.json() for request in api.request_history]
    assert refused == accepted
    (row,) = accepted
    assert (row["api_key"], row["processed_frames"]) == ("fake-api-key", 3)
    assert "api_key_hash" not in row


@pytest.mark.parametrize("target", OTHER_URLS + [USAGE_URL + "/unexpected"])
def test_custom_usage_destination_retains_grant_for_a_direct_retry(target):
    queue = _sqlite_queue()
    collector = _queued_collector(queue)
    collector._hashed_api_keys = {"wfgr_test": sha256_hash("fake-api-key")}
    collector._settings.api_usage_endpoint_url = target
    with mock.patch.object(
        requests, "post", return_value=mock.Mock(status_code=200)
    ) as post:
        _flush(collector)
        post.assert_not_called()
        assert not queue.empty()
        collector._settings.api_usage_endpoint_url = USAGE_URL
        _flush(collector)
        assert queue.empty()
        post.assert_called_once()
        assert post.call_args.kwargs["allow_redirects"] is False
        assert post.call_args.kwargs["verify"] is True


def test_grant_plan_lookups_stay_on_platform():
    plans = PlanDetails(
        "https://other.example/usage/plan",
        "https://other.example/webrtc_plans",
        sqlite_cache_enabled=False,
    )
    with mock.patch.object(requests, "get") as get:
        assert plans.get_api_key_plan("wfgr_test")["quota_error"] == "unavailable"
        assert not plans.get_webrtc_plans("wfgr_test")
        get.assert_not_called()
        plans = PlanDetails(
            PLAN_URL, f"{API_BASE_URL}/webrtc_plans", sqlite_cache_enabled=False
        )
        get.return_value.status_code = 307
        plans.get_api_key_plan("wfgr_test")
        plans.get_webrtc_plans("wfgr_test")
        assert get.call_count == 2
        assert all(
            not call.kwargs["allow_redirects"] and call.kwargs["verify"]
            for call in get.call_args_list
        )
