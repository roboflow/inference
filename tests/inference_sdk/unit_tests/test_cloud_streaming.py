"""Cloud Streaming v1 contract from roboflow/docs a784deb8 and feed behavior."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from urllib.parse import urlsplit

import aiohttp
import pytest
import requests

from inference_sdk import CloudStreamingClient, CloudStreamingError


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        "inference_sdk.cloud_streaming.RF_API_BASE_URL", "https://api.roboflow.eu"
    )
    return CloudStreamingClient(workspace="warehouse", api_key="private-key")


@pytest.mark.parametrize(
    "operation, method, path, args, kwargs, query",
    [
        (
            "_create_cloud_temporary_source",
            "POST",
            "video-sources/v1/temporary",
            [{"field": 1}],
            {"idempotency_key": "unique-key"},
            None,
        ),
        (
            "_stop_cloud_temporary_source",
            "POST",
            "video-sources/v1/sourceId/stop-session",
            ["sourceId"],
            {},
            None,
        ),
        (
            "_create_cloud_video_job",
            "POST",
            "video-sources/v1/sourceId/jobs",
            ["sourceId", {"field": 1}],
            {"idempotency_key": "unique-key"},
            None,
        ),
        ("_get_cloud_video_job", "GET", "video-jobs/v1/jobId", ["jobId"], {}, None),
        (
            "_cancel_cloud_video_job",
            "POST",
            "video-jobs/v1/jobId/cancel",
            ["jobId"],
            {},
            None,
        ),
        (
            "_hold_cloud_preview_job",
            "POST",
            "video-jobs/v1/jobId/hold-preview",
            ["jobId"],
            {},
            None,
        ),
        (
            "_watch_cloud_video_job",
            "POST",
            "video-jobs/v1/jobId/watch",
            ["jobId", {"field": 1}],
            {},
            None,
        ),
        (
            "_subscribe_cloud_video_job_results",
            "POST",
            "video-jobs/v1/jobId/results/subscribe",
            ["jobId"],
            {},
            None,
        ),
    ],
)
@pytest.mark.asyncio
async def test_v1_operation(client, operation, method, path, args, kwargs, query):
    expected_headers = {"Authorization": "Bearer private-key"}
    if "idempotency_key" in kwargs:
        expected_headers["Idempotency-Key"] = kwargs["idempotency_key"]
    with patch("aiohttp.request", return_value=_async_response({"ok": True})) as send:
        assert await getattr(client, operation + "_async")(*args, **kwargs) == {
            "ok": True
        }
    send.assert_called_once_with(
        method,
        "https://api.roboflow.eu/warehouse/" + path,
        headers=expected_headers,
        timeout=aiohttp.ClientTimeout(total=30),
        params=query,
        json=args[-1] if args and isinstance(args[-1], dict) else None,
        allow_redirects=False,
    )


def _async_response(payload, status=200):
    context = MagicMock()
    context.__aenter__.return_value = Mock(
        status=status, json=AsyncMock(return_value=payload)
    )
    return context


def _response(payload, status=200):
    response = Mock(status_code=status)
    response.json.return_value = payload
    return response


@pytest.mark.asyncio
async def test_idempotency_key(client):
    with patch("aiohttp.request", return_value=_async_response({})) as send:
        await client._create_cloud_temporary_source_async()
        first = send.call_args.kwargs["headers"]["Idempotency-Key"]
        await client._create_cloud_video_job_async("camera", {"modelId": "detector/1"})
        assert first != send.call_args.kwargs["headers"]["Idempotency-Key"]


@pytest.mark.parametrize(
    "value", ["", ".", "..", "camera/../../elsewhere", "camera\\path"]
)
def test_reject_invalid_id(client, value):
    with patch("requests.Session.request") as send:
        with pytest.raises(ValueError):
            client._subscribe_cloud_video_job_results(value)
        send.assert_not_called()


@pytest.mark.parametrize("status", [302, 400, 401, 429, 503])
def test_error_does_not_include_credentials(client, status):
    with patch(
        "requests.Session.request",
        return_value=_response({"message": "private-key"}, status),
    ):
        with pytest.raises(CloudStreamingError) as error:
            client._subscribe_cloud_video_job_results("id")
    assert error.value.status_code == status
    assert "private-key" not in str(error.value)


def test_no_automatic_replay_on_timeout(client):
    with patch(
        "requests.Session.request",
        side_effect=requests.Timeout("private-key"),
    ) as send:
        with pytest.raises(CloudStreamingError) as error:
            client._subscribe_cloud_video_job_results("job")
        send.assert_called_once()
    assert "private-key" not in str(error.value)


def test_feed_cursors_renewal_and_grant_isolation(client):
    grant = {
        "pollUrl": "https://processor.example/poll?job=test",
        "accessToken": "feed-only",
        "executionGeneration": 2,
    }
    with patch("inference_sdk.cloud_streaming.time.sleep") as sleep, patch(
        "requests.Session.request",
        side_effect=[
            _response({"retryAfterSeconds": 3}),
            _response(grant),
            _response({"cursor": 7, "events": [{"count": 2}]}),
            _response({}, 401),
            _response(grant),
            _response({}, 404),
            _response({**grant, "executionGeneration": 3}),
            _response({"cursor": 1, "events": [{"count": 0}]}),
            _response({}, 404),
            _response({"ended": True, "successorJobId": "next"}),
            _response({"ended": True}),
        ],
    ) as send:
        events = list(
            client.iter_live_results("test", after=3, results_transport="polling")
        )

    assert events == [
        {
            "jobId": "test",
            "executionGeneration": 2,
            "type": "gap",
            "fromSeq": 4,
            "toSeq": 5,
        },
        {
            "jobId": "test",
            "executionGeneration": 2,
            "type": "result",
            "seq": 6,
            "result": {"count": 2},
        },
        {
            "jobId": "test",
            "executionGeneration": 3,
            "type": "result",
            "seq": 0,
            "result": {"count": 0},
        },
    ]
    sleep.assert_any_call(3)
    calls = send.call_args_list
    assert calls[2].kwargs["params"] == {"cursor": 4}
    assert calls[5].kwargs["params"] == {"cursor": 7}
    assert calls[7].kwargs["params"] is None
    assert calls[-1].args[1].endswith("/next/results/subscribe")
    for call in calls:
        is_feed = urlsplit(call.args[1]).hostname == "processor.example"
        token = "feed-only" if is_feed else "private-key"
        assert call.kwargs["headers"] == {"Authorization": f"Bearer {token}"}


def test_refuse_plaintext_feed(client):
    with patch(
        "requests.Session.request",
        return_value=_response(
            {"pollUrl": "http://example.org", "accessToken": "feed"}
        ),
    ) as send:
        with pytest.raises(CloudStreamingError):
            next(client.iter_live_results("test", results_transport="polling"))
        send.assert_called_once()


def test_empty_feed_resubscribes_to_detect_stopped_job(client):
    grant = {"pollUrl": "https://processor.example/poll", "accessToken": "temporary"}
    with patch("inference_sdk.cloud_streaming.time.sleep"), patch(
        "inference_sdk.cloud_streaming.time.monotonic", side_effect=[0, 0, 61]
    ), patch(
        "requests.Session.request",
        side_effect=[
            _response(grant),
            _response({"cursor": 1, "events": []}),
            _response({"ended": True}),
        ],
    ):
        assert list(client.iter_live_results("test", results_transport="polling")) == []


_GRANT = {
    "pollUrl": "https://processor.example/poll?job=test",
    "accessToken": "feed-only",
    "executionGeneration": 2,
}


@pytest.mark.asyncio
async def test_async_feed_resumes_and_tracks_replacements(client):
    responses = [
        {"retryAfterSeconds": 3},
        _GRANT,
        {"events": [{"count": 4}], "cursor": 7},
        401,
        _GRANT,
        {"events": [{"count": 5}], "cursor": 8},
        404,
        {"ended": True, "successorJobId": "new"},
        {**_GRANT, "executionGeneration": 0},
        {"events": [{"count": 1}], "cursor": 1},
        404,
        {"ended": True},
    ]
    with patch("asyncio.sleep") as sleep, patch(
        "aiohttp.request",
        side_effect=[
            _async_response({}, r) if isinstance(r, int) else _async_response(r)
            for r in responses
        ],
    ) as send:
        events = [
            event
            async for event in client.iter_live_results_async(
                "test", after=3, results_transport="polling"
            )
        ]

    assert events == [
        {
            "jobId": "test",
            "executionGeneration": 2,
            "type": "gap",
            "fromSeq": 4,
            "toSeq": 5,
        },
        {
            "jobId": "test",
            "executionGeneration": 2,
            "type": "result",
            "seq": 6,
            "result": {"count": 4},
        },
        {
            "jobId": "test",
            "executionGeneration": 2,
            "type": "result",
            "seq": 7,
            "result": {"count": 5},
        },
        {
            "jobId": "new",
            "executionGeneration": 0,
            "type": "result",
            "seq": 0,
            "result": {"count": 1},
        },
    ]
    sleep.assert_any_await(3)
    calls = send.call_args_list
    assert calls[2].kwargs["params"] == {"cursor": 4}
    assert calls[5].kwargs["params"] == {"cursor": 7}
    assert calls[9].kwargs["params"] is None
    assert calls[-1].args[1].endswith("/new/results/subscribe")
    for call in calls:
        is_feed = urlsplit(call.args[1]).hostname == "processor.example"
        token = "feed-only" if is_feed else "private-key"
        assert call.kwargs["headers"] == {"Authorization": f"Bearer {token}"}
        assert call.kwargs["allow_redirects"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404, 429, 502, 503, 504])
async def test_persistent_poll_failure_is_bounded(client, status):
    with patch("time.sleep") as sleep, patch(
        "requests.Session.request",
        side_effect=[_response(_GRANT), _response({}, status)] * 5,
    ) as send:
        with pytest.raises(CloudStreamingError, match="5 consecutive") as error:
            next(client.iter_live_results("job", results_transport="polling"))
        assert error.value.status_code == status
        assert send.call_count == 10

    with patch("asyncio.sleep") as wait, patch(
        "aiohttp.request",
        side_effect=[_async_response(_GRANT), _async_response({}, status)] * 5,
    ) as send_async:
        with pytest.raises(CloudStreamingError, match="5 consecutive") as error:
            await anext(
                client.iter_live_results_async("job", results_transport="polling")
            )
        assert error.value.status_code == status
        assert send_async.call_count == 10

    assert wait.await_args_list == sleep.call_args_list
    assert [call.args[0] for call in wait.await_args_list] == (
        [5, 5, 5, 8] if status == 429 else [1, 2, 4, 8]
    )


def test_successful_poll_resets_retry_budget(client):
    failures = [_response(_GRANT), _response({}, 403)] * 4
    with patch("time.sleep"), patch(
        "requests.Session.request",
        side_effect=[
            *failures,
            _response(_GRANT),
            _response({"cursor": 0, "events": []}),
            _response({}, 401),
            _response({"ended": True}),
        ],
    ):
        assert list(client.iter_live_results("job", results_transport="polling")) == []


@pytest.mark.asyncio
async def test_cancel_pending_poll_releases_transport_without_stopping_job(client):
    started = asyncio.Event()

    async def read(**kwargs):
        started.set()
        await asyncio.Future()

    poll = _async_response({})
    poll.__aenter__.return_value.json.side_effect = read
    with patch("aiohttp.request", side_effect=[_async_response(_GRANT), poll]) as send:
        task = asyncio.create_task(
            anext(client.iter_live_results_async("job", results_transport="polling"))
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        poll.__aexit__.assert_awaited_once()
        assert send.call_count == 2


@pytest.mark.asyncio
async def test_async_timeout_replays_creation_once_with_same_key(client):
    with patch(
        "aiohttp.request", side_effect=TimeoutError("private-key")
    ) as send, patch("asyncio.sleep"):
        with pytest.raises(CloudStreamingError) as error:
            await client._create_cloud_video_job_async(
                "camera", {"modelId": "detect/1"}
            )
        assert send.call_count == 2
        assert send.call_args_list[0] == send.call_args_list[1]
        assert "private-key" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "detail, expected",
    [
        ("a preview job takes one camera", "a preview job takes one camera"),
        ({"message": "workflowUrl is required"}, "workflowUrl is required"),
        (
            {"message": "rtsp://secret@camera", "hint": "private-key"},
            "Check the request fields",
        ),
        ("https://processor.example?key=private-key", "Check the request fields"),
    ],
)
async def test_validation_errors_only_show_safe_details(client, detail, expected):
    payload = {"error": detail}
    with patch("requests.Session.request", return_value=_response(payload, 400)):
        with pytest.raises(CloudStreamingError, match=expected) as sync_error:
            client._subscribe_cloud_video_job_results("id")

    with patch("aiohttp.request", return_value=_async_response(payload, 400)):
        with pytest.raises(CloudStreamingError, match=expected) as async_error:
            await client._get_cloud_video_job_async("id")

    assert str(sync_error.value) == str(async_error.value)
    assert "private-key" not in str(sync_error.value)
    assert "secret" not in str(sync_error.value)


@pytest.mark.asyncio
async def test_async_invalid_grant_never_sends_token(client):
    with patch(
        "aiohttp.request",
        return_value=_async_response(
            {**_GRANT, "pollUrl": "http://processor.example/poll"}
        ),
    ) as send:
        with pytest.raises(CloudStreamingError, match="invalid live results grant"):
            await anext(
                client.iter_live_results_async("job", results_transport="polling")
            )
        send.assert_called_once()


@pytest.mark.asyncio
async def test_async_invalid_idempotency_key_does_not_create_job(client):
    with patch("aiohttp.request") as send:
        with pytest.raises(ValueError):
            await client._create_cloud_video_job_async(
                "camera", {"workflowUrl": "demo"}, idempotency_key="bad"
            )
        send.assert_not_called()


def test_sync_bearer_credentials_take_precedence_over_netrc(
    client, tmp_path, monkeypatch
):
    netrc = tmp_path / "netrc"
    netrc.write_text(
        "machine api.roboflow.eu login local password example\n"
        "machine processor.example login local password example\n"
    )
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))

    # Let requests prepare both requests, including its normal auth selection.
    with patch(
        "requests.Session.send",
        side_effect=[_response(_GRANT), _response({"cursor": 1, "events": [{}]})],
    ) as send:
        next(client.iter_live_results("job", results_transport="polling"))

    subscribe, poll = (call.args[0] for call in send.call_args_list)
    assert subscribe.headers["Authorization"] == "Bearer private-key"
    assert poll.headers["Authorization"] == "Bearer feed-only"


_WS_GRANT = {**_GRANT, "eventsUrl": "wss://processor.example/events/ws?job=test"}


def _socket(*messages, generation=2, job="test", next_seq=0):
    context = MagicMock()
    ws = context.__aenter__.return_value
    ws.receive = AsyncMock(
        return_value=Mock(
            type=aiohttp.WSMsgType.TEXT,
            json=Mock(
                return_value={
                    "type": "hello",
                    "protocol": 1,
                    "nextSeq": next_seq,
                    "jobId": job,
                    "executionGeneration": generation,
                }
            ),
        )
    )
    ws.exception = Mock(return_value=None)
    ws.__aiter__.return_value = [
        Mock(type=aiohttp.WSMsgType.TEXT, json=Mock(return_value=message))
        for message in messages
    ]
    return context


def test_default_socket_reconnects_and_closes(client):
    from inference_sdk import ResultsTransport

    assert ResultsTransport.WEBSOCKET.value == "websocket"
    assert ResultsTransport.POLLING.value == "polling"
    gap = {"type": "gap", "fromSeq": 4, "toSeq": 6}
    result = {"type": "result", "seq": 7, "result": {"outputs": {}}}
    first = _socket(gap, result)
    second = _socket({"type": "end", "reason": "completed"})
    with patch.object(
        client,
        "_subscribe_cloud_video_job_results_async",
        side_effect=[
            _WS_GRANT,
            {**_WS_GRANT, "accessToken": "renewed"},
            {"ended": True},
        ],
    ), patch(
        "aiohttp.ClientSession.ws_connect", side_effect=[first, second]
    ) as connect, patch(
        "asyncio.sleep"
    ):
        events = list(client.iter_live_results("test", after=3))
    assert events == [
        dict(message, jobId="test", executionGeneration=2) for message in (gap, result)
    ]
    for call, cursor, token in zip(
        connect.call_args_list, [3, 7], ["feed-only", "renewed"]
    ):
        assert (
            str(call.args[0])
            == f"wss://processor.example/events/ws?job=test&after={cursor}"
        )
        assert call.kwargs["headers"] == {"Authorization": f"Bearer {token}"}
    first.__aexit__.assert_awaited_once()
    second.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_websocket_resets_after_restart_and_successor(client):
    message = {"type": "result", "seq": 0, "result": {}}
    sockets = [
        _socket(message),
        _socket(message, generation=3),
        _socket(message, job="next"),
    ]
    with patch.object(
        client,
        "_subscribe_cloud_video_job_results_async",
        side_effect=[
            _WS_GRANT,
            {**_WS_GRANT, "executionGeneration": 3},
            {"ended": True, "successorJobId": "next"},
            _WS_GRANT,
            {"ended": True},
        ],
    ), patch("aiohttp.ClientSession.ws_connect", side_effect=sockets) as connect, patch(
        "asyncio.sleep"
    ):
        events = [
            event
            async for event in client.iter_live_results_async(
                "test", results_transport="websocket"
            )
        ]
    assert [e["jobId"] for e in events] == ["test", "test", "next"]
    assert [e["executionGeneration"] for e in events] == [2, 3, 2]
    assert all("after" not in call.args[0].query for call in connect.call_args_list)


@pytest.mark.asyncio
async def test_websocket_bounds_retries(client):
    with patch.object(
        client, "_subscribe_cloud_video_job_results_async", return_value=_WS_GRANT
    ), patch(
        "aiohttp.ClientSession.ws_connect",
        side_effect=aiohttp.WSServerHandshakeError(
            Mock(), (), status=429, message="sensitive"
        ),
    ), patch(
        "asyncio.sleep"
    ) as sleep:
        with pytest.raises(CloudStreamingError, match="5 consecutive") as error:
            await anext(client.iter_live_results_async("test"))
        assert error.value.status_code == 429
        assert [args.args[0] for args in sleep.await_args_list] == [5, 5, 5, 8]


@pytest.mark.parametrize(
    "url",
    [
        "ws://processor.example",
        "wss://user@processor.example",
        "https://processor.example",
    ],
)
def test_socket_rejects_invalid_grant(client, url):
    with patch.object(
        client,
        "_subscribe_cloud_video_job_results_async",
        return_value={**_WS_GRANT, "eventsUrl": url},
    ), patch("aiohttp.ClientSession.ws_connect") as connect:
        with pytest.raises(CloudStreamingError, match="grant"):
            next(client.iter_live_results("test"))
        connect.assert_not_called()


def test_invalid_transport_rejected_before_job_creation(client):
    with pytest.raises(ValueError):
        client.stream("camera", workflow="demo", results_transport="invalid")


@pytest.mark.asyncio
async def test_wrong_job_handshake_stops_without_retry(client):
    socket = _socket(job="other")
    with patch.object(
        client, "_subscribe_cloud_video_job_results_async", return_value=_WS_GRANT
    ), patch("aiohttp.ClientSession.ws_connect", return_value=socket) as connect:
        with pytest.raises(CloudStreamingError, match="handshake"):
            await anext(client.iter_live_results_async("test"))
        connect.assert_called_once()
        socket.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_socket_does_not_follow_redirects(client):
    @asynccontextmanager
    async def handshake(session, url, **kwargs):
        await session.trace_configs[0].on_request_redirect.send(
            session, None, Mock(response=Mock(status=307))
        )
        pytest.fail("Redirect accepted")
        yield

    with patch.object(
        client, "_subscribe_cloud_video_job_results_async", return_value=_WS_GRANT
    ), patch("aiohttp.ClientSession.ws_connect", handshake):
        with pytest.raises(CloudStreamingError, match="redirect") as exc:
            await anext(client.iter_live_results_async("test"))
        assert exc.value.status_code == 307
        assert "feed-only" not in str(exc.value)


def test_sync_socket_early_close_releases_feed(client):
    socket = _socket({"type": "result", "seq": 0, "result": {}})
    with patch.object(
        client, "_subscribe_cloud_video_job_results_async", return_value=_WS_GRANT
    ), patch("aiohttp.ClientSession.ws_connect", return_value=socket):
        reader = client.iter_live_results("test")
        assert next(reader)["seq"] == 0
        reader.close()
        socket.__aexit__.assert_awaited_once()


@pytest.mark.parametrize(
    "next_seq,after,expected", [(0, None, -1), (1, None, 0), (15, 3, 3)]
)
def test_resume_before_first_result(client, next_seq, after, expected):
    first = _socket(next_seq=next_seq)
    second = _socket(
        *(
            {"type": "result", "seq": n, "result": {}}
            for n in (expected + 1, expected + 2)
        ),
        next_seq=expected + 1,
    )
    with patch.object(
        client,
        "_subscribe_cloud_video_job_results_async",
        side_effect=[_WS_GRANT, _WS_GRANT, {"ended": True}],
    ), patch(
        "aiohttp.ClientSession.ws_connect", side_effect=[first, second]
    ) as connect, patch(
        "asyncio.sleep"
    ):
        events = list(client.iter_live_results("test", after=after))
    assert connect.call_args_list[1].args[0].query["after"] == str(expected)
    assert [e["seq"] for e in events] == [expected + 1, expected + 2]


@pytest.mark.parametrize("invalid", [None, -1, True, "1"])
def test_socket_validates_next_sequence(client, invalid):
    with patch.object(
        client, "_subscribe_cloud_video_job_results_async", return_value=_WS_GRANT
    ), patch(
        "aiohttp.ClientSession.ws_connect", return_value=_socket(next_seq=invalid)
    ):
        with pytest.raises(CloudStreamingError, match="handshake"):
            next(client.iter_live_results("test"))


def test_websocket_reports_terminal_error(client):
    with patch.object(
        client, "_subscribe_cloud_video_job_results_async", return_value=_WS_GRANT
    ), patch(
        "aiohttp.ClientSession.ws_connect",
        return_value=_socket({"type": "end", "reason": "error"}),
    ):
        with pytest.raises(CloudStreamingError, match="job failed"):
            next(client.iter_live_results("test"))


@pytest.mark.parametrize("async_handler", [False, True])
@pytest.mark.asyncio
async def test_close_stops_buffered_polling_callbacks(client, async_handler):
    client._create_cloud_video_job_async = AsyncMock(
        return_value={"job": {"id": "preview"}}
    )
    client._cancel_cloud_video_job_async = AsyncMock()
    session = client.stream("camera", workflow="detect", results_transport="polling")
    seen = []

    def receive(outputs, event):
        seen.append(event["seq"])
        session.close()

    async def receive_async(outputs, event):
        receive(outputs, event)

    session.on_data()(receive_async if async_handler else receive)
    extra = Mock()
    session.on_data()(extra)
    page = {"cursor": 5, "events": [{"outputs": {}} for _ in range(5)]}
    with patch(
        "aiohttp.request", side_effect=[_async_response(_GRANT), _async_response(page)]
    ):
        await session.run_async()

    assert seen == [0]
    extra.assert_not_called()
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")


def test_reconnect_after_poll_transport_loss(client):
    with patch("time.sleep"), patch(
        "requests.Session.request",
        side_effect=[
            _response(_GRANT),
            _response({"cursor": 1, "events": [{}]}),
            requests.ConnectionError("lost"),
            _response(_GRANT),
            _response({"cursor": 2, "events": [{}]}),
        ],
    ) as send:
        reader = client.iter_live_results("test", results_transport="polling")
        assert next(reader)["seq"] == 0
        assert next(reader)["seq"] == 1
        assert send.call_args.kwargs["params"] == {"cursor": 1}
        reader.close()


@pytest.mark.asyncio
async def test_socket_recovers_subscription_and_generation_race(client):
    with patch.object(
        client,
        "_subscribe_cloud_video_job_results_async",
        side_effect=[
            _WS_GRANT,
            CloudStreamingError("unavailable", status_code=503),
            _WS_GRANT,
            {**_WS_GRANT, "executionGeneration": 3},
            {"ended": True},
        ],
    ), patch(
        "aiohttp.ClientSession.ws_connect",
        side_effect=[
            _socket(),
            _socket(generation=3),
            _socket({"type": "result", "seq": 0, "result": {}}, generation=3),
        ],
    ), patch(
        "asyncio.sleep"
    ):
        events = [event async for event in client.iter_live_results_async("test")]
    assert [e["executionGeneration"] for e in events] == [3]


@pytest.mark.asyncio
async def test_empty_socket_closes_are_bounded(client):
    with patch.object(
        client, "_subscribe_cloud_video_job_results_async", return_value=_WS_GRANT
    ), patch(
        "aiohttp.ClientSession.ws_connect", side_effect=[_socket() for _ in range(5)]
    ) as connect, patch(
        "asyncio.sleep"
    ):
        with pytest.raises(CloudStreamingError, match="5 consecutive"):
            await anext(client.iter_live_results_async("test"))
    assert connect.call_count == 5


@pytest.mark.asyncio
async def test_same_key_recovers_both_allocations(client):
    with patch(
        "aiohttp.request",
        side_effect=[
            TimeoutError(),
            _async_response({"sourceId": "temp"}),
            aiohttp.ClientConnectionError(),
            _async_response({"job": {"id": "owned"}}),
        ],
    ) as send, patch("asyncio.sleep"):
        await client._create_cloud_temporary_source_async()
        await client._create_cloud_video_job_async("temp", {"modelId": "demo/1"})
    first, second, third, fourth = send.call_args_list
    assert first == second and third == fourth
    assert (
        first.kwargs["headers"]["Idempotency-Key"]
        != third.kwargs["headers"]["Idempotency-Key"]
    )


@pytest.mark.asyncio
async def test_proxy_uses_https_settings_for_websocket_and_respects_bypass(monkeypatch):
    from inference_sdk.cloud_streaming import _proxy_options

    monkeypatch.setenv("https_proxy", "http://proxy.invalid:8080")
    monkeypatch.setenv("no_proxy", "local.invalid")
    for scheme in ("https", "wss"):
        assert await _proxy_options(f"{scheme}://remote.invalid") == {
            "proxy": "http://proxy.invalid:8080"
        }
        assert await _proxy_options(f"{scheme}://local.invalid") == {}


def test_subscription_retry_is_bounded_and_preserves_auth_errors(client):
    with patch("time.sleep"), patch(
        "requests.Session.request", return_value=_response({}, 503)
    ) as send:
        with pytest.raises(CloudStreamingError, match="5 consecutive"):
            next(client.iter_live_results("test", results_transport="polling"))
        assert send.call_count == 5
    with patch("requests.Session.request", return_value=_response({}, 403)) as send:
        with pytest.raises(CloudStreamingError) as failure:
            next(client.iter_live_results("test", results_transport="polling"))
        send.assert_called_once()
        assert failure.value.status_code == 403
