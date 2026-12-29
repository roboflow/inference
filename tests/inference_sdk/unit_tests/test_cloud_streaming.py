"""Cloud Streaming v1 contract from roboflow/docs a784deb8 and feed behavior."""

import asyncio
import inspect
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, patch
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
            "list_cloud_video_sources",
            "GET",
            "video-sources/v1",
            [],
            {"include_temporary": True},
            {"includeTemporary": "true"},
        ),
        (
            "get_cloud_workflow_interface",
            "GET",
            "video-sources/v1/workflow-interface",
            ["sample"],
            {},
            {"workflowUrl": "sample"},
        ),
        (
            "get_cloud_pull_capabilities",
            "GET",
            "video-sources/v1/pull/capabilities",
            [],
            {},
            None,
        ),
        (
            "create_cloud_pull_source",
            "POST",
            "video-sources/v1/pull",
            [{"field": 1}],
            {"idempotency_key": "unique-key"},
            None,
        ),
        (
            "get_cloud_pull_source",
            "GET",
            "video-sources/v1/sourceId/pull",
            ["sourceId"],
            {},
            None,
        ),
        (
            "update_cloud_pull_source",
            "PATCH",
            "video-sources/v1/sourceId/pull",
            ["sourceId", {"field": 1}],
            {},
            None,
        ),
        (
            "create_cloud_temporary_source",
            "POST",
            "video-sources/v1/temporary",
            [{"field": 1}],
            {"idempotency_key": "unique-key"},
            None,
        ),
        (
            "stop_cloud_temporary_source",
            "POST",
            "video-sources/v1/sourceId/stop-session",
            ["sourceId"],
            {},
            None,
        ),
        (
            "preview_cloud_video_source",
            "POST",
            "video-sources/v1/sourceId/preview",
            ["sourceId", {"field": 1}],
            {},
            None,
        ),
        (
            "create_cloud_source_recording",
            "POST",
            "video-sources/v1/sourceId/recordings",
            ["sourceId", {"field": 1}],
            {},
            None,
        ),
        (
            "list_cloud_source_recordings",
            "GET",
            "video-sources/v1/sourceId/recordings",
            ["sourceId"],
            {},
            None,
        ),
        (
            "get_cloud_source_recording",
            "GET",
            "video-sources/v1/sourceId/recordings/recordingId",
            ["sourceId", "recordingId"],
            {},
            None,
        ),
        (
            "cancel_cloud_source_recording",
            "POST",
            "video-sources/v1/sourceId/recordings/recordingId/cancel",
            ["sourceId", "recordingId"],
            {},
            None,
        ),
        ("list_cloud_stream_groups", "GET", "video-sources/v1/groups", [], {}, None),
        (
            "create_cloud_stream_group",
            "POST",
            "video-sources/v1/groups",
            [{"field": 1}],
            {},
            None,
        ),
        (
            "get_cloud_stream_group",
            "GET",
            "video-sources/v1/groups/groupId",
            ["groupId"],
            {},
            None,
        ),
        (
            "rename_cloud_stream_group",
            "PATCH",
            "video-sources/v1/groups/groupId",
            ["groupId", {"field": 1}],
            {},
            None,
        ),
        (
            "delete_cloud_stream_group",
            "DELETE",
            "video-sources/v1/groups/groupId",
            ["groupId"],
            {},
            None,
        ),
        (
            "add_cloud_stream_group_sources",
            "POST",
            "video-sources/v1/groups/groupId/sources",
            ["groupId", {"field": 1}],
            {},
            None,
        ),
        (
            "remove_cloud_stream_group_sources",
            "POST",
            "video-sources/v1/groups/groupId/sources/remove",
            ["groupId", {"field": 1}],
            {},
            None,
        ),
        (
            "create_cloud_stream_group_job",
            "POST",
            "video-sources/v1/groups/groupId/jobs",
            ["groupId", {"field": 1}],
            {"idempotency_key": "unique-key"},
            None,
        ),
        (
            "create_cloud_video_job",
            "POST",
            "video-sources/v1/sourceId/jobs",
            ["sourceId", {"field": 1}],
            {"idempotency_key": "unique-key"},
            None,
        ),
        (
            "list_cloud_video_jobs",
            "GET",
            "video-jobs/v1",
            [],
            {"active_only": True},
            {"activeOnly": "true"},
        ),
        ("get_cloud_video_job", "GET", "video-jobs/v1/jobId", ["jobId"], {}, None),
        (
            "cancel_cloud_video_job",
            "POST",
            "video-jobs/v1/jobId/cancel",
            ["jobId"],
            {},
            None,
        ),
        (
            "set_cloud_video_job_schedule",
            "PUT",
            "video-jobs/v1/jobId/schedule",
            ["jobId", {"field": 1}],
            {},
            None,
        ),
        (
            "hold_cloud_preview_job",
            "POST",
            "video-jobs/v1/jobId/hold-preview",
            ["jobId"],
            {},
            None,
        ),
        (
            "watch_cloud_video_job",
            "POST",
            "video-jobs/v1/jobId/watch",
            ["jobId", {"field": 1}],
            {},
            None,
        ),
        (
            "subscribe_cloud_video_job_results",
            "POST",
            "video-jobs/v1/jobId/results/subscribe",
            ["jobId"],
            {},
            None,
        ),
        (
            "get_cloud_batch_results",
            "GET",
            "video-jobs/v1/jobId/results",
            ["jobId"],
            {},
            None,
        ),
    ],
)
@pytest.mark.asyncio
async def test_v1_operation(client, operation, method, path, args, kwargs, query):
    with patch("requests.Session.request") as send:
        send.return_value.status_code = 200
        send.return_value.json.return_value = {"ok": True}
        assert getattr(client, operation)(*args, **kwargs) == {"ok": True}

    expected_headers = {"Authorization": "Bearer private-key"}
    if "idempotency_key" in kwargs:
        expected_headers["Idempotency-Key"] = kwargs["idempotency_key"]
    send.assert_called_once_with(
        method,
        "https://api.roboflow.eu/warehouse/" + path,
        headers=expected_headers,
        auth=ANY,
        timeout=30,
        params=query,
        json=args[-1] if args and isinstance(args[-1], dict) else None,
        allow_redirects=False,
    )

    async_method = getattr(client, operation + "_async")
    assert inspect.iscoroutinefunction(async_method)
    assert inspect.signature(async_method) == inspect.signature(
        getattr(client, operation)
    )
    with patch(
        "aiohttp.request", return_value=_async_response({"ok": True})
    ) as send_async:
        assert await async_method(*args, **kwargs) == {"ok": True}
    expected = {**send.call_args.kwargs, "timeout": aiohttp.ClientTimeout(total=30)}
    expected.pop("auth")
    send_async.assert_called_once_with(*send.call_args.args, **expected)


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


def test_idempotency_key_and_false_query(client):
    with patch("requests.Session.request", return_value=_response({})) as send:
        client.create_cloud_temporary_source()
        first = send.call_args.kwargs["headers"]["Idempotency-Key"]
        client.create_cloud_video_job("camera", {"modelId": "detector/1"})
        assert first != send.call_args.kwargs["headers"]["Idempotency-Key"]
        client.list_cloud_video_sources(include_temporary=False)
        assert send.call_args.kwargs["params"] == {"includeTemporary": "false"}


@pytest.mark.parametrize(
    "value", ["", ".", "..", "camera/../../elsewhere", "camera\\path"]
)
def test_reject_invalid_id(client, value):
    with patch("requests.Session.request") as send:
        with pytest.raises(ValueError):
            client.get_cloud_video_job(value)
        send.assert_not_called()


@pytest.mark.parametrize("status", [302, 400, 401, 429, 503])
def test_error_does_not_include_credentials(client, status):
    with patch(
        "requests.Session.request",
        return_value=_response({"message": "private-key"}, status),
    ):
        with pytest.raises(CloudStreamingError) as error:
            client.list_cloud_video_sources()
    assert error.value.status_code == status
    assert "private-key" not in str(error.value)


def test_no_automatic_replay_on_timeout(client):
    with patch(
        "requests.Session.request",
        side_effect=requests.Timeout("private-key"),
    ) as send:
        with pytest.raises(CloudStreamingError) as error:
            client.create_cloud_video_job("camera", {"workflowUrl": "detect"})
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
        events = list(client.iter_live_results("test", after=3))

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
            next(client.iter_live_results("test"))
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
        assert list(client.iter_live_results("test")) == []


def test_invalid_idempotency_key_does_not_create_job(client):
    with patch("requests.Session.request") as send:
        with pytest.raises(ValueError):
            client.create_cloud_video_job(
                "camera", {"workflowUrl": "demo"}, idempotency_key="bad"
            )
        send.assert_not_called()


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
            event async for event in client.iter_live_results_async("test", after=3)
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
            next(client.iter_live_results("job"))
        assert error.value.status_code == status
        assert send.call_count == 10

    with patch("asyncio.sleep") as wait, patch(
        "aiohttp.request",
        side_effect=[_async_response(_GRANT), _async_response({}, status)] * 5,
    ) as send_async:
        with pytest.raises(CloudStreamingError, match="5 consecutive") as error:
            await anext(client.iter_live_results_async("job"))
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
        assert list(client.iter_live_results("job")) == []


@pytest.mark.asyncio
async def test_cancel_pending_poll_releases_transport_without_stopping_job(client):
    started = asyncio.Event()

    async def read(**kwargs):
        started.set()
        await asyncio.Future()

    poll = _async_response({})
    poll.__aenter__.return_value.json.side_effect = read
    with patch("aiohttp.request", side_effect=[_async_response(_GRANT), poll]) as send:
        task = asyncio.create_task(anext(client.iter_live_results_async("job")))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        poll.__aexit__.assert_awaited_once()
        assert send.call_count == 2


@pytest.mark.asyncio
async def test_async_timeout_is_safe_and_creation_is_not_replayed(client):
    with patch("aiohttp.request", side_effect=TimeoutError("private-key")) as send:
        with pytest.raises(CloudStreamingError) as error:
            await client.create_cloud_video_job_async("camera", {"modelId": "detect/1"})
        send.assert_called_once()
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
            client.list_cloud_video_jobs()

    with patch("aiohttp.request", return_value=_async_response(payload, 400)):
        with pytest.raises(CloudStreamingError, match=expected) as async_error:
            await client.list_cloud_video_jobs_async()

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
            await anext(client.iter_live_results_async("job"))
        send.assert_called_once()


@pytest.mark.asyncio
async def test_async_invalid_idempotency_key_does_not_create_job(client):
    with patch("aiohttp.request") as send:
        with pytest.raises(ValueError):
            await client.create_cloud_video_job_async(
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
        next(client.iter_live_results("job"))

    subscribe, poll = (call.args[0] for call in send.call_args_list)
    assert subscribe.headers["Authorization"] == "Bearer private-key"
    assert poll.headers["Authorization"] == "Bearer feed-only"
