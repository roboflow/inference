"""Inference session ownership, callbacks and cleanup without camera access."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from inference_sdk import CloudStreamingClient, CloudStreamingError, ResultsTransport


@pytest.fixture
def client():
    sdk = CloudStreamingClient(workspace="demo", api_key="test")
    sdk._create_cloud_video_job_async = AsyncMock(
        return_value={"job": {"id": "preview"}}
    )
    sdk._cancel_cloud_video_job_async = AsyncMock()
    sdk._stop_cloud_temporary_source_async = AsyncMock()
    sdk._create_cloud_temporary_source_async = AsyncMock(
        return_value={
            "sourceId": "tmp-camera",
            "whipUrl": "https://publisher.invalid/whip",
        }
    )
    sdk.iter_live_results_async = results
    return sdk


async def results(job_id, *, results_transport):
    yield {
        "type": "result",
        "jobId": job_id,
        "seq": 2,
        "result": {"outputs": {"objects": [1]}},
    }
    await asyncio.Future()


@pytest.mark.parametrize(
    "options, transport",
    [
        ({}, ResultsTransport.WEBSOCKET),
        ({"results_transport": "polling"}, ResultsTransport.POLLING),
    ],
)
def test_connected_camera(client, options, transport):
    client.iter_live_results_async = Mock(side_effect=results)
    session = client.stream("connected", workflow="detect", **options)
    seen = []

    @session.on_data("objects")
    def receive(data, event):
        seen.append((data, event["seq"]))
        session.close()

    session.run()
    assert seen == [([1], 2)]
    client.iter_live_results_async.assert_called_once_with(
        "preview", results_transport=transport
    )
    client._create_cloud_video_job_async.assert_awaited_once_with(
        "connected", {"workflowUrl": "detect", "autoSize": True, "purpose": "preview"}
    )
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")
    client._stop_cloud_temporary_source_async.assert_not_called()
    with pytest.raises(RuntimeError):
        session.run()


@pytest.mark.asyncio
async def test_callback_failure_cancels_only_preview(client):
    session = client.stream("camera", model_id="detector/1")

    @session.on_data()
    async def fail(data, event):
        assert data == {"objects": [1]}
        raise ValueError("bad prediction")

    with pytest.raises(ValueError, match="bad prediction"):
        await session.run_async()
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")
    client._stop_cloud_temporary_source_async.assert_not_called()


@pytest.mark.asyncio
async def test_cancel_during_creation(client):
    response = asyncio.Future()
    started = asyncio.Event()

    async def create(*args):
        started.set()
        return await response

    client._create_cloud_video_job_async = create
    session = client.stream("camera", workflow={"version": "1.0"})
    task = asyncio.create_task(session.run_async())
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    response.set_result({"job": {"id": "late"}})
    with pytest.raises(asyncio.CancelledError):
        await task
    client._cancel_cloud_video_job_async.assert_awaited_once_with("late")


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"workflow": "x", "model_id": "y"},
        {"model_id": "x", "video_output": "image"},
        {"workflow": ""},
    ],
)
def test_reject_invalid_inputs(client, kwargs):
    with pytest.raises(ValueError):
        client.stream("camera", **kwargs)
    client._create_cloud_video_job_async.assert_not_called()


@pytest.mark.asyncio
async def test_failed_publisher_releases_owned_source(client):
    pytest.importorskip("aiortc")
    from inference_sdk.webrtc import WebcamSource

    source = WebcamSource()
    source.cleanup = AsyncMock()
    with patch(
        "inference_sdk._cloud_media._publish",
        side_effect=CloudStreamingError("offline"),
    ), patch("cv2.VideoCapture", side_effect=AssertionError):
        with pytest.raises(CloudStreamingError, match="offline"):
            await client.stream(source, workflow="test").run_async()
    source.cleanup.assert_awaited_once()
    client._stop_cloud_temporary_source_async.assert_awaited_once_with("tmp-camera")
    client._create_cloud_video_job_async.assert_not_called()


@pytest.mark.asyncio
async def test_reject_unsafe_media_url():
    pytest.importorskip("aiortc")
    from inference_sdk._cloud_media import _negotiate

    with patch("aiohttp.request") as send:
        with pytest.raises(CloudStreamingError) as exc:
            await _negotiate(Mock(), "http://publisher.invalid/?key=private")
        assert "private" not in str(exc.value)
        send.assert_not_called()


def test_public_passive_relay_only():
    pytest.importorskip("aiortc")
    from inference_sdk._cloud_ice import _relay_targets

    sdp = "\r\n".join(
        [
            "a=candidate:1 1 tcp 1 10.0.0.1 8189 typ host tcptype passive",
            "a=candidate:2 1 tcp 1 1.1.1.1 8189 typ host tcptype passive",
            "a=candidate:3 1 tcp 1 1.1.1.2 8189 typ host tcptype active",
            "a=candidate:4 1 tcp 1 1.1.1.3 8888 typ host tcptype passive",
            "a=candidate:5 1 udp 1 1.1.1.4 8189 typ host",
        ]
    )
    assert _relay_targets(sdp) == ["1.1.1.1"]


@pytest.mark.asyncio
async def test_loopback_framing():
    pytest.importorskip("aiortc")
    from inference_sdk._cloud_ice import _Framer

    writer, transport = Mock(), Mock()
    writer.is_closing.return_value = False
    writer.transport.get_write_buffer_size.return_value = 0
    local = ("127.0.0.1", 10000)
    framer = _Framer(writer, allowed={local})
    framer.datagram_received(b"ignored", ("127.0.0.1", 1234))
    framer.datagram_received(b"abc", local)
    writer.write.assert_called_once_with(b"\x00\x03abc")
    reader = asyncio.StreamReader()
    reader.feed_data(b"\x00\x00\x00\x03two\x00\x05ab")
    reader.feed_eof()
    await framer._receive(reader, transport=transport)
    transport.sendto.assert_called_once_with(b"two", local)
    writer.close.assert_called_once()
    transport.close.assert_called_once()


@pytest.mark.asyncio
async def test_temporary_camera_ownership(client):
    pytest.importorskip("aiortc")
    from inference_sdk import _cloud_media as media
    from inference_sdk.webrtc import WebcamSource

    src = WebcamSource()
    src.cleanup = AsyncMock()
    peer = Mock(
        connectionState="connected",
        close=AsyncMock(),
        getSenders=Mock(return_value=[Mock(track=Mock(readyState="live"))]),
    )
    lease = asyncio.Event()

    async def hold(job_id):
        lease.set()
        return {"held": True}

    client._hold_cloud_preview_job_async = hold
    session = client.stream(src, workflow="test")

    @session.on_data()
    async def receive(data, event):
        await lease.wait()
        session.close()

    original = asyncio.sleep

    async def tick(seconds):
        await original(0 if seconds == 30 else seconds)

    with patch.object(media, "_peer", return_value=peer), patch.object(
        media, "_publish", new_callable=AsyncMock
    ), patch("asyncio.sleep", tick):
        await asyncio.wait_for(session.run_async(), timeout=3)
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")
    client._stop_cloud_temporary_source_async.assert_awaited_once_with("tmp-camera")
    src.cleanup.assert_awaited_once()
    peer.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["ended", "cleared", "removed"])
async def test_capture_loss_stops_owned_job_and_publisher(client, loss):
    pytest.importorskip("aiortc")
    from inference_sdk import _cloud_media as media
    from inference_sdk.webrtc import WebcamSource

    source = WebcamSource()
    source.cleanup = AsyncMock()
    peer = Mock(connectionState="connected", close=AsyncMock())
    sender = Mock(track=Mock(readyState="live"))
    peer.getSenders.return_value = [sender]
    session = client.stream(source, workflow="test")

    @session.on_data()
    def lose_camera(outputs, event):
        assert session.job_id == "preview"
        if loss == "ended":
            sender.track.readyState = "ended"
        elif loss == "cleared":
            sender.track = None
        else:
            peer.getSenders.return_value = []

    with patch.object(media, "_peer", return_value=peer), patch.object(
        media, "_publish", new_callable=AsyncMock
    ):
        with pytest.raises(CloudStreamingError, match="capture ended"):
            await asyncio.wait_for(session.run_async(), timeout=4)
    client._stop_cloud_temporary_source_async.assert_awaited_once_with("tmp-camera")
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")
    source.cleanup.assert_awaited_once()
    peer.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["websocket", "polling", "video"])
async def test_failed_preview_raises_and_cleans_up(client, mode):
    if mode == "video":
        pytest.importorskip("aiortc")
        client._get_cloud_video_job_async = AsyncMock(
            return_value={"job": {"state": "error"}}
        )
        session = client.stream("camera", workflow="detect")
        session.on_frame(Mock())
    else:
        del client.iter_live_results_async
        client._subscribe_cloud_video_job_results_async = AsyncMock(
            return_value={"ended": True, "state": "error"}
        )
        session = client.stream("camera", workflow="detect", results_transport=mode)

    with pytest.raises(CloudStreamingError, match="job failed"):
        await asyncio.wait_for(session.run_async(), timeout=3)
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")
    client._stop_cloud_temporary_source_async.assert_not_called()


@pytest.mark.asyncio
async def test_slow_callback_only_receives_latest_waiting_frame(client):
    session = client.stream("camera", workflow="detect")
    incoming = asyncio.Queue()
    started = asyncio.Event()
    drained = asyncio.Event()
    seen = []

    async def recv():
        if seen and incoming.empty():
            drained.set()
        return await incoming.get()

    @session.on_frame
    async def slow(image, metadata):
        seen.append(metadata["time"])
        if len(seen) == 1:
            started.set()
            await drained.wait()
        else:
            raise RuntimeError("stop playback")

    async with asyncio.timeout(3):
        incoming.put_nowait(Mock(time=0))
        playback = asyncio.create_task(session._deliver_frames(Mock(recv=recv)))
        try:
            await started.wait()
            for index in range(1, 61):
                incoming.put_nowait(Mock(time=index))
            with pytest.raises(RuntimeError, match="stop playback"):
                await playback
        finally:
            playback.cancel()
            await asyncio.gather(playback, return_exceptions=True)
    assert seen == [0, 60]
