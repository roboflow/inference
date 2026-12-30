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
    pytest.importorskip("aiortc")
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


@pytest.mark.parametrize("transport", ["polling", "websocket"])
@pytest.mark.parametrize("async_handler", [False, True])
@pytest.mark.parametrize("async_run", [False, True])
def test_close_waits_for_slow_cancellation(client, transport, async_handler, async_run):
    session = client.stream("camera", workflow="detect", results_transport=transport)
    completed = []

    async def cancel(job_id):
        await asyncio.sleep(0.03)
        completed.append(job_id)

    async def receive(outputs, event):
        session.close()

    client._cancel_cloud_video_job_async = cancel
    session.on_data()(receive if async_handler else lambda *_: session.close())
    if async_run:
        asyncio.run(session.run_async())
    else:
        session.run()
    assert completed == ["preview"]


@pytest.mark.asyncio
async def test_repeated_cancellation_waits_for_late_job(client):
    created = asyncio.Future()
    started = asyncio.Event()

    async def create(*args, **kwargs):
        started.set()
        return await created

    client._create_cloud_video_job_async = create
    session = client.stream("camera", workflow="detect")
    task = asyncio.create_task(session.run_async())
    await started.wait()
    for _ in range(3):
        task.cancel()
        await asyncio.sleep(0)

    assert not created.cancelled()
    created.set_result({"job": {"id": "late"}})
    with pytest.raises(asyncio.CancelledError):
        await task
    client._cancel_cloud_video_job_async.assert_awaited_once_with("late")


@pytest.mark.asyncio
async def test_close_before_first_request(client):
    session = client.stream("camera", workflow="detect")
    task = asyncio.create_task(session.run_async())
    await asyncio.sleep(0)
    session.close()
    await task
    client._create_cloud_video_job_async.assert_not_called()


@pytest.mark.asyncio
async def test_close_from_another_thread_during_release(client):
    session = client.stream("camera", workflow="detect")
    started = asyncio.Event()
    completed = []

    async def finite(*args, **kwargs):
        yield {"type": "result", "result": {"outputs": {}}}

    async def cancel(job_id):
        started.set()
        await asyncio.sleep(0.05)
        completed.append(job_id)

    client.iter_live_results_async = finite
    client._cancel_cloud_video_job_async = cancel
    task = asyncio.create_task(session.run_async())
    await asyncio.wait_for(started.wait(), 2)
    await asyncio.to_thread(session.close)
    await task
    assert completed == ["preview"]


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [False, True])
async def test_release_retries_and_reports_unconfirmed_job(client, recover):
    failure = CloudStreamingError("unavailable", status_code=503)
    client._cancel_cloud_video_job_async.side_effect = [
        failure,
        failure,
        {} if recover else failure,
    ]
    session = client.stream("camera", workflow="detect")
    session.on_data()(lambda *_: session.close())
    with patch("asyncio.sleep") as sleep:
        if recover:
            await session.run_async()
        else:
            with pytest.raises(
                CloudStreamingError, match="job preview.*may still be running"
            ):
                await session.run_async()
    assert [args.args[0] for args in sleep.await_args_list] == [1, 2]
    assert client._cancel_cloud_video_job_async.await_count == 3


@pytest.mark.asyncio
async def test_hold_retries_but_stops_on_explicit_lease_loss(client):
    client._hold_cloud_preview_job_async = AsyncMock(
        side_effect=[CloudStreamingError("busy", status_code=502), {"held": False}]
    )
    session = client.stream("camera", workflow="detect")
    with patch("asyncio.sleep") as sleep:
        with pytest.raises(CloudStreamingError, match="lease ended"):
            await session._hold("preview")
    assert [args.args[0] for args in sleep.await_args_list] == [30, 1]


@pytest.mark.asyncio
async def test_terminal_video_does_not_interrupt_results(client):
    pytest.importorskip("aiortc")
    checked = asyncio.Event()

    async def status(job_id):
        checked.set()
        return {"job": {"state": "completed"}}

    async def buffered(*args, **kwargs):
        await checked.wait()
        await asyncio.sleep(0.02)
        yield {"type": "result", "result": {"outputs": {"predictions": [1]}}}

    client._get_cloud_video_job_async = status
    client.iter_live_results_async = buffered
    session = client.stream("camera", model_id="detector/1")
    session.on_frame(Mock())
    receive = Mock()
    session.on_data("predictions")(receive)
    await asyncio.wait_for(session.run_async(), 2)
    receive.assert_called_once_with(
        [1], {"type": "result", "result": {"outputs": {"predictions": [1]}}}
    )
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")


@pytest.mark.asyncio
async def test_watch_renewal_retries_and_playback_ends_normally(client):
    pytest.importorskip("aiortc")
    from aiortc.mediastreams import MediaStreamError

    from inference_sdk import _cloud_media as media

    session = client.stream("camera", workflow="detect", video_output="image")
    received, renewed = asyncio.Event(), asyncio.Event()
    frames = []
    url = "https://relay.example/watch"
    client._get_cloud_video_job_async = AsyncMock(
        side_effect=[
            CloudStreamingError("busy", status_code=429),
            {"job": {"state": "running"}},
            {"job": {"state": "completed"}},
        ]
    )
    grants = iter(
        [
            {"whepUrl": url},
            CloudStreamingError("busy", status_code=503),
            {"whepUrl": url},
        ]
    )

    async def watch(job_id, body):
        grant = next(grants)
        if isinstance(grant, Exception):
            raise grant
        if received.is_set():
            renewed.set()
        return grant

    async def recv():
        if not frames:
            frames.append(Mock(time=1))
            return frames[0]

        await renewed.wait()
        raise MediaStreamError

    async def tick(seconds):
        if seconds == 30:
            await received.wait()
            if renewed.is_set():
                await asyncio.Future()

    client._watch_cloud_video_job_async = AsyncMock(side_effect=watch)
    session.on_frame(lambda image, metadata: received.set())
    peer = Mock(close=AsyncMock())
    peer.addTransceiver.return_value.receiver.track = Mock(recv=recv)
    with patch.object(media, "_peer", return_value=peer), patch.object(
        media, "_negotiate", new_callable=AsyncMock
    ) as negotiate, patch("asyncio.sleep", tick):
        await asyncio.wait_for(session._video("preview"), 2)

    negotiate.assert_awaited_once_with(peer, url)
    peer.addTransceiver.assert_called_once_with("video", direction="recvonly")
    assert client._watch_cloud_video_job_async.await_count == 3
    assert received.is_set() and renewed.is_set()
    peer.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_skips_buffered_frame_handlers(client):
    pytest.importorskip("aiortc")
    session = client.stream("camera", workflow="detect")
    second = Mock()
    session.on_frame(lambda *_: session.close())
    session.on_frame(second)
    queue = asyncio.Queue()
    queue.put_nowait(Mock(time=1))
    await asyncio.wait_for(session._deliver_frames(Mock(recv=queue.get)), 2)
    second.assert_not_called()


@pytest.mark.asyncio
async def test_bridge_rewrites_passive_candidate_and_closes():
    pytest.importorskip("aiortc")
    from inference_sdk._cloud_ice import _MediaPeer

    peer = _MediaPeer()
    writer = Mock()
    reader = asyncio.StreamReader()
    sdp = "a=candidate:1 1 tcp 1 1.1.1.1 8189 typ host tcptype passive\r\n"
    local = Mock(sdp="a=candidate:1 1 udp 1 127.0.0.1 1234 typ host")
    with patch.object(type(peer), "localDescription", local), patch.object(
        peer, "setRemoteDescription", new_callable=AsyncMock
    ) as answer, patch("asyncio.open_connection", return_value=(reader, writer)):
        try:
            await peer._answer(sdp)
            transport, _, task = peer._bridge
            assert "127.0.0.1" in answer.await_args.args[0].sdp
            assert "1.1.1.1" not in answer.await_args.args[0].sdp
        finally:
            await peer.close()
    assert transport.is_closing() and task.done() and peer._bridge is None
    writer.close.assert_called()


@pytest.mark.asyncio
async def test_webcam_capture_runs_off_event_loop():
    pytest.importorskip("aiortc")
    import threading

    import numpy as np

    from inference_sdk.webrtc import WebcamSource

    threads = []
    cap = Mock()

    def record(value):
        threads.append(threading.get_ident())
        return value

    cap.read.side_effect = lambda: record((True, np.zeros((8, 8, 3), dtype=np.uint8)))
    cap.release.side_effect = lambda: record(None)
    cap.get.return_value = 30
    peer = Mock()
    source = WebcamSource()
    with patch("cv2.VideoCapture", side_effect=lambda _: record(cap)):
        await source.configure_peer_connection(peer)
        try:
            await peer.addTrack.call_args.args[0].recv()
        finally:
            await source.cleanup()
    assert len(threads) == 3 and len(set(threads)) == 1
    assert threading.get_ident() not in threads


@pytest.mark.asyncio
async def test_bad_outputs_still_cancel_preview(client):
    async def malformed(*args, **kwargs):
        yield {"type": "result", "result": None}

    client.iter_live_results_async = malformed
    with pytest.raises(CloudStreamingError, match="outputs"):
        await client.stream("camera", workflow="detect").run_async()
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")


@pytest.mark.asyncio
async def test_close_before_buffered_prediction(client):
    session = client.stream("camera", workflow="detect")
    callback = Mock()
    session.on_data()(callback)

    async def buffered(*args, **kwargs):
        session.close()
        yield {"type": "result", "result": {"outputs": {}}}

    client.iter_live_results_async = buffered
    await session.run_async()
    callback.assert_not_called()
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")


@pytest.mark.asyncio
async def test_repeated_cancellation_during_release(client):
    started = asyncio.Event()
    released = []

    async def release(job_id):
        started.set()
        await asyncio.sleep(0.05)
        released.append(job_id)

    client._cancel_cloud_video_job_async = release
    session = client.stream("camera", workflow="detect")
    session.on_data()(lambda *_: session.close())
    task = asyncio.create_task(session.run_async())
    await asyncio.wait_for(started.wait(), 2)
    for _ in range(3):
        task.cancel()
        await asyncio.sleep(0)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert released == ["preview"]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["whipUrl", "held", "state", "whepUrl"])
async def test_incomplete_preview_response(client, missing):
    pytest.importorskip("aiortc")
    from inference_sdk.webrtc import WebcamSource

    session = client.stream(WebcamSource(), workflow="detect")
    client._create_cloud_temporary_source_async.return_value = {"sourceId": "owned"}
    client._hold_cloud_preview_job_async = AsyncMock(return_value={})
    client._get_cloud_video_job_async = AsyncMock(
        return_value={"job": {} if missing == "state" else {"state": "running"}}
    )
    client._watch_cloud_video_job_async = AsyncMock(return_value={})
    with pytest.raises(CloudStreamingError, match=missing):
        if missing == "whipUrl":
            await session.run_async()
        elif missing == "held":
            with patch("asyncio.sleep"):
                await session._hold("preview")
        else:
            await session._video("preview")
    if missing == "whipUrl":
        client._stop_cloud_temporary_source_async.assert_awaited_once_with("owned")


@pytest.mark.asyncio
async def test_interrupted_playback_uses_fresh_peer_and_grant(client):
    pytest.importorskip("aiortc")
    import aiohttp
    from aiortc.mediastreams import MediaStreamError

    from inference_sdk import _cloud_media as media

    session = client.stream("camera", workflow="detect")
    client._get_cloud_video_job_async = AsyncMock(
        side_effect=[{"job": {"state": "running"}}, {"job": {"state": "completed"}}]
    )
    client._watch_cloud_video_job_async = AsyncMock(
        side_effect=[{"whepUrl": f"https://relay.invalid/{n}"} for n in (1, 2)]
    )
    peers = [
        Mock(
            createOffer=AsyncMock(),
            setLocalDescription=AsyncMock(),
            close=AsyncMock(),
            _answer=AsyncMock(),
        )
        for _ in range(2)
    ]
    peers[1].addTransceiver.return_value.receiver.track.recv = AsyncMock(
        side_effect=MediaStreamError
    )
    response = AsyncMock()
    response.__aenter__.return_value.status = 201
    response.__aenter__.return_value.text.return_value = "answer"
    sleep = asyncio.sleep

    async def tick(seconds):
        if seconds == 30:
            await asyncio.Future()
        await sleep(0)

    with patch.object(media, "_peer", side_effect=peers), patch(
        "aiohttp.request", side_effect=[aiohttp.ServerDisconnectedError(), response]
    ) as send, patch("asyncio.sleep", tick):
        await asyncio.wait_for(session._video("preview"), 2)
    assert [str(c.args[1]) for c in send.call_args_list] == [
        "https://relay.invalid/1",
        "https://relay.invalid/2",
    ]
    peers[1]._answer.assert_awaited_once_with("answer")
    for peer in peers:
        peer.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
@pytest.mark.parametrize("stall", [True, False])
async def test_active_playback_loss_while_predictions_continue(client, recover, stall):
    pytest.importorskip("aiortc")
    from aiortc.mediastreams import MediaStreamError

    from inference_sdk import _cloud_media as media

    session = client.stream("camera", workflow="detect")
    client._get_cloud_video_job_async = AsyncMock(
        return_value={"job": {"state": "running"}}
    )
    peers = [Mock(close=AsyncMock()) for _ in range(2 if recover else 3)]
    urls = [f"https://relay.invalid/{i}" for i in range(len(peers))]
    client._watch_cloud_video_job_async = AsyncMock(
        side_effect=[{"whepUrl": url} for url in urls]
    )
    lost, predicted = asyncio.Event(), asyncio.Event()
    frames = []
    delivered = asyncio.Event()

    async def predictions(*args, **kwargs):
        await lost.wait()
        yield {"type": "result", "result": {"outputs": {}}}
        await asyncio.Future()

    client.iter_live_results_async = predictions
    session.on_data()(lambda *_: predicted.set())

    @session.on_frame
    def receive(image, metadata):
        frames.append(metadata["time"])
        delivered.set()
        if recover and len(frames) == 2:
            session.close()

    async def play(peer, url):
        index = peers.index(peer)
        assert url == urls[index]
        if index:
            peers[index - 1].close.assert_awaited_once()
            await predicted.wait()

        delivered.clear()

        async def stream():
            yield Mock(time=index)
            await delivered.wait()
            lost.set()
            if stall:
                raise TimeoutError
            raise MediaStreamError

        return Mock(recv=stream().__anext__)

    sleep = asyncio.sleep

    async def tick(seconds):
        if seconds == 30:
            await asyncio.Future()
        await sleep(0)

    with patch.object(media, "_peer", side_effect=peers), patch.object(
        media, "_play", play
    ), patch("asyncio.sleep", tick):
        if recover:
            await asyncio.wait_for(session.run_async(), 2)
        else:
            with pytest.raises(CloudStreamingError, match="playback"):
                await asyncio.wait_for(session.run_async(), 2)
    assert frames == list(range(len(peers)))
    assert predicted.is_set()
    for peer in peers:
        peer.close.assert_awaited_once()
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["watch", "negotiation", "renewal"])
@pytest.mark.parametrize(
    "state", ["completed", "stopped", "cancelled", "running", "error"]
)
async def test_playback_rejection_while_draining_results(client, failure, state):
    pytest.importorskip("aiortc")
    from aiortc.mediastreams import MediaStreamError

    from inference_sdk import _cloud_media as media

    session = client.stream("camera", workflow="detect", results_transport="polling")
    session.on_frame(Mock())
    delivered = []
    playing = asyncio.Event()
    rechecked = asyncio.Event()
    delayed = False

    async def buffered(*args, **kwargs):
        for seq in range(12):
            yield {"type": "result", "seq": seq, "result": {"outputs": {}}}

    @session.on_data()
    async def receive(outputs, event):
        # Keep the last three callbacks pending until the rejected request
        # has been reconciled with the job state.
        if event["seq"] == 9:
            await rechecked.wait()
        delivered.append(event["seq"])

    async def tick(seconds):
        nonlocal delayed
        if seconds == 30 and failure != "renewal":
            await asyncio.Future()
        assert seconds == (30 if failure == "renewal" else 2)
        await playing.wait()
        delayed = True

    async def watch(*args):
        if delayed and failure != "negotiation":
            raise CloudStreamingError("watch rejected", status_code=400)
        return {"whepUrl": "https://relay.invalid/watch"}

    async def recv():
        playing.set()
        if failure == "renewal":
            await asyncio.Future()
        raise MediaStreamError

    async def play(*args):
        if delayed:
            raise CloudStreamingError("negotiation rejected", status_code=400)
        return Mock(recv=recv)

    async def status(job_id):
        if delayed:
            if state in {"completed", "stopped", "cancelled"}:
                rechecked.set()
            return {"job": {"state": state}}
        return {"job": {"state": "running"}}

    client.iter_live_results_async = buffered
    client._get_cloud_video_job_async = status
    client._watch_cloud_video_job_async = AsyncMock(side_effect=watch)
    with patch.object(
        media, "_peer", side_effect=lambda: Mock(close=AsyncMock())
    ), patch.object(media, "_play", play), patch("asyncio.sleep", tick):
        if state in {"running", "error"}:
            message = "rejected" if state == "running" else "job failed"
            with pytest.raises(CloudStreamingError, match=message):
                await asyncio.wait_for(session.run_async(), 2)
        else:
            await asyncio.wait_for(session.run_async(), 2)
            assert delivered == list(range(12))
    assert client._watch_cloud_video_job_async.await_count == 2
    client._cancel_cloud_video_job_async.assert_awaited_once_with("preview")
