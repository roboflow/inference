import io
import stat
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, List

import av
import cv2
import numpy as np
import pytest
from roboflow_workflows.core_steps.common.video_clips import artifact as artifact_module
from roboflow_workflows.core_steps.common.video_clips import ring as ring_module
from roboflow_workflows.core_steps.common.video_clips.admission import (
    REJECT_CLIP_TOO_LARGE,
    Budget,
)
from roboflow_workflows.core_steps.common.video_clips.artifact import ClipArtifact
from roboflow_workflows.core_steps.common.video_clips.capture import (
    PARTIAL_RESOLUTION_CHANGE,
    PARTIAL_RING_EVICTED,
    PARTIAL_SHUTDOWN,
    PARTIAL_STALLED,
    ClipAnchor,
    ClipEncodeError,
    ClipUnavailableError,
    bind_capture,
)
from roboflow_workflows.core_steps.common.video_clips.grid import PTS_CLOCK_RATE
from roboflow_workflows.core_steps.common.video_clips.ring import Ring
from roboflow_workflows.core_steps.common.video_clips.x264_ring import X264Ring
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
FPS = 30


def _pixels(index: int, *, width: int = 320, height: int = 240) -> np.ndarray:
    pixels = np.full((height, width, 3), (index * 7) % 200, dtype=np.uint8)
    cv2.putText(
        pixels, str(index), (10, height // 2), 0, height / 120, (255, 255, 255), 2
    )

    return pixels


def _image(index: int, *, width: int = 320, height: int = 240) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=None,
        numpy_image=_pixels(index, width=width, height=height),
    )


def _ts(index: int, fps: float = FPS) -> datetime:
    return T0 + timedelta(seconds=index / fps)


def _ring(**kwargs) -> X264Ring:
    settings = {"pre_roll_seconds": 2.0, "budget": Budget(), "queue_depth": 1000}
    settings.update(kwargs)

    return X264Ring("camera-1", **settings)


def _wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.005)


def _feed(ring: X264Ring, indices, **image_kwargs) -> None:
    for index in indices:
        ring.submit(_ts(index), index, _image(index, **image_kwargs))
    _wait_for(lambda: ring.stats().queue_depth == 0)


def _decode(artifact: ClipArtifact):
    container = av.open(io.BytesIO(artifact.read_bytes()))
    stream = container.streams.video[0]
    frames = list(container.decode(stream))
    duration = float(stream.duration * stream.time_base)
    container.close()

    return frames, duration


@pytest.fixture
def ring():
    created: List[X264Ring] = []

    def _factory(**kwargs) -> X264Ring:
        instance = _ring(**kwargs)
        created.append(instance)
        return instance

    yield _factory
    for instance in created:
        instance.close()


def test_x264_ring_implements_the_ring_protocol(ring) -> None:
    assert isinstance(ring(), Ring)


def test_post_roll_zero_clip_contains_the_trigger_frame(ring) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(61))
    anchor = ClipAnchor(
        recorder_step="recorder",
        video_identifier="camera-1",
        frame_timestamp=_ts(60),
        frame_number=60,
        availability="ok",
        label="Evidence",
        pre_roll_seconds=1.0,
        post_roll_seconds=0.0,
        _capture=bind_capture(recorder, _ts(60)),
    )

    # when
    capture = anchor.capture(anchor.pre_roll_seconds, anchor.post_roll_seconds)
    _feed(recorder, range(61, 63))
    artifact = capture.future.result(timeout=10)

    # then
    report = artifact.report
    assert report.frames == 31
    assert report.actual_start == _ts(30)
    assert report.lead_seconds == 0.0
    assert report.partial is None
    frames, _ = _decode(artifact)
    assert len(frames) == 31
    assert frames[0].pts == 0
    artifact.release()


@pytest.mark.parametrize(
    "playback_speed, start_index",
    [(1.0, 44), (1.0, 59), (1.0, 31), (2.0, 89), (2.0, 61)],
)
def test_gop_lead_never_exceeds_one_output_second(
    ring, playback_speed: float, start_index: int
) -> None:
    # given
    recorder = ring(playback_speed=playback_speed, pre_roll_seconds=4.0)
    _feed(recorder, range(150))

    # when
    capture = recorder.capture(_ts(start_index), _ts(start_index + 15))
    artifact = capture.future.result(timeout=10)

    # then
    report = artifact.report
    assert 0.0 <= report.lead_seconds <= playback_speed + 1e-6
    assert report.actual_start <= _ts(start_index)
    frames, _ = _decode(artifact)
    assert frames[0].key_frame
    assert len(frames) == report.frames
    artifact.release()


def test_future_resolves_on_the_ring_thread_and_packets_are_released_once_muxed(
    ring,
) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(60))
    resolved_on = []
    first = recorder.capture(_ts(30), _ts(70))
    second = recorder.capture(_ts(35), _ts(70))
    first.future.add_done_callback(
        lambda _: resolved_on.append(threading.current_thread().name)
    )

    # when: before completion both captures reference the same packets
    pending = list(recorder._pending)
    shared = set(map(id, pending[0].packets)) & set(map(id, pending[1].packets))
    assert shared
    assert all(packet.refs == 2 for packet in pending[1].packets)
    captured_packets = pending[0].packets + pending[1].packets
    _feed(recorder, range(60, 75))
    artifacts = [first.future.result(timeout=10), second.future.result(timeout=10)]

    # then
    assert resolved_on and "finalizer" in resolved_on[0]
    assert resolved_on[0] != threading.current_thread().name
    # the muxed MP4s own their bytes, so no packet stays referenced by them
    assert all(packet.refs == 0 for packet in captured_packets)
    _feed(recorder, range(75, 400))
    stats = recorder.stats()
    assert stats.held_bytes == 0
    assert all(packet.refs == 0 for packet in recorder._store._packets)
    assert all(artifact.read_bytes() for artifact in artifacts)
    for artifact in artifacts:
        artifact.release()


def test_clips_finishing_together_are_muxed_one_at_a_time_in_chunks(
    ring, monkeypatch
) -> None:
    # given: two recorders whose captures complete on the same frame
    real_mux = ring_module.mux_h264_packets
    lock = threading.Lock()
    calls: List[dict] = []
    state = {"active": 0, "peak": 0}

    def tracking_mux(packets, **kwargs):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            calls.append(kwargs)
        try:
            time.sleep(0.05)  # widen the window in which two muxes could overlap
            real_mux(packets, **kwargs)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(ring_module, "mux_h264_packets", tracking_mux)
    rings = [ring(), ring()]
    for recorder in rings:
        _feed(recorder, range(60))
    handles = [recorder.capture(_ts(30), _ts(60)) for recorder in rings]

    # when
    for recorder in rings:
        _feed(recorder, range(60, 70))
    artifacts = [handle.future.result(timeout=10) for handle in handles]

    # then
    assert len(calls) == 2
    assert state["peak"] == 1
    assert all(
        call["pause_every"] == ring_module.MUX_CHUNK_PACKETS
        and call["pause_seconds"] == ring_module.MUX_PAUSE_SECONDS
        for call in calls
    )
    assert all(_decode(artifact)[0] for artifact in artifacts)
    for artifact in artifacts:
        artifact.release()


def test_mux_pauses_after_every_chunk_of_packets(ring, monkeypatch) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(60))
    pauses: List[float] = []
    real_sleep = time.sleep
    monkeypatch.setattr(
        ring_module.time,
        "sleep",
        lambda seconds: pauses.append(seconds) or real_sleep(0),
    )
    packets = recorder._store.snapshot(
        ring_module.to_seconds(_ts(0)),
        ring_module.to_seconds(_ts(59)),
        max_lead_seconds=1.0,
    )
    plan = ring_module.plan_timeline(
        [packet.t for packet in packets],
        playback_speed=1.0,
        clip_fps=None,
        declared_fps=None,
    )

    # when
    path = ring_module.allocate_clip_path()
    try:
        ring_module.mux_h264_packets(
            packets,
            pts=plan.pts,
            final_duration_ticks=plan.final_duration_ticks,
            width=packets[0].width,
            height=packets[0].height,
            path=path,
            pause_every=16,
            pause_seconds=0.001,
        )
    finally:
        path.unlink(missing_ok=True)

    # then
    assert len(packets) >= 32
    assert pauses == [0.001] * (len(packets) // 16)


def test_byte_cap_eviction_marks_capture_ring_evicted(ring) -> None:
    # given: noisy frames and a tiny cap force evictions
    recorder = ring(byte_cap_bytes=200_000, pre_roll_seconds=5.0)
    rng = np.random.default_rng(0)
    for index in range(150):
        noisy = WorkflowImageData(
            parent_metadata=None,
            numpy_image=rng.integers(0, 255, (240, 320, 3), dtype=np.uint8),
        )
        recorder.submit(_ts(index), index, noisy)
    _wait_for(lambda: recorder.stats().queue_depth == 0)
    assert recorder.stats().ring_drops > 0
    assert recorder.stats().packets <= 2 * FPS

    # when
    capture = recorder.capture(_ts(0), _ts(140))
    artifact = capture.future.result(timeout=10)

    # then
    report = artifact.report
    assert report.partial == PARTIAL_RING_EVICTED
    assert report.actual_start > _ts(0)
    assert report.loss.ring_drops > 0
    assert capture.available_from == report.actual_start
    artifact.release()


def test_stalled_capture_is_finalised_as_partial(ring) -> None:
    # given
    recorder = ring(stall_grace_seconds=0.2)
    _feed(recorder, range(30))

    # when: post-roll ends 0.3 s after the newest frame, then frames stop
    started = time.monotonic()
    capture = recorder.capture(_ts(0), _ts(29) + timedelta(seconds=0.3))
    artifact = capture.future.result(timeout=5)

    # then
    assert artifact.report.partial == PARTIAL_STALLED
    assert artifact.report.frames == 30
    assert time.monotonic() - started >= 0.45
    artifact.release()


def test_source_slower_than_real_time_is_not_finalised_as_stalled(ring) -> None:
    # given: a 10 fps source processed at 1/3 real time and a 0.5 s grace
    recorder = ring(stall_grace_seconds=0.5)
    source_fps = 10
    for index in range(20):
        recorder.submit(_ts(index, source_fps), index, _image(index))
    _wait_for(lambda: recorder.stats().queue_depth == 0)

    # when: a 1 s post-roll needs 3 s of wall time to arrive
    capture = recorder.capture(
        _ts(10, source_fps), _ts(19, source_fps) + timedelta(seconds=1)
    )
    for index in range(20, 31):
        time.sleep(0.3)
        recorder.submit(_ts(index, source_fps), index, _image(index))
    artifact = capture.future.result(timeout=10)

    # then: the whole post-roll is in the clip
    report = artifact.report
    assert report.partial is None
    assert report.actual_end == _ts(30, source_fps)
    assert report.frames == 20
    artifact.release()


def test_clip_kept_on_disk_is_private_to_the_owner(ring, tmp_path, monkeypatch) -> None:
    # given: every clip stays on disk, in the configured directory
    monkeypatch.setattr(artifact_module, "WORKFLOWS_VIDEO_CLIP_TEMP_DIR", tmp_path)
    monkeypatch.setattr(artifact_module, "WORKFLOWS_VIDEO_CLIP_INMEMORY_MAX_BYTES", 0)
    recorder = ring()
    _feed(recorder, range(40))

    # when
    capture = recorder.capture(_ts(5), _ts(30))
    artifact = capture.future.result(timeout=10)

    # then: the muxed (faststart-rewritten) file keeps mode 0600
    assert artifact.in_memory is False
    assert artifact.bytes_or_path.parent == tmp_path
    assert stat.S_IMODE(artifact.bytes_or_path.stat().st_mode) == 0o600
    artifact.release()
    assert list(tmp_path.iterdir()) == []


class _FailingX264Ring(X264Ring):
    """Fails to encode the first `failures` frames, then encodes normally."""

    failures = 0
    attempts = 0

    def _encode_frame(self, frame, *, pts, force_keyframe):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise RuntimeError("encoder cannot open")
        return super()._encode_frame(frame, pts=pts, force_keyframe=force_keyframe)


FRAMES_UNTIL_ENCODER_FAILED = (
    ring_module.MAX_ENCODER_RESTARTS * ring_module.MAX_CONSECUTIVE_ENCODE_ERRORS
)


def test_encoder_that_never_recovers_is_reported_as_failed(monkeypatch) -> None:
    # given: only the count matters here
    monkeypatch.setattr(ring_module, "ENCODER_FAILURE_MIN_SECONDS", 0.0)
    recorder = _FailingX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=1000
    )
    recorder.failures = 10_000
    try:
        # when: one frame short of the limit
        _feed(recorder, range(FRAMES_UNTIL_ENCODER_FAILED - 1))
        _wait_for(lambda: recorder.attempts == FRAMES_UNTIL_ENCODER_FAILED - 1)

        # then
        assert recorder.encoder_failed is False

        # when: the limit is reached
        _feed(recorder, [FRAMES_UNTIL_ENCODER_FAILED - 1])
        _wait_for(lambda: recorder.encoder_failed)

        # then
        assert recorder.stats().encode_errors == FRAMES_UNTIL_ENCODER_FAILED
        assert recorder.stats().frames_encoded == 0
    finally:
        recorder.close()


def test_burst_of_encoder_failures_is_not_reported_as_failed(monkeypatch) -> None:
    # given: queued frames are encoded back to back, so many failures can happen
    # within milliseconds of a short hiccup. The time condition is set far out of
    # reach, so the outcome does not depend on how fast this machine is. The queue
    # holds every frame: a dropped frame would never reach the encoder.
    monkeypatch.setattr(ring_module, "ENCODER_FAILURE_MIN_SECONDS", 3600.0)
    recorder = _FailingX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=1000
    )
    recorder.failures = 10 * FRAMES_UNTIL_ENCODER_FAILED
    try:
        # when: ten times the failed frames the count asks for
        _feed(recorder, range(recorder.failures))
        _wait_for(lambda: recorder.stats().encode_errors == recorder.failures)

        # then: the count alone does not write the encoder off
        assert recorder.stats().queue_drops == 0
        assert recorder.encoder_failed is False

        # and: the encoder works again afterwards
        _feed(recorder, [recorder.failures])
        _wait_for(lambda: recorder.stats().frames_encoded == 1)
        assert recorder.encoder_failed is False
    finally:
        recorder.close()


def test_encoder_that_recovers_is_not_reported_as_failed(monkeypatch) -> None:
    # given: failures up to one frame short of the limit, then a working encoder
    monkeypatch.setattr(ring_module, "ENCODER_FAILURE_MIN_SECONDS", 0.0)
    recorder = _FailingX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=1000
    )
    recorder.failures = FRAMES_UNTIL_ENCODER_FAILED - 1
    try:
        # when: a success in between, then the same number of failures again
        _feed(recorder, range(FRAMES_UNTIL_ENCODER_FAILED))
        _wait_for(lambda: recorder.stats().frames_encoded == 1)
        recorder.attempts = 0
        _feed(
            recorder,
            range(FRAMES_UNTIL_ENCODER_FAILED, 2 * FRAMES_UNTIL_ENCODER_FAILED - 1),
        )
        _wait_for(
            lambda: recorder.stats().encode_errors
            == 2 * (FRAMES_UNTIL_ENCODER_FAILED - 1)
        )

        # then: the count starts again after every encoded frame
        assert recorder.encoder_failed is False
    finally:
        recorder.close()


class _SlowX264Ring(X264Ring):
    encoded = 0

    def _encode_frame(self, frame, *, pts, force_keyframe):
        self.encoded += 1
        time.sleep(0.02)
        return super()._encode_frame(frame, pts=pts, force_keyframe=force_keyframe)


class _GatedX264Ring(X264Ring):
    """The encoder thread encodes nothing until `gate` is set."""

    def __init__(self, *args, **kwargs):
        self.gate = threading.Event()
        super().__init__(*args, **kwargs)

    def _encode_frame(self, frame, *, pts, force_keyframe):
        self.gate.wait(timeout=30)
        return super()._encode_frame(frame, pts=pts, force_keyframe=force_keyframe)


def test_capture_taken_during_an_encoder_backlog_stays_within_the_lead() -> None:
    # given: five seconds of frames wait behind a blocked encoder, so none of them
    # is in the ring yet when the capture is taken
    recorder = _GatedX264Ring(
        "camera-1", pre_roll_seconds=0.0, budget=Budget(), queue_depth=1000
    )
    trigger = 5 * FPS
    try:
        for index in range(trigger + 1):
            recorder.submit(_ts(index), index, _image(index))
        assert recorder.stats().frames_encoded == 0

        # when: zero pre-roll and zero post-roll at second 5; then the encoder
        # catches up and the stream goes on
        capture = recorder.capture(_ts(trigger), _ts(trigger))
        recorder.gate.set()
        for index in range(trigger + 1, trigger + 10):
            recorder.submit(_ts(index), index, _image(index))
        artifact = capture.future.result(timeout=30)

        # then: the queued footage from second 0 on is not attached. The clip
        # starts at most one output second before the window, as documented.
        try:
            assert artifact.report.lead_seconds <= 1.0 + 1e-6
            assert artifact.report.frames <= FPS + 1
        finally:
            artifact.release()
    finally:
        recorder.gate.set()
        recorder.close()


def test_skipped_frames_add_at_most_one_tick_between_two_queued_frames() -> None:
    # given: a 30 fps source recorded at 1 fps behind a stalled encoder, with a
    # capture waiting for its post-roll
    recorder = _GatedX264Ring(
        "camera-1",
        pre_roll_seconds=2.0,
        budget=Budget(),
        queue_depth=30,
        clip_fps=1.0,
    )
    try:
        capture = recorder.capture(_ts(0), _ts(100 * FPS))

        # when: 1,501 frames, 50 s of source video, arrive
        for index in range(1501):
            recorder.submit(_ts(index), index, _image(index))

        # then: the queue holds the 30 frames and at most one tick between two
        # frames, in source-time order
        jobs = list(recorder._queue.queue)
        kinds = [job.kind for job in jobs]
        assert recorder.stats().queue_depth == kinds.count(ring_module._FRAME)
        assert kinds.count(ring_module._FRAME) <= 30
        assert len(jobs) <= 2 * 30 + 1
        assert all(
            not (previous == ring_module._TICK and current == ring_module._TICK)
            for previous, current in zip(kinds, kinds[1:])
        )
        times = [job.t for job in jobs]
        assert times == sorted(times)
        assert jobs[-1].kind == ring_module._TICK
        assert jobs[-1].t == pytest.approx(ring_module.to_seconds(_ts(1499)))
        capture.release()
    finally:
        recorder.gate.set()
        recorder.close()


def test_capture_rejected_while_queued_behind_a_busy_writer_frees_its_packets(
    ring, monkeypatch
) -> None:
    # given: the clip writer is busy with an earlier clip, and the recorder has
    # already recorded the window the next captures ask for
    real_mux = ring_module.mux_h264_packets
    writer_busy = threading.Event()
    writer_free = threading.Event()

    def _gated_mux(packets, **kwargs):
        writer_busy.set()
        writer_free.wait(timeout=30)
        real_mux(packets, **kwargs)

    monkeypatch.setattr(ring_module, "mux_h264_packets", _gated_mux)
    recorder = ring()
    try:
        _feed(recorder, range(5 * FPS))
        earlier = recorder.capture(_ts(4 * FPS), _ts(4 * FPS + 10))
        assert writer_busy.wait(timeout=10)
        [earlier_state] = list(recorder._outstanding)
        earlier_bytes = sum(packet.nbytes for packet in earlier_state.packets)

        # when: ten captures of the second before it are queued for the writer,
        # then rejected by the budget
        budget = Budget(max_clip_bytes=1)
        rejected = []
        for _ in range(10):
            capture = recorder.capture(_ts(3 * FPS), _ts(3 * FPS + 15))
            assert capture not in [state.pending for state in recorder._pending]
            assert budget.admit(capture).reason == REJECT_CLIP_TOO_LARGE
            rejected.append(capture)
        _feed(recorder, range(5 * FPS, 12 * FPS))

        # then: once their footage ages out of the ring, only the clip being
        # written still holds packets
        assert all(capture.future.cancelled() for capture in rejected)
        assert recorder.stats().held_bytes == earlier_bytes
    finally:
        writer_free.set()
    earlier.future.result(timeout=10).release()
    _wait_for(lambda: recorder.stats().held_bytes == 0)


class _UnstageableX264Ring(X264Ring):
    """`_prepare_frame` raises for the first `failures` frames."""

    failures = 0
    prepared = 0

    def _prepare_frame(self, image):
        self.prepared += 1
        if self.prepared <= self.failures:
            raise RuntimeError("cannot allocate the staging buffer")
        return super()._prepare_frame(image)


def test_frames_that_cannot_be_prepared_are_reported_as_encoder_failed(
    monkeypatch,
) -> None:
    # given: staging fails on the caller's thread, so no frame reaches the encoder
    # and no encode error is ever counted
    monkeypatch.setattr(ring_module, "ENCODER_FAILURE_MIN_SECONDS", 0.0)
    recorder = _UnstageableX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=1000
    )
    recorder.failures = 10_000
    try:
        # when: one frame short of the limit
        for index in range(FRAMES_UNTIL_ENCODER_FAILED - 1):
            recorder.submit(_ts(index), index, _image(index))

        # then
        assert recorder.encoder_failed is False

        # when: the limit is reached
        recorder.submit(
            _ts(FRAMES_UNTIL_ENCODER_FAILED),
            FRAMES_UNTIL_ENCODER_FAILED,
            _image(FRAMES_UNTIL_ENCODER_FAILED),
        )

        # then: the owner can fall back or report the stream as not recorded
        assert recorder.encoder_failed is True
        assert recorder.stats().frames_encoded == 0
        assert recorder.stats().encode_errors == 0
    finally:
        recorder.close()


def test_frame_that_can_be_prepared_ends_a_run_of_prepare_failures(monkeypatch) -> None:
    # given
    monkeypatch.setattr(ring_module, "ENCODER_FAILURE_MIN_SECONDS", 0.0)
    recorder = _UnstageableX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=1000
    )
    recorder.failures = FRAMES_UNTIL_ENCODER_FAILED - 1
    try:
        # when: failures one short of the limit, a good frame, then as many again
        _feed(recorder, range(FRAMES_UNTIL_ENCODER_FAILED))
        recorder.prepared = 0
        _feed(
            recorder,
            range(FRAMES_UNTIL_ENCODER_FAILED, 2 * FRAMES_UNTIL_ENCODER_FAILED - 1),
        )

        # then
        assert recorder.encoder_failed is False
    finally:
        recorder.close()


def test_burst_of_prepare_failures_is_not_reported_as_encoder_failed(
    monkeypatch,
) -> None:
    # given: the time condition is out of reach, so only the count is met
    monkeypatch.setattr(ring_module, "ENCODER_FAILURE_MIN_SECONDS", 3600.0)
    recorder = _UnstageableX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=1000
    )
    recorder.failures = 10 * FRAMES_UNTIL_ENCODER_FAILED
    try:
        # when
        for index in range(recorder.failures):
            recorder.submit(_ts(index), index, _image(index))

        # then
        assert recorder.encoder_failed is False
    finally:
        recorder.close()


def test_prepare_close_drops_queue_and_finalises_eight_captures_fast() -> None:
    # given: a slow encoder with a long queue and 8 pending captures
    recorder = _SlowX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=200
    )
    try:
        _feed(recorder, range(10))
        for index in range(10, 200):
            recorder.submit(_ts(index), index, _image(index))
        captures = [recorder.capture(_ts(0), _ts(100 + index)) for index in range(8)]
        assert recorder.stats().queue_depth > 50

        # when
        recorder.prepare_close(5.0)
        encoded_at_return = recorder.encoded
        artifacts = [capture.future.result(timeout=5) for capture in captures]

        # then: the backlog is dropped, not encoded; once prepare_close returns
        # the encoder may only finish the one frame it already held
        assert recorder.encoded <= encoded_at_return + 1
        assert all(a.report.partial == PARTIAL_SHUTDOWN for a in artifacts)
        assert all(a.report.frames >= 10 for a in artifacts)
        stats = recorder.stats()
        assert stats.queue_depth == 0
        assert stats.queue_bytes == 0
        assert stats.queue_drops > 50
        assert artifacts[0].report.loss.queue_drops > 50
        for artifact in artifacts:
            artifact.release()
    finally:
        recorder.close()
    assert recorder.stats().held_bytes == 0


def test_concurrent_close_from_two_threads_is_safe(ring) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(20))
    capture = recorder.capture(_ts(0), _ts(100))
    errors = []

    def _close() -> None:
        try:
            recorder.close()
        except Exception as error:
            errors.append(error)

    # when
    threads = [threading.Thread(target=_close) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    # then
    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert capture.future.result(timeout=1).report.partial == PARTIAL_SHUTDOWN
    assert not recorder._encoder_thread.is_alive()
    assert not recorder._finalizer_thread.is_alive()
    recorder.close()
    capture.release()


def test_closed_ring_refuses_frames_and_captures(ring) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(5))
    recorder.close()

    # when
    recorder.submit(_ts(6), 6, _image(6))

    # then
    assert recorder.stats().frames_submitted == 5
    with pytest.raises(ClipUnavailableError) as error:
        recorder.capture(_ts(0), _ts(1))
    assert error.value.reason == "unavailable:closing"


def test_resolution_change_finalises_pending_capture_as_partial(ring) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(30))
    capture = recorder.capture(_ts(10), _ts(60))

    # when
    _feed(recorder, range(30, 40), width=160, height=120)
    artifact = capture.future.result(timeout=10)

    # then
    assert artifact.report.partial == PARTIAL_RESOLUTION_CHANGE
    assert artifact.report.width == 320
    later = recorder.capture(_ts(31), _ts(35))
    _feed(recorder, range(40, 42), width=160, height=120)
    later_artifact = later.future.result(timeout=10)
    assert later_artifact.report.width == 160
    artifact.release()
    later_artifact.release()


def test_retire_finalises_pending_with_reason_and_stops_threads(ring) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(30))
    capture = recorder.capture(_ts(10), _ts(60))

    # when
    recorder.retire(PARTIAL_RESOLUTION_CHANGE)
    artifact = capture.future.result(timeout=5)

    # then
    assert artifact.report.partial == PARTIAL_RESOLUTION_CHANGE
    _wait_for(lambda: not recorder._encoder_thread.is_alive())
    _wait_for(lambda: not recorder._finalizer_thread.is_alive())
    artifact.release()


def test_retired_ring_releases_itself_once_its_last_capture_is_finalised(
    ring,
) -> None:
    # given
    budget = Budget()
    recorder = ring(budget=budget)
    _feed(recorder, range(30))
    capture = recorder.capture(_ts(10), _ts(60))
    released = threading.Event()

    # when
    recorder.retire(PARTIAL_RESOLUTION_CHANGE, on_released=released.set)
    artifact = capture.future.result(timeout=5)

    # then: packets and the budget share are gone without close()
    assert released.wait(timeout=5)
    assert recorder.budget_bytes() == 0
    assert budget.usage().source_bytes == 0
    assert recorder not in budget._sources
    artifact.release()
    recorder.close()


def test_retired_ring_without_frames_releases_itself_at_once(ring) -> None:
    # given
    budget = Budget()
    recorder = ring(budget=budget)
    released = threading.Event()

    # when
    recorder.retire(PARTIAL_RESOLUTION_CHANGE, on_released=released.set)

    # then
    assert released.is_set()
    assert recorder not in budget._sources


def test_submit_never_keeps_a_reference_to_the_callers_frame() -> None:
    # given: the encoder is slow, so the frame is still queued when mutated
    recorder = _SlowX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=100
    )
    try:
        pixels = np.zeros((240, 320, 3), dtype=np.uint8)
        image = WorkflowImageData(parent_metadata=None, numpy_image=pixels)
        for index in range(20):
            recorder.submit(_ts(index), index, image)
        pixels[:] = 255
        capture = recorder.capture(_ts(0), _ts(18))
        _feed(recorder, range(20, 22))

        # when
        artifact = capture.future.result(timeout=10)
        frames, _ = _decode(artifact)

        # then
        assert all(frame.to_ndarray(format="gray").mean() < 40 for frame in frames)
        artifact.release()
    finally:
        recorder.close()


def test_full_queue_counts_queue_drops() -> None:
    # given
    recorder = _SlowX264Ring(
        "camera-1", pre_roll_seconds=2.0, budget=Budget(), queue_depth=2
    )
    try:
        # when
        for index in range(20):
            recorder.submit(_ts(index), index, _image(index))

        # then
        assert recorder.stats().queue_drops >= 15
    finally:
        recorder.close()


@pytest.mark.parametrize("skipped_by", ["clip_fps", "full_queue"])
def test_capture_before_a_skipped_frame_does_not_wait_for_another(skipped_by) -> None:
    # given: the newest frame never reaches the encoder, either because it is off
    # the 10 fps grid or because the queue behind a busy encoder is full
    recorder = _GatedX264Ring(
        "camera-1",
        pre_roll_seconds=2.0,
        budget=Budget(),
        queue_depth=30 if skipped_by == "full_queue" else 1000,
        clip_fps=10.0 if skipped_by == "clip_fps" else None,
    )
    try:
        recorder.submit(_ts(0), 0, _image(0))
        _wait_for(lambda: recorder.stats().queue_depth == 0)
        for index in range(1, FPS + 2):
            recorder.submit(_ts(index), index, _image(index))
        stats = recorder.stats()
        assert (stats.queue_drops == 1) is (skipped_by == "full_queue")

        # when: the caller waits for the clip, so no later frame arrives
        capture = recorder.capture(_ts(0), _ts(FPS + 1) - timedelta(milliseconds=1))
        recorder.gate.set()
        artifact = capture.future.result(timeout=5)

        # then: the clip still has every frame queued before the skipped one
        try:
            assert artifact.report.partial is None
            assert artifact.report.frames == (
                FPS + 1 if skipped_by == "full_queue" else 11
            )
        finally:
            artifact.release()
    finally:
        recorder.gate.set()
        recorder.close()


def test_released_pending_capture_frees_its_packets(ring) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(60))
    capture = recorder.capture(_ts(10), _ts(1000))
    _feed(recorder, range(60, 400))
    assert recorder.stats().held_bytes > 0

    # when
    capture.release()
    capture.release()

    # then
    assert capture.future.cancelled()
    assert recorder.stats().held_bytes == 0
    assert recorder.stats().pending_captures == 0


def test_window_with_no_frames_fails_with_clip_encode_error(ring) -> None:
    # given
    recorder = ring(stall_grace_seconds=0.1)

    # when
    capture = recorder.capture(_ts(0), _ts(1))

    # then
    with pytest.raises(ClipEncodeError):
        capture.future.result(timeout=5)


def test_speed_and_clip_fps_decimate_and_report(ring) -> None:
    # given: 30 fps source, 15x speed, 30 fps output -> one frame per 0.5 s
    recorder = ring(playback_speed=15.0, clip_fps=30.0, pre_roll_seconds=10.0)
    _feed(recorder, range(20 * FPS))

    # when
    capture = recorder.capture(_ts(5 * FPS), _ts(15 * FPS))
    _feed(recorder, range(20 * FPS, 21 * FPS))
    artifact = capture.future.result(timeout=10)

    # then
    report = artifact.report
    assert report.loss.decimated == pytest.approx(10 * FPS - 21, abs=2)
    assert report.lead_seconds <= 15.0
    frames, duration = _decode(artifact)
    assert len(frames) == report.frames
    assert all(
        b.pts - a.pts == PTS_CLOCK_RATE // 30 for a, b in zip(frames, frames[1:])
    )
    assert duration == pytest.approx(report.frames / 30, abs=1 / 30)
    artifact.release()


def test_stale_frames_are_counted_in_the_window(ring) -> None:
    # given
    recorder = ring()
    _feed(recorder, range(30))
    recorder.record_stale(_ts(15))
    recorder.record_stale(_ts(100))
    capture = recorder.capture(_ts(0), _ts(29))
    _feed(recorder, range(30, 32))

    # when
    artifact = capture.future.result(timeout=10)

    # then
    assert artifact.report.loss.stale_dropped == 1
    assert recorder.stats().stale_dropped == 2
    artifact.release()


def test_ring_bytes_count_against_the_budget() -> None:
    # given
    budget = Budget()
    recorder = X264Ring("camera-1", pre_roll_seconds=2.0, budget=budget)
    try:
        # when
        _feed(recorder, range(30))

        # then
        assert budget.usage().source_bytes == recorder.stats().bytes > 0
    finally:
        recorder.close()
    assert budget.usage().source_bytes == 0


def test_max_width_downscales_with_even_dimensions(ring) -> None:
    # given
    recorder = ring(max_width=200)
    _feed(recorder, range(20), width=321, height=241)

    # when
    capture = recorder.capture(_ts(0), _ts(18))
    _feed(recorder, range(20, 22), width=321, height=241)
    artifact = capture.future.result(timeout=10)

    # then
    assert (artifact.report.width, artifact.report.height) == (200, 150)
    artifact.release()


def test_300_frame_1080p_clip_decodes_with_exact_timing(ring) -> None:
    # given: 300 frames of 1080p at a jittered ~30 fps
    recorder = ring(pre_roll_seconds=10.0)
    jitter_us = [0, 4000, -3000, 2000, -5000, 1000]
    stamps = [
        T0 + timedelta(microseconds=33333 * i + jitter_us[i % len(jitter_us)])
        for i in range(300)
    ]
    for index, stamp in enumerate(stamps):
        recorder.submit(stamp, index, _image(index, width=1920, height=1080))
    _wait_for(lambda: recorder.stats().frames_encoded == 300, timeout=30)

    # when
    capture = recorder.capture(stamps[0], stamps[298])
    recorder.submit(
        stamps[299] + timedelta(seconds=1 / 30),
        300,
        _image(300, width=1920, height=1080),
    )
    artifact = capture.future.result(timeout=30)
    frames, duration = _decode(artifact)

    # then
    assert artifact.report.frames == 299
    assert len(frames) == 299
    expected_pts = [
        round((stamp - stamps[0]).total_seconds() * PTS_CLOCK_RATE)
        for stamp in stamps[:299]
    ]
    assert all(abs(f.pts - e) <= 1 for f, e in zip(frames, expected_pts))
    expected_duration = (stamps[298] - stamps[0]).total_seconds() + 1 / 30
    assert duration == pytest.approx(expected_duration, abs=1 / 30)
    assert (frames[0].width, frames[0].height) == (1920, 1080)
    artifact.release()
