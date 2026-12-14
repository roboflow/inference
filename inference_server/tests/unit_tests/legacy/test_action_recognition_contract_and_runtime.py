import asyncio
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import List

import cv2
import pytest

from inference_models.models.base.action_recognition import (
    ActionRecognitionPrediction as ModelPrediction,
)
from inference_server.legacy import action_recognition, video
from inference_server.legacy.action_recognition import classify_video
from inference_server.legacy.bridge import Route
from inference_server.legacy.entities import (
    ActionRecognitionInferenceRequest,
    ActionRecognitionInferenceResponse,
)
from inference_server.legacy.errors import DeadlineExceededError, LegacyHTTPError
from tests.unit_tests.legacy.test_action_recognition import (
    SAMPLING,
    FakeBridge,
    action_route,
    clip_base64,
    write_clip,
)

_FIXED_SAMPLING = {
    "window_seconds": 1.0,
    "sample_fps": 2.0,
    "min_frames": 1,
    "max_frame_side": None,
    "mode": "sliding_window",
    "max_frames": 2,
    "fixed_sample_fps": True,
}
_FAST_SAMPLING = {
    "window_seconds": 1.0,
    "sample_fps": 20.0,
    "min_frames": 1,
    "max_frame_side": None,
    "mode": "sliding_window",
    "max_frames": 20,
    "fixed_sample_fps": True,
}


@pytest.fixture
def clip(tmp_path) -> Path:
    return write_clip(tmp_path / "clip.mp4")


@pytest.fixture(autouse=True)
def temp_dir(tmp_path, monkeypatch) -> Path:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def _route(**fields) -> Route:
    route = action_route(
        video_sampling=fields.pop("video_sampling", SAMPLING),
        class_names=fields.pop("class_names", ("wave", "jump")),
    )
    for name, value in fields.items():
        setattr(route, name, value)
    return route


async def _classify(route, bridge, clip, **kwargs):
    return await classify_video(
        route,
        None,
        bridge,
        video_type="base64",
        video_value=clip_base64(clip),
        class_filter=None,
        **kwargs,
    )


def _spans(response):
    return [
        (entry.start_frame_idx, entry.end_frame_idx, entry.class_name)
        for entry in response.timeline
    ]


class TestRequestAndResponseFields:
    def test_request_defines_include_candidates_off_by_default(self):
        assert (
            ActionRecognitionInferenceRequest.model_fields["include_candidates"].default
            is False
        )

    def test_response_defines_span_semantics_and_candidates(self):
        fields = ActionRecognitionInferenceResponse.model_fields

        assert fields["span_semantics"].default == "instances"
        assert fields["candidates"].default is None

    @pytest.mark.asyncio
    async def test_include_candidates_keeps_every_scored_span_and_filters_the_timeline(
        self, clip
    ):
        def segments(action, params):
            scored = [("wave", 0.9), ("jump", 0.1)]
            return [
                ModelPrediction(0, 1, name, confidence=score)
                for name, score in scored
                if score >= params.get("confidence", 0.5)
            ]

        bridge = FakeBridge(segments)

        response = await _classify(
            _route(supports_confidence=True),
            bridge,
            clip,
            confidence=0.5,
            include_candidates=True,
        )

        assert {entry.class_name for entry in response.timeline} == {"wave"}
        assert {entry.class_name for entry in response.candidates} == {"wave", "jump"}
        assert len(response.candidates) == 2 * response.windows_classified
        assert [params["confidence"] for _, params in bridge.calls] == [0.0] * 3

    @pytest.mark.asyncio
    async def test_numeric_confidence_costs_one_model_call_per_window(self, clip):
        bridge = FakeBridge(
            lambda action, params: [
                ModelPrediction(0, 1, "wave", confidence=0.9),
                ModelPrediction(0, 1, "jump", confidence=0.5),
                ModelPrediction(0, 1, "fall", confidence=0.1),
            ]
        )

        response = await _classify(
            _route(supports_confidence=True, class_names=("wave", "jump", "fall")),
            bridge,
            clip,
            confidence=0.5,
            include_candidates=True,
        )

        assert len(bridge.calls) == response.windows_classified
        assert {entry.class_name for entry in response.timeline} == {"wave", "jump"}
        assert len(response.candidates) == 3 * response.windows_classified

    @pytest.mark.asyncio
    @pytest.mark.parametrize("confidence", [None, "best"])
    async def test_unresolved_threshold_keeps_a_second_call_per_window(
        self, clip, confidence
    ):
        bridge = FakeBridge([ModelPrediction(0, 1, "wave", confidence=0.9)])

        response = await _classify(
            _route(supports_confidence=True),
            bridge,
            clip,
            confidence=confidence,
            include_candidates=True,
        )

        assert len(bridge.calls) == 2 * response.windows_classified
        assert bridge.calls[0][1]["confidence"] == 0.0

    @pytest.mark.asyncio
    async def test_candidates_are_absent_unless_requested(self, clip):
        bridge = FakeBridge([ModelPrediction(0, 1, "wave", confidence=0.9)])

        response = await _classify(_route(supports_confidence=True), bridge, clip)

        assert response.candidates is None
        assert len(bridge.calls) == response.windows_classified

    @pytest.mark.asyncio
    async def test_candidates_are_absent_for_a_model_without_scores(self, clip):
        bridge = FakeBridge([ModelPrediction(0, 1, "wave")])

        response = await _classify(
            _route(supports_confidence=False), bridge, clip, include_candidates=True
        )

        assert response.candidates is None
        assert len(bridge.calls) == response.windows_classified

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_class_name", "expected"),
        [("VJepaActionRecognition", "class_union"), ("Other", "instances")],
    )
    async def test_response_reports_the_span_semantics_of_the_model(
        self, clip, model_class_name, expected
    ):
        route = _route(
            model_class_name=model_class_name, model_mro_names=[model_class_name]
        )

        response = await _classify(route, FakeBridge([]), clip)

        assert response.span_semantics == expected


class TestCandidateBudget:
    @pytest.mark.asyncio
    async def test_candidate_count_over_the_limit_is_a_413(self, clip, monkeypatch):
        monkeypatch.setattr(action_recognition, "MAX_ACTION_RECOGNITION_CANDIDATES", 2)
        bridge = FakeBridge(
            [ModelPrediction(0, 1, name, confidence=0.9) for name in ("wave", "jump")]
        )

        with pytest.raises(LegacyHTTPError) as error:
            await _classify(
                _route(supports_confidence=True),
                bridge,
                clip,
                confidence=0.5,
                include_candidates=True,
            )

        assert error.value.status_code == 413
        assert "MAX_ACTION_RECOGNITION_CANDIDATES" in error.value.message
        assert len(bridge.calls) == 2

    @pytest.mark.asyncio
    async def test_candidate_bytes_over_the_limit_is_a_413(self, clip, monkeypatch):
        monkeypatch.setattr(
            action_recognition, "MAX_ACTION_RECOGNITION_RESPONSE_BYTES", 100
        )
        bridge = FakeBridge([ModelPrediction(0, 1, "wave", confidence=0.9)])

        with pytest.raises(LegacyHTTPError) as error:
            await _classify(
                _route(supports_confidence=True),
                bridge,
                clip,
                confidence=0.5,
                include_candidates=True,
            )

        assert error.value.status_code == 413
        assert "MAX_ACTION_RECOGNITION_RESPONSE_BYTES" in error.value.message

    @pytest.mark.asyncio
    async def test_limits_do_not_apply_without_candidates(self, clip, monkeypatch):
        monkeypatch.setattr(action_recognition, "MAX_ACTION_RECOGNITION_CANDIDATES", 1)
        monkeypatch.setattr(
            action_recognition, "MAX_ACTION_RECOGNITION_RESPONSE_BYTES", 1
        )
        bridge = FakeBridge([ModelPrediction(0, 1, "wave", confidence=0.9)])

        response = await _classify(_route(supports_confidence=True), bridge, clip)

        assert response.candidates is None


class TestHalfOpenSpans:
    @pytest.mark.asyncio
    async def test_end_exclusive_spans_cover_the_frames_their_samples_stand_for(
        self, clip
    ):
        per_window = iter(
            [
                [ModelPrediction(0.0, 2.0, "wave", 0.9, end_exclusive=True)],
                [ModelPrediction(1.0, 2.0, "jump", 0.9, end_exclusive=True)],
                [ModelPrediction(0.5, 2.0, "wave", 0.9, end_exclusive=True)],
            ]
        )
        bridge = FakeBridge(lambda action, params: next(per_window))

        response = await _classify(_route(), bridge, clip)

        assert _spans(response) == [
            (0, 9, "wave"),
            (15, 19, "jump"),
            (22, 24, "wave"),
        ]

    @pytest.mark.asyncio
    async def test_end_exclusive_spans_use_the_sample_stride_below_one_frame(
        self, clip
    ):
        calls = []

        def segments(action, params):
            calls.append(params)
            if len(calls) == 1:
                return [ModelPrediction(0.0, 4.0, "wave", 0.9, end_exclusive=True)]
            return []

        response = await _classify(
            _route(video_sampling=_FAST_SAMPLING), FakeBridge(segments), clip
        )

        assert _spans(response) == [(0, 1, "wave")]

    @pytest.mark.asyncio
    async def test_discrete_spans_keep_inclusive_sample_indices(self, clip):
        bridge = FakeBridge([ModelPrediction(0, 1, "wave")])

        response = await _classify(_route(), bridge, clip)

        assert _spans(response)[0] == (0, 24, "wave")


class TestFrameSize:
    @pytest.mark.asyncio
    async def test_frames_reach_a_sideless_trained_model_at_its_input_size(self, clip):
        bridge = FakeBridge([])

        await _classify(
            _route(video_sampling=_FIXED_SAMPLING, input_height=24, input_width=32),
            bridge,
            clip,
        )

        shapes = {
            frame.shape for _, params in bridge.calls for frame in params["frames"]
        }
        assert shapes == {(24, 32, 3)}

    @pytest.mark.asyncio
    async def test_frames_stay_whole_without_a_published_input_size(self, clip):
        bridge = FakeBridge([])

        await _classify(_route(video_sampling=_FIXED_SAMPLING), bridge, clip)

        shapes = {
            frame.shape for _, params in bridge.calls for frame in params["frames"]
        }
        assert shapes == {(48, 64, 3)}


class TestTruncatedClip:
    @pytest.mark.asyncio
    async def test_reports_the_decoded_frames_and_the_observed_duration(
        self, clip, monkeypatch
    ):
        monkeypatch.setattr(action_recognition, "probe_video", lambda path: (10.0, 35))
        bridge = FakeBridge([])

        response = await _classify(
            _route(video_sampling=_FIXED_SAMPLING, supports_observed_duration=True),
            bridge,
            clip,
        )

        assert response.frame_count == 25
        assert [len(params["frames"]) for _, params in bridge.calls] == [2, 2, 1]
        assert [params["duration_seconds"] for _, params in bridge.calls] == (
            pytest.approx([1.0, 1.0, 0.5])
        )

    @pytest.mark.asyncio
    async def test_sends_no_duration_to_a_model_that_does_not_use_it(
        self, clip, monkeypatch
    ):
        monkeypatch.setattr(action_recognition, "probe_video", lambda path: (10.0, 35))
        bridge = FakeBridge([])

        await _classify(_route(video_sampling=_FIXED_SAMPLING), bridge, clip)

        assert all("duration_seconds" not in params for _, params in bridge.calls)


class TestConfidenceRange:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("confidence", [1.5, -0.1, float("nan")])
    async def test_out_of_range_model_confidence_is_a_clear_500(self, clip, confidence):
        bridge = FakeBridge([ModelPrediction(0, 1, "wave", confidence=confidence)])

        with pytest.raises(LegacyHTTPError) as error:
            await _classify(_route(supports_confidence=True), bridge, clip)

        assert error.value.status_code == 500
        assert "confidence" in error.value.message

    @pytest.mark.asyncio
    async def test_boundary_confidences_are_kept(self, clip):
        bridge = FakeBridge(
            [
                ModelPrediction(0, 1, "wave", confidence=0.0),
                ModelPrediction(0, 1, "jump", confidence=1.0),
            ]
        )

        response = await _classify(_route(supports_confidence=True), bridge, clip)

        assert {entry.confidence for entry in response.timeline} == {0.0, 1.0}


class TestDeadlineAndDisconnect:
    @pytest.mark.asyncio
    async def test_expired_deadline_is_a_deadline_error_before_any_model_call(
        self, clip, monkeypatch
    ):
        monkeypatch.setattr(
            action_recognition, "ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS", 1e-9
        )
        bridge = FakeBridge([])

        with pytest.raises(DeadlineExceededError):
            await _classify(_route(), bridge, clip)

        assert bridge.calls == []

    @pytest.mark.asyncio
    async def test_deadline_expiring_between_windows_stops_the_remaining_windows(
        self, clip, monkeypatch
    ):
        monkeypatch.setattr(
            action_recognition, "ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS", 0.3
        )

        def slow(action, params):
            time.sleep(0.4)
            return []

        bridge = FakeBridge(slow)

        with pytest.raises(DeadlineExceededError):
            await _classify(_route(), bridge, clip)

        assert len(bridge.calls) == 1

    @pytest.mark.asyncio
    async def test_deadline_expiring_during_a_call_stops_before_the_next_call(
        self, clip, monkeypatch
    ):
        monkeypatch.setattr(
            action_recognition, "ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS", 0.3
        )

        def slow(action, params):
            time.sleep(0.4)
            return []

        bridge = FakeBridge(slow)

        with pytest.raises(DeadlineExceededError):
            await _classify(
                _route(supports_confidence=True),
                bridge,
                clip,
                include_candidates=True,
            )

        assert len(bridge.calls) == 1

    @pytest.mark.asyncio
    async def test_disconnect_between_windows_is_a_499_that_stops_the_windows(
        self, clip
    ):
        bridge = FakeBridge([])

        async def is_disconnected():
            return len(bridge.calls) >= 1

        with pytest.raises(LegacyHTTPError) as error:
            await _classify(_route(), bridge, clip, is_disconnected=is_disconnected)

        assert error.value.status_code == 499
        assert len(bridge.calls) == 1

    @pytest.mark.asyncio
    async def test_connected_caller_is_served(self, clip):
        async def is_disconnected():
            return False

        response = await _classify(
            _route(), FakeBridge([]), clip, is_disconnected=is_disconnected
        )

        assert response.windows_classified == 3

    @pytest.mark.asyncio
    async def test_cancellation_stops_the_decode_early(
        self, clip, monkeypatch, temp_dir
    ):
        real_capture = cv2.VideoCapture
        reads = []
        started, release = threading.Event(), threading.Event()
        blocking = {"on": True}

        class Counting:
            def __init__(self, path):
                self._capture = real_capture(path)

            def read(self):
                reads.append(1)
                if blocking["on"] and len(reads) > 3:
                    started.set()
                    release.wait(10)
                return self._capture.read()

            def release(self):
                self._capture.release()

            def __getattr__(self, name):
                return getattr(self._capture, name)

        monkeypatch.setattr(video.cv2, "VideoCapture", Counting)
        monkeypatch.setattr(action_recognition, "probe_video", lambda path: (10.0, 25))
        task = asyncio.ensure_future(_classify(_route(), FakeBridge([]), clip))
        try:
            while not started.is_set() and not task.done():
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.sleep(0.05)
            blocking["on"] = False
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            blocking["on"] = False
            release.set()

        assert len(reads) <= 4
        assert list(temp_dir.iterdir()) == []


class TestVideoExecutor:
    @pytest.mark.asyncio
    async def test_probe_and_decode_run_on_the_dedicated_bounded_pool(
        self, clip, monkeypatch
    ):
        real_probe = video.probe_video
        real_read = video.read_frame_windows
        names = {"probe": None, "reads": set(), "base64": None, "write": None}

        def probe(path):
            names["probe"] = threading.current_thread().name
            return real_probe(path)

        def read(*args, **kwargs):
            generator = real_read(*args, **kwargs)
            while True:
                names["reads"].add(threading.current_thread().name)
                try:
                    yield next(generator)
                except StopIteration:
                    return

        real_decode = video._decode_base64_video
        real_write = video._write_payload

        def decode(value):
            names["base64"] = threading.current_thread().name
            return real_decode(value)

        def write(handle, payload):
            names["write"] = threading.current_thread().name
            return real_write(handle, payload)

        monkeypatch.setattr(action_recognition, "probe_video", probe)
        monkeypatch.setattr(action_recognition, "read_frame_windows", read)
        monkeypatch.setattr(video, "_decode_base64_video", decode)
        monkeypatch.setattr(video, "_write_payload", write)

        await _classify(_route(), FakeBridge([]), clip)

        executor = video.video_executor()
        assert executor._max_workers <= 8
        assert names["probe"].startswith(video.VIDEO_THREAD_PREFIX)
        assert names["base64"].startswith(video.VIDEO_THREAD_PREFIX)
        assert names["write"].startswith(video.VIDEO_THREAD_PREFIX)
        assert all(
            name.startswith(video.VIDEO_THREAD_PREFIX) for name in names["reads"]
        )
        assert names["reads"]


class TestTemporaryFileDescriptor:
    @pytest.mark.asyncio
    async def test_cancelled_write_closes_the_descriptor_and_removes_the_file(
        self, clip, temp_dir, monkeypatch
    ):
        handles: List[int] = []
        real_mkstemp = video.tempfile.mkstemp
        started, release = threading.Event(), threading.Event()

        def mkstemp(*args, **kwargs):
            handle, path = real_mkstemp(*args, **kwargs)
            handles.append(handle)
            return handle, path

        def never_takes_the_descriptor(handle, payload):
            started.set()
            release.wait(10)
            raise RuntimeError("write abandoned")

        monkeypatch.setattr(video.tempfile, "mkstemp", mkstemp)
        monkeypatch.setattr(video, "_write_payload", never_takes_the_descriptor)

        async def use_source():
            async with video.video_source_path("base64", clip_base64(clip)):
                pass

        task = asyncio.ensure_future(use_source())
        try:
            while not started.is_set() and not task.done():
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.sleep(0.05)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

        assert len(handles) == 1
        with pytest.raises(OSError):
            os.fstat(handles[0])
        assert list(temp_dir.iterdir()) == []


class _FailingClose:
    def __init__(self, file):
        self._file = file

    def write(self, data):
        return self._file.write(data)

    def close(self):
        self._file.close()
        raise OSError("close failed")


class TestTemporaryFileCleanup:
    @pytest.mark.asyncio
    async def test_failing_close_still_removes_the_file(
        self, clip, temp_dir, monkeypatch
    ):
        real_fdopen = os.fdopen
        monkeypatch.setattr(
            video.os, "fdopen", lambda *a, **k: _FailingClose(real_fdopen(*a, **k))
        )

        with pytest.raises(OSError, match="close failed"):
            async with video.video_source_path("base64", clip_base64(clip)):
                pass

        assert list(temp_dir.iterdir()) == []

    @pytest.mark.asyncio
    async def test_failing_fdopen_closes_the_descriptor_and_removes_the_file(
        self, clip, temp_dir, monkeypatch
    ):
        handles: List[int] = []
        real_mkstemp = video.tempfile.mkstemp

        def mkstemp(*args, **kwargs):
            handle, path = real_mkstemp(*args, **kwargs)
            handles.append(handle)
            return handle, path

        def fdopen(*args, **kwargs):
            raise OSError("fdopen failed")

        monkeypatch.setattr(video.tempfile, "mkstemp", mkstemp)
        monkeypatch.setattr(video.os, "fdopen", fdopen)

        with pytest.raises(OSError, match="fdopen failed"):
            async with video.video_source_path("base64", clip_base64(clip)):
                pass

        with pytest.raises(OSError):
            os.fstat(handles[0])
        assert list(temp_dir.iterdir()) == []
