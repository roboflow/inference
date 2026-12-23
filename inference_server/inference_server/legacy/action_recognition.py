"""Action recognition over a clip, one window at a time.

The model declares how a clip is cut and sampled, so a caller sends the clip
and nothing else. The clip is probed and decoded off the event loop; each
window then crosses the model bridge as a params-only call, in clip order,
and its segments are unioned into one timeline that counts the clip's frames.
"""

import asyncio
import contextlib
import json
import math
import threading
import time
from typing import Any, Awaitable, Callable, List, Optional, Sequence

import numpy as np

from inference_models.models.base.action_recognition import (
    VideoSampling,
    effective_max_frame_side,
    merge_segment,
    plan_windows,
)
from inference_models.utils.environment import get_float_from_env, get_integer_from_env
from inference_server.legacy.bridge import Route
from inference_server.legacy.entities import (
    ActionRecognitionInferenceResponse,
    ActionRecognitionPrediction,
    Confidence,
)
from inference_server.legacy.errors import DeadlineExceededError, LegacyHTTPError
from inference_server.legacy.video import (
    VideoDecodeState,
    ensure_clip_fits_the_duration_cap,
    probe_video,
    read_frame_windows,
    run_video_work,
    video_source_path,
)

ACTION_RECOGNITION_TASK = "action-recognition"
ACTION_RECOGNITION_ACTION = "infer"
ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS = get_float_from_env(
    "ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS", default=600.0
)
MAX_ACTION_RECOGNITION_CANDIDATES = get_integer_from_env(
    "MAX_ACTION_RECOGNITION_CANDIDATES", default=250000
)
MAX_ACTION_RECOGNITION_RESPONSE_BYTES = get_integer_from_env(
    "MAX_ACTION_RECOGNITION_RESPONSE_BYTES", default=64 * 1024 * 1024
)
_COSMOS_REASONER_CLASS = "Cosmos3EdgeReasoner"
_COSMOS_ACTION_RECOGNITION_CLASS = "Cosmos3EdgeActionRecognition"
_CLASS_UNION_MODEL_CLASSES = frozenset({"VJepaActionRecognition"})
_DISCONNECT_POLL_SECONDS = 0.25
_DISCONNECTED_MESSAGE = "Action-recognition caller disconnected."


class _CandidateBudget:
    def __init__(self, max_candidates: int) -> None:
        self._max_candidates = max_candidates
        self._count = 0
        self._bytes = 2

    def check_count(self, additional: int) -> None:
        if self._count + additional > self._max_candidates:
            raise LegacyHTTPError(
                413,
                f"Action-recognition candidates exceed the limit of "
                f"{self._max_candidates}. Use fewer classes or disable "
                "include_candidates. The server administrator can raise "
                "MAX_ACTION_RECOGNITION_CANDIDATES. No partial results were returned.",
            )

    def add(self, candidates: Sequence[ActionRecognitionPrediction]) -> None:
        for candidate in candidates:
            self._count += 1
            self._bytes += len(json.dumps(candidate.model_dump(mode="json"))) + 2
            ensure_action_recognition_response_fits(self._bytes)


def ensure_action_recognition_response_fits(size: int) -> None:
    """Refuse an action-recognition response over the configured byte limit.

    Args:
        size: Bytes of the serialized response, or of the part counted so far.

    Raises:
        LegacyHTTPError: 413 when ``size`` exceeds
            ``MAX_ACTION_RECOGNITION_RESPONSE_BYTES``.
    """
    if size <= MAX_ACTION_RECOGNITION_RESPONSE_BYTES:
        return

    raise LegacyHTTPError(
        413,
        f"Action-recognition response exceeds the limit of "
        f"{MAX_ACTION_RECOGNITION_RESPONSE_BYTES} bytes. Use fewer classes or "
        "disable include_candidates. The server administrator can raise "
        "MAX_ACTION_RECOGNITION_RESPONSE_BYTES. No partial results were returned.",
    )


class _WorkStopped(Exception):
    pass


class _ProcessingControl:
    def __init__(
        self,
        timeout_seconds: float,
        is_disconnected: Optional[Callable[[], Awaitable[bool]]],
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Video processing timeout must be positive and finite")
        self.deadline = time.monotonic() + timeout_seconds
        self._is_disconnected = is_disconnected
        self._stopped = threading.Event()
        self._disconnected = threading.Event()

    def stop(self) -> None:
        self._stopped.set()

    def check_in_thread(self) -> None:
        if self._stopped.is_set():
            raise _WorkStopped()
        self._raise_if_over()

    async def check(self) -> None:
        self._raise_if_over()
        if self._is_disconnected is not None and await self._is_disconnected():
            self._disconnected.set()
            self._raise_if_over()

    def _raise_if_over(self) -> None:
        if time.monotonic() >= self.deadline:
            raise DeadlineExceededError()
        if self._disconnected.is_set():
            raise LegacyHTTPError(499, _DISCONNECTED_MESSAGE)

    @contextlib.asynccontextmanager
    async def watching(self):
        watcher = (
            asyncio.ensure_future(self._watch())
            if self._is_disconnected is not None
            else None
        )
        try:
            yield
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    async def _watch(self) -> None:
        while not self._disconnected.is_set():
            await asyncio.sleep(_DISCONNECT_POLL_SECONDS)
            if await self._is_disconnected():
                self._disconnected.set()


def ensure_action_recognition_route(model_id: str, route: Route) -> None:
    """Refuse a model that is not served for the action-recognition task.

    Args:
        model_id: Model id as the caller named it, for the message.
        route: Resolved route of the model.

    Raises:
        LegacyHTTPError: 400 naming the task the model serves instead. A bare
            Cosmos reasoner, which a platform fine-tune registered under the
            VLM task loads as, is named as such.
    """
    if route.task_type == ACTION_RECOGNITION_TASK:
        return

    if route.model_class_name == _COSMOS_REASONER_CLASS:
        raise LegacyHTTPError(
            400,
            f"Model {model_id!r} is a {route.task_type} model, loaded as "
            f"{_COSMOS_REASONER_CLASS}; action recognition needs a model "
            f"registered for the {ACTION_RECOGNITION_TASK} task.",
        )
    raise LegacyHTTPError(400, f"Model {model_id!r} is a {route.task_type} model.")


def ensure_route_takes_prompt(
    model_id: str, route: Route, prompt: Optional[str]
) -> None:
    """Refuse a prompt the model behind ``route`` would not answer under.

    Only zero-shot Cosmos 3 takes one. A model with its own class list was
    trained under a fixed prompt, and other architectures read no text.

    Args:
        model_id: Model id as the caller named it, for the message.
        route: Resolved route of an action recognition model.
        prompt: The caller's prompt, or ``None`` when none was sent.

    Raises:
        LegacyHTTPError: 400 for a blank prompt, or for a prompt sent to a
            model that is not zero-shot Cosmos 3.
    """
    if prompt is None:
        return
    if not prompt.strip():
        raise LegacyHTTPError(400, "prompt must not be blank.")
    if route.model_class_name != _COSMOS_ACTION_RECOGNITION_CLASS:
        raise LegacyHTTPError(
            400,
            f"Model {model_id!r} does not take a prompt; only zero-shot "
            f"Cosmos 3 action recognition does.",
        )
    if route.class_names:
        raise LegacyHTTPError(
            400,
            f"Model {model_id!r} is a fine-tuned Cosmos 3 model, which answers "
            f"as trained only under its training prompt and does not take one.",
        )


async def classify_video(
    route: Route,
    api_key: Optional[str],
    bridge: Any,
    *,
    video_type: str,
    video_value: Any,
    class_filter: Optional[List[str]],
    prompt: Optional[str] = None,
    confidence: Optional[Confidence] = None,
    include_candidates: bool = False,
    model_monitoring: bool = True,
    is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
) -> ActionRecognitionInferenceResponse:
    """Classify the actions in a clip with the model behind ``route``.

    The clip lands in a temporary file, is checked against the duration cap
    and cut into the windows the model's sampling asks for. The decoder is one
    sequential pass advanced a window at a time from the video pool, never
    from two threads at once, and each window is classified before the next is
    read, so at most the window being classified and the one being read are
    held. A window with fewer frames than the sampling's minimum is skipped.
    The decoder is closed when the windows end; a read still in flight when
    the request is cancelled is told to stop and awaited, then the decoder is
    closed and the cancellation propagates.

    The request stops at the next frame or window once
    ``ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS`` have passed or the
    caller has disconnected; a model call already running finishes first.

    Args:
        route: Resolved route of an action recognition model; its metadata
            carries the sampling contract and the class list.
        api_key: Key the model was resolved with.
        bridge: Model bridge offering ``infer_params_only``.
        video_type: ``url`` or ``base64``.
        video_value: The URL, or the base64 text of the clip.
        class_filter: Classes a fine-tuned model should report; ``None`` for
            all of them.
        prompt: Instruction for zero-shot Cosmos 3, sent to the model only
            when given; ``None`` keeps the model's own.
        confidence: Optional prediction threshold for models that score spans.
        include_candidates: Also return every scored span before the
            threshold. A numeric ``confidence`` is applied locally to the same
            call; otherwise this route cannot resolve the model's default
            thresholds, so each window costs a second model call; only
            the first is recorded as usage.
        model_monitoring: False when the request opted out of model monitoring.
        is_disconnected: Reports whether the caller has gone away.

    Returns:
        The classified ranges covering the clip, sorted by start frame and
        class id, without the request's identity fields. The frame count is
        what the decoder produced when the container declared more.

    Raises:
        LegacyHTTPError: 400 for a clip that cannot be fetched or decoded, 413
            for one over the size or duration cap or candidates over the
            configured limits, 499 when the caller disconnected.
        DeadlineExceededError: The processing time budget ran out.
    """
    sampling = (
        VideoSampling(**route.video_sampling)
        if route.video_sampling is not None
        else VideoSampling()
    )
    id_vocabulary = route.class_names or None
    control = _ProcessingControl(
        ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS, is_disconnected
    )
    timeline: List[ActionRecognitionPrediction] = []
    candidates: Optional[List[ActionRecognitionPrediction]] = (
        [] if include_candidates and route.supports_confidence else None
    )
    budget = _CandidateBudget(MAX_ACTION_RECOGNITION_CANDIDATES)
    windows_classified = 0
    async with control.watching(), video_source_path(
        video_type, video_value, deadline=control.deadline
    ) as path:
        await control.check()
        source_fps, frame_count = await run_video_work(
            probe_video,
            path,
            control.check_in_thread,
            on_cancel=control.stop,
            deadline=control.deadline,
        )
        ensure_clip_fits_the_duration_cap(frame_count=frame_count, fps=source_fps)
        windows = plan_windows(
            frame_count=frame_count, source_fps=source_fps, sampling=sampling
        )
        window_limits = [
            min(
                frame_count,
                round(
                    window.frame_indices[0]
                    + (
                        window.duration_seconds
                        if window.duration_seconds is not None
                        else len(window.frame_indices) / window.sample_fps
                    )
                    * source_fps
                ),
            )
            for window in windows
        ]
        decode_state = VideoDecodeState()
        window_frames = read_frame_windows(
            path,
            windows=[window.frame_indices for window in windows],
            max_frame_side=effective_max_frame_side(sampling),
            decode_state=decode_state,
            window_end_frames=window_limits,
            check_cancelled=control.check_in_thread,
        )
        try:
            for window, planned_limit in zip(windows, window_limits):
                await control.check()
                frames = await run_video_work(
                    next,
                    window_frames,
                    on_cancel=control.stop,
                    deadline=control.deadline,
                )
                await control.check()
                if len(frames) < max(1, sampling.min_frames):
                    continue

                windows_classified += 1
                window_frame_limit = min(
                    planned_limit,
                    (
                        decode_state.frame_count
                        if decode_state.reached_end
                        else frame_count
                    ),
                )
                params = {
                    "frames": frames,
                    "class_names": class_filter,
                    "fps": window.sample_fps,
                }
                if prompt is not None:
                    params["prompt"] = prompt
                if (
                    route.supports_observed_duration
                    and window.duration_seconds is not None
                ):
                    params["duration_seconds"] = min(
                        window.duration_seconds,
                        (window_frame_limit - window.frame_indices[0]) / source_fps,
                    )
                sample_stride = source_fps / window.sample_fps
                frame_numbers = window.frame_indices[: len(frames)]
                if candidates is not None:
                    every_segment = await bridge.infer_params_only(
                        route,
                        api_key,
                        ACTION_RECOGNITION_ACTION,
                        {**params, "confidence": 0.0},
                        model_monitoring=model_monitoring,
                    )
                    await control.check()
                    budget.check_count(len(every_segment))
                    await asyncio.to_thread(
                        _collect_candidates,
                        budget,
                        timeline=candidates,
                        frame_numbers=frame_numbers,
                        segments=every_segment,
                        id_vocabulary=id_vocabulary,
                        stride=sample_stride,
                        frame_limit=window_frame_limit,
                        sample_stride=sample_stride,
                    )
                if candidates is not None and _is_numeric(confidence):
                    threshold = np.float32(confidence)
                    segments = [
                        segment
                        for segment in every_segment
                        if np.float32(getattr(segment, "confidence", None) or 0.0)
                        >= threshold
                    ]
                else:
                    if confidence is not None:
                        params["confidence"] = confidence
                    await control.check()
                    segments = await bridge.infer_params_only(
                        route,
                        api_key,
                        ACTION_RECOGNITION_ACTION,
                        params,
                        model_monitoring=model_monitoring,
                        record=candidates is None,
                    )
                    await control.check()
                # Off the event loop: a low confidence threshold can return one
                # span per frame and class, and merging them is quadratic.
                await asyncio.to_thread(
                    merge_window_segments,
                    timeline=timeline,
                    frame_numbers=frame_numbers,
                    segments=segments,
                    id_vocabulary=id_vocabulary,
                    stride=max(1.0, sample_stride),
                    frame_limit=window_frame_limit,
                    sample_stride=sample_stride,
                )
            await control.check()
        finally:
            control.stop()
            window_frames.close()

    if decode_state.reached_end:
        frame_count = decode_state.frame_count
    timeline.sort(key=lambda entry: (entry.start_frame_idx, entry.class_id))
    response = ActionRecognitionInferenceResponse(
        timeline=timeline,
        source_fps=source_fps,
        frame_count=frame_count,
        windows_classified=windows_classified,
        span_semantics=_span_semantics(route),
        candidates=candidates,
    )

    return response


def _is_numeric(confidence: Optional[Confidence]) -> bool:
    return isinstance(confidence, (int, float)) and not isinstance(confidence, bool)


def _span_semantics(route: Route) -> str:
    names = {route.model_class_name, *route.model_mro_names}
    return "class_union" if names & _CLASS_UNION_MODEL_CLASSES else "instances"


def _collect_candidates(
    budget: _CandidateBudget, timeline: List[ActionRecognitionPrediction], **arguments
) -> None:
    first = len(timeline)
    merge_window_segments(timeline=timeline, merge=False, **arguments)
    budget.add(timeline[first:])


def merge_window_segments(
    timeline: List[ActionRecognitionPrediction],
    frame_numbers: Sequence[int],
    segments: List[Any],
    id_vocabulary: Optional[List[str]],
    stride: float,
    class_filter: Optional[List[str]] = None,
    frame_limit: Optional[int] = None,
    sample_stride: Optional[float] = None,
    merge: bool = True,
) -> None:
    """Union one window's segments into ``timeline``, in place.

    ``frame_numbers`` holds the source frame each sampled index came from, in
    the order the model saw them. ``class_filter`` drops classes the caller
    did not ask for. Classes outside ``id_vocabulary`` report ``-1``, which is
    what an open-vocabulary answer gets. A segment marked ``end_exclusive``
    is a half-open span in continuous sample coordinates, and lands on the
    source frames its samples stand for; any other segment names sampled
    indices, both ends included.

    Args:
        timeline: Ranges found so far, widened or extended in place.
        frame_numbers: Source frame of each sampled index of the window.
        segments: The model's segments, indexed into the window's samples.
        id_vocabulary: The model's own class list, or ``None`` without one.
        stride: Sampling stride in source frames; ranges closer than it merge.
        class_filter: Classes to keep, or ``None`` to keep every class.
        frame_limit: Exclusive source frame the window ends at.
        sample_stride: Source frames one sample stands for, which maps
            half-open spans; ``stride`` when ``None``.
        merge: Union overlapping ranges instead of appending each segment.
    """
    sample_count = len(frame_numbers)
    if sample_count == 0:
        return
    class_ids = (
        {class_name: index for index, class_name in enumerate(id_vocabulary)}
        if id_vocabulary is not None
        else {}
    )
    for segment in segments:
        class_name = segment.class_name
        if class_filter is not None and class_name not in class_filter:
            continue
        if getattr(segment, "end_exclusive", False):
            step = stride if sample_stride is None else sample_stride
            origin = frame_numbers[0]
            sample_limit = (
                sample_count if frame_limit is None else (frame_limit - origin) / step
            )
            start = max(0.0, min(float(segment.start_frame_idx), sample_limit))
            end = max(0.0, min(float(segment.end_frame_idx), sample_limit))
            limit = (
                frame_limit
                if frame_limit is not None
                else math.ceil(frame_numbers[-1] + step)
            )
            start_frame = max(math.floor(origin), math.floor(origin + start * step))
            end_frame = min(limit - 1, math.ceil(origin + end * step) - 1)
            if end <= start or end_frame < start_frame:
                continue
            merge_stride = 1
        else:
            start_index = min(sample_count - 1, max(0, int(segment.start_frame_idx)))
            end_index = min(sample_count - 1, max(0, int(segment.end_frame_idx)))
            if start_index > end_index:
                start_index, end_index = end_index, start_index
            start_frame, end_frame = (
                frame_numbers[start_index],
                frame_numbers[end_index],
            )
            merge_stride = stride
        prediction = ActionRecognitionPrediction(
            start_frame_idx=start_frame,
            end_frame_idx=end_frame,
            class_name=class_name,
            class_id=class_ids.get(class_name, -1),
            confidence=getattr(segment, "confidence", None),
        )
        if merge:
            merge_segment(timeline=timeline, segment=prediction, stride=merge_stride)
        else:
            timeline.append(prediction)
