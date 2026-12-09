import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch

from inference_models.entities import Confidence
from inference_models.errors import ModelImplementationNotFoundError


@dataclass(frozen=True)
class ActionRecognitionPrediction:
    """One classified frame segment; ranges may overlap."""

    start_frame_idx: Union[int, float]
    end_frame_idx: Union[int, float]
    class_name: str
    confidence: Optional[float] = None
    end_exclusive: bool = False


@dataclass(frozen=True)
class VideoFilePredictions:
    """What a model that reads a whole file found in it.

    The model decodes the file itself, so it also reports what it decoded:
    callers have no probe of their own to compare against.

    Attributes:
        predictions: Spans in source-frame indices, inclusive at both ends.
        source_fps: Average frame rate the container declares.
        frame_count: Frames actually decoded.
        windows_classified: Passes that produced predictions, which is zero
            for a file too short to hold one clip.
    """

    predictions: List[ActionRecognitionPrediction]
    source_fps: float
    frame_count: int
    windows_classified: int


SLIDING_WINDOW_MODE = "sliding_window"
WHOLE_VIDEO_MODE = "whole_video"
_MICROSECONDS = 1_000_000
WINDOW_DURATION_ROUNDING_SECONDS = 0.5 / _MICROSECONDS
# The frames one sample holds when a model recorded no budget of its own.
#
# Nothing bounds an untrained sample otherwise, so a long clip is read whole
# and every sampled frame is held at once, which grows without limit. This is
# the cut, and the value is empirical rather than principled: 75 and 76 frames
# are the only sizes at which finer-grained answers have been observed, on two
# clips that have distinct actions to find. Neighbouring sizes on the same
# clips returned coarse answers, and no mechanism explains why. Treat it as
# the best available guess, not a threshold.
UNTRAINED_MAX_FRAMES = 76
# The longest frame side an untrained model reads, which is 1080p for a
# landscape clip: a 3840x2160 frame lands at 1920x1080 and a portrait
# 1080x1920 frame is untouched. Nothing else shrinks a large frame on that
# path. The checkpoint's own video processor bounds a frame by pixel count at
# 6144x4096, so a 4K frame reaches the model whole, and its visual tokens grow
# with the pixels: four times the tokens of 1080p, over every sampled frame.
# NVIDIA's demo clips are 720p and 1080p and are unchanged by this.
UNTRAINED_MAX_FRAME_SIDE = 1920

DENSE_CLIP_RESIZE_METHODS = ("tensor_bilinear_noaa", "pil_bilinear")
PRESENTATION_CLOCK = "presentation"
FRAME_INDEX_CLOCK = "frame_index"


@dataclass(frozen=True)
class DenseClipSampling:
    """Overlapping clips cut from every decoded frame of a finite video.

    A temporal detector does not sample a clip at a rate. It reads the file's
    own frame grid: each clip holds ``clip_frames`` consecutive source frames
    and clips start ``stride_frames`` apart, so the reader has to decode every
    frame and cannot seek. A trailing run too short for a clip is not encoded.

    ``frame_side`` is the square side each frame is stretched to and
    ``resize`` names the interpolation training used, one of
    ``DENSE_CLIP_RESIZE_METHODS``. ``clock`` says where a frame's time comes
    from: ``presentation`` reads the decoded timestamp, ``frame_index``
    divides the frame's index by the declared rate.

    ``max_clips`` bounds the clips one video may produce and
    ``clips_per_batch`` the clips one encoder call accepts. Both are the
    model's limits, so a caller that decodes on the model's behalf honours
    them without knowing the model.
    """

    clip_frames: int
    stride_frames: int
    frame_side: int
    resize: str
    clock: str
    max_clips: int
    clips_per_batch: int = 1

    @property
    def max_frames(self) -> int:
        """The most source frames a video may hold."""
        return self.clip_frames + self.max_clips * self.stride_frames - 1


@dataclass(frozen=True)
class VideoSampling:
    """The temporal contract a model is trained (or validated) for.

    Consumers window and sample video to match: window length in seconds,
    frames sampled per second, the fewest frames worth classifying, and
    the longest frame side the model was trained on.

    ``mode`` says how training cut a video. Under ``sliding_window`` a video
    becomes tiled windows of ``window_seconds``. Under ``whole_video`` it
    becomes one sample.

    Sampling assumes the source has a constant frame rate. Frame positions
    come from one nominal rate for the whole clip, where training reads each
    frame's own decoded timestamp. A variable-frame-rate source therefore
    samples at different instants than training did, by however far its local
    rate departs from the nominal one. Nothing detects or rejects such a
    source today, here or elsewhere in the video stack.

    ``max_frame_side`` and ``max_frames`` are trained values, so both stay
    ``None`` for a model that never trained on them, and the frames then reach
    the model at their own size and rate. Reading a model below what it
    expects costs the detail the answer is made of.

    ``requires_regular_sampling`` rejects incomplete streaming windows when
    the model requires a regular sample clock. Otherwise, streams retain
    available frames and map discrete spans through their actual source indices.
    ``max_sample_lateness_seconds`` allows a later source frame after the
    requested source index for a regular streaming sample. The block caps
    this allowance at half a sample interval and retains the intended time
    separately from the selected source index.

    ``max_frames`` is the budget one sample holds, which only a trained model
    has. A fine-tune records it, and a clip longer than the budget is sampled
    below ``sample_fps`` so the frames still span it. It stays ``None`` for a
    model that never trained on a budget, and then the clip is sampled at
    ``sample_fps`` however long it runs. The processor pools frames to its own
    token budget, so an unbounded count costs decode time and host memory
    rather than accelerator memory.

    ``dense_clips`` is set by a model that reads a finite file on its native
    frame grid rather than sampling it. The window fields above then describe
    nothing, ``plan_windows`` refuses the contract, and the video goes through
    ``ActionRecognitionModel.infer_video`` or the dense clip reader instead.
    """

    window_seconds: float = 16.0
    sample_fps: float = 4.0
    min_frames: int = 4
    max_frame_side: Optional[int] = None
    mode: str = SLIDING_WINDOW_MODE
    max_frames: Optional[int] = None
    overlap_frames: int = 0
    end_aligned: bool = False
    fixed_sample_fps: bool = False
    requires_regular_sampling: bool = False
    max_sample_lateness_seconds: float = 0.0
    dense_clips: Optional[DenseClipSampling] = None

    def __post_init__(self) -> None:
        # The contract crosses process boundaries as a plain dict.
        if isinstance(self.dense_clips, dict):
            object.__setattr__(
                self, "dense_clips", DenseClipSampling(**self.dense_clips)
            )


FrameStorageTransform = Callable[
    [Union[np.ndarray, torch.Tensor]], Union[np.ndarray, torch.Tensor]
]


@dataclass(frozen=True)
class ActionRecognitionContract:
    """What a caller must know about a model before its first call.

    A client that windows video itself and sends each window elsewhere (for
    example a Workflows step under REMOTE execution) needs this before any
    server answers. Read it with ``get_action_recognition_contract`` or a
    model class's ``contract_from_package``; neither loads weights.

    Attributes:
        class_names: The model's class list, or None for open vocabulary.
        video_sampling: How video must be windowed and sampled for the model.
        supports_confidence: The model scores spans and takes a threshold.
        supports_observed_duration: The model clips spans to the observed
            window duration.
        end_exclusive_spans: The model emits half-open spans in continuous
            sample coordinates, so ``end_frame_idx`` is exclusive.
        frame_storage_transform: The model's preparation of a frame before it
            is retained, or None to keep frames as they are.
    """

    class_names: Optional[List[str]]
    video_sampling: VideoSampling
    supports_confidence: bool = False
    supports_observed_duration: bool = False
    end_exclusive_spans: bool = False
    frame_storage_transform: Optional[FrameStorageTransform] = None


class ActionRecognitionModel(ABC):

    span_semantics = "instances"
    confidence_threshold = None
    supports_confidence: bool = False
    supports_observed_duration: bool = False
    end_exclusive_spans: bool = False
    # Package files that contract_from_package reads; nothing else is fetched.
    contract_files: Tuple[str, ...] = ()

    @classmethod
    def contract_from_package(cls, package_dir: str) -> ActionRecognitionContract:
        """Read the model's contract from a package directory, without weights.

        ``from_pretrained`` reads the same files with the same code, so the
        contract matches what a loaded model reports.

        Args:
            package_dir (str): Directory holding at least ``contract_files``.

        Returns:
            ActionRecognitionContract: The model's contract.

        Raises:
            ModelImplementationNotFoundError: The model class cannot read its
                contract without loading.
            CorruptedModelPackageError: The package files are invalid.
        """
        raise ModelImplementationNotFoundError(
            message=(
                f"{cls.__name__} cannot describe its action recognition "
                f"contract without loading its weights."
            ),
            help_url="https://inference-models.roboflow.com/errors/model-loading/#modelimplementationnotfounderror",
        )

    def estimate_candidate_count(
        self, sampled_frames: int, *, class_names: Optional[List[str]] = None
    ) -> Optional[int]:
        """Estimate the maximum unfiltered output count when the model knows it.

        Args:
            sampled_frames (int): Total sampled frames across all windows.
            class_names (Optional[List[str]]): Requested class filter.

        Returns:
            Optional[int]: Upper bound, or None when the model cannot provide one.
        """
        return None

    @property
    def frame_storage_transform(self) -> Optional[FrameStorageTransform]:
        """Get the optional model-owned transform used before retaining frames.

        Returns:
            A transform that prepares RGB uint8 frames for storage, or None
            to retain the existing max-frame-side policy. The transform must
            preserve inference pixels when called again on a prepared frame.
        """
        return None

    @property
    def video_sampling(self) -> VideoSampling:
        return VideoSampling()

    def infer_video(
        self,
        path: str,
        class_names: Optional[List[str]] = None,
        confidence: Optional[Confidence] = None,
        duration_limit_seconds: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
        **kwargs,
    ) -> VideoFilePredictions:
        """Decode a local video file and return the actions found in all of it.

        Only a model whose ``video_sampling`` declares ``dense_clips`` serves
        this call. Every other model takes sampled windows through ``infer``.

        Args:
            path (str): Local video file.
            class_names (Optional[List[str]]): Requested class filter.
            confidence (Optional[Confidence]): Threshold, "best", or "default".
            duration_limit_seconds (Optional[float]): Longest video to decode,
                or None for no limit.
            check_cancelled (Optional[Callable]): Raises when request work must stop.
            **kwargs: Additional model-specific inference options.

        Returns:
            VideoFilePredictions: Spans in source-frame indices, with the
            frame rate and frame count the model decoded.

        Raises:
            ModelImplementationNotFoundError: The model reads sampled windows.
            VideoLimitError: The video exceeds a model or caller limit.
        """
        raise ModelImplementationNotFoundError(
            message=(
                f"{type(self).__name__} classifies sampled windows and cannot "
                f"read a whole video file."
            ),
            help_url="https://inference-models.roboflow.com/errors/model-loading/#modelimplementationnotfounderror",
        )

    @classmethod
    @abstractmethod
    def from_pretrained(
        cls, model_name_or_path: str, **kwargs
    ) -> "ActionRecognitionModel":
        pass

    @property
    @abstractmethod
    def class_names(self) -> Optional[List[str]]:
        """Fixed-vocabulary models return their class list.

        Open-vocabulary models return None and take ``class_names`` per call.
        """
        pass

    @abstractmethod
    def infer(
        self,
        frames: List[Union[np.ndarray, torch.Tensor]],
        class_names: Optional[List[str]] = None,
        fps: Optional[float] = None,
        confidence: Optional[Confidence] = None,
        duration_seconds: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
        **kwargs,
    ) -> List[ActionRecognitionPrediction]:
        """Classify RGB frames and return segments in their index space.

        Frames are numpy HWC arrays or torch CHW tensors. ``class_names``
        restricts a model's own vocabulary to a subset, and supplies the
        vocabulary for an open-vocabulary model.

        Args:
            frames (list): Sampled RGB images in temporal order.
            class_names (Optional[List[str]]): Requested class vocabulary or filter.
            fps (Optional[float]): Sampling rate represented by the images.
            confidence (Optional[Confidence]): Threshold, "best", or "default".
                Models with supports_confidence=False ignore this option.
            duration_seconds (Optional[float]): Observed window duration before
                padding. Only models with supports_observed_duration=True use it.
            check_cancelled (Optional[Callable]): Raises when request work must stop.
                Models call it at safe boundaries, never inside an active GPU operation.
            **kwargs: Additional model-specific inference options.

        Returns:
            List[ActionRecognitionPrediction]: Spans in sampled-frame coordinates.
        """
        pass

    def __call__(
        self,
        frames: List[Union[np.ndarray, torch.Tensor]],
        class_names: Optional[List[str]] = None,
        fps: Optional[float] = None,
        confidence: Optional[Confidence] = None,
        duration_seconds: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
        **kwargs,
    ) -> List[ActionRecognitionPrediction]:
        return self.infer(
            frames=frames,
            class_names=class_names,
            fps=fps,
            confidence=confidence,
            duration_seconds=duration_seconds,
            check_cancelled=check_cancelled,
            **kwargs,
        )


@dataclass(frozen=True)
class WindowSpec:
    """The source frames one classification reads, in order.

    ``sample_fps`` is the rate those frames stand for, which is what turns a
    frame index back into a timestamp. Under ``whole_video`` the step
    stretches, so this drops below the model's nominal rate.
    """

    frame_indices: Tuple[int, ...]
    sample_fps: float
    duration_seconds: Optional[float] = None


def plan_windows(
    frame_count: int,
    source_fps: float,
    sampling: VideoSampling,
) -> List[WindowSpec]:
    """Cut a clip into the windows a model trained for ``sampling`` expects.

    Windows are measured in whole microseconds, not in frames, because that is
    what training does. Under ``sliding_window`` the clip tiles from the start,
    and whatever is left over gets a shorter window of its own so no part of a
    clip goes unread. A clip shorter than one window becomes a single sample
    spanning it, which is what training does. Under ``whole_video`` the clip is
    one sample.
    """
    if sampling.dense_clips is not None:
        raise ValueError(
            "This model reads every frame of a finite video, so a clip cannot "
            "be cut into sampled windows for it."
        )

    if frame_count <= 0 or source_fps <= 0 or sampling.sample_fps <= 0:
        return []
    duration_us = int(round(frame_count / source_fps * _MICROSECONDS))
    window_us = _window_span_us(sampling=sampling)
    if window_us is None or duration_us <= window_us:
        return [_plan_interval(0, duration_us, frame_count, source_fps, sampling)]
    if sampling.overlap_frames or sampling.end_aligned:
        stride_us = window_us - round(
            sampling.overlap_frames / sampling.sample_fps * _MICROSECONDS
        )
        if sampling.overlap_frames < 0 or stride_us <= 0:
            raise ValueError(
                "Window overlap must be nonnegative and shorter than the window"
            )
        last_start = duration_us - window_us
        starts = list(range(0, last_start + 1, stride_us))
        if sampling.end_aligned and starts[-1] != last_start:
            starts.append(last_start)
        elif not sampling.end_aligned and starts[-1] + window_us < duration_us:
            starts.append(starts[-1] + stride_us)
        return [
            _plan_interval(
                start,
                min(start + window_us, duration_us),
                frame_count,
                source_fps,
                sampling,
            )
            for start in starts
        ]
    whole_windows = duration_us // window_us
    windows = [
        _plan_interval(
            index * window_us,
            (index + 1) * window_us,
            frame_count,
            source_fps,
            sampling,
        )
        for index in range(whole_windows)
    ]
    # Training drops the trailing remainder when it validates, because a
    # partial window there would score against labels it only half covers.
    # A caller sending a clip wants all of it read, so the remainder gets a
    # window of its own, sampled the way a short clip is.
    remainder_us = duration_us - whole_windows * window_us
    if remainder_us > 0:
        remainder = _plan_interval(
            whole_windows * window_us,
            duration_us,
            frame_count,
            source_fps,
            sampling,
        )
        # The tiling leaves whatever it leaves, so the remainder can be a
        # sliver. _plan_interval lifts any span to min_frames by repeating
        # the frames it finds, which is right for a source slower than the
        # recorded rate and wrong for a one-frame tail: that becomes a window
        # of one frame repeated, with no motion to classify, and the model
        # answers it with a segment pinned to the end of the clip.
        #
        # Two distinct frames is the floor, because an action is a change and
        # one frame cannot show one. Counting min_frames instead would drop
        # honest tails: a tail whose last samples step past the clip end
        # clamps them onto the final frame, so it holds fewer distinct frames
        # than samples while still covering real time.
        #
        # A clip shorter than one window has no whole windows to fall back
        # on, and it keeps its only window however short it is.
        if not windows or len(set(remainder.frame_indices)) > 1:
            windows.append(remainder)
    return windows


def effective_max_frame_side(sampling: VideoSampling) -> Optional[int]:
    """The longest side frames are read at, or ``None`` to read them whole.

    A declared side is training's and wins. A model that recorded no frame
    budget recorded nothing about size either, and is read at
    ``UNTRAINED_MAX_FRAME_SIDE``. A trained model that declared no side keeps
    its frames whole: absent means absent for a contract training wrote.
    """
    if sampling.max_frame_side is not None:
        return sampling.max_frame_side
    if sampling.max_frames is None:
        return UNTRAINED_MAX_FRAME_SIDE
    return None


def _window_span_us(sampling: VideoSampling) -> Optional[int]:
    """How much of a clip one sample covers, or ``None`` for all of it.

    A model that recorded a frame budget bounds its own sample, so under
    ``whole_video`` it reads the clip in one go however long that clip runs.
    A model that recorded nothing has no such bound, and reading a long clip
    whole holds every sampled frame at once, so it is cut at
    ``UNTRAINED_MAX_FRAMES``.
    """
    if sampling.mode == WHOLE_VIDEO_MODE:
        if sampling.max_frames is not None:
            return None
        return int(round(UNTRAINED_MAX_FRAMES / sampling.sample_fps * _MICROSECONDS))
    window_us = int(round(sampling.window_seconds * _MICROSECONDS))
    if window_us <= 0:
        # Treating this as one whole-clip sample would guess at a window the
        # model never declared, which is the reading its answer depends on.
        raise ValueError(
            f"Sliding-window sampling needs a positive window, got "
            f"window_seconds={sampling.window_seconds!r}."
        )
    return window_us


def _plan_interval(
    start_us: int,
    end_us: int,
    frame_count: int,
    source_fps: float,
    sampling: VideoSampling,
) -> WindowSpec:
    """The frames one sample reads, and the rate they stand for.

    Two grids exist, and a model reads the one it was trained on.

    A model that recorded ``max_frames`` was trained by the platform. That
    picks the count from the recorded rate alone, divides the interval into
    whole-microsecond timestamps, and takes the first frame at or after each
    one. A source too slow to supply that many distinct frames yields repeats,
    which is what training fed. The rate is ``count / duration``, which is
    what the trainer stamped the frames with.

    A model that recorded nothing has only its pretraining to match, and that
    used a plain rate. Its frames sit ``1 / sample_fps`` apart, capped at what
    the source can actually supply, and the rate is nominal. Reporting
    anything else moves every frame timestamp off the values the model saw,
    and the answer degrades to a summary.
    """
    span_us = end_us - start_us
    duration_seconds = span_us / _MICROSECONDS
    last_frame = frame_count - 1
    floor = max(1, sampling.min_frames)
    if sampling.max_frames is not None:
        count = max(
            floor,
            min(
                sampling.max_frames, int(round(duration_seconds * sampling.sample_fps))
            ),
        )
        step_us = (
            _MICROSECONDS / sampling.sample_fps
            if sampling.fixed_sample_fps
            else span_us / count
        )
        indices = tuple(
            min(last_frame, _frame_at_or_after(start_us + index * step_us, source_fps))
            for index in range(count)
        )
        return WindowSpec(
            frame_indices=indices,
            sample_fps=(
                sampling.sample_fps
                if sampling.fixed_sample_fps
                else count / duration_seconds
            ),
            duration_seconds=duration_seconds if sampling.fixed_sample_fps else None,
        )
    effective_fps = min(sampling.sample_fps, source_fps)
    count = max(floor, int(round(duration_seconds * effective_fps)))
    step_us = _MICROSECONDS / effective_fps
    indices = tuple(
        min(
            last_frame,
            int(int(start_us + index * step_us) * source_fps / _MICROSECONDS),
        )
        for index in range(count)
    )
    return WindowSpec(frame_indices=indices, sample_fps=effective_fps)


def _frame_at_or_after(timestamp_us: float, source_fps: float) -> int:
    """The first frame no earlier than a timestamp, which is how training reads.

    The timestamp truncates to whole microseconds first, and the frame comes
    from one multiplication rather than a chain. Both keep binary floating
    point from drifting a frame off the trainer's grid.

    This assumes a constant frame rate. Training picks the frame by its
    decoded timestamp, while ``source_fps`` here is one nominal rate for the
    whole clip, so the two agree only while frames really are evenly spaced.
    On a variable-frame-rate source they diverge by however far the local rate
    departs from the nominal one, and the frames the model reads shift with
    it. See the note on :class:`VideoSampling`.
    """
    return math.ceil(int(timestamp_us) * source_fps / _MICROSECONDS)


def merge_segment(timeline: list, segment, stride: float) -> None:
    """Union ``segment`` into ``timeline`` in place, keeping ranges monotone.

    Two ranges of one class merge when no sampled frame lies in the gap
    between them, so ``stride`` is the sampling stride rounded up. Ranges only
    ever grow; nothing here extends or retracts a range on its own. Entries
    need ``start_frame_idx``, ``end_frame_idx`` and ``class_name``.
    """
    matching = [
        existing
        for existing in timeline
        if existing.class_name == segment.class_name
        and existing.start_frame_idx <= segment.end_frame_idx + stride
        and segment.start_frame_idx <= existing.end_frame_idx + stride
    ]
    if not matching:
        timeline.append(segment)
        return
    start_frame_idx = min(
        segment.start_frame_idx, *(entry.start_frame_idx for entry in matching)
    )
    end_frame_idx = max(
        segment.end_frame_idx, *(entry.end_frame_idx for entry in matching)
    )
    timeline[:] = [entry for entry in timeline if entry not in matching]
    # Replaced rather than mutated: the result type this module declares is
    # frozen, so widening a range in place raises on its own predictions.
    timeline.append(
        _widened(
            segment=segment,
            start_frame_idx=start_frame_idx,
            end_frame_idx=end_frame_idx,
            confidence=max(
                (
                    value
                    for entry in [segment, *matching]
                    if (value := getattr(entry, "confidence", None)) is not None
                ),
                default=None,
            ),
        )
    )


def _widened(segment, start_frame_idx: int, end_frame_idx: int, confidence=None):
    """A copy of ``segment`` covering the wider range.

    Timeline entries are frozen dataclasses on the model side and pydantic
    models on the response side, so the copy uses whichever protocol the entry
    offers rather than assuming one.
    """
    updates = {"start_frame_idx": start_frame_idx, "end_frame_idx": end_frame_idx}
    if confidence is not None:
        updates["confidence"] = confidence
    model_copy = getattr(segment, "model_copy", None)
    if callable(model_copy):
        return model_copy(update=updates)
    return replace(segment, **updates)
