"""Read bounded batches of overlapping clips and retain the original video timestamps."""

import math
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from inference_models.errors import (
    MissingDependencyError,
    ModelInputError,
    VideoLimitError,
)
from inference_models.models.base.action_recognition import (
    DENSE_CLIP_RESIZE_METHODS,
    DenseClipSampling,
)

# The largest frame decoded, which is DCI 4K. A frame is stretched to the
# model's side straight away, so this bounds one decoded frame, not a clip.
MAX_SOURCE_FRAMES = 16_399
MAX_FRAME_PIXELS = 4096 * 2160
_CONTAINER_FORMATS = "mov,matroska,webm,avi,mpeg,mpegts"
_DECODER_THREADS = 2

Frame = Union[np.ndarray, torch.Tensor]
TimestampedFrame = Tuple[float, Frame]


def resize_frame(frame: Frame, *, side: int, method: str) -> np.ndarray:
    """Stretch an RGB frame to a square the way training did.

    Args:
        frame: An HWC RGB uint8 array or CHW RGB uint8 tensor.
        side: Side of the square, in pixels.
        method: One of ``DENSE_CLIP_RESIZE_METHODS``.

    Returns:
        An HWC RGB uint8 array with storage independent of the source frame.

    Raises:
        ModelInputError: The frame is not RGB uint8.
        VideoLimitError: The frame exceeds ``MAX_FRAME_PIXELS``.
    """
    if isinstance(frame, torch.Tensor):
        frame = frame.permute(1, 2, 0).cpu().numpy()
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
        raise ModelInputError("Each frame must be RGB uint8.")
    if frame.shape[0] * frame.shape[1] > MAX_FRAME_PIXELS:
        raise VideoLimitError("Frame exceeds the decoded pixel limit.")
    if frame.shape[:2] == (side, side):
        # A decoder can reuse its output buffer while this frame is still in a clip.
        return frame.copy()
    if method == "pil_bilinear":
        return np.asarray(
            Image.fromarray(frame).resize((side, side), Image.Resampling.BILINEAR)
        )
    pixels = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)[None]
    resized = F.interpolate(
        pixels, size=(side, side), mode="bilinear", align_corners=False, antialias=False
    )
    return resized[0].permute(1, 2, 0).numpy()


def _window_limit_error(sampling: DenseClipSampling) -> VideoLimitError:
    return VideoLimitError(
        f"Video produces more than {sampling.max_clips:,} windows at stride "
        f"{sampling.stride_frames} ({sampling.clip_frames} frames per window)."
    )


def sample_count(duration: float, rate: float, sampling: DenseClipSampling) -> int:
    if duration * rate > sampling.max_frames + 1e-9:
        raise _window_limit_error(sampling)
    return max(1, math.ceil(duration * rate - 1e-9))


class DenseClipWindows:
    """Cut timestamped frames into clips, keeping every frame's time.

    Attributes:
        fps: Average frame rate the source declares.
        edges: Time each frame starts at, in seconds from the first frame.
            Once the frames end it holds one more entry, the time the last
            frame ends, so frame ``i`` spans ``edges[i]`` to ``edges[i + 1]``.
        frame_count: Frames read so far.
    """

    def __init__(
        self,
        source_fps: float,
        *,
        sampling: DenseClipSampling,
        duration_limit_seconds: Optional[float] = None,
    ):
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ModelInputError("Video has no usable source frame rate.")
        if sampling.resize not in DENSE_CLIP_RESIZE_METHODS:
            raise ValueError(f"Unsupported dense clip resize: {sampling.resize!r}")
        self.fps = source_fps
        self.sampling = sampling
        self.duration_limit_seconds = duration_limit_seconds
        self.edges: List[float] = []
        self.frame_count = 0

    def batches(
        self,
        frames: Iterable[TimestampedFrame],
        *,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> Iterator[np.ndarray]:
        """Yield batches of clips as the frames arrive.

        Args:
            frames: Pairs of a presentation time in seconds and an RGB frame,
                in presentation order.
            check_cancelled: Raises when request work must stop. Called once
                per frame.

        Yields:
            Arrays of at most ``clips_per_batch`` clips, shaped
            ``(clips, clip_frames, frame_side, frame_side, 3)``.

        Raises:
            ModelInputError: Frame times do not increase.
            VideoLimitError: The video exceeds the duration or clip limit.
        """
        sampling = self.sampling
        window = deque(maxlen=sampling.clip_frames)
        batch = []
        for index, pixel in enumerate(self._sampled_pixels(frames, check_cancelled)):
            window.append(pixel)
            clip_start = index + 1 - sampling.clip_frames
            if clip_start >= 0 and clip_start % sampling.stride_frames == 0:
                batch.append(np.stack(window))
                if len(batch) == sampling.clips_per_batch:
                    yield np.stack(batch)
                    batch = []
        if batch:
            yield np.stack(batch)

    def _sampled_pixels(self, frames, check_cancelled):
        sampling = self.sampling
        origin = 0.0
        sampled = 0
        rate = self.sampling.sample_fps
        for index, (pts, frame) in enumerate(frames):
            if check_cancelled is not None:
                check_cancelled()
            if index == 0:
                origin = pts
            time = pts - origin
            if not math.isfinite(time) or (self.edges and time <= self.edges[-1]):
                raise ModelInputError(
                    "Video must have increasing presentation timestamps."
                )
            self._ensure_within_duration(time)
            if index >= MAX_SOURCE_FRAMES:
                raise VideoLimitError(
                    f"Video exceeds the limit of {MAX_SOURCE_FRAMES:,} source frames."
                )
            self.edges.append(time)
            self.frame_count += 1
            if rate is None:
                end = index + 1
            else:
                if time * rate >= sampling.max_frames:
                    raise _window_limit_error(sampling)
                end = math.floor(time * rate + 1e-9) + 1
            if end > sampling.max_frames:
                raise _window_limit_error(sampling)
            pixel = None
            if sampled < end:
                pixel = resize_frame(
                    frame, side=sampling.frame_side, method=sampling.resize
                )
                for _ in range(sampled, end):
                    yield pixel
                sampled = end
        if self.edges:
            # The last frame is shown for as long as the one before it was.
            interval = (
                self.edges[-1] - self.edges[-2] if len(self.edges) > 1 else 1 / self.fps
            )
            end = self.edges[-1] + interval
            self._ensure_within_duration(end)
            self.edges.append(end)
            if rate is not None:
                count = sample_count(end, rate, sampling)
                if count > sampled:
                    if pixel is None:
                        pixel = resize_frame(
                            frame, side=sampling.frame_side, method=sampling.resize
                        )
                    for _ in range(sampled, count):
                        yield pixel

    def _ensure_within_duration(self, time: float) -> None:
        if (
            self.duration_limit_seconds is not None
            and time > self.duration_limit_seconds
        ):
            raise VideoLimitError("Video exceeds the server duration limit.")


def _display_rgb(frame) -> np.ndarray:
    angle = frame.rotation
    if angle % 90 == 0:
        pixels = frame.to_ndarray(format="rgb24")
        return np.rot90(pixels, angle // 90) if angle else pixels

    # A non-right-angle rotation expands the canvas. Bound that allocation before rotating.
    radians = math.radians(angle)
    cosine, sine = abs(math.cos(radians)), abs(math.sin(radians))
    w, h = frame.width, frame.height
    dx, dy = (w * cosine + h * sine) / 2, (w * sine + h * cosine) / 2
    width = math.ceil(w / 2 + dx) - math.floor(w / 2 - dx)
    height = math.ceil(h / 2 + dy) - math.floor(h / 2 - dy)
    if width * height > MAX_FRAME_PIXELS:
        raise VideoLimitError("Rotated frame exceeds the decoded pixel limit.")
    return np.array(frame.to_image().rotate(angle, expand=True))


@contextmanager
def open_dense_clip_video(
    path: str,
    *,
    sampling: DenseClipSampling,
    duration_limit_seconds: Optional[float] = None,
) -> Iterator[Tuple[DenseClipWindows, Iterator[TimestampedFrame]]]:
    """Open a local video for one sequential pass over all of its frames.

    PyAV decodes here because the detector needs each frame's presentation
    timestamp, which the OpenCV readers used for sampled windows do not
    carry. The container is read through a file handle with every protocol
    but ``pipe`` disabled, so a file cannot direct the demuxer to another
    source.

    Args:
        path: Local video file.
        sampling: The model's dense clip contract.
        duration_limit_seconds: Longest video to decode, or None for no limit.

    Yields:
        The clip cutter and the video's timestamped RGB frames.

    Raises:
        MissingDependencyError: PyAV is not installed.
        ModelInputError: The file is not a decodable video.
    """
    try:
        import av
    except ImportError as error:
        raise MissingDependencyError(
            message=(
                "Reading a video file needs PyAV. Install it with "
                "`pip install 'inference-models[video-decoding]'`."
            ),
            help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
        ) from error

    def decode(container, stream) -> Iterator[TimestampedFrame]:
        try:
            for frame in container.decode(stream):
                if frame.width * frame.height > MAX_FRAME_PIXELS:
                    raise VideoLimitError("Frame exceeds the decoded pixel limit.")
                if frame.pts is None or frame.time_base is None:
                    raise ModelInputError("Video is missing presentation timestamps.")
                pts = float(frame.pts * frame.time_base)
                yield pts, _display_rgb(frame)
        except av.FFmpegError as error:
            raise ModelInputError("Could not decode the video stream.") from error

    with Path(path).open("rb") as handle:
        try:
            opened = av.open(
                handle,
                options={
                    "format_whitelist": _CONTAINER_FORMATS,
                    "protocol_whitelist": "pipe",
                    "max_pixels": str(MAX_FRAME_PIXELS),
                },
            )
        except av.FFmpegError as error:
            raise ModelInputError("Could not open the video container.") from error
        with opened as container:
            if not container.streams.video:
                raise ModelInputError("File has no video stream.")
            stream = container.streams.video[0]
            stream.thread_count = _DECODER_THREADS
            windows = DenseClipWindows(
                float(stream.average_rate or 0),
                sampling=sampling,
                duration_limit_seconds=duration_limit_seconds,
            )
            yield windows, decode(container, stream)
