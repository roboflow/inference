"""Decode a finite video in presentation order and retain one encoder window."""

import math
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from inference_models.errors import ModelInputError

FRAMES = 16
STRIDE = 4
SIDE = 224
MAX_STEPS = 4096
MAX_FRAME_PIXELS = 4096 * 2160


class VideoLimitError(ModelInputError):
    """The clip exceeds the resources supported by this runtime."""


def _resize(rgb, method):
    if isinstance(rgb, torch.Tensor):
        rgb = rgb.permute(1, 2, 0).cpu().numpy()
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ModelInputError("Each frame must be RGB uint8.")
    if rgb.shape[0] * rgb.shape[1] > MAX_FRAME_PIXELS:
        raise VideoLimitError("Frame exceeds the decoded pixel limit.")
    if rgb.shape[:2] == (SIDE, SIDE):
        return rgb
    if method == "pil_bilinear":
        return np.asarray(
            Image.fromarray(rgb).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
        )
    pixels = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]
    resized = F.interpolate(
        pixels, size=(SIDE, SIDE), mode="bilinear", align_corners=False, antialias=False
    )
    return resized[0].permute(1, 2, 0).numpy()


class ClipWindows:
    """Keep timestamps for final source-frame mapping and pixels for one window."""

    def __init__(self, source_fps, *, options, duration_limit=None):
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ModelInputError("Video has no usable source frame rate.")
        self.fps = source_fps
        self.resize, self.clock = options["resize"], options["clock"]
        self.duration_limit = duration_limit
        self.edges = []
        self.frame_count = 0

    def batches(self, frames, *, check_cancelled=lambda: None):
        """Yield small batches of contiguous 16-frame windows from timestamped RGB frames."""
        window = deque(maxlen=FRAMES)
        batch = []
        for index, (pts, rgb) in enumerate(frames):
            check_cancelled()
            if index == 0:
                origin = pts
            time = index / self.fps if self.clock == "frame_index" else pts - origin
            if not math.isfinite(time) or (self.edges and time <= self.edges[-1]):
                raise ModelInputError(
                    "Video must have increasing presentation timestamps."
                )
            if self.duration_limit is not None and time > self.duration_limit:
                raise VideoLimitError("Video exceeds the server duration limit.")
            if index >= FRAMES + MAX_STEPS * STRIDE - 1:
                raise VideoLimitError(
                    f"Video exceeds the limit of {MAX_STEPS} feature steps."
                )
            self.edges.append(time)
            self.frame_count += 1
            window.append(_resize(rgb, self.resize))
            if len(window) == FRAMES and (index + 1 - FRAMES) % STRIDE == 0:
                batch.append(np.stack(window))
                if len(batch) == 2:
                    yield np.stack(batch)
                    batch = []
        if self.edges:
            interval = (
                self.edges[-1] - self.edges[-2] if len(self.edges) > 1 else 1 / self.fps
            )
            end = self.edges[-1] + interval
            if self.duration_limit is not None and end > self.duration_limit:
                raise VideoLimitError("Video exceeds the server duration limit.")
            self.edges.append(end)
        if batch:
            yield np.stack(batch)


@contextmanager
def open_video(path, *, options, duration_limit=None):
    """Open a local video, yielding the window reader and timestamped RGB iterator.

    Args:
        path: Local seekable video file.
        options: Validated resize and clock policy from the package.
        duration_limit: Maximum decoded seconds, or None.

    Yields:
        A ClipWindows instance and its source frames.
    """
    try:
        import av
    except ImportError as error:
        from inference_models.errors import MissingDependencyError

        raise MissingDependencyError(
            "Install inference-models[tridet-video] to decode video files."
        ) from error

    def frames(container, stream):
        try:
            for frame in container.decode(stream):
                if frame.width * frame.height > MAX_FRAME_PIXELS:
                    raise VideoLimitError("Frame exceeds the decoded pixel limit.")
                if frame.pts is None and reader.clock == "presentation":
                    raise ModelInputError("Video is missing presentation timestamps.")
                pts = (
                    float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
                )
                yield pts, frame.to_ndarray(format="rgb24")
        except av.FFmpegError as error:
            raise ModelInputError("Could not decode the video stream.") from error

    with Path(path).open("rb") as handle:
        try:
            opened = av.open(
                handle,
                options={
                    "format_whitelist": "mov,matroska,webm,avi,mpeg,mpegts",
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
            stream.thread_count = 2
            reader = ClipWindows(
                float(stream.average_rate or 0),
                options=options,
                duration_limit=duration_limit,
            )
            yield reader, frames(container, stream)
