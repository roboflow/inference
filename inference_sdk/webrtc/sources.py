"""Stream source abstractions for WebRTC SDK.

This module defines the StreamSource interface and concrete implementations
for different video streaming sources (webcam, RTSP, video files, manual frames).
"""

import asyncio
import hashlib
import os
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
from aiortc import RTCPeerConnection, VideoStreamTrack
from aiortc.contrib.media import MediaPlayer
from aiortc.mediastreams import VIDEO_CLOCK_RATE, VIDEO_PTIME, VIDEO_TIME_BASE
from av import VideoFrame

from inference_sdk.http.errors import InvalidParameterError
from inference_sdk.http.utils.url_utils import fetch_url_to_file
from inference_sdk.webrtc.datachannel import VideoFileUploader

if TYPE_CHECKING:
    from aiortc import RTCDataChannel

    from inference_sdk.webrtc.config import StreamConfig

# Type alias for upload progress callback
UploadProgressCallback = Callable[[int, int], None]  # (uploaded_chunks, total_chunks)

# Cache directory for videos downloaded from http(s) URLs
VIDEO_DOWNLOAD_CACHE_DIR = os.getenv(
    "INFERENCE_SDK_VIDEO_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "inference-sdk", "videos"),
)
VIDEO_DOWNLOAD_TIMEOUT_SECONDS = int(
    os.getenv("INFERENCE_SDK_VIDEO_DOWNLOAD_TIMEOUT", "300")
)


def _download_video(url: str, use_cache: bool) -> str:
    """Download a video from an http(s) URL to a local file.

    The download goes through fetch_url_to_file, which applies the SDK's
    URL-input policy and SSRF protections. With use_cache=True the file lands
    in VIDEO_DOWNLOAD_CACHE_DIR keyed by a hash of the URL and is reused on
    subsequent calls. With use_cache=False it lands in a fresh temporary file
    which the caller is expected to delete.

    Returns:
        Path to the local video file.
    """
    ext = os.path.splitext(urlparse(url).path)[1] or ".mp4"
    if use_cache:
        os.makedirs(VIDEO_DOWNLOAD_CACHE_DIR, exist_ok=True)
        cache_key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]
        target_path = os.path.join(VIDEO_DOWNLOAD_CACHE_DIR, f"{cache_key}{ext}")
        if os.path.isfile(target_path) and os.path.getsize(target_path) > 0:
            return target_path
    else:
        fd, target_path = tempfile.mkstemp(suffix=ext, prefix="inference-sdk-video-")
        os.close(fd)

    # Download to a unique sibling temp file (same filesystem, so os.replace
    # stays atomic), then move into place. Uniqueness matters: concurrent
    # downloads of the same URL must not interleave writes into one staging
    # file, and a partially-downloaded file must never look like a cached video.
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(target_path), suffix=".part")
    os.close(fd)
    try:
        fetch_url_to_file(
            url=url,
            destination_path=tmp_path,
            request_timeout=VIDEO_DOWNLOAD_TIMEOUT_SECONDS,
        )
        os.replace(tmp_path, target_path)
    except Exception:
        for stale in (tmp_path,) if use_cache else (tmp_path, target_path):
            try:
                os.remove(stale)
            except OSError:
                pass
        raise
    return target_path


class StreamSource(ABC):
    """Base interface for all stream sources.

    A StreamSource is responsible for:
    1. Configuring the RTCPeerConnection (adding tracks or transceivers)
    2. Providing initialization parameters for the server
    3. Cleaning up resources when done
    """

    @abstractmethod
    async def configure_peer_connection(self, pc: RTCPeerConnection) -> None:
        """Configure the peer connection for this source type.

        This is where the source decides:
        - Whether to add a local track (webcam, video file, manual)
        - Whether to add a receive-only transceiver (RTSP)
        - Any other peer connection configuration

        Args:
            pc: The RTCPeerConnection to configure
        """
        pass

    @abstractmethod
    def get_initialization_params(self, config: "StreamConfig") -> Dict[str, Any]:
        """Get parameters to send to server in /initialise_webrtc_worker payload.

        Args:
            config: Stream configuration with stream_output, data_output, etc.

        Returns:
            Dictionary of parameters specific to this source type.
            Examples:
            - RTSP: {"rtsp_url": "rtsp://..."}
            - Video file: {"stream_output": [], "data_output": [...]}
            - Webcam/Manual: {} (empty, no server-side source)
        """
        pass

    async def cleanup(self) -> None:
        """Cleanup resources when session ends.

        Default implementation does nothing. Override if cleanup is needed.
        """
        pass


class _OpenCVVideoTrack(VideoStreamTrack):
    """Base class for video tracks that use OpenCV capture.

    This consolidates common logic for webcam tracks.
    """

    def __init__(self, source: Any, error_name: str, *, worker: ThreadPoolExecutor):
        """Initialize OpenCV video track.

        Args:
            source: OpenCV VideoCapture source (int for webcam, str for file)
            error_name: Human-readable name for error messages
            worker: Single worker that serializes capture operations.
        """
        super().__init__()
        self._worker = worker
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open {error_name}: {source}")
        self._error_name = error_name

    async def recv(self) -> VideoFrame:  # type: ignore[override]
        """Read next frame from OpenCV capture."""
        ret, frame = await asyncio.get_running_loop().run_in_executor(
            self._worker, self._cap.read
        )
        if not ret or frame is None:
            raise RuntimeError(f"Failed to read from {self._error_name}")

        return await self._frame_to_video(frame)

    async def _frame_to_video(self, frame: np.ndarray) -> VideoFrame:
        """Convert numpy frame to VideoFrame with timestamp.

        Args:
            frame: BGR numpy array (H, W, 3) uint8

        Returns:
            VideoFrame with proper timestamp
        """
        vf = VideoFrame.from_ndarray(frame, format="bgr24")
        vf.pts, vf.time_base = await self.next_timestamp()
        return vf

    def get_declared_fps(self) -> Optional[float]:
        """Get the declared FPS from the OpenCV capture."""
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        return float(fps) if fps and fps > 0 else None

    def release(self) -> None:
        """Release the OpenCV capture."""
        try:
            self._cap.release()
        except Exception:
            pass


class _WebcamVideoTrack(_OpenCVVideoTrack):
    """aiortc VideoStreamTrack that reads frames from OpenCV webcam."""

    def __init__(
        self,
        device_id: int,
        resolution: Optional[Tuple[int, int]],
        *,
        worker: ThreadPoolExecutor,
    ):
        super().__init__(device_id, "webcam device", worker=worker)

        if resolution:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])


class WebcamSource(StreamSource):
    """Stream source for local webcam/USB camera.

    This source creates a local video track that captures frames from
    a webcam device using OpenCV and sends them to the server.
    """

    def __init__(
        self, device_id: int = 0, resolution: Optional[Tuple[int, int]] = None
    ):
        """Initialize webcam source.

        Args:
            device_id: Camera device index (0 for default camera)
            resolution: Optional (width, height) tuple to set camera resolution
        """
        self.device_id = device_id
        self.resolution = resolution
        self._worker: Optional[ThreadPoolExecutor] = None
        self._track: Optional[_WebcamVideoTrack] = None
        self._declared_fps: Optional[float] = None

    async def configure_peer_connection(self, pc: RTCPeerConnection) -> None:
        """Create webcam video track and add it to the peer connection."""
        # A single worker keeps OpenCV open/read/release ordered even if a
        # cancelled await leaves a camera operation running in the background.
        worker = self._worker = ThreadPoolExecutor(max_workers=1)

        def open_camera():
            self._track = _WebcamVideoTrack(
                self.device_id, self.resolution, worker=worker
            )
            self._declared_fps = self._track.get_declared_fps()

        try:
            await asyncio.get_running_loop().run_in_executor(worker, open_camera)
            pc.addTrack(self._track)
        except BaseException:
            await self.cleanup()
            raise

    def get_initialization_params(self, config: "StreamConfig") -> Dict[str, Any]:
        """Return FPS if available."""
        params: Dict[str, Any] = {}
        if self._declared_fps:
            params["declared_fps"] = self._declared_fps
        return params

    async def cleanup(self) -> None:
        """Release webcam resources."""
        worker, self._worker = self._worker, None
        if worker is None:
            return

        def release():
            if self._track:
                self._track.release()
                self._track = None

        try:
            await asyncio.get_running_loop().run_in_executor(worker, release)
        finally:
            worker.shutdown(wait=False)


class _PacedTrack(VideoStreamTrack):
    """Wraps a source track and paces frame delivery like VideoStreamTrack.

    MediaPlayer's PlayerStreamTrack does NOT pace RTSP frames (RTSP is in
    REAL_TIME_FORMATS so _throttle_playback is False).  This means frames
    are pulled from FFmpeg and forwarded to the RTP sender as fast as
    possible, causing packet bursts that overflow the receiver's jitter
    buffer.

    This wrapper adds the same ~33 ms sleep between frames that the base
    VideoStreamTrack uses, preventing bursts.
    """

    def __init__(self, source):  # noqa: ANN001
        super().__init__()
        self._source = source
        self._start_time: float = 0.0
        self._pts = 0

    async def recv(self) -> VideoFrame:
        from aiortc.mediastreams import MediaStreamError

        if self.readyState != "live":
            raise MediaStreamError

        frame = await self._source.recv()

        # Pace delivery: sleep until the next frame slot (~33 ms apart)
        if self._pts == 0:
            self._start_time = time.time()
        else:
            wait = self._start_time + (self._pts / VIDEO_CLOCK_RATE) - time.time()
            if wait > 0:
                await asyncio.sleep(wait)

        frame.pts = self._pts
        frame.time_base = VIDEO_TIME_BASE
        self._pts += int(VIDEO_PTIME * VIDEO_CLOCK_RATE)
        return frame

    def stop(self) -> None:
        super().stop()
        self._source.stop()


class LocalStreamSource(StreamSource):
    """Stream source for locally captured RTSP/RTMP camera streams.

    Unlike RTSPSource (where the server captures the RTSP stream), this source
    captures the stream locally using aiortc's MediaPlayer (FFmpeg-based) and
    sends frames to the server via WebRTC, similar to WebcamSource.

    Supported protocols:
    - RTSP: rtsp://host/path or rtsps://host/path
    - RTMP: rtmp://host/path or rtmps://host/path

    Use this when:
    - The camera is only accessible from the client machine (e.g., local network)
    - You want to preprocess frames before sending to the server
    - The server cannot access the stream URL directly
    """

    # Supported URL schemes
    SUPPORTED_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "rtmps://")

    def __init__(self, url: str):
        """Initialize local stream source.

        Args:
            url: Stream URL. Supported formats:
                - RTSP: "rtsp://host/stream" or "rtsps://host/stream"
                - RTMP: "rtmp://host/stream" or "rtmps://host/stream"
                Credentials can be included: "rtsp://user:pass@host/stream"
        """
        if not url.startswith(self.SUPPORTED_SCHEMES):
            raise InvalidParameterError(
                f"Invalid stream URL: {url}. "
                f"Must start with one of: {', '.join(self.SUPPORTED_SCHEMES)}"
            )
        self.url = url
        self._player: Optional[MediaPlayer] = None

    async def configure_peer_connection(self, pc: RTCPeerConnection) -> None:
        """Create MediaPlayer for stream and add video track to peer connection."""

        if self.url.startswith(("rtsp://", "rtsps://")):
            self._player = await asyncio.to_thread(
                MediaPlayer,
                self.url,
                format="rtsp",
                options={
                    "rtsp_transport": "tcp",
                    "rtsp_flags": "prefer_tcp",
                    "stimeout": "5000000",  # 5s RTSP socket timeout
                    "timeout": "5000000",  # 5s TCP connection timeout
                },
            )
        else:
            self._player = await asyncio.to_thread(
                MediaPlayer,
                self.url,
                options={
                    "rw_timeout": "5000000",  # 5s socket timeout
                },
            )

        if self._player.video is None:
            raise RuntimeError(f"No video track available from stream: {self.url}")

        # Wrap in a pacing track — MediaPlayer does not pace RTSP frames
        # (RTSP is in REAL_TIME_FORMATS so _throttle_playback is False).
        # Without pacing the RTP sender bursts all packets at once,
        # overflowing the receiver's jitter buffer → truncated VP8 frames.
        self._paced_track = _PacedTrack(self._player.video)
        pc.addTrack(self._paced_track)

    def get_initialization_params(self, config: "StreamConfig") -> Dict[str, Any]:
        """Return empty params - stream is captured locally, not by server."""
        return {}

    async def cleanup(self) -> None:
        """Stop the paced track and MediaPlayer."""
        if hasattr(self, "_paced_track") and self._paced_track:
            self._paced_track.stop()
            self._paced_track = None
        if self._player:
            if self._player.video:
                self._player.video.stop()
            self._player = None


class RTSPSource(StreamSource):
    """Stream source for RTSP camera streams.

    This source doesn't create a local track - instead, the server
    captures the RTSP stream and sends processed video back to the client.
    """

    def __init__(self, url: str):
        """Initialize RTSP source.

        Args:
            url: RTSP URL (e.g., "rtsp://camera.local/stream")
                Credentials can be included: "rtsp://user:pass@host/stream"
        """
        if not url.startswith(("rtsp://", "rtsps://")):
            raise InvalidParameterError(
                f"Invalid RTSP URL: {url}. Must start with rtsp:// or rtsps://"
            )
        self.url = url

    async def configure_peer_connection(self, pc: RTCPeerConnection) -> None:
        """Add receive-only video transceiver (server sends video to us)."""
        # Don't create a local track - we're receiving video from server
        # Add receive-only transceiver
        pc.addTransceiver("video", direction="recvonly")

    def get_initialization_params(self, config: "StreamConfig") -> Dict[str, Any]:
        """Return RTSP URL for server to capture."""
        # Server needs to know the RTSP URL to capture
        return {"rtsp_url": self.url}


class MJPEGSource(StreamSource):
    """Stream source for MJPEG streams."""

    def __init__(self, url: str):
        if not url.startswith(("http://", "https://")):
            raise InvalidParameterError(
                f"Invalid MJPEG URL: {url}. Must start with http:// or https://"
            )
        self.url = url

    async def configure_peer_connection(self, pc: RTCPeerConnection) -> None:
        pc.addTransceiver("video", direction="recvonly")

    def get_initialization_params(self, config: "StreamConfig") -> Dict[str, Any]:
        return {"mjpeg_url": self.url}


class VideoFileSource(StreamSource):
    """Stream source for video files.

    Uploads video file via datachannel to the server, which processes it
    and streams results back. This is more efficient than frame-by-frame
    streaming for pre-recorded video files.

    Supports two output modes:
    - Datachannel mode (default): Frames received as base64 JSON via datachannel.
      Higher bandwidth but includes all workflow output data inline.
    - Video track mode: Frames received via WebRTC video track with hardware-
      accelerated codec (H.264/VP8). Lower bandwidth, workflow data sent separately.
    """

    def __init__(
        self,
        path: str,
        on_upload_progress: Optional[UploadProgressCallback] = None,
        use_datachannel_frames: bool = True,
        realtime_processing: bool = False,
        use_cache: bool = True,
    ):
        """Initialize video file source.

        Args:
            path: Path to video file (any format supported by FFmpeg), or an
                http(s) URL to a video file. URLs are downloaded before upload;
                see use_cache.
            on_upload_progress: Optional callback called during upload with
                (uploaded_chunks, total_chunks). Use to track upload progress.
            use_datachannel_frames: If enabled, frames are received through the
                datachannel. It consumes much more network bandwidth, but it
                provides guaranteed in-order and high quality delivery of the
                frames. If False, frames are received via WebRTC video track
                with hardware-accelerated codec (lower bandwidth).
            realtime_processing: If True, process frames at original video FPS
                (throttled playback for live preview). If False (default),
                process all frames as fast as possible (batch mode).
            use_cache: Only relevant when path is an http(s) URL. If True
                (default), the downloaded video is cached on disk (keyed by
                URL) and reused on subsequent runs. If False, it is downloaded
                to a temporary file and deleted when the session ends.
        """
        self.path = path
        self.use_cache = use_cache
        self._is_url = path.startswith(("http://", "https://"))
        self._temp_download_path: Optional[str] = None
        self.on_upload_progress = on_upload_progress
        self.use_datachannel_frames = use_datachannel_frames
        self.realtime_processing = realtime_processing
        self._upload_channel: Optional["RTCDataChannel"] = None
        self._uploader: Optional[VideoFileUploader] = None
        # Note: _upload_started is created lazily in configure_peer_connection()
        # to avoid Python 3.9 issue where asyncio.Event binds to wrong event loop
        self._upload_started: Optional[asyncio.Event] = None

    async def configure_peer_connection(self, pc: RTCPeerConnection) -> None:
        """Configure peer connection for video file upload.

        Creates video_upload datachannel for file transfer. In video track mode,
        also adds a receive-only transceiver for processed video output.
        """
        # Create event in the async context to bind to correct event loop (Python 3.9 compat)
        self._upload_started = asyncio.Event()

        # Create upload channel - server will create VideoFileUploadHandler
        self._upload_channel = pc.createDataChannel("video_upload")

        # Add receive-only transceiver for video track output mode (when not using datachannel)
        if not self.use_datachannel_frames:
            pc.addTransceiver("video", direction="recvonly")

        # Setup channel open handler to signal upload can start
        @self._upload_channel.on("open")
        def on_open() -> None:
            self._upload_started.set()

    def get_initialization_params(self, config: "StreamConfig") -> Dict[str, Any]:
        """Return params for video file processing mode.

        In datachannel mode (default), merges stream_output into data_output
        so frames are received as base64 via the inference datachannel.
        In video track mode, preserves stream_output for video track rendering.
        """
        params: Dict[str, Any] = {
            "webrtc_realtime_processing": self.realtime_processing,
            "video_file_upload": True,  # Signal to server that video will be uploaded
        }

        if not self.use_datachannel_frames:
            # Video track mode: keep stream_output for video track rendering
            return params

        # Datachannel mode (default): merge stream_output into data_output
        data_output = list(config.data_output or [])
        if config.stream_output:
            for field in config.stream_output:
                if field and field not in data_output:
                    data_output.append(field)

        params["stream_output"] = []  # No video track
        params["data_output"] = data_output  # Receive frames via data channel
        return params

    async def start_upload(self) -> None:
        """Start uploading the video file.

        Called by session after connection is established.
        Uses self.on_upload_progress if provided.
        """
        # Wait for channel to open
        await self._upload_started.wait()

        if not self._upload_channel:
            raise RuntimeError("Upload channel not configured")

        local_path = self.path
        if self._is_url:
            local_path = await asyncio.to_thread(
                _download_video, self.path, self.use_cache
            )
            if not self.use_cache:
                self._temp_download_path = local_path

        self._uploader = VideoFileUploader(local_path, self._upload_channel)
        await self._uploader.upload(on_progress=self.on_upload_progress)
        # self._upload_complete.set()

    async def cleanup(self) -> None:
        """Remove temporary download (URL source with use_cache=False)."""
        if self._temp_download_path:
            try:
                os.remove(self._temp_download_path)
            except OSError:
                pass
            self._temp_download_path = None


# Configuration constants for manual source
MANUAL_SOURCE_QUEUE_MAX_SIZE = 10  # maximum number of queued frames for manual source


class ManualSource(StreamSource):
    """Stream source for manually sent frames.

    This source allows the user to programmatically send frames
    to be processed by the workflow using the send() method.
    """

    def __init__(self):
        """Initialize manual source."""
        self._track: Optional[_ManualTrack] = None

    async def configure_peer_connection(self, pc: RTCPeerConnection) -> None:
        """Create manual track and add it to the peer connection."""
        # Create special track that accepts programmatic frames
        self._track = _ManualTrack()
        pc.addTrack(self._track)

    def get_initialization_params(self, config: "StreamConfig") -> Dict[str, Any]:
        """Return manual mode flag."""
        return {"manual_mode": True}

    def send(self, frame: np.ndarray) -> None:
        """Send a frame to be processed by the workflow.

        Args:
            frame: BGR numpy array (H, W, 3) uint8

        Raises:
            RuntimeError: If session not started
        """
        if not self._track:
            raise RuntimeError("Session not started. Use within 'with' context.")
        self._track.queue_frame(frame)


class _ManualTrack(VideoStreamTrack):
    """aiortc VideoStreamTrack that accepts programmatically queued frames."""

    def __init__(self):
        super().__init__()
        self._queue: asyncio.Queue[Optional[np.ndarray]] = asyncio.Queue(
            maxsize=MANUAL_SOURCE_QUEUE_MAX_SIZE
        )

    async def recv(self) -> VideoFrame:  # type: ignore[override]
        """Wait for next frame to be queued."""
        # Wait for next frame to be queued
        frame = await self._queue.get()
        if frame is None:
            raise Exception("Manual track stopped")

        return await self._frame_to_video(frame)

    async def _frame_to_video(self, frame: np.ndarray) -> VideoFrame:
        """Convert numpy frame to VideoFrame with timestamp.

        Args:
            frame: BGR numpy array (H, W, 3) uint8

        Returns:
            VideoFrame with proper timestamp
        """
        vf = VideoFrame.from_ndarray(frame, format="bgr24")
        vf.pts, vf.time_base = await self.next_timestamp()
        return vf

    def queue_frame(self, frame: np.ndarray) -> None:
        """Queue a frame to be sent (called from main thread).

        If the queue is full, the oldest frame is dropped.
        """
        try:
            self._queue.put_nowait(frame)
        except asyncio.QueueFull:
            # Drop oldest frame
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(frame)
            except Exception:
                pass
