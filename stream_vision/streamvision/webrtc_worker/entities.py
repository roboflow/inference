import datetime
import time
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, PrivateAttr, field_validator
from streamvision.stream.environment import (
    WEBRTC_MODAL_FUNCTION_TIME_LIMIT,
    WEBRTC_REALTIME_PROCESSING,
)
from streamvision.stream_manager.manager_app.entities import (
    WebRTCOffer,
    WebRTCTURNConfig,
    WorkflowConfiguration,
)


class RTCIceServer(BaseModel):
    # Accepts a single URL or a list; always normalized to a list (per WebRTC spec).
    urls: Union[str, List[str]]
    username: Optional[str] = None
    credential: Optional[str] = None

    @field_validator("urls", mode="after")
    @classmethod
    def _normalize_urls(cls, value: Union[str, List[str]]) -> List[str]:
        return [value] if isinstance(value, str) else value


class WebRTCConfig(BaseModel):
    iceServers: List[RTCIceServer]


class WebRTCWorkerRequest(BaseModel):
    api_key: Optional[str] = None
    workflow_configuration: WorkflowConfiguration
    is_preview: bool = False
    webrtc_offer: WebRTCOffer
    webrtc_config: Optional[WebRTCConfig] = None
    # TODO: to be removed, replaced with webrtc_config
    webrtc_turn_config: Optional[WebRTCTURNConfig] = None
    webrtc_realtime_processing: bool = (
        WEBRTC_REALTIME_PROCESSING  # when set to True, MediaRelay.subscribe will be called with buffered=False
    )
    stream_output: Optional[List[str]] = Field(default=None)
    data_output: Optional[List[str]] = Field(default=None)
    declared_fps: Optional[float] = None
    rtsp_url: Optional[str] = None
    mjpeg_url: Optional[str] = None
    processing_timeout: Optional[int] = WEBRTC_MODAL_FUNCTION_TIME_LIMIT
    processing_session_started: Optional[datetime.datetime] = None
    requested_plan: Optional[str] = "webrtc-gpu-small"
    # TODO: replaced with requested_plan
    requested_gpu: Optional[str] = None
    # must be valid region: https://modal.com/docs/guide/region-selection#region-options
    requested_region: Optional[str] = None

    workspace_id: Optional[str] = None
    session_id: Optional[str] = None

    # Retained by multiprocessing and Modal pickling, never accepted from JSON.
    _workflow_grant_expires_at: Optional[int] = PrivateAttr(default=None)

    def bind_workflow_grant(self, expires_at: Optional[int]) -> bool:
        """Apply an issuer-approved deadline before handing a session to a worker.

        Args:
            expires_at: Verified expiry in Unix seconds from the hosted middleware.

        Returns:
            Whether there is still time to start the authorized stream.
        """
        if not isinstance(expires_at, int) or expires_at <= time.time():
            return False

        timeout = (
            self.processing_timeout if self.processing_timeout is not None else 3600
        )
        if timeout <= 0:
            return False

        # A caller-supplied start time must never extend a delegated session.
        self.processing_session_started = None
        self.processing_timeout = min(timeout, 3600)
        self._workflow_grant_expires_at = expires_at

        return True


class WebRTCVideoMetadata(BaseModel):
    frame_id: int
    received_at: str  # datetime.datetime.isoformat()
    pts: Optional[int] = None
    time_base: Optional[float] = None
    declared_fps: Optional[float] = None
    measured_fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None


class WebRTCOutput(BaseModel):
    """Output sent via WebRTC data channel.

    serialized_output_data contains a dictionary with workflow outputs:
    - If data_output is None or []: no data sent (only metadata)
    - If data_output is ["*"]: all workflow outputs (excluding images, unless explicitly named)
    - If data_output is ["field1", "field2"]: only those fields (including images if explicitly named)
    """

    serialized_output_data: Optional[Dict[str, Any]] = None
    video_metadata: Optional[WebRTCVideoMetadata] = None
    errors: List[str] = Field(default_factory=list)
    processing_complete: bool = False  # Signals end of video file processing
    termination_reason: Optional[str] = None


class WebRTCWorkerResult(BaseModel):
    answer: Optional[WebRTCOffer] = None
    process_id: Optional[Union[int, str]] = None
    exception_type: Optional[str] = None
    error_message: Optional[str] = None
    error_context: Optional[str] = None
    inner_error: Optional[str] = None
    inner_error_type: Optional[str] = None
    blocks_errors: Optional[List[Dict[str, Any]]] = None


class WebRTCSessionHeartbeatRequest(BaseModel):
    """Request body for WebRTC session heartbeat and end endpoints."""

    session_id: str
    # Optional since header-based auth: the key may alternatively arrive in the
    # `Authorization: Bearer <api_key>` header; the routes still 401 when no
    # channel carries a key.
    api_key: Optional[str] = None


class StreamOutputMode(str, Enum):
    AUTO_DETECT = "auto_detect"  # None -> auto-detect first image
    NO_VIDEO = "no_video"  # [] -> no video track
    SPECIFIC_FIELD = "specific"  # ["field"] -> use specific field


class DataOutputMode(str, Enum):
    NONE = "none"  # None or [] -> no data sent
    ALL = "all"  # ["*"] -> send all (skip images)
    SPECIFIC = "specific"  # ["field1", "field2"] -> send only these


# Video File Upload Protocol
# Binary header: [chunk_index:u32][total_chunks:u32][payload]
VIDEO_FILE_HEADER_SIZE = 8


class VideoFileUploadState(str, Enum):
    """State of video file upload."""

    IDLE = "idle"
    UPLOADING = "uploading"
    COMPLETE = "complete"
    PROCESSING = "processing"
    ERROR = "error"
