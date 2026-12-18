"""Builds the stream runtime configuration from the server's resolved settings.

Mirrors `inference.core.interfaces.workflows_configuration`: `env.py` does the
parsing (including the tensor-dependent buffer and backpressure defaults,
`env.py:1684` and `:1734`); this module ONLY copies the resolved attributes.
The three stream-manager address settings have no `env.py` counterpart and are
left unset (`None`) here on purpose: parsing `STREAM_MANAGER_PORT` /
`STREAM_MANAGER_SOCKET_TIMEOUT` this early would run on every import of
`inference.core` (including through `inference.core.exceptions`, ahead of
`env.py`'s own bootstrap), and `streamvision.stream.environment`
is imported far too early too - by the camera and pipeline modules, for
settings that have nothing to do with the manager - to parse them either.
They keep the historical timing instead: `manager_app/app.py` resolves them
itself, with the same `os.getenv` expressions it always used, at its own
import - the only place that actually needs them.

`install_streams_configuration()` is called from `inference/core/__init__.py`
after `env.py` has completed and before anything imports the constants facade
(`streamvision.stream.environment`). It also installs
`LEGACY_PIPELINE_HOST_DESCRIPTOR` as the process default of the stream
manager's pipeline host, so `manager_app.app.start()` called without a
descriptor keeps running pipelines with the `inference` host.
"""

import os
from typing import Optional

from streamvision.stream.configuration import (
    ModelConfigDefaults,
    StreamsConfiguration,
    configure_process,
)
from streamvision.stream_manager.manager_app.host import (
    PipelineHostDescriptor,
    install_default_host_descriptor,
)

from inference.core import env

# Referenced by path: importing the host module here would pull in the models stack.
LEGACY_PIPELINE_HOST_DESCRIPTOR = PipelineHostDescriptor(
    factory="inference.core.interfaces.legacy_stream.host:LegacyPipelineHost",
)

_SERVER_CONFIGURATION: Optional[StreamsConfiguration] = None


def build_configuration_from_env() -> StreamsConfiguration:
    return StreamsConfiguration(
        default_buffer_size=env.DEFAULT_BUFFER_SIZE,
        default_adaptive_mode_backpressure=env.DEFAULT_ADAPTIVE_MODE_BACKPRESSURE,
        default_adaptive_mode_reader_pace_tolerance=env.DEFAULT_ADAPTIVE_MODE_READER_PACE_TOLERANCE,
        default_adaptive_mode_stream_pace_tolerance=env.DEFAULT_ADAPTIVE_MODE_STREAM_PACE_TOLERANCE,
        default_maximum_adaptive_frames_dropped_in_row=env.DEFAULT_MAXIMUM_ADAPTIVE_FRAMES_DROPPED_IN_ROW,
        default_minimum_adaptive_mode_samples=env.DEFAULT_MINIMUM_ADAPTIVE_MODE_SAMPLES,
        disable_gstreamer_video_sources=env.DISABLE_GSTREAMER_VIDEO_SOURCES,
        disable_native_stderr_capture=env.DISABLE_NATIVE_STDERR_CAPTURE,
        restart_attempt_delay=env.RESTART_ATTEMPT_DELAY,
        runs_on_jetson=env.RUNS_ON_JETSON,
        video_source_allow_cpu_fallback=env.VIDEO_SOURCE_ALLOW_CPU_FALLBACK,
        enable_frame_drop_on_video_file_rate_limiting=env.ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING,
        enable_tensor_data_representation=env.ENABLE_TENSOR_DATA_REPRESENTATION,
        enable_workflows_profiling=env.ENABLE_WORKFLOWS_PROFILING,
        workflows_profiler_buffer_size=env.WORKFLOWS_PROFILER_BUFFER_SIZE,
        workflows_block_close_deadline_seconds=env.WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS,
        workflows_profiling_directory=env.WORKFLOWS_PROFILING_DIRECTORY,
        predictions_queue_size=env.PREDICTIONS_QUEUE_SIZE,
        predictions_queue_size_explicit=(
            "INFERENCE_PIPELINE_PREDICTIONS_QUEUE_SIZE" in os.environ
        ),
        stream_manager_max_active_pipelines=env.STREAM_MANAGER_MAX_ACTIVE_PIPELINES,
        stream_manager_max_ram_mb=env.STREAM_MANAGER_MAX_RAM_MB,
        stream_manager_ram_usage_queue_size=env.STREAM_MANAGER_RAM_USAGE_QUEUE_SIZE,
        # Left unset: see the module docstring; `manager_app/app.py` resolves them.
        stream_manager_host=None,
        stream_manager_port=None,
        stream_manager_socket_timeout=None,
        allow_unsafe_gstreamer_pipelines=env.ALLOW_UNSAFE_GSTREAMER_PIPELINES,
        debug_aiortc_queues=env.DEBUG_AIORTC_QUEUES,
        debug_webrtc_processing_latency=env.DEBUG_WEBRTC_PROCESSING_LATENCY,
        offline_mode=env.OFFLINE_MODE,
        webrtc_realtime_processing=env.WEBRTC_REALTIME_PROCESSING,
        webrtc_data_channel_ack_window=env.WEBRTC_DATA_CHANNEL_ACK_WINDOW,
        webrtc_data_channel_buffer_draining_delay=env.WEBRTC_DATA_CHANNEL_BUFFER_DRAINING_DELAY,
        webrtc_data_channel_buffer_size_limit=env.WEBRTC_DATA_CHANNEL_BUFFER_SIZE_LIMIT,
        webrtc_gzip_preview_frame_compression=env.WEBRTC_GZIP_PREVIEW_FRAME_COMPRESSION,
        webrtc_mjpeg_allow_non_global_addresses=env.WEBRTC_MJPEG_ALLOW_NON_GLOBAL_ADDRESSES,
        webrtc_modal_function_time_limit=env.WEBRTC_MODAL_FUNCTION_TIME_LIMIT,
        webrtc_modal_public_stun_servers=env.WEBRTC_MODAL_PUBLIC_STUN_SERVERS,
        webrtc_modal_rtsp_placeholder=env.WEBRTC_MODAL_RTSP_PLACEHOLDER,
        webrtc_modal_rtsp_placeholder_url=env.WEBRTC_MODAL_RTSP_PLACEHOLDER_URL,
        webrtc_modal_shutdown_reserve=env.WEBRTC_MODAL_SHUTDOWN_RESERVE,
        webrtc_preview_frame_jpeg_quality=env.WEBRTC_PREVIEW_FRAME_JPEG_QUALITY,
        webrtc_modal_min_cpu_cores=env.WEBRTC_MODAL_MIN_CPU_CORES,
        webrtc_modal_min_ram_mb=env.WEBRTC_MODAL_MIN_RAM_MB,
        webrtc_modal_usage_quota_enabled=env.WEBRTC_MODAL_USAGE_QUOTA_ENABLED,
        webrtc_modal_watchdog_timemout=env.WEBRTC_MODAL_WATCHDOG_TIMEMOUT,
        webrtc_session_heartbeat_interval_seconds=env.WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS,
        webrtc_session_heartbeat_url=env.WEBRTC_SESSION_HEARTBEAT_URL,
        model_config_defaults=ModelConfigDefaults(
            class_agnostic_nms_env=env.CLASS_AGNOSTIC_NMS_ENV,
            confidence_env=env.CONFIDENCE_ENV,
            iou_threshold_env=env.IOU_THRESHOLD_ENV,
            max_candidates_env=env.MAX_CANDIDATES_ENV,
            max_detections_env=env.MAX_DETECTIONS_ENV,
            class_agnostic_nms=env.DEFAULT_CLASS_AGNOSTIC_NMS,
            confidence=env.DEFAULT_CONFIDENCE,
            iou_threshold=env.DEFAULT_IOU_THRESHOLD,
            max_candidates=env.DEFAULT_MAX_CANDIDATES,
            max_detections=env.DEFAULT_MAX_DETECTIONS,
        ),
    )


def server_streams_configuration() -> StreamsConfiguration:
    """The one configuration this process uses. Built once, reused thereafter."""
    global _SERVER_CONFIGURATION
    if _SERVER_CONFIGURATION is None:
        _SERVER_CONFIGURATION = build_configuration_from_env()
    return _SERVER_CONFIGURATION


def install_streams_configuration() -> None:
    """Hand the configuration and pipeline host to the stream runtime.

    Idempotent by value.
    """
    configure_process(server_streams_configuration())
    install_default_host_descriptor(LEGACY_PIPELINE_HOST_DESCRIPTOR)
