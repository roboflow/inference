# Changelog

This is the canonical changelog for the `streamvision` package.

## Unreleased

- Expose per-frame V2 image and video metadata alongside images on individual
  and grouped video sources, retaining camera indices and available clocks.

- Declare the observation clock of V2 video sources so alignment can reject
  unsupported timestamp requirements during compilation.

- Support opt-in V2 live stream recovery with capped exponential backoff,
  per-camera lifecycle events and connection generations. Finite files still
  end at EOF. Use the matching Workflows package with SourceLifecycle support.

- Defer V2 tensor conversion until frame selection, bound preview buffering and pair watchdog timings by frame.

- Let a pipeline host run active Workflows V2 sessions through the existing
  stream manager and serialize buffered results on consumption. Video sources
  accept optional host controls for camera creation and frame pacing.

## `0.2.5`

### Fixed

- The video track of a WebRTC session shows single-channel images, such as the output of
  the Convert Grayscale, Threshold and Morphological Transformation blocks. It accepted
  only three-channel images, so the session connected and showed no frame.

## `0.2.4`

### Changed

- The `workflows` extra requires `roboflow-workflows>=0.8.1`. No code change since `0.2.3`.

## `0.2.3`

### Changed

- The `webrtc` extra pins `meteorjson==3.13.0` instead of the range `>=3.13.0,<4.0.0`, so a later version of the fork is not installed without a reviewed version bump.
- A workflow `InferencePipeline` asks the Execution Engine to run a wave of one step on the
  pipeline's inference thread (`ExecutionEngine.init(run_single_step_waves_inline=True)`)
  instead of submitting the step to the engine pool and waiting for it. The engine pool
  belongs to one pipeline and the pipeline runs one frame, or one batch of frames, at a
  time, so a linear workflow saves two thread hand-offs per step of every frame. Workflow
  results are unchanged. A block in a one-step wave runs on the inference thread, so raw
  `threading.local` state it sets lands there. Waves of two or more steps still run on the
  engine pool (`execution_engine_thread_pool_workers`). With a `roboflow-workflows` that
  has no `run_single_step_waves_inline` parameter, nothing changes.

## `0.2.2`

### Added

- Python 3.14 support: `requires-python` is now `>=3.11,<3.15`.

### Changed

- Dependency ranges are wider, on every Python version: `pydantic>=2.8.0,<2.13.0` and `opencv-python>=4.8.1.78,<4.14.0`.
- The `webrtc` extra installs `meteorjson>=3.13.0,<4.0.0` instead of `orjson`, and the WebRTC worker imports `meteorjson`. `orjson` has [unpatched vulnerabilities](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/); `meteorjson` is the patched fork with the same API.

## `0.2.1`

### Added

- A workflow `InferencePipeline` now closes its workflow in two phases. When the
  pipeline ends, `on_pipeline_end` calls the Execution Engine's
  `prepare_close(deadline_seconds)` before shutting down the thread pools, then
  `close()` after them as before, so blocks such as the Video Clip Recorder start
  muxing and uploading pending clips while sink tasks drain. A failing
  `prepare_close` is logged. With a `roboflow-workflows` that has no
  `prepare_close()`, nothing changes.
- `InferencePipeline.init_with_workflow` sets the Execution Engine init parameter
  `workflows_core.host_manages_block_lifecycle` to `True`, because the pipeline
  closes the engine when it ends. Blocks that hold threads between frames (the
  Video Clip Recorder) run only for hosts that declare this.
- `WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS` (default 30) sets the deadline passed to
  `prepare_close`, and `InferencePipeline.set_block_close_deadline(deadline_seconds)`
  overrides it per pipeline (call it before `join()`; `None` restores the setting).
  It applies to pipelines built by `init_with_workflow` and does nothing for custom
  logic.
- The WebRTC worker passes a deadline that fits the shutdown reserve for sessions
  with a time limit: `max(1, WEBRTC_MODAL_SHUTDOWN_RESERVE - 1)` seconds, capped at
  `WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS`. Sessions without a time limit use the
  default.

### Changed

- Pin the `webrtc` extra to PyAV 15.1.0 to meet upcoming Supervision requirements. Decoded pixels and timestamps match in the tested cases; H.264 encoder identification metadata changes. PyAV 15 binary wheels need macOS 13 or newer and no longer bundle libxml2 (FFmpeg DASH demuxer) and xz.
- The `webrtc` extra now requires `aiortc>=1.14.0`; older aiortc releases do not accept PyAV 15.
- Require Python 3.11–3.13 and Pillow 13 on all supported interpreters.
- Security maintenance, no functional change. The lockfile is refreshed for advisories in transitive dependencies: `dnspython` 2.8.0 -> 2.9.2 (GHSA-45c3-73f7-pv4m, excessive CPU use in `dns.name.from_wire_parser()`, and GHSA-vvf4-9x63-8xvv, excessive memory and CPU use when parsing a WKS record), `filelock` 3.32.7 -> 4.3.2 (GHSA-v4x8-3wr5-3wq8, GHSA-69hj-f68j-2879 and 11 further advisories fixed by 4.2.1), `hydra-core` 1.3.7 -> 1.3.8 (GHSA-wf6j-7hvr-gr93, unsafe PyYAML loading in `hydra.utils.instantiate()`) and `msgpack` 1.2.2 -> 1.2.4 (GHSA-j586-36cw-2gc2, unbounded memory leak in the C extension). Declared dependency ranges are unchanged.
- **Operator warning: `filelock` 4 (pulled by the `workflows` and torch extras) fails in two setups where `filelock` 3 worked.** Both raise `PermissionError` (`EACCES`) instead of waiting for the lock: a lock file in a sticky directory (mode `1777`, such as `/tmp`) owned by a user other than the current user and the directory owner, and a cache on a filesystem without `flock` support where new files get group or other write bits. See the `inference-models` changelog for details.

### Fixed

- The NVDEC file producer (`PyNvVideoCodecFrameProducer`) applies a video's
  display-matrix rotation, as the cv2 file decoder already does. Portrait phone
  videos used to reach the Workflow sideways on dGPU hosts. The producer reads the
  rotation once with OpenCV and turns each frame on the GPU; width and height in
  the source properties follow the upright frame.

## `0.2.0`

### Added

- `StreamsConfiguration.workflows_profiling_directory` (default
  `./inference_profiling`) sets where `InferencePipeline` writes Workflow profiler
  traces. The `inference` and `inference_server` hosts fill it from
  `WORKFLOWS_PROFILING_DIRECTORY`.

### Changed

- The `workflows` extra now requires `roboflow-workflows>=0.3.0`.

### Fixed

- Workflow profiler traces are written as
  `inference_pipeline_workflow_execution_track_<timestamp>.json`; the file name used
  to say `tack`.

- Cap the WebRTC extra's aiortc dependency below 1.17 while retaining PyAV 14.2.0.
  aiortc 1.17 accesses `VideoFrame.duration`, which is unavailable in that PyAV
  version, causing video decoding workers to crash.

## `0.1.7`

### Added

- The GStreamer CUDA producer supports VP8 over RTSP with
  `ROBOFLOW_RTSP_VIDEO_CODEC=vp8` on GPUs with a VP8 decoder.

### Changed

- The `workflows` extra now requires `roboflow-workflows>=0.2.17`.

### Fixed

- Preserve declared and measured FPS on replacement frames with `DROP_OLDEST`
  and `ADAPTIVE_DROP_OLDEST`.

## `0.1.6`

### Changed

- Pillow 13 is required on Python 3.11 and newer (`pillow>=13.0.0,<14.0.0`), so
  installs pick up its security fixes. Python 3.10 keeps `pillow>=12.3.0,<13.0.0`,
  because Pillow 13 does not support it.
- The `workflows` extra requires `roboflow-workflows>=0.2.16` instead of
  `>=0.2.15`.
- Python 3.10 is deprecated and planned for removal in inference 1.10.0. It stays
  on Pillow 12.3, which lacks the Pillow 13 security fixes; move to Python 3.11 or
  newer.

## `0.1.5`

### Changed

- The `workflows` extra requires `roboflow-workflows>=0.2.15` instead of
  `>=0.2.13`.

### Fixed

- Jetson USB camera capture honors requested format, dimensions and frame rate before startup, including automatic format selection and rounded NTSC rates. Bridge diagnostics are safe before deferred capture starts and after release.
- When tensor-native Jetson USB capture falls back to OpenCV, startup fails with an error state if the effective camera format, dimensions or frame rate differ from the requested mode, including drivers that silently ignore property writes.

## `0.1.4`

### Changed

- Security maintenance release, no functional change. The lockfile is refreshed for three advisories in transitive dependencies: `certifi` 2026.7.22 -> 2026.10.23 (GHSA-6q48-6c7w-9gw2, bundled emSign root CAs whose intermediate CA keys were compromised), `GitPython` 3.1.62 -> 3.2.1 (GHSA-83vg-56qc-22m7, remote code execution through a submodule `.git` path) and `setuptools` 84.0.0 -> 84.2.1 (GHSA-xmj3-9gf7-h52w, Windows path escape during legacy wheel installation). Declared dependency ranges are unchanged.

## `0.1.3`

### Changed

- The `workflows` extra requires `roboflow-workflows>=0.2.13` instead of
  `>=0.2.11rc1`, providing the execution-engine cleanup used below.

### Documentation

- Clarify `max_fps` behavior: video files retain every frame and wait by default; streams drop intermediate frames. `ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING=True` enables frame dropping for files, and the Inference CLI sets this flag automatically.

### Fixed

- Joining a workflow `InferencePipeline` (after end of stream, `terminate()` or an inference error) now closes the workflow's blocks through `ExecutionEngine.close()`, after the workflow thread pools are shut down. Blocks with background connections, such as the OPC UA Reader, MQTT Reader and Kafka Consumer, no longer keep their threads and broker or server sessions while a stopped pipeline object is still referenced. With a `roboflow-workflows` that has no `ExecutionEngine.close()`, nothing changes.

## `0.1.2`

### Changed

- The `workflows` extra requires `aiohttp~=3.14.4`, the aiohttp release that fixes GHSA-2g87-pp6c-29x5 and GHSA-5wr8-gcqf-gqf3.
- The `workflows` extra requires `roboflow-workflows>=0.2.11rc1` (previously `>=0.2.4rc3`).

## `0.1.1`

### Added

- `VideoFrame.total_frames` carries the source video file's frame count (`None` for streams, unknown counts, realtime WebRTC uploads, and after a source restart or initial seek). `InferencePipeline` workflow runs and WebRTC video-file uploads pass it into workflow `VideoMetadata.total_frames`.

### Fixed

- WebRTC sessions await peer/transport cleanup on cancellation and setup failures, finish in-flight inference, and join workflow thread pools before returning. Normal connection closure is no longer logged as fatal.
- WebRTC worker logs TURN channel binds the relay refuses (403) at debug level instead of asyncio "Task exception was never retrieved" tracebacks.

## `0.1.0`

### Added

- The optional `streamvision.workflows_v2` module exposes `WORKFLOWS_V2_CATALOGUE` and `create_catalogue()` for explicit discovery through `Catalogue.from_modules`. Ordinary streamvision imports and legacy pipeline selection are unchanged.

- `VideoSource.release_error` exposes the latest credential-redacted producer cleanup failure, retaining it across successful releases and restarts without changing existing status events or exception behavior.

- Camera, stream and stream-manager runtime moved here from `inference.core.interfaces`.
- `python -m streamvision --host-factory ...` launches the stream manager standalone (needs the `webrtc` extra).
- `scripts/streamvision_isolation_probe.py` verifies an installed wheel runs without `inference`.
- `nvdec` extra installs PyNvVideoCodec for NVIDIA hardware decoding of video files; messages shown when it is missing name the extra.
- WebRTC worker engine (`streamvision.webrtc_worker`: `webrtc`, `entities`, `serializers`, `sources`, `utils`) moved here from `inference.core.interfaces.webrtc_worker`; it reaches its host through `streamvision.webrtc_worker.host`.
- WebRTC worker watchdog and Modal session runner (`streamvision.webrtc_worker.watchdog`, `.modal_session`) moved here from `inference.core.interfaces.webrtc_worker`.

### Changed

- `roboflow-workflows` moved from base dependencies to the `workflows` extra; install `streamvision[workflows]` for `InferencePipeline.init_with_workflow` and the stream manager.
- `StreamsConfiguration` manager address fields default to `None`; the manager then reads `STREAM_MANAGER_HOST`, `STREAM_MANAGER_PORT` and `STREAM_MANAGER_SOCKET_TIMEOUT`.
- Requires `supervision>=0.30.6,<0.31.0` (was `>=0.29.0,<0.30.0`); the `workflows` extra requires `roboflow-workflows>=0.2.4rc3`.
- The `webrtc` extra installs `orjson` and `requests`.
- `StreamsConfiguration` carries the WebRTC worker settings (data channel, preview compression, STUN, RTSP placeholder, time limits, Modal watchdog, session heartbeat and usage quota).

### Fixed

- Declare Pillow directly for camera imports and Torch in the `workflows` and supported-platform `nvdec` extras; GPU decoding still requires a compatible CUDA-enabled Torch build.

- Video source properties are applied in a camera-safe order: `fourcc` first, `fps` last, others in the given order. USB/V4L2 cameras (e.g. Logitech C920) no longer stay at the frame rate clamped for their startup pixel format when `fps` arrived before `fourcc`. `fourcc` also accepts a case-sensitive four-character code such as `"MJPG"`; the stream manager API rejects invalid values with a validation error, other invalid values are logged and skipped, and a `fourcc` the device rejects is logged as a warning.
- The stream manager no longer blocks forever on a command sent to a pipeline process that has exited; the caller gets a `not_found` error.
- `GstreamerCudaVideoFrameProducer` decodes container files such as MP4 and MKV; the previous pipeline never produced a frame for them.
- Declared dependencies are enough to import the workflows runtime, and the `test` extra installs `pytest-asyncio` and `pytest-timeout`.
- `streamvision.stream.watchdog.RTCPeerConnection` resolves again.
- Processes started by the stream manager install the passed configuration before importing the host factory module.
- `render_boxes` leaves out predictions whose polygon has fewer than 3 points. Labels stay aligned with the drawn detections and the other detections keep their masks; `supervision` 0.30 on its own would remove the masks of the whole frame.
