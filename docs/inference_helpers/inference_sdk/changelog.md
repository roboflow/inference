# Inference SDK changelog

## Unreleased

### Fixed

- Bound WebRTC session cleanup with `WEBRTC_CLEANUP_TIMEOUT` (10 seconds of
  grace for each asynchronous resource cleanup phase by default). Slow peer
  shutdown can abort the peer's own ICE transports before attempting
  cancellation. A concurrent `close()` can cancel a pending startup.
  Startup and context-manager exceptions keep their original diagnostics,
  repeated `close()` calls return normally, and
  `WEBRTC_EVENT_LOOP_SHUTDOWN_TIMEOUT` still controls the loop-thread join.
