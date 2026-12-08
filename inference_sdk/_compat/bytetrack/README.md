# Legacy ByteTrack compatibility

Copied from `supervision==0.30.9`, `supervision/tracker/byte_tracker` (MIT).
Only imports, documentation, formatting and the obsolete deprecation wrapper
are changed; matching,
Kalman state, thresholds, ID allocation, filtering and reset behavior are retained.

Existing Byte Tracker v1–v3, legacy streams and CLI tracking depend on these
semantics. `trackers.ByteTrackTracker` is a different implementation and remains
available through the newer tracker blocks. Do not switch the old blocks silently.

The SDK is already a dependency of both the CLI and standalone Workflows, so this
copy is shared without introducing a dependency on the Inference server.
