"""Read the recorded window preceding a decision without waiting for future frames."""

from concurrent.futures import CancelledError

from roboflow_workflows.core_steps.common.video_clips.admission import default_budget
from roboflow_workflows.core_steps.common.video_clips.capture import (
    ClipAnchor,
    ClipEncodeError,
    ClipShutdownError,
    ClipUnavailableError,
)

# The ring finalizes an inclusive window only once the source is past its end.
# Exclude the trigger by more than the ring's timestamp tolerance so the trigger
# itself, recorded or skipped, can close the window while the pipeline is waiting
# for this decision.
_END_OFFSET_SECONDS = 0.001
_CAPTURE_TIMEOUT_SECONDS = 5
# Leave room for base64 expansion and the JSON envelope on the proxy path.
_MAX_INLINE_BYTES = 14 * 1024 * 1024


def _read_clip(anchor: ClipAnchor) -> bytes | None:
    if not anchor.available or anchor.pre_roll_seconds <= _END_OFFSET_SECONDS:
        return None

    try:
        capture = anchor.capture(
            pre_roll_seconds=anchor.pre_roll_seconds,
            post_roll_seconds=-_END_OFFSET_SECONDS,
        )
    except ClipUnavailableError:
        return None

    ticket = default_budget().admit(capture).ticket
    if ticket is None:
        return None

    try:
        artifact = capture.future.result(timeout=_CAPTURE_TIMEOUT_SECONDS)
        # result() can return before the budget's done callback has run.
        if (
            ticket.rejection
            or not ticket.claim_bytes(artifact.size_bytes)
            or not 0 < artifact.size_bytes <= _MAX_INLINE_BYTES
            or artifact.report.partial
        ):
            return None

        data = artifact.read_bytes()

        return data
    except (TimeoutError, CancelledError, ClipEncodeError, ClipShutdownError, OSError):
        return None
    finally:
        capture.release()
        ticket.release()
