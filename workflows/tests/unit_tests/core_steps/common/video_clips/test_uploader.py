import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional
from urllib.parse import quote

import pytest
import requests
from roboflow_workflows.core_steps.common.video_clips import uploader as uploader_module
from roboflow_workflows.core_steps.common.video_clips.admission import Budget
from roboflow_workflows.core_steps.common.video_clips.artifact import (
    ClipArtifact,
    allocate_clip_path,
)
from roboflow_workflows.core_steps.common.video_clips.capture import (
    ClipEncodeError,
    ClipShutdownError,
    PendingCapture,
)
from roboflow_workflows.core_steps.common.video_clips.report import ClipReport
from roboflow_workflows.core_steps.common.video_clips.uploader import (
    COMPLETION_EVENT,
    STATUS_CANCELLED,
    STATUS_CLIP_FAILED,
    STATUS_EXPIRED,
    STATUS_PUT_ACCEPTED,
    STATUS_SHUTDOWN_DEADLINE,
    STATUS_UPLOAD_FAILED,
    ClipUploader,
    describe_put_error,
    redact_text,
    redact_url,
)
from urllib3.exceptions import MaxRetryError, NewConnectionError

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
SECRET = "X-Goog-Signature=deadbeefsecret&X-Goog-Credential=svc%40proj"
SIGNED_URL = f"https://storage.googleapis.com/bucket/videos/abc.mp4?{SECRET}"
REQUIRED_HEADERS = {"Content-Type": "video/mp4", "x-goog-content-length-range": "0,1"}
CLIP_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"\x01" * 100


class _Response:
    def __init__(self, status_code: int, text: str = ""):
        self.status_code = status_code
        self.text = text


def _read_all(stream) -> bytes:
    # How http.client sends a file body: read(blocksize) until empty.
    chunks = []
    while True:
        chunk = stream.read(8192)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


class _FakePut:
    def __init__(self, outcomes: List[object], delay: float = 0.0):
        self.outcomes = list(outcomes)
        self.calls: List[dict] = []
        self.delay = delay
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    def __call__(self, url, *, data, headers, timeout):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            body = data if isinstance(data, (bytes, bytearray)) else _read_all(data)
            self.calls.append(
                {"url": url, "body": body, "headers": headers, "data": data}
            )
            outcome = (
                self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
            )
        try:
            if self.delay:
                time.sleep(self.delay)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        finally:
            with self._lock:
                self.active -= 1


class _FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: List[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _report() -> ClipReport:
    return ClipReport(requested_window=(START, START + timedelta(seconds=5)))


def _capture(artifact: Optional[ClipArtifact] = None) -> PendingCapture:
    capture = PendingCapture(
        capture_id="capture-1",
        video_identifier="camera-1",
        backend="x264",
        requested_window=(START, START + timedelta(seconds=5)),
        available_from=START,
        estimated_size_bytes=len(CLIP_BYTES),
    )
    if artifact is not None:
        capture.future.set_result(artifact)

    return capture


def _artifact(released: Optional[list] = None) -> ClipArtifact:
    return ClipArtifact(
        CLIP_BYTES,
        size_bytes=len(CLIP_BYTES),
        duration_seconds=5.0,
        report=_report(),
        on_release=(lambda: released.append(True)) if released is not None else None,
    )


def _uploader(put: _FakePut, clock: _FakeClock, **kwargs) -> ClipUploader:
    settings = {
        "budget": Budget(),
        "http_put": put,
        "sleep": clock.sleep,
        "clock": clock,
    }
    settings.update(kwargs)

    return ClipUploader(**settings)


def _submit(uploader: ClipUploader, capture: PendingCapture, **kwargs):
    settings = {
        "video_id": "video-1",
        "signed_url": SIGNED_URL,
        "required_headers": REQUIRED_HEADERS,
        "event_id": "event-1",
        "label": "Evidence",
        "upload_timeout_seconds": 3300.0,
    }
    settings.update(kwargs)

    return uploader.submit(capture, **settings)


def test_successful_put_sends_exactly_the_required_headers_and_releases(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # given
    put = _FakePut([_Response(200)])
    clock = _FakeClock()
    budget = Budget()
    released: list = []
    capture = _capture(_artifact(released))
    ticket = budget.admit(capture).ticket
    uploader = _uploader(put, clock, budget=budget)
    completions = []

    # when
    with caplog.at_level(logging.INFO):
        completion = _submit(
            uploader,
            capture,
            admission_ticket=ticket,
            on_complete=completions.append,
        ).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_PUT_ACCEPTED
    assert put.calls[0]["headers"] == REQUIRED_HEADERS
    assert put.calls[0]["body"] == CLIP_BYTES
    assert put.calls[0]["url"] == SIGNED_URL
    assert ticket.released is True
    assert budget.usage().pending_captures == 0
    assert released == [True]
    assert completions == [completion]
    record = completion.to_record()
    assert record["event_id"] == "event-1"
    assert record["video_id"] == "video-1"
    assert record["ingestion"] is None
    assert record["timings"]["uploaded_at"] is not None
    assert record["report"]["requested_window"]["start"] == START.isoformat()
    logged = [r for r in caplog.records if hasattr(r, COMPLETION_EVENT)]
    assert len(logged) == 1
    assert getattr(logged[0], COMPLETION_EVENT)["terminal_status"] == "put_accepted"
    assert "deadbeefsecret" not in caplog.text


@pytest.mark.parametrize(
    "response, expected_status",
    [
        (_Response(412, "<Code>PreconditionFailed</Code>"), STATUS_PUT_ACCEPTED),
        (_Response(400, "<Code>ExpiredToken</Code>"), STATUS_EXPIRED),
        (_Response(400, "<Code>MalformedSecurityHeader</Code>"), STATUS_UPLOAD_FAILED),
        (_Response(403, "<Code>SignatureDoesNotMatch</Code>"), STATUS_UPLOAD_FAILED),
    ],
)
def test_terminal_http_statuses(response: _Response, expected_status: str) -> None:
    # given
    put = _FakePut([response])
    uploader = _uploader(put, _FakeClock())

    # when
    completion = _submit(uploader, _capture(_artifact())).result(timeout=5)

    # then
    assert completion.terminal_status == expected_status
    assert len(put.calls) == 1


def test_transient_errors_back_off_then_succeed_with_redacted_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # given
    put = _FakePut(
        [
            _Response(503, f"retry {SIGNED_URL}"),
            requests.ConnectionError(f"connection reset for url: {SIGNED_URL}"),
            _Response(429),
            _Response(200),
        ]
    )
    clock = _FakeClock()
    uploader = _uploader(put, clock)

    # when
    with caplog.at_level(logging.INFO):
        completion = _submit(uploader, _capture(_artifact())).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_PUT_ACCEPTED
    assert clock.sleeps == [1.0, 2.0, 4.0]
    assert len(put.calls) == 4
    assert "deadbeefsecret" not in caplog.text
    assert "X-Goog-Credential" not in caplog.text
    assert "storage.googleapis.com/bucket/videos/abc.mp4?REDACTED" in caplog.text


def _requests_connection_error(path_and_query: str) -> requests.ConnectionError:
    """Build the error `requests` raises when a connection cannot be made.

    The real urllib3 classes format the message, so it reads as in production:
    "... Max retries exceeded with url: <path>?<query> (Caused by ...)", the
    request named by its path and query alone, without scheme or host.
    """
    refused = NewConnectionError(None, "Failed to establish a new connection")
    try:
        try:
            raise MaxRetryError(pool=None, url=path_and_query, reason=refused)
        except MaxRetryError as retries_exhausted:
            raise requests.ConnectionError(retries_exhausted)
    except requests.ConnectionError as error:
        return error


def test_expired_token_is_recognised_when_redaction_covers_the_error_code() -> None:
    # given: an error body where the code follows a query string with no space or
    # quote in between, so redacting the query also removes the code
    body = f"denied for /bucket/videos/abc.mp4?{SECRET};code=ExpiredToken"
    put = _FakePut([_Response(400, body)])
    uploader = _uploader(put, _FakeClock())

    # when
    completion = _submit(uploader, _capture(_artifact())).result(timeout=5)

    # then: the status comes from the raw body, the message stays redacted
    assert completion.terminal_status == STATUS_EXPIRED
    assert "deadbeefsecret" not in completion.error
    assert "ExpiredToken" not in completion.error


def test_real_connection_error_never_exposes_the_signature(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # given: the error `requests` raises for a refused connection. A pattern that
    # looks for "https://...?" does not find the query string in it.
    error = _requests_connection_error(f"/bucket/videos/abc.mp4?{SECRET}")
    assert "deadbeefsecret" in repr(error)
    assert "https://" not in repr(error)
    clock = _FakeClock()
    uploader = _uploader(_FakePut([error]), clock)

    # when
    with caplog.at_level(logging.INFO):
        completion = _submit(
            uploader, _capture(_artifact()), upload_timeout_seconds=10.0
        ).result(timeout=5)

    # then: retried, reported by exception type, and the signature is nowhere
    assert completion.terminal_status == STATUS_SHUTDOWN_DEADLINE
    assert clock.sleeps
    assert completion.error == (
        "upload deadline passed: "
        "ConnectionError <- MaxRetryError <- NewConnectionError"
    )
    assert "deadbeefsecret" not in caplog.text
    assert "X-Goog-Credential" not in caplog.text
    assert "storage.googleapis.com/bucket/videos/abc.mp4?REDACTED" in caplog.text


def test_describe_put_error_names_the_causes_without_their_messages() -> None:
    # given
    try:
        try:
            raise TimeoutError(f"timed out for {SIGNED_URL}")
        except TimeoutError as inner:
            raise requests.ConnectionError(f"failed: /abc.mp4?{SECRET}") from inner
    except requests.ConnectionError as error:
        # when
        description = describe_put_error(error)

    # then
    assert description == "ConnectionError <- TimeoutError"


def test_transient_errors_until_deadline_end_as_shutdown_deadline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # given
    put = _FakePut([_Response(500, f"oops {SIGNED_URL}")])
    clock = _FakeClock()
    uploader = _uploader(put, clock)

    # when
    with caplog.at_level(logging.INFO):
        completion = _submit(
            uploader, _capture(_artifact()), upload_timeout_seconds=10.0
        ).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_SHUTDOWN_DEADLINE
    assert clock.sleeps == [1.0, 2.0, 4.0]
    assert "deadbeefsecret" not in (completion.error or "")
    assert "deadbeefsecret" not in caplog.text


def test_encode_failure_is_clip_failed_with_partial_report() -> None:
    # given
    capture = _capture()
    capture.future.set_exception(ClipEncodeError("no frames", report=_report()))
    put = _FakePut([_Response(200)])
    uploader = _uploader(put, _FakeClock())

    # when
    completion = _submit(uploader, capture).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_CLIP_FAILED
    assert completion.report is not None
    assert completion.error == "no frames"
    assert put.calls == []


def test_ring_shutdown_error_is_shutdown_deadline() -> None:
    # given
    capture = _capture()
    capture.future.set_exception(ClipShutdownError("closed"))
    uploader = _uploader(_FakePut([_Response(200)]), _FakeClock())

    # when
    completion = _submit(uploader, capture).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_SHUTDOWN_DEADLINE


def test_cancelled_capture_is_cancelled() -> None:
    # given
    capture = _capture()
    capture.future.cancel()
    uploader = _uploader(_FakePut([_Response(200)]), _FakeClock())

    # when
    completion = _submit(uploader, capture).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_CANCELLED


def test_clip_resolved_later_is_uploaded_when_ready() -> None:
    # given
    put = _FakePut([_Response(200)])
    capture = _capture()
    uploader = _uploader(put, _FakeClock())
    future = _submit(uploader, capture)
    time.sleep(0.05)
    assert not future.done()

    # when
    capture.future.set_result(_artifact())

    # then
    assert future.result(timeout=5).terminal_status == STATUS_PUT_ACCEPTED
    assert future.result().timings["ready_at"] is not None


def test_clip_not_ready_before_deadline_is_shutdown_deadline() -> None:
    # given
    clock = _FakeClock()
    capture = _capture()
    uploader = _uploader(_FakePut([_Response(200)]), clock)
    future = _submit(uploader, capture, upload_timeout_seconds=60.0)

    # when
    clock.now += 61.0

    # then
    completion = future.result(timeout=5)
    assert completion.terminal_status == STATUS_SHUTDOWN_DEADLINE
    assert capture.future.cancelled()


def test_shutdown_finishes_waiting_jobs_and_refuses_new_ones() -> None:
    # given
    uploader = _uploader(_FakePut([_Response(200)]), _FakeClock())
    waiting = _submit(uploader, _capture())

    # when
    started = time.monotonic()
    uploader.shutdown(0.2)
    late = _submit(uploader, _capture(_artifact()))

    # then
    assert time.monotonic() - started < 2.0
    assert waiting.result(timeout=1).terminal_status == STATUS_SHUTDOWN_DEADLINE
    assert late.result(timeout=1).terminal_status == STATUS_SHUTDOWN_DEADLINE
    assert uploader.pending_jobs() == 0


class _BlockingPut:
    """A PUT that runs until the test lets it return."""

    def __init__(self, outcome: object):
        self.outcome = outcome
        self.started = threading.Event()
        self.proceed = threading.Event()

    def __call__(self, url, *, data, headers, timeout):
        self.started.set()
        self.proceed.wait(timeout=10)
        if not isinstance(data, (bytes, bytearray)):
            _read_all(data)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize(
    "outcome, expected_status",
    [
        (_Response(200), STATUS_PUT_ACCEPTED),
        (requests.ConnectionError("reset"), STATUS_SHUTDOWN_DEADLINE),
    ],
)
def test_shutdown_lets_an_in_flight_put_record_its_real_outcome(
    outcome: object, expected_status: str
) -> None:
    # given: a PUT is running when the shutdown deadline passes
    put = _BlockingPut(outcome)
    uploader = _uploader(put, _FakeClock())
    released: list = []
    completion = _submit(uploader, _capture(_artifact(released)))
    assert put.started.wait(timeout=5)

    # when
    uploader.shutdown(0.1)

    # then: the clip is neither released nor reported while the PUT runs
    assert not completion.done()
    assert released == []
    put.proceed.set()
    result = completion.result(timeout=5)
    assert result.terminal_status == expected_status
    assert released == [True]
    assert uploader.pending_jobs() == 0


def test_oversized_clip_is_upload_failed() -> None:
    # given
    put = _FakePut([_Response(200)])
    uploader = _uploader(put, _FakeClock(), budget=Budget(max_clip_bytes=10))

    # when
    completion = _submit(uploader, _capture(_artifact())).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_UPLOAD_FAILED
    assert "clip_too_large" in completion.error
    assert put.calls == []


def test_file_backed_artifact_is_streamed(tmp_path: Path) -> None:
    # given
    path = allocate_clip_path(tmp_path)
    path.write_bytes(CLIP_BYTES)
    artifact = ClipArtifact.from_muxed_file(
        path, duration_seconds=1.0, report=_report(), inmemory_max_bytes=1
    )
    put = _FakePut([_Response(200)])
    uploader = _uploader(put, _FakeClock())

    # when
    completion = _submit(uploader, _capture(artifact)).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_PUT_ACCEPTED
    assert put.calls[0]["body"] == CLIP_BYTES
    assert not path.exists()


def test_confirm_ingestion_polls_the_probe_until_confirmed() -> None:
    # given
    states = ["pending", "pending", "confirmed"]
    probed = []

    def _probe(video_id: str) -> str:
        probed.append(video_id)
        return states.pop(0)

    clock = _FakeClock()
    uploader = _uploader(_FakePut([_Response(200)]), clock)

    # when
    completion = _submit(
        uploader, _capture(_artifact()), confirm_ingestion=True, ingestion_probe=_probe
    ).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_PUT_ACCEPTED
    assert completion.ingestion == "confirmed"
    assert probed == ["video-1"] * 3


def test_ingestion_confirmations_are_limited_and_the_rest_report_pending() -> None:
    # given: ingestion never confirms while the test holds it, and at most two
    # confirmations may be polled at once
    release = threading.Event()
    probing = []

    def _probe(video_id: str) -> str:
        probing.append(video_id)
        release.wait(timeout=10)
        return "confirmed"

    uploader = ClipUploader(
        budget=Budget(), http_put=_FakePut([_Response(200)]), max_ingestion_probes=2
    )

    # when: five clips are uploaded while ingestion is slow
    futures = [
        _submit(
            uploader,
            _capture(_artifact()),
            video_id=f"video-{index}",
            confirm_ingestion=True,
            ingestion_probe=_probe,
        )
        for index in range(5)
    ]
    try:
        skipped = []
        deadline = time.monotonic() + 10
        while len(skipped) < 3 and time.monotonic() < deadline:
            skipped = [future for future in futures if future.done()]
            time.sleep(0.01)
        probe_threads = [
            thread
            for thread in threading.enumerate()
            if thread.name == "video-clip-ingestion-probe"
        ]

        # then: two are polled, the other three finish at once as pending
        assert len(probing) == 2
        assert len(probe_threads) == 2
        assert len(skipped) == 3
        for future in skipped:
            completion = future.result()
            assert completion.terminal_status == STATUS_PUT_ACCEPTED
            assert completion.ingestion == "pending"
    finally:
        release.set()

    # and: the polled ones report what ingestion said, and their slots are free again
    results = [future.result(timeout=10) for future in futures]
    assert sorted(result.ingestion for result in results) == (
        ["confirmed"] * 2 + ["pending"] * 3
    )
    late = _submit(
        uploader,
        _capture(_artifact()),
        video_id="video-late",
        confirm_ingestion=True,
        ingestion_probe=_probe,
    ).result(timeout=10)
    assert late.ingestion == "confirmed"
    uploader.shutdown(0)


def test_built_clip_waiting_for_a_worker_counts_with_its_real_size() -> None:
    # given: a clip admitted with a small estimate, built much larger, and no
    # upload slot free, so it waits
    budget = Budget(
        budget_bytes=10_000, max_clip_bytes=10_000, max_upload_concurrency=1
    )
    assert budget.acquire_upload_slot(timeout=1.0)
    capture = _capture()
    capture.estimated_size_bytes = 10
    decision = budget.admit(capture)
    assert decision.ticket.bytes == 10
    uploader = ClipUploader(budget=budget, http_put=_FakePut([_Response(200)]))
    future = _submit(uploader, capture, admission_ticket=decision.ticket)

    try:
        # when: the clip is built
        capture.future.set_result(_artifact())

        # then: its real size is counted although no upload has started
        assert decision.ticket.bytes == len(CLIP_BYTES)
        assert budget.usage().ticket_bytes == len(CLIP_BYTES)
    finally:
        budget.release_upload_slot()
    assert future.result(timeout=5).terminal_status == STATUS_PUT_ACCEPTED
    assert budget.usage().ticket_bytes == 0
    uploader.shutdown(0)


def test_clip_that_does_not_fit_the_budget_once_built_is_not_uploaded() -> None:
    # given: two captures admitted with 0-byte estimates whose clips are built
    # before the event hands them over, under a budget that fits only one clip
    budget = Budget(budget_bytes=len(CLIP_BYTES) + 50, max_clip_bytes=10_000)
    captures = [_capture(), _capture()]
    decisions = []
    for capture in captures:
        capture.estimated_size_bytes = 0
        decisions.append(budget.admit(capture))
    released: list = []
    captures[0].future.set_result(_artifact())
    captures[1].future.set_result(_artifact(released))
    put = _FakePut([_Response(200)])
    uploader = ClipUploader(budget=budget, http_put=put)

    # when
    completions = [
        _submit(
            uploader,
            capture,
            video_id=f"video-{index}",
            admission_ticket=decision.ticket,
        ).result(timeout=5)
        for index, (capture, decision) in enumerate(zip(captures, decisions))
    ]

    # then: only the clip that fits is uploaded; the other is released and its
    # completion record says why
    assert [completion.terminal_status for completion in completions] == [
        STATUS_PUT_ACCEPTED,
        STATUS_UPLOAD_FAILED,
    ]
    assert completions[1].error.startswith("budget_exceeded")
    assert completions[1].report is not None
    assert len(put.calls) == 1
    assert released == [True]
    assert budget.usage().ticket_bytes == 0
    assert budget.usage().pending_captures == 0
    uploader.shutdown(0)


def test_confirmation_thread_that_fails_to_start_still_resolves_the_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: one confirmation slot, and the first confirmation thread cannot start
    real_thread = threading.Thread
    refused: List[str] = []

    class _Thread(real_thread):
        def start(self) -> None:
            if self.name == "video-clip-ingestion-probe" and not refused:
                refused.append(self.name)
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(uploader_module.threading, "Thread", _Thread)
    probed: List[str] = []

    def _probe(video_id: str) -> str:
        probed.append(video_id)
        return "confirmed"

    uploader = ClipUploader(
        budget=Budget(), http_put=_FakePut([_Response(200)]), max_ingestion_probes=1
    )

    # when
    first = _submit(
        uploader,
        _capture(_artifact()),
        video_id="video-1",
        confirm_ingestion=True,
        ingestion_probe=_probe,
    ).result(timeout=5)

    # then: the upload still resolves, as accepted with ingestion pending, and the
    # slot is free again
    assert refused == ["video-clip-ingestion-probe"]
    assert first.terminal_status == STATUS_PUT_ACCEPTED
    assert first.ingestion == "pending"
    assert uploader._active_ingestion_probes == 0
    assert uploader.pending_jobs() == 0

    # and: the next clip's confirmation uses the slot
    second = _submit(
        uploader,
        _capture(_artifact()),
        video_id="video-2",
        confirm_ingestion=True,
        ingestion_probe=_probe,
    ).result(timeout=5)
    assert second.ingestion == "confirmed"
    assert probed == ["video-2"]
    uploader.shutdown(0)


def test_uploader_worker_that_fails_to_start_does_not_keep_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: the first worker thread cannot start, and no later start fails
    real_thread = threading.Thread
    refused: List[str] = []

    class _Thread(real_thread):
        def start(self) -> None:
            if not refused:
                refused.append(self.name)
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(uploader_module.threading, "Thread", _Thread)
    budget = Budget()
    capture = _capture()
    ticket = budget.admit(capture).ticket
    assert ticket is not None
    put = _FakePut([_Response(200)])
    uploader = ClipUploader(budget=budget, http_put=put, max_workers=1)

    # when
    completion = _submit(uploader, capture, admission_ticket=ticket).result(timeout=5)

    # then: the clip fails at once, and its ticket, capture and job are released
    assert refused == ["video-clip-uploader-0"]
    assert completion.terminal_status == STATUS_UPLOAD_FAILED
    assert completion.error == "uploader worker could not start (RuntimeError)"
    assert uploader.pending_jobs() == 0
    assert uploader._work.empty()
    assert ticket.released is True
    assert capture.released is True
    assert capture.future.cancelled()
    assert budget.usage().ticket_bytes == 0
    assert budget.usage().pending_captures == 0
    assert put.calls == []

    # and: the next clip uploads on a worker that does start
    second = _submit(uploader, _capture(_artifact())).result(timeout=5)
    assert second.terminal_status == STATUS_PUT_ACCEPTED
    assert len(put.calls) == 1

    # and: shutdown does not wait out its deadline for the failed start
    started = time.monotonic()
    uploader.shutdown(5)
    elapsed = time.monotonic() - started
    assert elapsed < 1


def test_confirm_ingestion_is_bounded_and_reports_pending() -> None:
    # given
    def _probe(video_id: str) -> str:
        raise requests.ConnectionError(f"boom {SIGNED_URL}")

    clock = _FakeClock()
    uploader = _uploader(_FakePut([_Response(200)]), clock)

    # when
    completion = _submit(
        uploader, _capture(_artifact()), confirm_ingestion=True, ingestion_probe=_probe
    ).result(timeout=5)

    # then
    assert completion.ingestion == "pending"
    assert sum(clock.sleeps) <= 300.0
    assert sum(clock.sleeps) >= 290.0


def test_put_waiting_for_an_upload_slot_does_not_start_after_shutdown() -> None:
    # given: the only upload slot of the process is taken by another uploader, so
    # this clip waits for it
    budget = Budget(max_upload_concurrency=1)
    assert budget.acquire_upload_slot(timeout=1.0)
    put = _FakePut([_Response(200)])
    uploader = ClipUploader(budget=budget, http_put=put)
    future = _submit(uploader, _capture(_artifact()))
    try:
        time.sleep(0.3)
        assert put.calls == []

        # when: the uploader is shut down, and only then the slot becomes free
        uploader.shutdown(0)
    finally:
        budget.release_upload_slot()
    completion = future.result(timeout=5)

    # then: no PUT was started after the shutdown
    assert completion.terminal_status == STATUS_SHUTDOWN_DEADLINE
    assert put.calls == []


def test_put_waiting_for_an_upload_slot_does_not_start_past_its_deadline() -> None:
    # given: the slot is taken, and the clip's upload deadline passes meanwhile
    budget = Budget(max_upload_concurrency=1)
    assert budget.acquire_upload_slot(timeout=1.0)
    put = _FakePut([_Response(200)])
    clock = _FakeClock()
    uploader = _uploader(put, clock, budget=budget)
    future = _submit(uploader, _capture(_artifact()), upload_timeout_seconds=10.0)
    try:
        time.sleep(0.3)
        assert put.calls == []

        # when
        clock.now += 11.0
        completion = future.result(timeout=5)
    finally:
        budget.release_upload_slot()

    # then
    assert completion.terminal_status == STATUS_SHUTDOWN_DEADLINE
    assert completion.error == "upload deadline passed"
    assert put.calls == []
    uploader.shutdown(0)


def test_upload_concurrency_is_bounded_by_the_budget() -> None:
    # given
    put = _FakePut([_Response(200)], delay=0.05)
    uploader = ClipUploader(
        budget=Budget(max_upload_concurrency=2), http_put=put, max_workers=4
    )

    # when
    futures = [_submit(uploader, _capture(_artifact())) for _ in range(6)]
    results = [future.result(timeout=10) for future in futures]

    # then
    assert all(r.terminal_status == STATUS_PUT_ACCEPTED for r in results)
    assert put.peak == 2


def test_redaction_helpers() -> None:
    assert (
        redact_url(SIGNED_URL)
        == "https://storage.googleapis.com/bucket/videos/abc.mp4?REDACTED"
    )
    assert redact_url("https://example.com/a") == "https://example.com/a"
    assert "deadbeefsecret" not in redact_text(f"error at {SIGNED_URL} (x)")


def test_redact_text_hides_the_query_of_a_request_path_without_scheme() -> None:
    # given: how urllib3 names a failed request, behind a gateway or not
    direct = (
        f"Max retries exceeded with url: /bucket/videos/abc.mp4?{SECRET} (Caused by"
    )
    wrapped = (
        "Max retries exceeded with url: /proxy?url="
        + quote(SIGNED_URL, safe="")
        + " (Caused by"
    )

    # then
    assert redact_text(direct) == (
        "Max retries exceeded with url: /bucket/videos/abc.mp4?REDACTED (Caused by"
    )
    assert redact_text(wrapped) == (
        "Max retries exceeded with url: /proxy?REDACTED (Caused by"
    )


def test_redaction_hides_the_signature_of_a_gateway_wrapped_url() -> None:
    # given: the sink wraps the signed URL for the secure gateway
    wrapped = "https://gateway.example/proxy?url=" + quote(SIGNED_URL, safe="")

    # then
    assert redact_url(wrapped) == "https://gateway.example/proxy?REDACTED"
    assert "deadbeefsecret" not in redact_text(f"PUT {wrapped} failed")


def test_in_memory_clip_is_sent_as_one_buffer() -> None:
    # given
    put = _FakePut([_Response(200)])
    uploader = _uploader(put, _FakeClock())

    # when
    completion = _submit(uploader, _capture(_artifact())).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_PUT_ACCEPTED
    assert isinstance(put.calls[0]["data"], bytes)
    assert put.calls[0]["body"] == CLIP_BYTES


def test_file_backed_clip_streams_in_large_chunks_with_its_length(tmp_path) -> None:
    # given
    payload = bytes(range(256)) * 12_000  # 3 MB: several 1 MiB reads
    path = tmp_path / "clip.mp4"
    path.write_bytes(payload)
    artifact = ClipArtifact(
        path, size_bytes=len(payload), duration_seconds=5.0, report=_report()
    )
    reads: List[int] = []

    class _Recorder:
        def __init__(self, stream):
            self.stream = stream

        def __call__(self, url, *, data, headers, timeout):
            assert len(data) == len(payload)  # Content-Length for requests
            chunks = []
            while True:
                chunk = data.read(8192)
                if not chunk:
                    break
                reads.append(len(chunk))
                chunks.append(chunk)
            self.stream.append(b"".join(chunks))
            return _Response(200)

    sent: List[bytes] = []
    uploader = _uploader(_Recorder(sent), _FakeClock())

    # when
    completion = _submit(uploader, _capture(artifact)).result(timeout=5)

    # then
    assert completion.terminal_status == STATUS_PUT_ACCEPTED
    assert sent == [payload]
    assert reads[0] == 1024 * 1024
    assert len(reads) == 3
