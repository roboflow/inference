"""Workspace-scoped Cloud Streaming API and live result pages."""

import asyncio
import re
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any
from urllib.parse import quote, urlsplit
from uuid import uuid4

import aiohttp
import requests

from inference_sdk import cloud_streaming_types as types
from inference_sdk.config import RF_API_BASE_URL
from inference_sdk.http.client import wrap_errors, wrap_errors_async
from inference_sdk.http.errors import HTTPClientError
from inference_sdk.http.utils.executors import _get_thread_local_requests_session


class CloudStreamingError(HTTPClientError):
    """Cloud Streaming request failed. HTTP failures expose status_code."""

    def __init__(self, message: str, *, status_code: int | None = None):
        self.status_code = status_code
        super().__init__(message)


def _segment(value: str) -> str:
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError("Expected a nonempty workspace slug or resource ID")

    encoded = quote(value, safe="")
    return encoded


def _key(value: str | None) -> str:
    if value is None:
        return str(uuid4())

    if not re.fullmatch(r"[A-Za-z0-9._:-]{8,128}", value):
        raise ValueError("Invalid idempotency key")

    return value


# Only surface known validation messages. Arbitrary platform or processor text
# may include a signed URL, a camera password or the submitted request body.
_VALIDATION_MESSAGES = {
    "workflowUrl is required",
    "workflowUrl or workflowSpecification is required",
    "invalid job purpose",
    "a preview job takes one camera",
    "a job with several cameras cannot be sized automatically",
    "a job with several cameras runs in stream mode",
    "a job with several cameras cannot replace deployments",
    "additionalSourceIds must not repeat a camera",
    "autoSize applies to GPU processing",
    "autoSize chooses the processor size; do not send one",
    "maxFps must be a positive finite number no greater than 240",
    "batchWaitMs applies to a job with additionalSourceIds",
    "sourceIds must list cameras of this job",
    "sourceIds must list cameras of this job, each once",
}
_HINTS = {
    400: "Check the request fields and camera configuration.",
    401: "Check the credential and its expiration.",
    403: "Check workspace access and permission scopes.",
    404: "Check the workspace and resource ID.",
    409: "Check the current resource state and idempotency key.",
    429: "Wait before retrying the request.",
}


def _decode(status: int, data: Any) -> dict[str, Any]:
    if not 200 <= status < 300:
        detail = data.get("error") if isinstance(data, dict) else None
        if isinstance(detail, dict):
            detail = detail.get("message")

        if not isinstance(detail, str) or detail not in _VALIDATION_MESSAGES:
            detail = _HINTS.get(status, "")

        raise CloudStreamingError(
            f"Cloud Streaming request failed (HTTP {status}) {detail}".rstrip(),
            status_code=status,
        )

    if not isinstance(data, dict):
        raise CloudStreamingError("Expected a Cloud Streaming JSON object")

    return data


def _options(
    *,
    token: str,
    body: Mapping[str, Any] | None = None,
    params: dict | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key

    options = dict(headers=headers, params=params, json=body, allow_redirects=False)
    return options


def _preserve_bearer_auth(
    request: requests.PreparedRequest,
) -> requests.PreparedRequest:
    # An explicit auth hook keeps requests from replacing the Authorization
    # header with .netrc credentials while retaining proxy and CA settings.
    return request


@wrap_errors
def _request(method: str, url: str, *, timeout: float, **kwargs: Any) -> dict[str, Any]:
    try:
        response = _get_thread_local_requests_session().request(
            method,
            url,
            timeout=timeout,
            auth=_preserve_bearer_auth,
            **_options(**kwargs),
        )
    except requests.RequestException:
        raise CloudStreamingError("Cloud Streaming transport error") from None

    try:
        payload = response.json()
    except ValueError:
        payload = None

    result = _decode(response.status_code, payload)
    return result


@wrap_errors_async
async def _request_async(
    method: str, url: str, *, timeout: float, **kwargs: Any
) -> dict[str, Any]:
    options = _options(**kwargs)
    try:
        async with aiohttp.request(
            method, url, timeout=aiohttp.ClientTimeout(total=timeout), **options
        ) as response:
            try:
                payload = await response.json(content_type=None)
            except (ValueError, LookupError):
                payload = None

            result = _decode(response.status, payload)
    except (aiohttp.ClientError, TimeoutError):
        # Never attach a prepared request, camera credentials or a grant URL.
        raise CloudStreamingError("Cloud Streaming transport error") from None

    return result


class _Feed:
    """Subscription and cursor state shared by blocking and async readers."""

    def __init__(self, job_id: str, *, after: int | None):
        if after is not None and after < 0:
            raise ValueError("after must be a nonnegative sequence")

        self.job_id = job_id
        self.cursor = None if after is None else after + 1
        self.generation: int | None = None
        self.failures = 0
        self.ended = False
        self.refresh_at = 0.0
        self.url = ""
        self.token = ""

    def accept(self, grant: types.CloudResultSubscription) -> int:
        """Return the delay before subscribing again, or zero for a ready feed."""
        if grant.get("ended"):
            successor = grant.get("successorJobId")
            if not successor:
                self.ended = True
                return 0

            self.job_id = successor
            self.cursor = self.generation = None
            self.failures = 0
            return 1

        if grant.get("retryAfterSeconds"):
            return grant["retryAfterSeconds"]

        generation = grant.get("executionGeneration")
        if self.generation is not None and generation != self.generation:
            self.cursor = None

        self.generation = generation
        url = grant.get("pollUrl")
        token = grant.get("accessToken")
        if not isinstance(url, str) or not isinstance(token, str) or not token:
            raise CloudStreamingError("Missing or invalid live results grant")

        try:
            target = urlsplit(url)
        except ValueError:
            raise CloudStreamingError("Invalid live results URL") from None

        if (
            target.scheme != "https"
            or not target.hostname
            or target.username is not None
        ):
            raise CloudStreamingError("Missing or invalid live results grant")

        self.url = url
        self.token = token
        # Refresh even on empty pages to detect a stopped job.
        self.refresh_at = time.monotonic() + 60
        return 0

    def params(self) -> dict[str, int] | None:
        if self.cursor is None:
            return None

        return {"cursor": self.cursor}

    def retry_delay(self, error: CloudStreamingError) -> int:
        if error.status_code not in (401, 403, 404, 429, 502, 503, 504):
            raise error

        self.failures += 1
        if self.failures >= 5:
            raise CloudStreamingError(
                f"Live results polling failed 5 consecutive times (HTTP {error.status_code}). "
                "Check job status and access before resubscribing.",
                status_code=error.status_code,
            ) from error

        delay = max(5 if error.status_code == 429 else 1, 2 ** (self.failures - 1))
        return delay

    def consume(self, page: dict[str, Any]) -> Iterator[types.CloudEvent]:
        events = page.get("events")
        next_cursor = page.get("cursor")
        if (
            not isinstance(events, list)
            or not isinstance(next_cursor, int)
            or next_cursor < len(events)
        ):
            raise CloudStreamingError("Invalid live results page")

        self.failures = 0
        first = next_cursor - len(events)
        if self.cursor is not None and first > self.cursor:
            yield {
                "type": "gap",
                "jobId": self.job_id,
                "executionGeneration": self.generation,
                "fromSeq": self.cursor,
                "toSeq": first - 1,
            }

        for sequence, event in enumerate(events, start=first):
            yield {
                "type": "result",
                "jobId": self.job_id,
                "executionGeneration": self.generation,
                "seq": sequence,
                "result": event,
            }

        self.cursor = next_cursor


class CloudStreamingClient:
    """Manage Cloud Streaming on the platform API for one workspace.

    Args:
        api_key (str): Workspace API key or OAuth access token.
        workspace (str): Workspace URL slug.
        timeout (float): Connect and read timeout in seconds for each request.

    Raises:
        ValueError: A required setting is missing or invalid.

    Notes:
        Each operation has an async counterpart with the suffix _async.
        Operations return API dictionaries with the original JSON keys.
        HTTP and transport failures raise CloudStreamingError. Supply and
        retain an idempotency key when retrying a creation after a timeout.
    """

    def __init__(self, *, api_key: str, workspace: str, timeout: float = 30):
        if not api_key.strip() or timeout <= 0:
            raise ValueError("Supply an API key and a positive timeout")

        self._base = f"{RF_API_BASE_URL.rstrip('/')}/{_segment(workspace)}"
        self._api_key = api_key
        self._timeout = timeout

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        data = _request(
            method,
            f"{self._base}/{path}",
            token=self._api_key,
            timeout=self._timeout,
            **kwargs,
        )
        return data

    async def _call_async(self, method: str, path: str, **kwargs: Any) -> Any:
        data = await _request_async(
            method,
            f"{self._base}/{path}",
            token=self._api_key,
            timeout=self._timeout,
            **kwargs,
        )
        return data

    def iter_live_results(
        self, job_id: str, *, after: int | None = None
    ) -> Iterator[types.CloudEvent]:
        """Read finite result pages until the job ends or the caller stops.

        Args:
            job_id (str): Job to follow, including replacement jobs.
            after (int | None): Last processed sequence in the current execution.
                Omit to start with the processor's recent events.

        Yields:
            dict: A result envelope with seq and result, or a gap envelope
                with fromSeq and toSeq if the processor discarded events. Both
                include jobId and executionGeneration (None for older jobs).

        Raises:
            CloudStreamingError: Subscription or polling failed. Five consecutive
                rejected polls exhaust the retry budget.
            ValueError: The supplied sequence is negative.

        Notes:
            Closing this iterator leaves the job running. Use cancel_cloud_video_job
            to stop processing. Use subscribe_cloud_video_job_results for direct
            WebSocket access, including the processor's full replay window.
        """
        feed = _Feed(job_id, after=after)
        while True:
            grant = self.subscribe_cloud_video_job_results(feed.job_id)
            delay = feed.accept(grant)
            if feed.ended:
                return

            if delay:
                time.sleep(delay)
                continue

            while time.monotonic() < feed.refresh_at:
                try:
                    page = _request(
                        "GET",
                        feed.url,
                        token=feed.token,
                        timeout=self._timeout,
                        params=feed.params(),
                    )
                except CloudStreamingError as exc:
                    time.sleep(feed.retry_delay(exc))
                    break

                yield from feed.consume(page)

                time.sleep(1)

    async def iter_live_results_async(
        self, job_id: str, *, after: int | None = None
    ) -> AsyncIterator[types.CloudEvent]:
        """Read finite result pages until the job ends or the caller stops.

        Args:
            job_id (str): Job to follow, including replacement jobs.
            after (int | None): Last processed sequence in the current execution.
                Omit to start with the processor's recent events.

        Yields:
            dict: A result envelope with seq and result, or a gap envelope
                with fromSeq and toSeq if the processor discarded events. Both
                include jobId and executionGeneration (None for older jobs).

        Raises:
            CloudStreamingError: Subscription or polling failed. Five consecutive
                rejected polls exhaust the retry budget.
            ValueError: The supplied sequence is negative.

        Notes:
            Closing this iterator leaves the job running. Use cancel_cloud_video_job_async
            to stop processing. Use subscribe_cloud_video_job_results_async for direct
            WebSocket access, including the processor's full replay window.
        """
        feed = _Feed(job_id, after=after)
        while True:
            grant = await self.subscribe_cloud_video_job_results_async(feed.job_id)
            delay = feed.accept(grant)
            if feed.ended:
                return

            if delay:
                await asyncio.sleep(delay)
                continue

            while time.monotonic() < feed.refresh_at:
                try:
                    page = await _request_async(
                        "GET",
                        feed.url,
                        token=feed.token,
                        timeout=self._timeout,
                        params=feed.params(),
                    )
                except CloudStreamingError as exc:
                    await asyncio.sleep(feed.retry_delay(exc))
                    break

                for event in feed.consume(page):
                    yield event

                await asyncio.sleep(1)

    def list_cloud_video_sources(
        self, *, include_temporary: bool | None = None
    ) -> types.CloudSources:
        """List Cloud Streaming sources.

        Args:
            include_temporary (bool | None): Include workspace temporary sessions.

        Returns:
            CloudSources: Platform response with original JSON field names.
        """
        response = self._call(
            "GET",
            "video-sources/v1",
            params=(
                {"includeTemporary": str(include_temporary).lower()}
                if include_temporary is not None
                else None
            ),
        )
        return response

    async def list_cloud_video_sources_async(
        self, *, include_temporary: bool | None = None
    ) -> types.CloudSources:
        """List Cloud Streaming sources.

        Args:
            include_temporary (bool | None): Include workspace temporary sessions.

        Returns:
            CloudSources: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET",
            "video-sources/v1",
            params=(
                {"includeTemporary": str(include_temporary).lower()}
                if include_temporary is not None
                else None
            ),
        )
        return response

    def get_cloud_workflow_interface(
        self, workflow_url: str
    ) -> types.CloudWorkflowInterface:
        """Inspect a Workflow interface.

        Args:
            workflow_url (str): Saved Workflow slug.

        Returns:
            CloudWorkflowInterface: Platform response with original JSON field names.
        """
        response = self._call(
            "GET",
            "video-sources/v1/workflow-interface",
            params={"workflowUrl": workflow_url},
        )
        return response

    async def get_cloud_workflow_interface_async(
        self, workflow_url: str
    ) -> types.CloudWorkflowInterface:
        """Inspect a Workflow interface.

        Args:
            workflow_url (str): Saved Workflow slug.

        Returns:
            CloudWorkflowInterface: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET",
            "video-sources/v1/workflow-interface",
            params={"workflowUrl": workflow_url},
        )
        return response

    def get_cloud_pull_capabilities(self) -> types.CloudPullCapabilities:
        """Check whether cameras can be added by URL.

        Returns:
            CloudPullCapabilities: Platform response with original JSON field names.
        """
        response = self._call("GET", "video-sources/v1/pull/capabilities")
        return response

    async def get_cloud_pull_capabilities_async(self) -> types.CloudPullCapabilities:
        """Check whether cameras can be added by URL.

        Returns:
            CloudPullCapabilities: Platform response with original JSON field names.
        """
        response = await self._call_async("GET", "video-sources/v1/pull/capabilities")
        return response

    def create_cloud_pull_source(
        self, body: types.CloudPullSourceRequest, *, idempotency_key: str | None = None
    ) -> types.CloudPullSource:
        """Add a camera by URL.

        Args:
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudPullSourceRequest): API JSON fields including name, url, username.

        Returns:
            CloudPullSource: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            "video-sources/v1/pull",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    async def create_cloud_pull_source_async(
        self, body: types.CloudPullSourceRequest, *, idempotency_key: str | None = None
    ) -> types.CloudPullSource:
        """Add a camera by URL.

        Args:
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudPullSourceRequest): API JSON fields including name, url, username.

        Returns:
            CloudPullSource: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST",
            "video-sources/v1/pull",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def get_cloud_pull_source(self, source_id: str) -> types.CloudPullSource:
        """Get a camera added by URL.

        Args:
            source_id (str): Source ID.

        Returns:
            CloudPullSource: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-sources/v1/{_segment(source_id)}/pull")
        return response

    async def get_cloud_pull_source_async(
        self, source_id: str
    ) -> types.CloudPullSource:
        """Get a camera added by URL.

        Args:
            source_id (str): Source ID.

        Returns:
            CloudPullSource: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET", f"video-sources/v1/{_segment(source_id)}/pull"
        )
        return response

    def update_cloud_pull_source(
        self, source_id: str, body: types.CloudPullSourceUpdate
    ) -> types.CloudPullSource:
        """Edit or retest a camera added by URL.

        Args:
            source_id (str): Source ID.
            body (CloudPullSourceUpdate): API JSON fields including name, url, username.

        Returns:
            CloudPullSource: Platform response with original JSON field names.
        """
        response = self._call(
            "PATCH", f"video-sources/v1/{_segment(source_id)}/pull", body=body
        )
        return response

    async def update_cloud_pull_source_async(
        self, source_id: str, body: types.CloudPullSourceUpdate
    ) -> types.CloudPullSource:
        """Edit or retest a camera added by URL.

        Args:
            source_id (str): Source ID.
            body (CloudPullSourceUpdate): API JSON fields including name, url, username.

        Returns:
            CloudPullSource: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "PATCH", f"video-sources/v1/{_segment(source_id)}/pull", body=body
        )
        return response

    def create_cloud_temporary_source(
        self,
        body: types.CloudTemporarySourceRequest | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudTemporarySourceGrant:
        """Allocate a temporary source.

        Args:
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudTemporarySourceRequest): API JSON fields including name, cell.

        Returns:
            CloudTemporarySourceGrant: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            "video-sources/v1/temporary",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    async def create_cloud_temporary_source_async(
        self,
        body: types.CloudTemporarySourceRequest | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudTemporarySourceGrant:
        """Allocate a temporary source.

        Args:
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudTemporarySourceRequest): API JSON fields including name, cell.

        Returns:
            CloudTemporarySourceGrant: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST",
            "video-sources/v1/temporary",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def stop_cloud_temporary_source(self, source_id: str) -> types.CloudStopSession:
        """End a temporary source session.

        Args:
            source_id (str): Source ID.

        Returns:
            CloudStopSession: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/{_segment(source_id)}/stop-session"
        )
        return response

    async def stop_cloud_temporary_source_async(
        self, source_id: str
    ) -> types.CloudStopSession:
        """End a temporary source session.

        Args:
            source_id (str): Source ID.

        Returns:
            CloudStopSession: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-sources/v1/{_segment(source_id)}/stop-session"
        )
        return response

    def preview_cloud_video_source(
        self, source_id: str, body: types.CloudPreviewRequest | None = None
    ) -> types.CloudSourcePreview:
        """Preview raw source video.

        Args:
            source_id (str): Source ID.
            body (CloudPreviewRequest): API JSON fields including cell.

        Returns:
            CloudSourcePreview: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/{_segment(source_id)}/preview", body=body
        )
        return response

    async def preview_cloud_video_source_async(
        self, source_id: str, body: types.CloudPreviewRequest | None = None
    ) -> types.CloudSourcePreview:
        """Preview raw source video.

        Args:
            source_id (str): Source ID.
            body (CloudPreviewRequest): API JSON fields including cell.

        Returns:
            CloudSourcePreview: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-sources/v1/{_segment(source_id)}/preview", body=body
        )
        return response

    def create_cloud_source_recording(
        self, source_id: str, body: types.CloudSourceRecordingRequest
    ) -> types.CloudRecordingResponse:
        """Record source video.

        Args:
            source_id (str): Source ID.
            body (CloudSourceRecordingRequest): API JSON fields including durationSeconds.

        Returns:
            CloudRecordingResponse: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/{_segment(source_id)}/recordings", body=body
        )
        return response

    async def create_cloud_source_recording_async(
        self, source_id: str, body: types.CloudSourceRecordingRequest
    ) -> types.CloudRecordingResponse:
        """Record source video.

        Args:
            source_id (str): Source ID.
            body (CloudSourceRecordingRequest): API JSON fields including durationSeconds.

        Returns:
            CloudRecordingResponse: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-sources/v1/{_segment(source_id)}/recordings", body=body
        )
        return response

    def list_cloud_source_recordings(
        self, source_id: str
    ) -> types.CloudSourceRecordingList:
        """List source recordings.

        Args:
            source_id (str): Source ID.

        Returns:
            CloudSourceRecordingList: Platform response with original JSON field names.
        """
        response = self._call(
            "GET", f"video-sources/v1/{_segment(source_id)}/recordings"
        )
        return response

    async def list_cloud_source_recordings_async(
        self, source_id: str
    ) -> types.CloudSourceRecordingList:
        """List source recordings.

        Args:
            source_id (str): Source ID.

        Returns:
            CloudSourceRecordingList: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET", f"video-sources/v1/{_segment(source_id)}/recordings"
        )
        return response

    def get_cloud_source_recording(
        self, source_id: str, recording_id: str
    ) -> types.CloudRecordingResponse:
        """Get a source recording.

        Args:
            source_id (str): Source ID.
            recording_id (str): Recording ID.

        Returns:
            CloudRecordingResponse: Platform response with original JSON field names.
        """
        response = self._call(
            "GET",
            f"video-sources/v1/{_segment(source_id)}/recordings/{_segment(recording_id)}",
        )
        return response

    async def get_cloud_source_recording_async(
        self, source_id: str, recording_id: str
    ) -> types.CloudRecordingResponse:
        """Get a source recording.

        Args:
            source_id (str): Source ID.
            recording_id (str): Recording ID.

        Returns:
            CloudRecordingResponse: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET",
            f"video-sources/v1/{_segment(source_id)}/recordings/{_segment(recording_id)}",
        )
        return response

    def cancel_cloud_source_recording(
        self, source_id: str, recording_id: str
    ) -> types.CloudRecordingResponse:
        """Cancel a source recording.

        Args:
            source_id (str): Source ID.
            recording_id (str): Recording ID.

        Returns:
            CloudRecordingResponse: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/{_segment(source_id)}/recordings/{_segment(recording_id)}/cancel",
        )
        return response

    async def cancel_cloud_source_recording_async(
        self, source_id: str, recording_id: str
    ) -> types.CloudRecordingResponse:
        """Cancel a source recording.

        Args:
            source_id (str): Source ID.
            recording_id (str): Recording ID.

        Returns:
            CloudRecordingResponse: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST",
            f"video-sources/v1/{_segment(source_id)}/recordings/{_segment(recording_id)}/cancel",
        )
        return response

    def list_cloud_stream_groups(self) -> types.CloudGroups:
        """List stream groups.

        Returns:
            CloudGroups: Platform response with original JSON field names.
        """
        response = self._call("GET", "video-sources/v1/groups")
        return response

    async def list_cloud_stream_groups_async(self) -> types.CloudGroups:
        """List stream groups.

        Returns:
            CloudGroups: Platform response with original JSON field names.
        """
        response = await self._call_async("GET", "video-sources/v1/groups")
        return response

    def create_cloud_stream_group(
        self, body: types.CloudCreateStreamGroupRequest
    ) -> types.CloudStreamGroup:
        """Create a stream group.

        Args:
            body (CloudCreateStreamGroupRequest): API JSON fields including name, sourceIds.

        Returns:
            CloudStreamGroup: Platform response with original JSON field names.
        """
        response = self._call("POST", "video-sources/v1/groups", body=body)
        return response

    async def create_cloud_stream_group_async(
        self, body: types.CloudCreateStreamGroupRequest
    ) -> types.CloudStreamGroup:
        """Create a stream group.

        Args:
            body (CloudCreateStreamGroupRequest): API JSON fields including name, sourceIds.

        Returns:
            CloudStreamGroup: Platform response with original JSON field names.
        """
        response = await self._call_async("POST", "video-sources/v1/groups", body=body)
        return response

    def get_cloud_stream_group(self, group_id: str) -> types.CloudStreamGroup:
        """Get a stream group.

        Args:
            group_id (str): Group ID.

        Returns:
            CloudStreamGroup: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-sources/v1/groups/{_segment(group_id)}")
        return response

    async def get_cloud_stream_group_async(
        self, group_id: str
    ) -> types.CloudStreamGroup:
        """Get a stream group.

        Args:
            group_id (str): Group ID.

        Returns:
            CloudStreamGroup: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET", f"video-sources/v1/groups/{_segment(group_id)}"
        )
        return response

    def rename_cloud_stream_group(
        self, group_id: str, body: types.CloudRenameStreamGroupRequest
    ) -> types.CloudStreamGroup:
        """Rename a stream group.

        Args:
            group_id (str): Group ID.
            body (CloudRenameStreamGroupRequest): API JSON fields including name.

        Returns:
            CloudStreamGroup: Platform response with original JSON field names.
        """
        response = self._call(
            "PATCH", f"video-sources/v1/groups/{_segment(group_id)}", body=body
        )
        return response

    async def rename_cloud_stream_group_async(
        self, group_id: str, body: types.CloudRenameStreamGroupRequest
    ) -> types.CloudStreamGroup:
        """Rename a stream group.

        Args:
            group_id (str): Group ID.
            body (CloudRenameStreamGroupRequest): API JSON fields including name.

        Returns:
            CloudStreamGroup: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "PATCH", f"video-sources/v1/groups/{_segment(group_id)}", body=body
        )
        return response

    def delete_cloud_stream_group(self, group_id: str) -> types.CloudDeletedGroup:
        """Delete a stream group.

        Args:
            group_id (str): Group ID.

        Returns:
            CloudDeletedGroup: Platform response with original JSON field names.
        """
        response = self._call("DELETE", f"video-sources/v1/groups/{_segment(group_id)}")
        return response

    async def delete_cloud_stream_group_async(
        self, group_id: str
    ) -> types.CloudDeletedGroup:
        """Delete a stream group.

        Args:
            group_id (str): Group ID.

        Returns:
            CloudDeletedGroup: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "DELETE", f"video-sources/v1/groups/{_segment(group_id)}"
        )
        return response

    def add_cloud_stream_group_sources(
        self, group_id: str, body: types.CloudStreamGroupSourcesRequest
    ) -> types.CloudAddedSources:
        """Add sources to a stream group.

        Args:
            group_id (str): Group ID.
            body (CloudStreamGroupSourcesRequest): API JSON fields including sourceIds.

        Returns:
            CloudAddedSources: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/groups/{_segment(group_id)}/sources", body=body
        )
        return response

    async def add_cloud_stream_group_sources_async(
        self, group_id: str, body: types.CloudStreamGroupSourcesRequest
    ) -> types.CloudAddedSources:
        """Add sources to a stream group.

        Args:
            group_id (str): Group ID.
            body (CloudStreamGroupSourcesRequest): API JSON fields including sourceIds.

        Returns:
            CloudAddedSources: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-sources/v1/groups/{_segment(group_id)}/sources", body=body
        )
        return response

    def remove_cloud_stream_group_sources(
        self, group_id: str, body: types.CloudStreamGroupSourcesRequest
    ) -> types.CloudRemovedSources:
        """Remove sources from a stream group.

        Args:
            group_id (str): Group ID.
            body (CloudStreamGroupSourcesRequest): API JSON fields including sourceIds.

        Returns:
            CloudRemovedSources: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/groups/{_segment(group_id)}/sources/remove",
            body=body,
        )
        return response

    async def remove_cloud_stream_group_sources_async(
        self, group_id: str, body: types.CloudStreamGroupSourcesRequest
    ) -> types.CloudRemovedSources:
        """Remove sources from a stream group.

        Args:
            group_id (str): Group ID.
            body (CloudStreamGroupSourcesRequest): API JSON fields including sourceIds.

        Returns:
            CloudRemovedSources: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST",
            f"video-sources/v1/groups/{_segment(group_id)}/sources/remove",
            body=body,
        )
        return response

    def create_cloud_stream_group_job(
        self,
        group_id: str,
        body: types.CloudCreateGroupJobRequest,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudStartResponse:
        """Start a Workflow job on a stream group.

        Args:
            group_id (str): Group ID.
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudCreateGroupJobRequest): Choose one of workflowUrl, workflowSpecification
                or modelId. Metered processing continues until stopped.

        Returns:
            CloudStartResponse: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/groups/{_segment(group_id)}/jobs",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    async def create_cloud_stream_group_job_async(
        self,
        group_id: str,
        body: types.CloudCreateGroupJobRequest,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudStartResponse:
        """Start a Workflow job on a stream group.

        Args:
            group_id (str): Group ID.
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudCreateGroupJobRequest): Choose one of workflowUrl, workflowSpecification
                or modelId. Metered processing continues until stopped.

        Returns:
            CloudStartResponse: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST",
            f"video-sources/v1/groups/{_segment(group_id)}/jobs",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def create_cloud_video_job(
        self,
        source_id: str,
        body: types.CloudCreateJobRequest,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudStartResponse:
        """Start a Workflow job.

        Args:
            source_id (str): Source ID.
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudCreateJobRequest): Choose one of workflowUrl, workflowSpecification
                or modelId. Metered processing continues until stopped.

        Returns:
            CloudStartResponse: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/{_segment(source_id)}/jobs",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    async def create_cloud_video_job_async(
        self,
        source_id: str,
        body: types.CloudCreateJobRequest,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudStartResponse:
        """Start a Workflow job.

        Args:
            source_id (str): Source ID.
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (CloudCreateJobRequest): Choose one of workflowUrl, workflowSpecification
                or modelId. Metered processing continues until stopped.

        Returns:
            CloudStartResponse: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST",
            f"video-sources/v1/{_segment(source_id)}/jobs",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def list_cloud_video_jobs(
        self, *, active_only: bool | None = None
    ) -> types.CloudJobs:
        """List Workflow jobs.

        Args:
            active_only (bool | None): Set True to exclude terminal jobs.

        Returns:
            CloudJobs: Platform response with original JSON field names.
        """
        response = self._call(
            "GET",
            "video-jobs/v1",
            params=(
                {"activeOnly": str(active_only).lower()}
                if active_only is not None
                else None
            ),
        )
        return response

    async def list_cloud_video_jobs_async(
        self, *, active_only: bool | None = None
    ) -> types.CloudJobs:
        """List Workflow jobs.

        Args:
            active_only (bool | None): Set True to exclude terminal jobs.

        Returns:
            CloudJobs: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET",
            "video-jobs/v1",
            params=(
                {"activeOnly": str(active_only).lower()}
                if active_only is not None
                else None
            ),
        )
        return response

    def get_cloud_video_job(self, job_id: str) -> types.CloudJobResponse:
        """Get a Workflow job.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudJobResponse: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-jobs/v1/{_segment(job_id)}")
        return response

    async def get_cloud_video_job_async(self, job_id: str) -> types.CloudJobResponse:
        """Get a Workflow job.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudJobResponse: Platform response with original JSON field names.
        """
        response = await self._call_async("GET", f"video-jobs/v1/{_segment(job_id)}")
        return response

    def cancel_cloud_video_job(self, job_id: str) -> types.CloudJobResponse:
        """Stop a Workflow job.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudJobResponse: Platform response with original JSON field names.
        """
        response = self._call("POST", f"video-jobs/v1/{_segment(job_id)}/cancel")
        return response

    async def cancel_cloud_video_job_async(self, job_id: str) -> types.CloudJobResponse:
        """Stop a Workflow job.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudJobResponse: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/cancel"
        )
        return response

    def set_cloud_video_job_schedule(
        self, job_id: str, body: types.CloudScheduleRequest
    ) -> types.CloudJobResponse:
        """Set a Workflow job schedule.

        Args:
            job_id (str): Job ID.
            body (CloudScheduleRequest): API JSON fields including schedule.

        Returns:
            CloudJobResponse: Platform response with original JSON field names.
        """
        response = self._call(
            "PUT", f"video-jobs/v1/{_segment(job_id)}/schedule", body=body
        )
        return response

    async def set_cloud_video_job_schedule_async(
        self, job_id: str, body: types.CloudScheduleRequest
    ) -> types.CloudJobResponse:
        """Set a Workflow job schedule.

        Args:
            job_id (str): Job ID.
            body (CloudScheduleRequest): API JSON fields including schedule.

        Returns:
            CloudJobResponse: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "PUT", f"video-jobs/v1/{_segment(job_id)}/schedule", body=body
        )
        return response

    def hold_cloud_preview_job(self, job_id: str) -> types.CloudPreviewHold:
        """Renew a temporary preview owner lease.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudPreviewHold: Platform response with original JSON field names.
        """
        response = self._call("POST", f"video-jobs/v1/{_segment(job_id)}/hold-preview")
        return response

    async def hold_cloud_preview_job_async(self, job_id: str) -> types.CloudPreviewHold:
        """Renew a temporary preview owner lease.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudPreviewHold: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/hold-preview"
        )
        return response

    def watch_cloud_video_job(
        self, job_id: str, body: types.CloudWatchRequest
    ) -> types.CloudWatchGrant:
        """Watch annotated Workflow output.

        Args:
            job_id (str): Job ID.
            body (CloudWatchRequest): API JSON fields including output, sourceIds.

        Returns:
            CloudWatchGrant: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-jobs/v1/{_segment(job_id)}/watch", body=body
        )
        return response

    async def watch_cloud_video_job_async(
        self, job_id: str, body: types.CloudWatchRequest
    ) -> types.CloudWatchGrant:
        """Watch annotated Workflow output.

        Args:
            job_id (str): Job ID.
            body (CloudWatchRequest): API JSON fields including output, sourceIds.

        Returns:
            CloudWatchGrant: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/watch", body=body
        )
        return response

    def subscribe_cloud_video_job_results(
        self, job_id: str
    ) -> types.CloudResultSubscription:
        """Subscribe to live results.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudResultSubscription: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-jobs/v1/{_segment(job_id)}/results/subscribe"
        )
        return response

    async def subscribe_cloud_video_job_results_async(
        self, job_id: str
    ) -> types.CloudResultSubscription:
        """Subscribe to live results.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudResultSubscription: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/results/subscribe"
        )
        return response

    def get_cloud_batch_results(self, job_id: str) -> types.CloudBatchResults:
        """Download completed file results.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudBatchResults: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-jobs/v1/{_segment(job_id)}/results")
        return response

    async def get_cloud_batch_results_async(
        self, job_id: str
    ) -> types.CloudBatchResults:
        """Download completed file results.

        Args:
            job_id (str): Job ID.

        Returns:
            CloudBatchResults: Platform response with original JSON field names.
        """
        response = await self._call_async(
            "GET", f"video-jobs/v1/{_segment(job_id)}/results"
        )
        return response
