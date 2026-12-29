"""Workspace-scoped Cloud Streaming API and live result pages."""

import re
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote, urlsplit
from uuid import uuid4

import requests

from inference_sdk.config import RF_API_BASE_URL
from inference_sdk.http.errors import HTTPClientError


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


def _request(
    method: str,
    url: str,
    *,
    token: str,
    timeout: float,
    body: dict | None = None,
    params: dict | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key

    try:
        response = requests.request(
            method,
            url,
            headers=headers,
            params=params,
            json=body,
            timeout=timeout,
            allow_redirects=False,
        )
    except requests.RequestException:
        # Never attach a prepared request, camera credentials or a grant URL.
        raise CloudStreamingError("Cloud Streaming transport error") from None

    if not 200 <= response.status_code < 300:
        raise CloudStreamingError(
            f"Cloud Streaming request failed (HTTP {response.status_code})",
            status_code=response.status_code,
        )

    try:
        data = response.json()
    except ValueError:
        raise CloudStreamingError("Invalid Cloud Streaming JSON") from None

    if not isinstance(data, dict):
        raise CloudStreamingError("Expected a Cloud Streaming JSON object")

    return data


class CloudStreamingClient:
    """Manage Cloud Streaming on the platform API for one workspace.

    Args:
        api_key (str): Workspace API key or OAuth access token.
        workspace (str): Workspace URL slug.
        timeout (float): Connect and read timeout in seconds for each request.

    Raises:
        ValueError: A required setting is missing or invalid.

    Notes:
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

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        data = _request(
            method,
            f"{self._base}/{path}",
            token=self._api_key,
            timeout=self._timeout,
            **kwargs,
        )
        return data

    def iter_live_results(
        self, job_id: str, *, after: int | None = None
    ) -> Iterator[dict[str, Any]]:
        """Read finite result pages until the job ends or the caller stops.

        Args:
            job_id (str): Job to follow, including replacement jobs.
            after (int | None): Last processed sequence in the current execution.
                Omit to start with the processor's recent events.

        Yields:
            dict: A result envelope with seq and result, or a gap envelope
                with fromSeq and toSeq if the processor discarded events.

        Raises:
            CloudStreamingError: Subscription or polling failed.
            ValueError: The supplied sequence is negative.

        Notes:
            Closing this iterator leaves the job running. Use cancel_cloud_video_job
            to stop processing. Use subscribe_cloud_video_job_results for direct
            WebSocket access, including the processor's full replay window.
        """
        if after is not None and after < 0:
            raise ValueError("after must be a nonnegative sequence")

        cursor = None if after is None else after + 1
        generation = None
        retry_delay = 1
        while True:
            grant = self.subscribe_cloud_video_job_results(job_id)
            if grant.get("ended"):
                successor = grant.get("successorJobId")
                if not successor:
                    return

                job_id = successor
                cursor = generation = None
                time.sleep(1)
                continue

            if grant.get("retryAfterSeconds"):
                time.sleep(grant["retryAfterSeconds"])
                continue

            if (
                generation is not None
                and grant.get("executionGeneration") != generation
            ):
                cursor = None
            generation = grant.get("executionGeneration")

            url = grant.get("pollUrl", "")
            if not isinstance(url, str) or not grant.get("accessToken"):
                raise CloudStreamingError("Missing or invalid live results grant")

            target = urlsplit(url)
            if (
                target.scheme != "https"
                or not target.hostname
                or target.username is not None
            ):
                raise CloudStreamingError("Missing or invalid live results grant")

            # A stopped job may keep returning an empty page. Periodically
            # refresh the subscription even if the processor has no errors.
            refresh_at = time.monotonic() + 60
            while time.monotonic() < refresh_at:
                try:
                    page = _request(
                        "GET",
                        url,
                        token=grant["accessToken"],
                        timeout=self._timeout,
                        params={"cursor": cursor} if cursor is not None else None,
                    )
                except CloudStreamingError as exc:
                    if exc.status_code not in (401, 403, 404, 429, 502, 503, 504):
                        raise
                    # A grant expires or its processor changes. Ask the platform
                    # for a fresh one, retaining the cursor for this execution.
                    time.sleep(max(5 if exc.status_code == 429 else 1, retry_delay))
                    retry_delay = min(30, retry_delay * 2)
                    break

                retry_delay = 1
                events = page.get("events")
                next_cursor = page.get("cursor")
                if (
                    not isinstance(events, list)
                    or not isinstance(next_cursor, int)
                    or next_cursor < len(events)
                ):
                    raise CloudStreamingError("Invalid live results page")

                first = next_cursor - len(events)
                if cursor is not None and first > cursor:
                    yield {"type": "gap", "fromSeq": cursor, "toSeq": first - 1}

                for sequence, event in enumerate(events, start=first):
                    yield {"type": "result", "seq": sequence, "result": event}

                cursor = next_cursor
                time.sleep(1)

    def list_cloud_video_sources(
        self, *, include_temporary: bool | None = None
    ) -> dict[str, Any]:
        """List Cloud Streaming sources.

        Args:
            include_temporary (bool | None): Include workspace temporary sessions.

        Returns:
            dict: Platform response with original JSON field names.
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

    def get_cloud_workflow_interface(self, workflow_url: str) -> dict[str, Any]:
        """Inspect a Workflow interface.

        Args:
            workflow_url (str): Saved Workflow slug.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "GET",
            "video-sources/v1/workflow-interface",
            params={"workflowUrl": workflow_url},
        )
        return response

    def get_cloud_pull_capabilities(self) -> dict[str, Any]:
        """Check whether cameras can be added by URL.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("GET", "video-sources/v1/pull/capabilities")
        return response

    def create_cloud_pull_source(
        self, body: dict[str, Any], *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Add a camera by URL.

        Args:
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (dict): API JSON fields including name, url, username.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            "video-sources/v1/pull",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def get_cloud_pull_source(self, source_id: str) -> dict[str, Any]:
        """Get a camera added by URL.

        Args:
            source_id (str): Source ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-sources/v1/{_segment(source_id)}/pull")
        return response

    def update_cloud_pull_source(
        self, source_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Edit or retest a camera added by URL.

        Args:
            source_id (str): Source ID.
            body (dict): API JSON fields including name, url, username.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "PATCH", f"video-sources/v1/{_segment(source_id)}/pull", body=body
        )
        return response

    def create_cloud_temporary_source(
        self, body: dict[str, Any] | None = None, *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Allocate a temporary source.

        Args:
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (dict): API JSON fields including name, cell.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            "video-sources/v1/temporary",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def stop_cloud_temporary_source(self, source_id: str) -> dict[str, Any]:
        """End a temporary source session.

        Args:
            source_id (str): Source ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/{_segment(source_id)}/stop-session"
        )
        return response

    def preview_cloud_video_source(
        self, source_id: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Preview raw source video.

        Args:
            source_id (str): Source ID.
            body (dict): API JSON fields including cell.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/{_segment(source_id)}/preview", body=body
        )
        return response

    def create_cloud_source_recording(
        self, source_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Record source video.

        Args:
            source_id (str): Source ID.
            body (dict): API JSON fields including durationSeconds.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/{_segment(source_id)}/recordings", body=body
        )
        return response

    def list_cloud_source_recordings(self, source_id: str) -> dict[str, Any]:
        """List source recordings.

        Args:
            source_id (str): Source ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "GET", f"video-sources/v1/{_segment(source_id)}/recordings"
        )
        return response

    def get_cloud_source_recording(
        self, source_id: str, recording_id: str
    ) -> dict[str, Any]:
        """Get a source recording.

        Args:
            source_id (str): Source ID.
            recording_id (str): Recording ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "GET",
            f"video-sources/v1/{_segment(source_id)}/recordings/{_segment(recording_id)}",
        )
        return response

    def cancel_cloud_source_recording(
        self, source_id: str, recording_id: str
    ) -> dict[str, Any]:
        """Cancel a source recording.

        Args:
            source_id (str): Source ID.
            recording_id (str): Recording ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/{_segment(source_id)}/recordings/{_segment(recording_id)}/cancel",
        )
        return response

    def list_cloud_stream_groups(self) -> dict[str, Any]:
        """List stream groups.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("GET", "video-sources/v1/groups")
        return response

    def create_cloud_stream_group(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create a stream group.

        Args:
            body (dict): API JSON fields including name, sourceIds.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("POST", "video-sources/v1/groups", body=body)
        return response

    def get_cloud_stream_group(self, group_id: str) -> dict[str, Any]:
        """Get a stream group.

        Args:
            group_id (str): Group ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-sources/v1/groups/{_segment(group_id)}")
        return response

    def rename_cloud_stream_group(
        self, group_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Rename a stream group.

        Args:
            group_id (str): Group ID.
            body (dict): API JSON fields including name.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "PATCH", f"video-sources/v1/groups/{_segment(group_id)}", body=body
        )
        return response

    def delete_cloud_stream_group(self, group_id: str) -> dict[str, Any]:
        """Delete a stream group.

        Args:
            group_id (str): Group ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("DELETE", f"video-sources/v1/groups/{_segment(group_id)}")
        return response

    def add_cloud_stream_group_sources(
        self, group_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Add sources to a stream group.

        Args:
            group_id (str): Group ID.
            body (dict): API JSON fields including sourceIds.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-sources/v1/groups/{_segment(group_id)}/sources", body=body
        )
        return response

    def remove_cloud_stream_group_sources(
        self, group_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Remove sources from a stream group.

        Args:
            group_id (str): Group ID.
            body (dict): API JSON fields including sourceIds.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/groups/{_segment(group_id)}/sources/remove",
            body=body,
        )
        return response

    def create_cloud_stream_group_job(
        self, group_id: str, body: dict[str, Any], *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Start a Workflow job on a stream group.

        Args:
            group_id (str): Group ID.
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (dict): Choose one of workflowUrl, workflowSpecification
                or modelId. Metered processing continues until stopped.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/groups/{_segment(group_id)}/jobs",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def create_cloud_video_job(
        self,
        source_id: str,
        body: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Start a Workflow job.

        Args:
            source_id (str): Source ID.
            idempotency_key (str | None): Reuse for retries. Defaults to a fresh UUID.
            body (dict): Choose one of workflowUrl, workflowSpecification
                or modelId. Metered processing continues until stopped.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST",
            f"video-sources/v1/{_segment(source_id)}/jobs",
            idempotency_key=_key(idempotency_key),
            body=body,
        )
        return response

    def list_cloud_video_jobs(
        self, *, active_only: bool | None = None
    ) -> dict[str, Any]:
        """List Workflow jobs.

        Args:
            active_only (bool | None): Set True to exclude terminal jobs.

        Returns:
            dict: Platform response with original JSON field names.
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

    def get_cloud_video_job(self, job_id: str) -> dict[str, Any]:
        """Get a Workflow job.

        Args:
            job_id (str): Job ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-jobs/v1/{_segment(job_id)}")
        return response

    def cancel_cloud_video_job(self, job_id: str) -> dict[str, Any]:
        """Stop a Workflow job.

        Args:
            job_id (str): Job ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("POST", f"video-jobs/v1/{_segment(job_id)}/cancel")
        return response

    def set_cloud_video_job_schedule(
        self, job_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Set a Workflow job schedule.

        Args:
            job_id (str): Job ID.
            body (dict): API JSON fields including schedule.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "PUT", f"video-jobs/v1/{_segment(job_id)}/schedule", body=body
        )
        return response

    def hold_cloud_preview_job(self, job_id: str) -> dict[str, Any]:
        """Renew a temporary preview owner lease.

        Args:
            job_id (str): Job ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("POST", f"video-jobs/v1/{_segment(job_id)}/hold-preview")
        return response

    def watch_cloud_video_job(
        self, job_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Watch annotated Workflow output.

        Args:
            job_id (str): Job ID.
            body (dict): API JSON fields including output, sourceIds.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-jobs/v1/{_segment(job_id)}/watch", body=body
        )
        return response

    def subscribe_cloud_video_job_results(self, job_id: str) -> dict[str, Any]:
        """Subscribe to live results.

        Args:
            job_id (str): Job ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call(
            "POST", f"video-jobs/v1/{_segment(job_id)}/results/subscribe"
        )
        return response

    def get_cloud_batch_results(self, job_id: str) -> dict[str, Any]:
        """Download completed file results.

        Args:
            job_id (str): Job ID.

        Returns:
            dict: Platform response with original JSON field names.
        """
        response = self._call("GET", f"video-jobs/v1/{_segment(job_id)}/results")
        return response
