"""Live inference on Cloud Streaming sources."""

import asyncio
import inspect
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import AsyncExitStack, aclosing
from enum import Enum
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit
from uuid import uuid4

import aiohttp
import requests
from yarl import URL

from inference_sdk import cloud_streaming_types as types
from inference_sdk.config import RF_API_BASE_URL
from inference_sdk.http.client import wrap_errors, wrap_errors_async
from inference_sdk.http.errors import HTTPClientError
from inference_sdk.http.utils.executors import _get_thread_local_requests_session

if TYPE_CHECKING:
    from inference_sdk.webrtc import WebcamSource


class ResultsTransport(str, Enum):
    """Delivery mode for Cloud Streaming predictions."""

    WEBSOCKET = "websocket"
    POLLING = "polling"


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
        raise _Disconnected("Cloud Streaming transport error") from None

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
    options.update(await _proxy_options(url))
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
        raise _Disconnected("Cloud Streaming transport error") from None

    return result


class _Disconnected(CloudStreamingError):
    """Transient transport failure or stale connection."""


async def _proxy_options(url) -> dict:
    # Match requests' HTTPS_PROXY / NO_PROXY handling without letting .netrc
    # replace the explicit Bearer credential. Never pass the signed query.
    try:
        origin = URL(url).origin().with_scheme("https")
        proxies = await asyncio.to_thread(
            requests.utils.get_environ_proxies, str(origin)
        )
        proxy = requests.utils.select_proxy(str(origin), proxies)
    except (ValueError, OSError):
        raise CloudStreamingError("Invalid Cloud Streaming URL or proxy") from None

    return {"proxy": proxy} if proxy else {}


def _transient(error: CloudStreamingError) -> bool:
    status = error.status_code or 0
    return (
        isinstance(error, _Disconnected) or status in (408, 429) or 500 <= status < 600
    )


async def _retry(operation, *, attempts=3, attempt_timeout=None):
    for attempt in range(attempts):
        try:
            async with asyncio.timeout(attempt_timeout):
                result = await operation()
            return result
        except TimeoutError:
            error = _Disconnected("Cloud Streaming request timed out")
        except CloudStreamingError as exc:
            error = exc

        if not _transient(error) or attempt + 1 == attempts:
            raise error

        await asyncio.sleep(5 if error.status_code == 429 else 2**attempt)


async def _finish(awaitable):
    """Defer even repeated cancellation until a bounded critical operation finishes."""
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True

    result = task.result()
    if cancelled:
        raise asyncio.CancelledError

    return result


def _field(data, name, expected=str):
    value = data.get(name) if isinstance(data, dict) else None
    if not isinstance(value, expected) or (expected is str and not value):
        raise CloudStreamingError(f"Invalid Cloud Streaming response field {name}")

    return value


async def _release(operation, resource_id, *, resource):
    try:
        await _retry(lambda: operation(resource_id))
    except CloudStreamingError as exc:
        raise CloudStreamingError(
            f"Could not release {resource} {resource_id}. The preview may still be running. "
            "Check Cloud Streaming in the dashboard.",
            status_code=exc.status_code,
        ) from exc


async def _reject_redirect(session, context, params):
    # Never forward a results grant to a redirect target.
    raise CloudStreamingError(
        "Unexpected live results redirect", status_code=params.response.status
    )


class _Feed:
    """Subscription and cursor state shared by blocking and async readers."""

    def __init__(
        self, job_id: str, *, after: int | None, transport: ResultsTransport | str
    ):
        self.transport = ResultsTransport(transport)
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
                if grant.get("state") == "error":
                    raise CloudStreamingError("Cloud Streaming job failed")
                self.ended = True
                return 0

            self.job_id = successor
            self.cursor = self.generation = None
            self.failures = 0
            return 1

        if grant.get("retryAfterSeconds"):
            delay = grant["retryAfterSeconds"]
            if not isinstance(delay, (int, float)) or delay < 0:
                raise CloudStreamingError("Invalid live results retry delay")

            return delay

        generation = grant.get("executionGeneration")
        if self.generation is not None and generation != self.generation:
            self.cursor = None

        self.generation = generation
        socket = self.transport is ResultsTransport.WEBSOCKET
        url = grant.get("eventsUrl" if socket else "pollUrl")
        token = grant.get("accessToken")
        if not isinstance(url, str) or not isinstance(token, str) or not token:
            raise CloudStreamingError("Missing or invalid live results grant")

        try:
            target = urlsplit(url)
        except ValueError:
            raise CloudStreamingError("Invalid live results URL") from None

        if (
            target.scheme != ("wss" if socket else "https")
            or not target.hostname
            or target.username is not None
            or target.fragment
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

    def retry_delay(self, error: CloudStreamingError, *, subscribing=False) -> int:
        # Refresh an expired processor grant, but fail fast on workspace auth errors.
        if not _transient(error) and (
            subscribing or error.status_code not in (401, 403, 404)
        ):
            raise error

        self.failures += 1
        if self.failures >= 5:
            raise CloudStreamingError(
                f"Live results {self.transport.value} failed 5 consecutive times. "
                "Check job status and access before resubscribing.",
                status_code=error.status_code,
            ) from error

        delay = max(5 if error.status_code == 429 else 1, 2 ** (self.failures - 1))
        return delay

    async def websocket(self, timeout: float) -> AsyncIterator[types.CloudEvent]:
        """Read one grant. The caller subscribes again after every disconnect."""
        try:
            url = URL(self.url, encoded=True)
            if self.cursor is not None:
                url = url.update_query(after=self.cursor - 1)
        except ValueError:
            raise CloudStreamingError("Invalid live results URL") from None

        trace = aiohttp.TraceConfig()
        trace.on_request_redirect.append(_reject_redirect)
        try:
            proxy = await _proxy_options(url)
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout), trace_configs=[trace]
            ) as client, client.ws_connect(
                url,
                headers={"Authorization": f"Bearer {self.token}"},
                heartbeat=20,
                **proxy,
            ) as ws:
                opening = await ws.receive(timeout=timeout)
                if opening.type != aiohttp.WSMsgType.TEXT:
                    raise _Disconnected("Live results closed before handshake")
                hello = opening.json()
                if (
                    not isinstance(hello, dict)
                    or hello.get("type") != "hello"
                    or hello.get("protocol") != 1
                    or type(hello.get("nextSeq")) is not int
                    or hello["nextSeq"] < 0
                    or hello.get("jobId") != self.job_id
                ):
                    raise CloudStreamingError("Unexpected live results handshake")

                if (
                    self.generation is not None
                    and hello.get("executionGeneration") != self.generation
                ):
                    raise _Disconnected("Live results execution changed")

                # Preserve replay even if the connection drops before the first result.
                if self.cursor is None:
                    self.cursor = hello["nextSeq"]

                received = False
                async for message in ws:
                    if message.type == aiohttp.WSMsgType.ERROR:
                        raise _Disconnected("Live results interrupted")
                    if message.type != aiohttp.WSMsgType.TEXT:
                        raise CloudStreamingError("Expected a live results text frame")
                    event = message.json()
                    if not isinstance(event, dict):
                        raise CloudStreamingError("Invalid live result")
                    if event.get("type") == "end":
                        if event.get("reason") == "error":
                            raise CloudStreamingError("Cloud Streaming job failed")
                        return
                    if (
                        event.get("type") == "result"
                        and isinstance(event.get("seq"), int)
                        and isinstance(event.get("result"), dict)
                    ):
                        self.cursor = event["seq"] + 1
                    elif (
                        event.get("type") == "gap"
                        and isinstance(event.get("fromSeq"), int)
                        and isinstance(event.get("toSeq"), int)
                    ):
                        self.cursor = event["toSeq"] + 1
                    else:
                        raise CloudStreamingError("Invalid live result")
                    received = True
                    self.failures = 0
                    yield {
                        **event,
                        "jobId": self.job_id,
                        "executionGeneration": self.generation,
                    }
                if not received or ws.exception() is not None:
                    raise _Disconnected("Live results interrupted")
        except aiohttp.WSServerHandshakeError as exc:
            raise CloudStreamingError(
                "Live results handshake failed", status_code=exc.status
            ) from None
        except (aiohttp.ClientError, TimeoutError):
            raise _Disconnected("Live results disconnected") from None
        except (ValueError, TypeError):
            raise CloudStreamingError("Invalid live results message") from None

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
    """Run bounded live inference on a camera or consume an existing job.

    Args:
        api_key (str): Workspace credential. Keep this on a trusted host.
        workspace (str): Workspace URL slug for the Workflow and camera.
        timeout (float): HTTP timeout in seconds.

    Raises:
        ValueError: The workspace, key or timeout is invalid.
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

    def stream(
        self,
        source: "str | WebcamSource",
        *,
        workflow: str | dict[str, Any] | None = None,
        model_id: str | None = None,
        workflow_parameters: dict[str, Any] | None = None,
        video_output: str | None = None,
        results_transport: ResultsTransport | str = ResultsTransport.WEBSOCKET,
    ) -> "CloudStreamingSession":
        """Prepare a metered, single-camera preview without opening the camera yet.

        Args:
            results_transport (ResultsTransport | str): WebSocket (default) or HTTP polling.
            source (str | WebcamSource): Connected camera ID or local webcam.
            workflow (str | dict | None): Saved Workflow slug or inline specification.
            model_id (str | None): Model to run instead of a Workflow.
            workflow_parameters (dict | None): Named Workflow inputs.
            video_output (str | None): Workflow image output for frame callbacks.
                Omit for the default visualization.

        Returns:
            CloudStreamingSession: A single-use session with run and run_async.

        Raises:
            ValueError: Exactly one Workflow or model must be supplied.
        """
        if (workflow is None) == (model_id is None) or not (workflow or model_id):
            raise ValueError("Provide exactly one nonempty workflow or model_id")

        body: types.CloudCreateJobRequest = {"purpose": "preview", "autoSize": True}
        if model_id is not None:
            if video_output is not None or workflow_parameters is not None:
                raise ValueError("Model sessions use the model's default outputs")

            body["modelId"] = model_id
        else:
            if isinstance(workflow, str):
                body["workflowUrl"] = workflow
            elif isinstance(workflow, dict):
                body["workflowSpecification"] = workflow
            else:
                raise ValueError("Expected a Workflow slug or specification")

            if workflow_parameters is not None:
                body["workflowParameters"] = workflow_parameters
            if video_output is not None:
                body["imageOutput"] = video_output

        session = CloudStreamingSession(
            self,
            source=source,
            body=body,
            results_transport=ResultsTransport(results_transport),
        )
        return session

    def iter_live_results(
        self,
        job_id: str,
        *,
        after: int | None = None,
        results_transport: ResultsTransport | str = ResultsTransport.WEBSOCKET,
    ) -> Iterator[types.CloudEvent]:
        """Read predictions until the job ends or the caller stops.

        Args:
            job_id (str): Job to follow, including replacement jobs.
            after (int | None): Last processed sequence in the current execution.
                Without a cursor, WebSocket starts live and polling includes recent results.
            results_transport (ResultsTransport | str): WebSocket (default) or HTTP polling.

        Yields:
            dict: A result envelope with seq and result, or a gap envelope
                with fromSeq and toSeq if the processor discarded events. Both
                include jobId and executionGeneration (None for older jobs).

        Raises:
            CloudStreamingError: Subscription or result delivery failed.
            ValueError: The supplied sequence is negative.

        Notes:
            Closing this iterator leaves the job running. To stop a preview that
            you started with stream(), close its owning session.
        """
        feed = _Feed(job_id, after=after, transport=results_transport)
        if feed.transport is ResultsTransport.WEBSOCKET:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise RuntimeError("Use iter_live_results_async inside an event loop")

            with asyncio.Runner(loop_factory=asyncio.new_event_loop) as runner:
                reader = self.iter_live_results_async(
                    job_id, after=after, results_transport=feed.transport
                )
                try:
                    while True:
                        event = runner.run(anext(reader, None))
                        if event is None:
                            return
                        yield event
                finally:
                    runner.run(reader.aclose())

        while True:
            try:
                grant = self._subscribe_cloud_video_job_results(feed.job_id)
            except CloudStreamingError as exc:
                time.sleep(feed.retry_delay(exc, subscribing=True))
                continue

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
        self,
        job_id: str,
        *,
        after: int | None = None,
        results_transport: ResultsTransport | str = ResultsTransport.WEBSOCKET,
    ) -> AsyncIterator[types.CloudEvent]:
        """Read predictions until the job ends or the caller stops.

        Args:
            job_id (str): Job to follow, including replacement jobs.
            after (int | None): Last processed sequence in the current execution.
                Without a cursor, WebSocket starts live and polling includes recent results.
            results_transport (ResultsTransport | str): WebSocket (default) or HTTP polling.

        Yields:
            dict: A result envelope with seq and result, or a gap envelope
                with fromSeq and toSeq if the processor discarded events. Both
                include jobId and executionGeneration (None for older jobs).

        Raises:
            CloudStreamingError: Subscription or result delivery failed.
            ValueError: The supplied sequence is negative.

        Notes:
            Closing this iterator leaves the job running. To stop a preview that
            you started with stream(), close its owning session.
        """
        feed = _Feed(job_id, after=after, transport=results_transport)
        while True:
            try:
                grant = await self._subscribe_cloud_video_job_results_async(feed.job_id)
            except CloudStreamingError as exc:
                await asyncio.sleep(feed.retry_delay(exc, subscribing=True))
                continue

            delay = feed.accept(grant)
            if feed.ended:
                return

            if delay:
                await asyncio.sleep(delay)
                continue

            if feed.transport is ResultsTransport.WEBSOCKET:
                try:
                    async with aclosing(feed.websocket(self._timeout)) as messages:
                        async for event in messages:
                            yield event
                except CloudStreamingError as exc:
                    await asyncio.sleep(feed.retry_delay(exc))
                else:
                    await asyncio.sleep(1)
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

    async def _create_cloud_temporary_source_async(
        self,
        body: types.CloudTemporarySourceRequest | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudTemporarySourceGrant:
        key = _key(idempotency_key)
        response = await _retry(
            lambda: self._call_async(
                "POST", "video-sources/v1/temporary", idempotency_key=key, body=body
            ),
            attempts=2,
        )
        return response

    async def _stop_cloud_temporary_source_async(
        self, source_id: str
    ) -> types.CloudStopSession:
        response = await self._call_async(
            "POST", f"video-sources/v1/{_segment(source_id)}/stop-session"
        )
        return response

    async def _create_cloud_video_job_async(
        self,
        source_id: str,
        body: types.CloudCreateJobRequest,
        *,
        idempotency_key: str | None = None,
    ) -> types.CloudStartResponse:
        key = _key(idempotency_key)
        response = await _retry(
            lambda: self._call_async(
                "POST",
                f"video-sources/v1/{_segment(source_id)}/jobs",
                idempotency_key=key,
                body=body,
            ),
            attempts=2,
        )
        return response

    async def _get_cloud_video_job_async(self, job_id: str) -> types.CloudJobResponse:
        response = await self._call_async("GET", f"video-jobs/v1/{_segment(job_id)}")
        return response

    async def _cancel_cloud_video_job_async(
        self, job_id: str
    ) -> types.CloudJobResponse:
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/cancel"
        )
        return response

    async def _hold_cloud_preview_job_async(
        self, job_id: str
    ) -> types.CloudPreviewHold:
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/hold-preview"
        )
        return response

    async def _watch_cloud_video_job_async(
        self, job_id: str, body: types.CloudWatchRequest
    ) -> types.CloudWatchGrant:
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/watch", body=body
        )
        return response

    def _subscribe_cloud_video_job_results(
        self, job_id: str
    ) -> types.CloudResultSubscription:
        response = self._call(
            "POST", f"video-jobs/v1/{_segment(job_id)}/results/subscribe"
        )
        return response

    async def _subscribe_cloud_video_job_results_async(
        self, job_id: str
    ) -> types.CloudResultSubscription:
        response = await self._call_async(
            "POST", f"video-jobs/v1/{_segment(job_id)}/results/subscribe"
        )
        return response


class CloudStreamingSession:
    """One metered preview, constructed by CloudStreamingClient.stream.

    Register callbacks before calling run or run_async. Callbacks may be plain
    functions or coroutines. Video and predictions arrive independently. Their
    timestamps and sequence numbers must not be interpreted as matching IDs.
    """

    def __init__(
        self,
        client: CloudStreamingClient,
        *,
        source: "str | WebcamSource",
        body: types.CloudCreateJobRequest,
        results_transport: ResultsTransport,
    ):
        self._results_transport = results_transport
        if isinstance(source, str):
            _segment(source)
        else:
            from inference_sdk.webrtc import WebcamSource

            if not isinstance(source, WebcamSource):
                raise TypeError("Pass a connected camera ID or WebcamSource")

        self._source = source
        self._client = client
        self._body = body
        self._data_handlers: list[tuple[str | None, Callable]] = []
        self._frame_handlers: list[Callable] = []
        self._close_requested = threading.Event()
        self._stop = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self.job_id: str | None = None

    def on_data(self, field: str | None = None) -> Callable:
        """Register a handler for Workflow outputs and result metadata.

        Args:
            field (str | None): Output key or None for all outputs.

        Returns:
            Callable: Decorator for a function accepting data and the result event.
        """

        def register(handler: Callable) -> Callable:
            self._data_handlers.append((field, handler))
            return handler

        return register

    def on_frame(self, handler: Callable) -> Callable:
        """Receive processed video using the optional WebRTC dependencies.

        Args:
            handler (Callable): Callback receiving a BGR array and video timestamp metadata.

        Returns:
            Callable: The registered callback.
        """
        self._frame_handlers.append(handler)
        return handler

    def close(self) -> None:
        """Request shutdown. Cleanup finishes before run or run_async returns."""
        # A buffered results page can dispatch without yielding to the event loop.
        self._close_requested.set()
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._stop.set)
        else:
            self._stop.set()

    def run(self) -> None:
        """Block until the session closes. In an async application use run_async."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.run_async())
            return

        raise RuntimeError("Use await session.run_async() inside an event loop")

    async def run_async(self) -> None:
        """Run inference and release the session on exit, error or cancellation.

        Raises:
            RuntimeError: A session was reused.
            CloudStreamingError: The preview, publishing or playback failed.
        """
        if self._started:
            raise RuntimeError("Create a fresh session for each preview")

        self._started = True
        if self._close_requested.is_set():
            return

        if self._frame_handlers or not isinstance(self._source, str):
            try:
                from inference_sdk import _cloud_media  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "Install inference-sdk[webrtc] for webcam input or video playback"
                ) from exc

        self._loop = asyncio.get_running_loop()
        stack = AsyncExitStack()
        try:
            await _until_first(self._run(stack), self._stop.wait())
        finally:
            self._loop = None
            # Shutdown must never race the requests that stop a metered preview.
            await _finish(stack.aclose())

    async def _acquire(self, stack, request, key, release, *, resource):
        async def register():
            result = await request
            resource_id = key(result)
            stack.push_async_callback(_release, release, resource_id, resource=resource)
            return result

        # Register ownership before propagating cancellation to the caller.
        return await _finish(register())

    async def _run(self, stack) -> None:
        if self._close_requested.is_set():
            return

        if isinstance(self._source, str):
            await self._process(stack, self._source, temporary=False)
            return

        from inference_sdk import _cloud_media as media

        grant = await self._acquire(
            stack,
            self._client._create_cloud_temporary_source_async(
                {"name": "Inference SDK webcam"}
            ),
            lambda g: _field(g, "sourceId"),
            self._client._stop_cloud_temporary_source_async,
            resource="temporary source",
        )
        peer = media._peer()
        stack.push_async_callback(self._source.cleanup)
        stack.push_async_callback(peer.close)
        await media._publish(peer, self._source, _field(grant, "whipUrl"))
        await media._connected(peer)
        await _until_first(
            self._process(stack, grant["sourceId"], temporary=True),
            media._monitor(peer),
        )

    async def _process(self, stack, source_id: str, *, temporary: bool) -> None:
        if self._close_requested.is_set():
            return

        job = await self._acquire(
            stack,
            self._client._create_cloud_video_job_async(source_id, self._body),
            lambda r: _field(_field(r, "job", dict), "id"),
            self._client._cancel_cloud_video_job_async,
            resource="job",
        )
        self.job_id = job["job"]["id"]
        readers = [self._results(self.job_id)]
        if temporary:
            readers.append(self._hold(self.job_id))
        if self._frame_handlers:

            async def playback():
                await self._video(self.job_id)
                # A normal end of video must not discard buffered predictions.
                await asyncio.Future()

            readers.append(playback())

        await _until_first(*readers)

    async def _results(self, job_id: str) -> None:
        async with aclosing(
            self._client.iter_live_results_async(
                job_id, results_transport=self._results_transport
            )
        ) as reader:
            async for event in reader:
                if self._close_requested.is_set():
                    return

                if event["type"] == "gap":
                    continue

                outputs = _field(event.get("result"), "outputs", dict)
                for field, callback in self._data_handlers:
                    if field is None or field in outputs:
                        await _invoke(
                            callback,
                            outputs if field is None else outputs[field],
                            event,
                        )
                        if self._close_requested.is_set():
                            return

    async def _hold(self, job_id: str) -> None:
        while True:
            await asyncio.sleep(30)
            response = await _retry(
                lambda: self._client._hold_cloud_preview_job_async(job_id),
                attempt_timeout=5,
            )
            if not _field(response, "held", bool):
                raise CloudStreamingError("Temporary preview lease ended")

    async def _video(self, job_id: str) -> None:
        from inference_sdk import _cloud_media as media

        async def job_state():
            response = await _retry(
                lambda: self._client._get_cloud_video_job_async(job_id)
            )
            state = _field(_field(response, "job", dict), "state")
            if state == "error":
                raise CloudStreamingError("Cloud Streaming job failed")
            return state

        terminal = {"cancelled", "completed", "stopped"}
        while (state := await job_state()) != "running":
            if state in terminal:
                return

            await asyncio.sleep(1)

        async def watch():
            # Three five-second attempts plus two rate-limit waits fit between
            # the 30-second refresh and the 60-second playback lease expiry.
            grant = await _retry(
                lambda: self._client._watch_cloud_video_job_async(
                    job_id, {"output": self._body.get("imageOutput")}
                ),
                attempt_timeout=5,
            )
            return _field(grant, "whepUrl")

        async def renew():
            while True:
                await asyncio.sleep(30)
                try:
                    await watch()
                except CloudStreamingError:
                    if await job_state() in terminal:
                        return
                    raise

        async def play_once(*, reconnecting: bool) -> bool:
            """Return False if the job finished before playback could start."""
            # The processor may still be starting the selected video output.
            for attempt in range(6):
                peer = media._peer()
                try:
                    url = None
                    try:
                        url = await watch()
                        track = await media._play(peer, url)
                    except CloudStreamingError as exc:
                        # A job can finish during backoff. Only confirmed completion
                        # lets the results reader drain after a rejected reconnect.
                        if reconnecting and await job_state() in terminal:
                            return False
                        if url is None:
                            # watch() already retried transient grant failures.
                            raise
                        if exc.status_code in (404, 409, 503):
                            if attempt == 5:
                                raise
                        elif not _transient(exc) or attempt >= 2:
                            raise

                        await asyncio.sleep(5 if exc.status_code == 429 else 2)
                        continue

                    await self._deliver_frames(track)
                    return True
                finally:
                    await peer.close()

        async def consume():
            # A track can end independently of its metered preview. Bound the
            # total reconnects even if each new peer delivers a few frames.
            for attempt in range(3):
                if not await play_once(reconnecting=attempt > 0):
                    return
                if self._close_requested.is_set() or await job_state() in terminal:
                    return

                if attempt == 2:
                    raise CloudStreamingError("Lost processed video playback")

                await asyncio.sleep(2)

        await _until_first(consume(), renew())

    async def _deliver_frames(self, track) -> None:
        from aiortc.mediastreams import MediaStreamError

        # Drain the decoder while async handlers run. Only the newest frame waits.
        pending = asyncio.Queue(maxsize=1)

        async def receive():
            while True:
                try:
                    async with asyncio.timeout(30):
                        frame = await track.recv()
                except (MediaStreamError, TimeoutError):
                    return
                if pending.full():
                    pending.get_nowait()
                pending.put_nowait(frame)

        async def dispatch():
            while True:
                frame = await pending.get()
                image = frame.to_ndarray(format="bgr24")
                for callback in self._frame_handlers:
                    if self._close_requested.is_set():
                        return

                    await _invoke(callback, image, {"time": frame.time})

        await _until_first(receive(), dispatch())


async def _invoke(callback, data, metadata):
    result = callback(data, metadata)
    if inspect.isawaitable(result):
        await result


async def _until_first(*coroutines) -> None:
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()

        results = await _finish(asyncio.gather(*tasks, return_exceptions=True))
        for result in results:
            if isinstance(result, BaseException) and not isinstance(
                result, asyncio.CancelledError
            ):
                raise result
