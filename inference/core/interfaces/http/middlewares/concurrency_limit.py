import asyncio
import threading
import time
from typing import Optional

from prometheus_client import REGISTRY, Counter, Gauge, Histogram
from prometheus_client.registry import CollectorRegistry
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from inference.core.logger import logger

# Up to the default queue timeout of 30 seconds; longer waits land in +Inf.
QUEUE_WAIT_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0)
QUEUE_WAIT_OUTCOMES = ("acquired", "rejected", "cancelled")
REJECTION_REASONS = ("queue_timeout", "queue_disabled")

EXEMPT_PATHS = frozenset(
    {
        "/",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/info",
        "/healthz",
        "/readiness",
        "/metrics",
        "/logs",
    }
)


class ConcurrencyLimitMetrics:
    """Prometheus metrics of the concurrent request limit.

    The limit applies to each uvicorn worker. The gauges use the ``livesum``
    multiprocess mode, so with ``PROMETHEUS_MULTIPROC_DIR`` set ``/metrics``
    reports the sum over the live workers.

    The ``outcome`` label of ``inference_request_queue_wait_seconds`` is
    ``acquired`` (the request got a slot), ``rejected`` (it got 503) or
    ``cancelled`` (the server task running the request was cancelled while it
    waited). A client disconnect is not detected while waiting, because the
    limiter leaves ``receive`` unread: that request still takes a slot when
    one frees and is recorded as ``acquired``.

    Args:
        registry: Registry to create the metrics in.
    """

    def __init__(self, registry: CollectorRegistry) -> None:
        self.limit = Gauge(
            "inference_concurrency_limit",
            "Number of requests allowed to execute at once.",
            multiprocess_mode="livesum",
            registry=registry,
        )
        self.in_flight = Gauge(
            "inference_requests_in_flight",
            "Number of requests holding a concurrency limit slot.",
            multiprocess_mode="livesum",
            registry=registry,
        )
        self.queued = Gauge(
            "inference_requests_queued",
            "Number of requests waiting for a concurrency limit slot.",
            multiprocess_mode="livesum",
            registry=registry,
        )
        self.queue_wait = Histogram(
            "inference_request_queue_wait_seconds",
            "Time a request waited for a concurrency limit slot.",
            labelnames=["outcome"],
            buckets=QUEUE_WAIT_BUCKETS,
            registry=registry,
        )
        self.rejected = Counter(
            "inference_requests_rejected",
            "Requests rejected with 503 by the concurrency limit.",
            labelnames=["reason"],
            registry=registry,
        )
        # A worker that reuses a dead worker's PID opens its gauge file and
        # would inherit the dead worker's values.
        self.in_flight.set(0)
        self.queued.set(0)
        # Export every series from the start, so increase() sees the first event.
        for outcome in QUEUE_WAIT_OUTCOMES:
            self.queue_wait.labels(outcome=outcome)
        for reason in REJECTION_REASONS:
            self.rejected.labels(reason=reason)


_default_metrics: Optional[ConcurrencyLimitMetrics] = None
_default_metrics_lock = threading.Lock()


def get_default_metrics() -> ConcurrencyLimitMetrics:
    """Return the concurrency limit metrics in the global Prometheus registry.

    They are created on first use, so that in multiprocess mode the
    multiprocess folder already exists (the instrumentator creates it).

    Returns:
        The metrics shared by every middleware in the process.
    """
    global _default_metrics
    with _default_metrics_lock:
        if _default_metrics is None:
            _default_metrics = ConcurrencyLimitMetrics(registry=REGISTRY)

    return _default_metrics


class ConcurrencyLimitMiddleware:
    """Caps concurrently executing HTTP requests, queueing the excess.

    Pure ASGI, so a waiting request leaves its body unread in the socket and the
    slot is held until the response is fully sent. Requests that cannot get a
    slot within the queue timeout receive 503.

    Args:
        app: Wrapped ASGI application.
        max_concurrent_requests: Number of requests allowed to execute at once.
        queue_timeout: Seconds a request waits for a slot; 0 rejects immediately.
        metrics: Prometheus metrics to record to. Defaults to the metrics in the
            global registry, which ``/metrics`` serves.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_concurrent_requests: int,
        queue_timeout: float,
        metrics: Optional[ConcurrencyLimitMetrics] = None,
    ) -> None:
        self.app = app
        self._max_concurrent_requests = max_concurrent_requests
        self._queue_timeout = queue_timeout
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._metrics = metrics if metrics is not None else get_default_metrics()
        self._metrics.limit.set(max_concurrent_requests)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] == "OPTIONS"
            or self._is_exempt(scope=scope)
        ):
            await self.app(scope, receive, send)
            return None

        if not await self._wait_for_slot():
            logger.warning(
                "Rejecting request to %s: concurrent request limit %s reached",
                scope["path"],
                self._max_concurrent_requests,
            )
            response = JSONResponse(
                status_code=503,
                content={
                    "message": "Server is at its concurrent request limit - retry request."
                },
                headers={"Retry-After": "1"},
            )
            await response(scope, receive, send)
            return None

        counted_in_flight = False
        try:
            self._metrics.in_flight.inc()
            counted_in_flight = True
            await self.app(scope, receive, send)
        finally:
            self._semaphore.release()
            if counted_in_flight:
                self._metrics.in_flight.dec()

    async def _wait_for_slot(self) -> bool:
        """Acquire a slot like ``_acquire_slot`` and record the wait.

        A request counts as queued only while it waits: no slot was free and
        the queue timeout is positive. If recording raises after the slot was
        acquired, the slot is released before the error propagates, so a
        failing metrics write cannot leak it.
        """
        started = time.monotonic()
        outcome = "cancelled"
        waits = self._semaphore.locked() and self._queue_timeout > 0
        if waits:
            self._metrics.queued.inc()
        try:
            acquired = await self._acquire_slot()
            outcome = "acquired" if acquired else "rejected"
        finally:
            try:
                self._record_wait(outcome=outcome, started=started, waited=waits)
            except BaseException:
                if outcome == "acquired":
                    self._semaphore.release()
                raise

        return acquired

    def _record_wait(self, outcome: str, started: float, waited: bool) -> None:
        if waited:
            self._metrics.queued.dec()
        self._metrics.queue_wait.labels(outcome=outcome).observe(
            time.monotonic() - started
        )
        if outcome == "rejected":
            reason = "queue_timeout" if self._queue_timeout > 0 else "queue_disabled"
            self._metrics.rejected.labels(reason=reason).inc()

    @staticmethod
    def _is_exempt(scope: Scope) -> bool:
        path = scope["path"]
        root_path = scope.get("root_path", "")
        if root_path and path.startswith(root_path):
            path = path[len(root_path) :]
        is_exempt = path in EXEMPT_PATHS

        return is_exempt

    async def _acquire_slot(self) -> bool:
        if not self._semaphore.locked():
            # Returns without suspending, so a free slot is taken inline.
            await self._semaphore.acquire()
            return True

        if self._queue_timeout <= 0:
            return False

        acquisition = asyncio.ensure_future(self._semaphore.acquire())
        try:
            await asyncio.wait({acquisition}, timeout=self._queue_timeout)
        except BaseException:
            self._abandon(acquisition=acquisition)
            raise

        if acquisition.done():
            acquisition.result()
            return True

        self._abandon(acquisition=acquisition)

        return False

    def _abandon(self, acquisition: "asyncio.Future[bool]") -> None:
        acquisition.cancel()
        if acquisition.done() and not acquisition.cancelled():
            if acquisition.exception() is None:
                self._semaphore.release()
