import asyncio
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prometheus_client import REGISTRY
from prometheus_client.registry import CollectorRegistry
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse, StreamingResponse
from starlette.routing import Route

from inference.core.interfaces.http.middlewares.concurrency_limit import (
    ConcurrencyLimitMetrics,
    ConcurrencyLimitMiddleware,
    get_default_metrics,
)

LIMIT = 2
MESSAGE = "Server is at its concurrent request limit - retry request."


class Gate:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.entered = asyncio.Semaphore(0)
        self.release = asyncio.Event()


def build_app(
    gate: Gate,
    queue_timeout: float,
    limit: int = LIMIT,
    metrics: Optional[ConcurrencyLimitMetrics] = None,
):
    async def hold(request: Request):
        gate.entered.release()
        await gate.release.wait()
        return PlainTextResponse("held")

    async def quick(request: Request):
        return PlainTextResponse("quick")

    async def boom(request: Request):
        raise RuntimeError("boom")

    async def stream(request: Request):
        async def body():
            yield b"first"
            gate.entered.release()
            await gate.release.wait()
            yield b"second"

        return StreamingResponse(body())

    async def healthz(request: Request):
        return PlainTextResponse("ok")

    routes = [
        Route("/hold", hold),
        Route("/quick", quick),
        Route("/boom", boom),
        Route("/stream", stream),
        Route("/healthz", healthz),
    ]
    inner = Starlette(routes=routes)
    middleware = ConcurrencyLimitMiddleware(
        inner,
        max_concurrent_requests=limit,
        queue_timeout=queue_timeout,
        metrics=metrics,
    )

    return middleware


def client_for(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)

    return httpx.AsyncClient(
        transport=transport, base_url="http://test", follow_redirects=True
    )


async def fill_slots(client: httpx.AsyncClient, gate: Gate, count: int, path="/hold"):
    tasks = [asyncio.ensure_future(client.get(path)) for _ in range(count)]
    for _ in range(count):
        await gate.entered.acquire()

    return tasks


async def assert_full_capacity(app, gate: Gate) -> None:
    gate.reset()
    app._queue_timeout = 0
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)
        rejected = await client.get("/quick")
        assert rejected.status_code == 503
        gate.release.set()
        responses = await asyncio.gather(*tasks)

    assert [r.status_code for r in responses] == [200] * LIMIT


async def run_asgi(app, path: str, root_path: str = "", scope_type: str = "http"):
    sent: List[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": scope_type,
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": root_path + path,
        "raw_path": (root_path + path).encode(),
        "root_path": root_path,
        "query_string": b"",
        "headers": [],
        "server": ("test", 80),
        "client": ("test", 1),
    }
    await app(scope, receive, send)

    return sent


@pytest.mark.asyncio
async def test_request_over_limit_is_rejected_immediately_and_slot_reusable() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        rejected = await client.get("/quick")

        assert rejected.status_code == 503
        assert rejected.headers["Retry-After"] == "1"
        assert rejected.json() == {"message": MESSAGE}

        gate.release.set()
        await asyncio.gather(*tasks)
        accepted = await client.get("/quick")

    assert accepted.status_code == 200


@pytest.mark.asyncio
async def test_queued_request_gets_slot_when_one_frees() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=5)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)
        queued = asyncio.ensure_future(client.get("/quick"))
        await asyncio.sleep(0)
        assert not queued.done()

        gate.release.set()
        response = await queued
        await asyncio.gather(*tasks)

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_queued_request_timing_out_gets_503_and_leaks_no_permit() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0.05)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        timed_out = await client.get("/quick")

        assert timed_out.status_code == 503
        gate.release.set()
        await asyncio.gather(*tasks)

    await assert_full_capacity(app, gate)


@pytest.mark.asyncio
async def test_cancelled_waiter_leaks_no_permit() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=5)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)
        waiter = asyncio.ensure_future(run_asgi(app, "/quick"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not waiter.done()

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        gate.release.set()
        await asyncio.gather(*tasks)

    await assert_full_capacity(app, gate)


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_before_cancel", [False, True])
async def test_waiter_cancelled_right_after_slot_freed_leaks_no_permit(
    yield_before_cancel: bool,
) -> None:
    mw = build_app(Gate(), queue_timeout=5)
    for _ in range(LIMIT):
        await mw._semaphore.acquire()
    waiter = asyncio.ensure_future(mw._acquire_slot())
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    mw._semaphore.release()
    if yield_before_cancel:
        await asyncio.sleep(0)
    assert not waiter.done()

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert mw._semaphore._value == 1


@pytest.mark.asyncio
async def test_queued_request_body_is_not_read_before_slot() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0.05)
    receive_calls: List[int] = []

    async def receive():
        receive_calls.append(1)
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: List[dict] = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/quick",
        "root_path": "",
        "headers": [],
    }
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        await app(scope, receive, send)

        assert sent[0]["status"] == 503
        assert receive_calls == []
        gate.release.set()
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_options_request_bypasses_limit() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        response = await client.options("/quick")

        assert response.status_code != 503
        gate.release.set()
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_app_raising_releases_permit() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0)
    async with client_for(app) as client:
        for _ in range(LIMIT + 1):
            response = await client.get("/boom")
            assert response.status_code == 500

    await assert_full_capacity(app, gate)


@pytest.mark.asyncio
@pytest.mark.parametrize("root_path", ["", "/prefix"])
async def test_exempt_path_bypasses_limit(root_path: str) -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        sent = await run_asgi(app, "/healthz", root_path=root_path)

        assert sent[0]["status"] == 200
        rejected = await client.get("/quick")
        assert rejected.status_code == 503
        gate.release.set()
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_exempt_match_is_exact_not_prefix() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        rejected = await client.get("/healthz/extra")

        assert rejected.status_code == 503
        gate.release.set()
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_type", ["lifespan", "websocket"])
async def test_non_http_scope_passes_through(scope_type: str) -> None:
    seen: List[str] = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    app = ConcurrencyLimitMiddleware(inner, max_concurrent_requests=1, queue_timeout=0)
    await app._semaphore.acquire()

    await app({"type": scope_type}, AsyncMock(), AsyncMock())

    assert seen == [scope_type]


@pytest.mark.asyncio
async def test_slot_held_until_streaming_body_fully_sent() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0, limit=1)
    async with client_for(app) as client:
        streaming = asyncio.ensure_future(client.get("/stream"))
        await gate.entered.acquire()

        rejected = await client.get("/quick")

        assert rejected.status_code == 503
        gate.release.set()
        response = await streaming
        accepted = await client.get("/quick")

    assert response.content == b"firstsecond"
    assert accepted.status_code == 200


def _build_interface(monkeypatch, limit: int):
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(
        http_api,
        "InferenceInstrumentator",
        lambda *args, **kwargs: SimpleNamespace(
            set_stream_manager_client=lambda client: None
        ),
    )
    monkeypatch.setattr(
        http_api.usage_collector, "async_push_usage_payloads", AsyncMock()
    )
    monkeypatch.setattr(http_api, "MAX_CONCURRENT_INFERENCE_REQUESTS", limit)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0

    return http_api.HttpInterface(model_manager=model_manager)


@pytest.mark.parametrize("limit, expected_present", [(3, True), (0, False)])
def test_middleware_wired_only_when_limit_enabled(
    monkeypatch, limit: int, expected_present: bool
) -> None:
    interface = _build_interface(monkeypatch, limit=limit)

    classes = [m.cls for m in interface.app.user_middleware]

    assert (ConcurrencyLimitMiddleware in classes) is expected_present
    if expected_present:
        assert interface.app.user_middleware[0].cls is ConcurrencyLimitMiddleware


def test_metrics_middleware_runs_before_auth_and_limiter(monkeypatch) -> None:
    import inference.core.interfaces.http.http_api as http_api

    class _MetricsMarker:
        def __init__(self, app) -> None:
            self.app = app

    def _instrumentator(app, model_manager, endpoint):
        app.add_middleware(_MetricsMarker)
        return SimpleNamespace(set_stream_manager_client=lambda client: None)

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _instrumentator)
    monkeypatch.setattr(
        http_api.usage_collector, "async_push_usage_payloads", AsyncMock()
    )
    monkeypatch.setattr(http_api, "MAX_CONCURRENT_INFERENCE_REQUESTS", 3)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0

    interface = http_api.HttpInterface(model_manager=model_manager)

    # Starlette runs user_middleware[0] first, so the responses the auth and
    # limiter middleware send are counted.
    classes = [m.cls for m in interface.app.user_middleware]
    assert classes[0] is _MetricsMarker
    assert classes[1] is ConcurrencyLimitMiddleware


def sample(registry: CollectorRegistry, name: str, **labels: str) -> float:
    value = registry.get_sample_value(name, labels)

    return 0.0 if value is None else value


async def wait_until_queued(registry: CollectorRegistry, count: int) -> None:
    for _ in range(100):
        if sample(registry, "inference_requests_queued") == count:
            return None

        await asyncio.sleep(0.01)

    raise AssertionError(f"never saw {count} queued requests")


def test_metrics_export_zero_for_every_outcome_and_reason() -> None:
    registry = CollectorRegistry()
    ConcurrencyLimitMetrics(registry)

    for outcome in ("acquired", "rejected", "cancelled"):
        count = registry.get_sample_value(
            "inference_request_queue_wait_seconds_count", {"outcome": outcome}
        )
        assert count == 0
    for reason in ("queue_timeout", "queue_disabled"):
        rejected = registry.get_sample_value(
            "inference_requests_rejected_total", {"reason": reason}
        )
        assert rejected == 0


def test_default_metrics_are_shared_in_global_registry() -> None:
    first = build_app(Gate(), queue_timeout=0)
    second = build_app(Gate(), queue_timeout=0, limit=5)

    assert first._metrics is second._metrics is get_default_metrics()
    assert REGISTRY.get_sample_value("inference_concurrency_limit") == 5


@pytest.mark.asyncio
async def test_metrics_track_queued_and_in_flight_requests() -> None:
    registry = CollectorRegistry()
    gate = Gate()
    app = build_app(gate, queue_timeout=5, metrics=ConcurrencyLimitMetrics(registry))
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)
        queued = asyncio.ensure_future(client.get("/quick"))
        await wait_until_queued(registry, count=1)

        assert sample(registry, "inference_concurrency_limit") == LIMIT
        assert sample(registry, "inference_requests_in_flight") == LIMIT

        gate.release.set()
        await asyncio.gather(queued, *tasks)

    assert sample(registry, "inference_requests_queued") == 0
    assert sample(registry, "inference_requests_in_flight") == 0
    assert (
        sample(
            registry,
            "inference_request_queue_wait_seconds_count",
            outcome="acquired",
        )
        == LIMIT + 1
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "queue_timeout, reason", [(0.05, "queue_timeout"), (0, "queue_disabled")]
)
async def test_metrics_count_rejections(queue_timeout: float, reason: str) -> None:
    registry = CollectorRegistry()
    gate = Gate()
    app = build_app(
        gate, queue_timeout=queue_timeout, metrics=ConcurrencyLimitMetrics(registry)
    )
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        rejected = await client.get("/quick")

        gate.release.set()
        await asyncio.gather(*tasks)

    assert rejected.status_code == 503
    assert sample(registry, "inference_requests_rejected_total", reason=reason) == 1
    assert (
        sample(
            registry,
            "inference_request_queue_wait_seconds_count",
            outcome="rejected",
        )
        == 1
    )
    assert sample(registry, "inference_requests_queued") == 0


@pytest.mark.asyncio
async def test_metrics_record_waiter_cancelled_while_queued() -> None:
    registry = CollectorRegistry()
    gate = Gate()
    app = build_app(gate, queue_timeout=5, metrics=ConcurrencyLimitMetrics(registry))
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)
        waiter = asyncio.ensure_future(run_asgi(app, "/quick"))
        await wait_until_queued(registry, count=1)

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        gate.release.set()
        await asyncio.gather(*tasks)

    assert sample(registry, "inference_requests_queued") == 0
    assert (
        sample(
            registry,
            "inference_request_queue_wait_seconds_count",
            outcome="cancelled",
        )
        == 1
    )


@pytest.mark.asyncio
async def test_metrics_release_in_flight_when_app_raises() -> None:
    registry = CollectorRegistry()
    app = build_app(Gate(), queue_timeout=0, metrics=ConcurrencyLimitMetrics(registry))
    async with client_for(app) as client:
        response = await client.get("/boom")

    assert response.status_code == 500
    assert sample(registry, "inference_requests_in_flight") == 0


def fail_once(monkeypatch, target: object, method: str) -> None:
    original = getattr(target, method)
    calls = []

    def failing(*args, **kwargs):
        if not calls:
            calls.append(None)
            raise RuntimeError("metrics storage failed")

        return original(*args, **kwargs)

    monkeypatch.setattr(target, method, failing)


def write_target(metrics: ConcurrencyLimitMetrics, write: str) -> tuple:
    targets = {
        "queued.dec": (metrics.queued, "dec"),
        "queue_wait.observe": (
            metrics.queue_wait.labels(outcome="acquired"),
            "observe",
        ),
        "in_flight.inc": (metrics.in_flight, "inc"),
    }

    return targets[write]


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["queued.dec", "queue_wait.observe", "in_flight.inc"])
async def test_failed_metric_write_after_acquiring_releases_slot(
    monkeypatch, write: str
) -> None:
    registry = CollectorRegistry()
    metrics = ConcurrencyLimitMetrics(registry)
    gate = Gate()
    app = build_app(gate, queue_timeout=5, metrics=metrics)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)
        waiter = asyncio.ensure_future(client.get("/quick"))
        await wait_until_queued(registry, count=1)
        target, method = write_target(metrics=metrics, write=write)
        fail_once(monkeypatch, target=target, method=method)
        gate.release.set()
        held = await asyncio.gather(*tasks)
        failed = await waiter
        next_response = await client.get("/quick")

    assert [r.status_code for r in held] == [200] * LIMIT
    assert failed.status_code == 500
    assert next_response.status_code == 200
    assert sample(registry, "inference_requests_in_flight") == 0


@pytest.mark.asyncio
async def test_metrics_count_queued_only_when_no_slot_is_free(monkeypatch) -> None:
    registry = CollectorRegistry()
    metrics = ConcurrencyLimitMetrics(registry)
    queued_increments = []
    original_inc = metrics.queued.inc

    def counting_inc(*args, **kwargs):
        queued_increments.append(sample(registry, "inference_requests_in_flight"))
        return original_inc(*args, **kwargs)

    monkeypatch.setattr(metrics.queued, "inc", counting_inc)
    gate = Gate()
    app = build_app(gate, queue_timeout=5, metrics=metrics)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate, LIMIT)

        assert queued_increments == []
        assert sample(registry, "inference_requests_in_flight") == LIMIT

        waiter = asyncio.ensure_future(client.get("/quick"))
        await wait_until_queued(registry, count=1)
        gate.release.set()
        responses = await asyncio.gather(waiter, *tasks)

    assert [r.status_code for r in responses] == [200] * (LIMIT + 1)
    assert queued_increments == [LIMIT]
    assert sample(registry, "inference_requests_queued") == 0
