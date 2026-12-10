import asyncio
import importlib
from typing import List, Optional

import httpx
import pytest
from prometheus_client.registry import CollectorRegistry
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from inference_server import configuration
from inference_server.middlewares.concurrency_limit import (
    ConcurrencyLimitMetrics,
    ConcurrencyLimitMiddleware,
)

LIMIT = 2
MESSAGE = "Server is at its concurrent request limit - retry request."


class Gate:
    def __init__(self) -> None:
        self.entered = asyncio.Semaphore(0)
        self.release = asyncio.Event()


def build_app(
    gate: Gate,
    queue_timeout: float,
    metrics: Optional[ConcurrencyLimitMetrics] = None,
) -> ConcurrencyLimitMiddleware:
    async def hold(request):
        gate.entered.release()
        await gate.release.wait()
        return PlainTextResponse("held")

    async def quick(request):
        return PlainTextResponse("quick")

    async def boom(request):
        raise RuntimeError("boom")

    inner = Starlette(
        routes=[
            Route("/hold", hold),
            Route("/quick", quick),
            Route("/boom", boom),
            Route("/healthz", quick),
        ]
    )

    return ConcurrencyLimitMiddleware(
        inner,
        max_concurrent_requests=LIMIT,
        queue_timeout=queue_timeout,
        metrics=metrics,
    )


def client_for(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)

    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def fill_slots(client: httpx.AsyncClient, gate: Gate) -> list:
    tasks = [asyncio.ensure_future(client.get("/hold")) for _ in range(LIMIT)]
    for _ in range(LIMIT):
        await gate.entered.acquire()

    return tasks


async def assert_full_capacity(app: ConcurrencyLimitMiddleware) -> None:
    assert app._semaphore._value == LIMIT


@pytest.mark.asyncio
async def test_over_limit_rejected_immediately_and_slot_reusable() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate)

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
        tasks = await fill_slots(client, gate)
        queued = asyncio.ensure_future(client.get("/quick"))
        await asyncio.sleep(0)
        assert not queued.done()

        gate.release.set()
        response = await queued
        await asyncio.gather(*tasks)

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_queued_request_timing_out_gets_503_and_keeps_capacity() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0.05)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate)

        timed_out = await client.get("/quick")

        assert timed_out.status_code == 503
        gate.release.set()
        await asyncio.gather(*tasks)

    await assert_full_capacity(app)


@pytest.mark.asyncio
async def test_waiter_cancelled_right_after_slot_freed_leaks_no_permit() -> None:
    app = build_app(Gate(), queue_timeout=5)
    for _ in range(LIMIT):
        await app._semaphore.acquire()
    waiter = asyncio.ensure_future(app._acquire_slot())
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    app._semaphore.release()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert app._semaphore._value == 1


@pytest.mark.asyncio
async def test_app_raising_releases_slot() -> None:
    app = build_app(Gate(), queue_timeout=0)
    async with client_for(app) as client:
        for _ in range(LIMIT + 1):
            response = await client.get("/boom")
            assert response.status_code == 500

    await assert_full_capacity(app)


@pytest.mark.asyncio
async def test_exempt_path_and_options_pass_while_full() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0)
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate)

        health = await client.get("/healthz")
        preflight = await client.options("/quick")

        assert health.status_code == 200
        assert preflight.status_code != 503
        gate.release.set()
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_queued_request_body_is_not_read_before_slot() -> None:
    gate = Gate()
    app = build_app(gate, queue_timeout=0.05)
    receive_calls: List[int] = []
    sent: List[dict] = []

    async def receive():
        receive_calls.append(1)
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/quick", "headers": []}
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate)

        await app(scope, receive, send)

        assert sent[0]["status"] == 503
        assert receive_calls == []
        gate.release.set()
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_non_http_scope_passes_through() -> None:
    seen: List[str] = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    app = ConcurrencyLimitMiddleware(inner, max_concurrent_requests=1, queue_timeout=0)
    await app._semaphore.acquire()

    await app({"type": "lifespan"}, None, None)

    assert seen == ["lifespan"]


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


@pytest.mark.asyncio
async def test_metrics_track_queued_and_in_flight_requests() -> None:
    registry = CollectorRegistry()
    gate = Gate()
    app = build_app(gate, queue_timeout=5, metrics=ConcurrencyLimitMetrics(registry))
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate)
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
    assert (
        sample(registry, "inference_requests_rejected_total", reason="queue_timeout")
        == 0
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
        tasks = await fill_slots(client, gate)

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
    assert (
        sample(
            registry,
            "inference_request_queue_wait_seconds_sum",
            outcome="rejected",
        )
        >= queue_timeout
    )
    assert sample(registry, "inference_requests_queued") == 0


@pytest.mark.asyncio
async def test_metrics_record_waiter_cancelled_while_queued() -> None:
    registry = CollectorRegistry()
    gate = Gate()
    app = build_app(gate, queue_timeout=5, metrics=ConcurrencyLimitMetrics(registry))

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        return None

    scope = {"type": "http", "method": "GET", "path": "/quick", "headers": []}
    async with client_for(app) as client:
        tasks = await fill_slots(client, gate)
        waiter = asyncio.ensure_future(app(scope, receive, send))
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
    assert (
        sample(registry, "inference_requests_rejected_total", reason="queue_timeout")
        == 0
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
        tasks = await fill_slots(client, gate)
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
    await assert_full_capacity(app)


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
        tasks = await fill_slots(client, gate)

        assert queued_increments == []
        assert sample(registry, "inference_requests_in_flight") == LIMIT

        waiter = asyncio.ensure_future(client.get("/quick"))
        await wait_until_queued(registry, count=1)
        gate.release.set()
        responses = await asyncio.gather(waiter, *tasks)

    assert [r.status_code for r in responses] == [200] * (LIMIT + 1)
    assert queued_increments == [LIMIT]
    assert sample(registry, "inference_requests_queued") == 0


@pytest.fixture
def reloaded_app(monkeypatch):
    import inference_server.app as app_mod

    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)

    def _reload(**overrides):
        for name, value in overrides.items():
            monkeypatch.setattr(configuration, name, value)
        return importlib.reload(app_mod)

    yield _reload
    monkeypatch.undo()
    importlib.reload(app_mod)


def test_limiter_wired_outside_body_readers_only_when_enabled(reloaded_app) -> None:
    names = [m.cls.__name__ for m in reloaded_app().app.user_middleware]
    assert "ConcurrencyLimitMiddleware" not in names

    names = [
        m.cls.__name__
        for m in reloaded_app(MAX_CONCURRENT_INFERENCE_REQUESTS=3).app.user_middleware
    ]

    assert names.index("ConcurrencyLimitMiddleware") == (
        names.index("CorrelationIdMiddleware") - 1
    )
    assert names.index("ConcurrencyLimitMiddleware") < names.index("_AuthMiddleware")


@pytest.mark.parametrize("enable_prometheus", [True, False])
def test_limiter_gets_metrics_only_with_prometheus(
    reloaded_app, enable_prometheus: bool
) -> None:
    module = reloaded_app(
        MAX_CONCURRENT_INFERENCE_REQUESTS=3, ENABLE_PROMETHEUS=enable_prometheus
    )

    limiter = next(
        m
        for m in module.app.user_middleware
        if m.cls.__name__ == "ConcurrencyLimitMiddleware"
    )

    assert (limiter.kwargs["metrics"] is not None) is enable_prometheus
