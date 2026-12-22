import asyncio
import io
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from inference_server import configuration
from inference_server.framework import dispatch
from inference_server.framework.entities import CommonRequestParams, ServerHooks
from inference_server.framework.model_stat import ModelStat
from inference_server.legacy import common
from inference_server.usage import model_calls
from inference_server.usage.rows import (
    MEGAPIXEL_BUCKET_UNKNOWN,
    UsageScope,
    bound_scope,
    megapixel_bucket,
)
from tests.unit_tests.usage.conftest import FakeUsageCollector

ENTRY = {"input_height": 640, "input_width": 640, "class_names": ["cat"]}
METADATA = {"input_height": 640, "input_width": 640, "class_names": ["cat"]}
STAT = ModelStat("object-detection", "infer", "yolov8", "yolov8-n")


class _Gateway:
    def __init__(self, models=None, error=None, release=None):
        self.models = {"ds/1": ENTRY} if models is None else models
        self.error = error
        self.release = release
        self.started = asyncio.Event()
        self.calls = 0

    async def stats(self):
        self.calls += 1
        self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return {"models": self.models}


@pytest.fixture(autouse=True)
def _empty_cache(monkeypatch):
    monkeypatch.setattr(model_calls, "_loaded_models", {})
    monkeypatch.setattr(model_calls, "_expires_at", 0.0)
    monkeypatch.setattr(model_calls, "_retry_at", 0.0)
    monkeypatch.setattr(model_calls, "_refresh_task", None)
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 5.0)


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(model_calls, "_clock", lambda: now[0])
    monkeypatch.setattr(configuration, "LEGACY_ROUTE_METADATA_TTL_S", 30.0)

    return now


async def _refreshed():
    refresh = model_calls._refresh_task
    if refresh is not None:
        await asyncio.wait_for(asyncio.shield(refresh), 5)


def _jpeg(width=800, height=600):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format="JPEG")

    return buffer.getvalue()


async def _handler(action, input_data, proxy, hooks):
    return "prediction"


async def _cancelled_handler(action, input_data, proxy, hooks):
    raise asyncio.CancelledError()


async def _infer_and_record(gateway, collector, handler=_handler, images=None):
    hooks = ServerHooks(common=CommonRequestParams(model_id="ds/1", api_key="k"))
    with bound_scope(UsageScope(collector=collector, api_key="k")):
        prediction = await dispatch._run_handler(
            SimpleNamespace(handler=handler),
            "infer",
            {"images": images or [_jpeg()], "params": {}},
            gateway,
            hooks,
            STAT,
        )

    return prediction


def _input_heights(collector):
    heights = [
        row["resource_details"].get("model_input_height") for row in collector.rows
    ]

    return heights


@pytest.mark.asyncio
async def test_concurrent_misses_share_one_stats_call():
    release = asyncio.Event()
    gateway = _Gateway(release=release)

    pending = asyncio.ensure_future(
        asyncio.gather(
            *(model_calls.loaded_model_metadata(gateway, "ds/1") for _ in range(32))
        )
    )
    await asyncio.wait_for(gateway.started.wait(), 5)
    release.set()
    results = await asyncio.wait_for(pending, 5)

    assert gateway.calls == 1
    assert results == [METADATA] * 32


@pytest.mark.asyncio
async def test_slow_stats_wait_is_bounded_and_fills_the_cache_later(monkeypatch):
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 0.01)
    release = asyncio.Event()
    gateway = _Gateway(release=release)

    first = await asyncio.wait_for(
        model_calls.loaded_model_metadata(gateway, "ds/1"), 5
    )
    release.set()
    await _refreshed()
    later = await model_calls.loaded_model_metadata(gateway, "ds/1")

    assert first is None
    assert later == METADATA
    assert gateway.calls == 1


@pytest.mark.parametrize(
    "gateway_kwargs",
    [
        {"error": RuntimeError("manager down")},
        {"models": {}},
        {"models": {"ds/1": {"state": "loading"}}},
    ],
    ids=["failing", "missing", "loading"],
)
@pytest.mark.asyncio
async def test_unusable_stats_are_not_asked_again_until_the_cooldown_expires(
    clock, gateway_kwargs
):
    gateway = _Gateway(**gateway_kwargs)

    first = await model_calls.loaded_model_metadata(gateway, "ds/1")
    clock[0] += 1.0
    within = await model_calls.loaded_model_metadata(gateway, "ds/1")
    calls_within_cooldown = gateway.calls
    clock[0] += 5.0
    await model_calls.loaded_model_metadata(gateway, "ds/1")

    assert first is within is None
    assert calls_within_cooldown == 1
    assert gateway.calls == 2


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_cancel_the_shared_refresh():
    release = asyncio.Event()
    gateway = _Gateway(release=release)
    cancelled = asyncio.ensure_future(
        model_calls.loaded_model_metadata(gateway, "ds/1")
    )
    waiting = asyncio.ensure_future(model_calls.loaded_model_metadata(gateway, "ds/1"))
    await asyncio.wait_for(gateway.started.wait(), 5)

    cancelled.cancel()
    await asyncio.sleep(0)
    release.set()
    result = await asyncio.wait_for(waiting, 5)

    assert cancelled.cancelled()
    assert result == METADATA
    assert gateway.calls == 1


@pytest.mark.asyncio
async def test_stale_labels_are_recorded_at_once_and_refreshed_in_the_background(
    clock,
):
    gateway = _Gateway(models={"ds/1": {"input_height": 320, "input_width": 320}})
    collector = FakeUsageCollector()
    await _infer_and_record(gateway, collector)
    clock[0] += 31.0
    gateway.models = {"ds/1": {"input_height": 2000, "input_width": 2000}}
    gateway.release = asyncio.Event()

    await asyncio.wait_for(_infer_and_record(gateway, collector), 1)
    gateway.release.set()
    await _refreshed()
    await _infer_and_record(gateway, collector)

    assert _input_heights(collector) == [320, 320, 2000]
    assert gateway.calls == 2


@pytest.mark.asyncio
async def test_cancellation_while_waiting_for_labels_still_records_the_model_call():
    gateway = _Gateway(release=asyncio.Event())
    collector = FakeUsageCollector()

    request = asyncio.ensure_future(_infer_and_record(gateway, collector))
    await asyncio.wait_for(gateway.started.wait(), 5)
    request.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(request, 5)
    gateway.release.set()
    await _refreshed()
    assert [row["category"] for row in collector.rows] == ["model"]
    assert collector.rows[0]["frames"] == 1
    assert collector.rows[0]["error_type"] is None


@pytest.mark.asyncio
async def test_call_cancelled_in_the_handler_is_recorded_without_waiting_for_labels():
    gateway = _Gateway(release=asyncio.Event())
    collector = FakeUsageCollector()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(
            _infer_and_record(gateway, collector, handler=_cancelled_handler), 1
        )

    assert gateway.calls == 0
    assert [row["category"] for row in collector.rows] == ["model"]
    assert collector.rows[0]["megapixel_buckets"].keys() == {"unknown"}


@pytest.mark.asyncio
async def test_unreadable_labels_do_not_fail_the_call_and_land_in_the_unknown_bucket():
    gateway = _Gateway(models={"ds/1": {**ENTRY, "model_mro_names": 5}})
    collector = FakeUsageCollector()

    prediction = await _infer_and_record(gateway, collector)

    assert prediction == "prediction"
    assert [row["category"] for row in collector.rows] == ["model"]
    assert collector.rows[0]["megapixel_buckets"].keys() == {"unknown"}


@pytest.mark.asyncio
async def test_unanswered_stats_call_is_never_started_twice(clock, monkeypatch):
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 0.01)
    gateway = _Gateway(release=asyncio.Event())

    first = await model_calls.loaded_model_metadata(gateway, "ds/1")
    await asyncio.sleep(0.05)
    clock[0] += 3600.0
    later = await model_calls.loaded_model_metadata(gateway, "ds/1")

    assert first is later is None
    assert gateway.calls == 1


@pytest.mark.asyncio
async def test_stats_blocked_in_an_executor_thread_bounds_waits_and_is_never_duplicated(
    clock, monkeypatch
):
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 0.25)
    release = threading.Event()
    loop = asyncio.get_running_loop()
    gateway = _Gateway()

    def _blocking_stats():
        release.wait(10)
        return {"models": gateway.models}

    async def _stats():
        gateway.calls += 1
        return await loop.run_in_executor(None, _blocking_stats)

    gateway.stats = _stats
    try:
        started = loop.time()
        first = await model_calls.loaded_model_metadata(gateway, "ds/1")
        waited = loop.time() - started
        waiter = asyncio.ensure_future(
            model_calls.loaded_model_metadata(gateway, "ds/1")
        )
        await asyncio.sleep(0.05)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        clock[0] += 3600.0
        later = await model_calls.loaded_model_metadata(gateway, "ds/1")
        calls_while_blocked = gateway.calls
        refresh_running = not model_calls._refresh_task.done()
    finally:
        release.set()
        await _refreshed()

    assert first is later is None
    assert 0.2 <= waited < 1.0
    assert refresh_running
    assert calls_while_blocked == 1
    assert await model_calls.loaded_model_metadata(gateway, "ds/1") == METADATA
    assert gateway.calls == 1


def test_metering_reads_image_sizes_without_scanning_for_truncation(monkeypatch):
    scans = []
    monkeypatch.setattr(
        common, "jpeg_is_truncated", lambda data: scans.append(1) or False
    )
    collector = FakeUsageCollector()

    with bound_scope(UsageScope(collector=collector, api_key="k")):
        model_calls.record_encoded_images_call(
            model_calls.model_labels(STAT, {}),
            "ds/1",
            api_key="k",
            images=[_jpeg(800, 600)],
            labels_known=True,
            duration=0.1,
            error=None,
        )

    assert collector.rows[0]["megapixel_buckets"].keys() == {"0.25-0.5"}
    assert scans == []


@pytest.mark.asyncio
async def test_model_without_a_fixed_input_size_is_bucketed_by_image_headers():
    gateway = _Gateway(models={"ds/1": {"class_names": ["cat"]}})
    collector = FakeUsageCollector()
    plain = _jpeg(4000, 3000)
    crafted = plain[:2] + b"\xff\xfe\x00\x02" * 100_000 + plain[2:]

    await _infer_and_record(gateway, collector, images=[plain, crafted])

    assert collector.rows[0]["megapixel_buckets"].keys() == {
        megapixel_bucket(3000, 4000),
        MEGAPIXEL_BUCKET_UNKNOWN,
    }


@pytest.mark.asyncio
async def test_one_stats_call_fills_the_labels_of_every_loaded_model():
    other = {"input_height": 320, "input_width": 320}
    gateway = _Gateway(models={"ds/1": ENTRY, "ds/2": other})

    first = await model_calls.loaded_model_metadata(gateway, "ds/1")
    second = await model_calls.loaded_model_metadata(gateway, "ds/2")

    assert first == METADATA
    assert second == other
    assert gateway.calls == 1


def test_fixed_input_model_images_are_not_sized(monkeypatch):
    def _sized(data):
        raise AssertionError("image was sized")

    monkeypatch.setattr(model_calls, "_encoded_image_size", _sized)
    collector = FakeUsageCollector()

    with bound_scope(UsageScope(collector=collector, api_key="k")):
        model_calls.record_encoded_images_call(
            model_calls.model_labels(STAT, METADATA),
            "ds/1",
            api_key="k",
            images=[_jpeg(4000, 3000), _jpeg(800, 600)],
            labels_known=True,
            duration=0.1,
            error=None,
        )

    assert collector.rows[0]["frames"] == 2
    assert collector.rows[0]["megapixel_buckets"].keys() == {"0.25-0.5"}
