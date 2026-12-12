import asyncio
import io
from collections import OrderedDict
from types import SimpleNamespace

import pytest
from PIL import Image

from inference_server import configuration
from inference_server.framework import dispatch
from inference_server.framework.entities import CommonRequestParams, ServerHooks
from inference_server.framework.model_stat import ModelStat
from inference_server.usage import model_calls
from inference_server.usage.rows import UsageScope, bound_scope
from tests.unit_tests.usage.conftest import FakeUsageCollector

ENTRY = {"input_height": 640, "input_width": 640, "class_names": ["cat"]}
METADATA = {"input_height": 640, "input_width": 640}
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
    monkeypatch.setattr(model_calls, "_loaded_models", OrderedDict())
    monkeypatch.setattr(model_calls, "_refreshes", {})
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 5.0)


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(model_calls, "_clock", lambda: now[0])
    monkeypatch.setattr(configuration, "LEGACY_ROUTE_METADATA_TTL_S", 30.0)

    return now


async def _refreshed(model_id="ds/1"):
    refresh = model_calls._refreshes.get(model_id)
    if refresh is not None:
        await asyncio.wait_for(asyncio.shield(refresh), 5)


def _jpeg(width=800, height=600):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format="JPEG")

    return buffer.getvalue()


async def _handler(action, input_data, proxy, hooks):
    return "prediction"


async def _infer_and_record(gateway, collector):
    hooks = ServerHooks(common=CommonRequestParams(model_id="ds/1", api_key="k"))
    with bound_scope(UsageScope(collector=collector, api_key="k")):
        prediction = await dispatch._run_handler(
            SimpleNamespace(handler=_handler),
            "infer",
            {"images": [_jpeg()], "params": {}},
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

    assert first == {}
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

    assert first == within == {}
    assert calls_within_cooldown == 1
    assert gateway.calls == 2


@pytest.mark.asyncio
async def test_hung_stats_frees_the_refresh_and_waits_out_the_timeout_cooldown(
    clock, monkeypatch
):
    monkeypatch.setattr(model_calls, "METADATA_REFRESH_TIMEOUT_S", 0.01)
    gateway = _Gateway(release=asyncio.Event())

    first = await asyncio.wait_for(
        model_calls.loaded_model_metadata(gateway, "ds/1"), 5
    )
    await _refreshed()
    slot_freed = "ds/1" not in model_calls._refreshes
    clock[0] += 29.0
    await model_calls.loaded_model_metadata(gateway, "ds/1")
    calls_within_cooldown = gateway.calls
    clock[0] += 2.0
    await asyncio.wait_for(model_calls.loaded_model_metadata(gateway, "ds/1"), 5)

    assert first == {}
    assert slot_freed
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
