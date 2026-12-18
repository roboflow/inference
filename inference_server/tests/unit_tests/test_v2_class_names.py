import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import torch
from fastapi import Request

from inference_models import ClassificationPrediction
from inference_server import configuration
from inference_server.framework.dispatch import handle_model_inference_request
from inference_server.framework.entities import (
    ModelHandlerDescription,
    ModelInterfaceDescription,
)
from inference_server.framework.model_stat import ModelStat
from inference_server.framework.registry import _HANDLERS, DYNAMIC_MODELS_HANDLERS
from inference_server.gateway import ModelManagerGateway
from inference_server.usage import model_calls
from inference_server.usage.rows import UsageScope, bound_scope
from tests.unit_tests.usage.conftest import FakeUsageCollector

MODEL_ID = "acme/1"
CLASS_NAMES = ["cat", "dog"]
SWAPPED_CLASS_NAMES = ["dog", "cat"]


class _Gateway:
    def __init__(self, release=None):
        self.release = release
        self.calls = 0
        self.error = None
        self.class_names = CLASS_NAMES
        self.generation = 0
        self.ensure_loaded = AsyncMock(return_value=("model_ready",))

    def load_generation(self, model_id):
        return self.generation

    async def stats(self):
        self.calls += 1
        class_names = self.class_names
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error

        return {"models": {MODEL_ID: {"class_names": class_names}}}


class _Manager:
    executor = None

    def __init__(self):
        self.loaded = set()
        self.class_names = CLASS_NAMES
        self.loaded_class_names = None

    def __contains__(self, model_id):
        return model_id in self.loaded

    def load(self, model_id, api_key, **kwargs):
        self.loaded.add(model_id)
        self.loaded_class_names = list(self.class_names)

    def stats(self):
        models = [
            {"model_id": model_id, "class_names": self.loaded_class_names}
            for model_id in self.loaded
        ]

        return {"models": models}


@pytest.fixture(autouse=True)
def _empty_metadata_cache(monkeypatch):
    monkeypatch.setattr(model_calls, "_loaded_models", {})
    monkeypatch.setattr(model_calls, "_loaded_generations", {})
    monkeypatch.setattr(model_calls, "_asked_generations", {})
    monkeypatch.setattr(model_calls, "_expires_at", 0.0)
    monkeypatch.setattr(model_calls, "_retry_at", 0.0)
    monkeypatch.setattr(model_calls, "_refresh_task", None)


def _request(style):
    query = f"model_id={MODEL_ID}&response_style={style}".encode()
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v2/models/infer",
        "query_string": query,
        "headers": [(b"authorization", b"Bearer k1")],
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, receive)


async def _infer(task, action, prediction, *, style, gateway, handler=None):
    real = DYNAMIC_MODELS_HANDLERS[(task, action)]
    key = (f"class-names-{task}", "infer")
    _HANDLERS[key] = ModelHandlerDescription(
        input_parser=AsyncMock(return_value={"images": [b"x"], "params": {}}),
        handler=handler or AsyncMock(return_value=prediction),
        output_serializer=real.output_serializer,
        interface_provider=lambda: ModelInterfaceDescription(
            task=task, params={}, output_schema={}
        ),
    )
    try:
        with patch(
            "inference_server.framework.dispatch."
            "stat_model_details_while_checking_auth",
            new=AsyncMock(return_value=ModelStat(key[0], "infer")),
        ):
            response = await handle_model_inference_request(_request(style), gateway)
    finally:
        del _HANDLERS[key]

    assert response.status_code == 200
    predictions = json.loads(response.body)["predictions"]

    return predictions[0]


def _detections():
    detections = SimpleNamespace(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        class_id=torch.tensor([1]),
        confidence=torch.tensor([0.9]),
    )

    return detections


def _instance_detections():
    detections = SimpleNamespace(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        class_id=torch.tensor([1]),
        confidence=torch.tensor([0.9]),
        mask=torch.zeros((1, 2, 2), dtype=torch.uint8),
    )

    return detections


@pytest.mark.asyncio
async def test_classification_compact_carries_class_names():
    prediction = ClassificationPrediction(
        class_id=torch.tensor([1]), confidence=torch.tensor([[0.25, 0.75]])
    )

    item = await _infer(
        "classification", "infer", prediction, style="compact", gateway=_Gateway()
    )

    assert item["class_names"] == CLASS_NAMES


@pytest.mark.asyncio
async def test_classification_rich_names_every_candidate():
    prediction = ClassificationPrediction(
        class_id=torch.tensor([1]), confidence=torch.tensor([[0.25, 0.75]])
    )

    item = await _infer(
        "classification", "infer", prediction, style="rich", gateway=_Gateway()
    )

    assert [c["class_name"] for c in item["candidates"]] == ["dog", "cat"]
    assert item["top"][0]["class_name"] == "dog"


@pytest.mark.asyncio
@pytest.mark.parametrize("style", ["compact", "rich"])
async def test_multi_label_classification_carries_class_names(style):
    prediction = SimpleNamespace(
        confidence=torch.tensor([[0.9, 0.8]]), class_ids=torch.tensor([0, 1])
    )

    item = await _infer(
        "multi-label-classification",
        "infer",
        prediction,
        style=style,
        gateway=_Gateway(),
    )

    assert item["class_names"] == CLASS_NAMES


@pytest.mark.asyncio
async def test_object_detection_compact_carries_class_names():
    item = await _infer(
        "object-detection", "infer", _detections(), style="compact", gateway=_Gateway()
    )

    assert item["class_names"] == CLASS_NAMES


@pytest.mark.asyncio
async def test_object_detection_rich_names_every_detection():
    item = await _infer(
        "object-detection", "infer", _detections(), style="rich", gateway=_Gateway()
    )

    assert [d["class_name"] for d in item["detections"]] == ["dog"]


@pytest.mark.asyncio
async def test_instance_segmentation_compact_carries_class_names():
    item = await _infer(
        "instance-segmentation",
        "infer",
        _instance_detections(),
        style="compact",
        gateway=_Gateway(),
    )

    assert item["class_names"] == CLASS_NAMES


@pytest.mark.asyncio
async def test_instance_segmentation_rich_names_every_detection():
    item = await _infer(
        "instance-segmentation",
        "infer",
        _instance_detections(),
        style="rich",
        gateway=_Gateway(),
    )

    assert [d["class_name"] for d in item["detections"]] == ["dog"]


@pytest.mark.asyncio
async def test_keypoint_detection_carries_class_names():
    keypoints = SimpleNamespace(
        xy=torch.tensor([[[1.0, 2.0]]]),
        class_id=torch.tensor([1]),
        confidence=torch.tensor([[0.9]]),
    )

    item = await _infer(
        "keypoint-detection",
        "infer",
        (keypoints, _detections()),
        style="compact",
        gateway=_Gateway(),
    )

    assert item["class_names"] == CLASS_NAMES


@pytest.mark.asyncio
async def test_semantic_segmentation_carries_class_names():
    prediction = SimpleNamespace(
        segmentation_map=torch.tensor([[0, 1]]),
        confidence=torch.tensor([[0.9, 0.8]]),
    )

    item = await _infer(
        "semantic-segmentation",
        "infer",
        prediction,
        style="compact",
        gateway=_Gateway(),
    )

    assert item["class_names"] == CLASS_NAMES


@pytest.mark.asyncio
async def test_structured_ocr_carries_class_names():
    item = await _infer(
        "structured-ocr",
        "infer",
        (["text"], [_detections()]),
        style="compact",
        gateway=_Gateway(),
    )

    assert item["class_names"] == CLASS_NAMES


@pytest.mark.asyncio
@pytest.mark.parametrize("usage", [False, True], ids=["usage-off", "usage-on"])
async def test_cache_miss_with_slow_stats_answers_within_one_wait_bound(
    monkeypatch, usage
):
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 0.3)
    gateway = _Gateway(release=asyncio.Event())
    scope = UsageScope(collector=FakeUsageCollector(), api_key="k1")

    started = time.perf_counter()
    if usage:
        with bound_scope(scope):
            item = await _infer(
                "object-detection",
                "infer",
                _detections(),
                style="compact",
                gateway=gateway,
            )
    else:
        item = await _infer(
            "object-detection", "infer", _detections(), style="compact", gateway=gateway
        )
    elapsed = time.perf_counter() - started
    gateway.release.set()
    refresh = model_calls._refresh_task
    if refresh is not None:
        await asyncio.wait_for(asyncio.shield(refresh), 5)
    later = await _infer(
        "object-detection", "infer", _detections(), style="compact", gateway=gateway
    )

    assert item["class_names"] is None
    assert elapsed < 0.55
    assert later["class_names"] == CLASS_NAMES
    assert gateway.calls == 1


@pytest.mark.asyncio
async def test_reload_with_swapped_class_order_answers_with_the_new_names(
    monkeypatch,
):
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 5.0)
    manager = _Manager()
    gateway = ModelManagerGateway(manager)

    before = await _infer(
        "object-detection", "infer", _detections(), style="rich", gateway=gateway
    )
    manager.loaded.discard(MODEL_ID)
    manager.class_names = SWAPPED_CLASS_NAMES
    after = await _infer(
        "object-detection", "infer", _detections(), style="rich", gateway=gateway
    )

    assert [d["class_name"] for d in before["detections"]] == ["dog"]
    assert [d["class_name"] for d in after["detections"]] == ["cat"]


def _finish_loads_before_their_waiters_suspend(monkeypatch):
    loop = asyncio.get_running_loop()

    def run_at_once(_executor, job, *args):
        future = loop.create_future()
        try:
            future.set_result(job(*args))
        except BaseException as error:
            future.set_exception(error)

        return future

    monkeypatch.setattr(loop, "run_in_executor", run_at_once)


@pytest.mark.asyncio
async def test_load_finished_before_its_waiter_suspends_answers_with_class_names(
    monkeypatch,
):
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 5.0)
    _finish_loads_before_their_waiters_suspend(monkeypatch)
    gateway = ModelManagerGateway(_Manager(), load_wait_s=0.0)

    answer = await _infer(
        "object-detection", "infer", _detections(), style="rich", gateway=gateway
    )

    assert [d["class_name"] for d in answer["detections"]] == ["dog"]


@pytest.mark.asyncio
async def test_load_generation_is_final_as_soon_as_the_load_has_finished(
    monkeypatch,
):
    _finish_loads_before_their_waiters_suspend(monkeypatch)
    gateway = ModelManagerGateway(_Manager(), load_wait_s=0.0)
    unloaded = gateway.load_generation(MODEL_ID)

    await gateway.ensure_loaded(MODEL_ID)
    at_resume = gateway.load_generation(MODEL_ID)
    await gateway.ensure_loaded(MODEL_ID)
    found_ready = gateway.load_generation(MODEL_ID)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    after_callbacks = gateway.load_generation(MODEL_ID)

    assert at_resume == found_ready == after_callbacks
    assert after_callbacks != unloaded


@pytest.mark.asyncio
async def test_refresh_started_before_a_reload_never_answers_with_its_names(
    monkeypatch,
):
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 0.05)
    gateway = _Gateway(release=asyncio.Event())

    first = await _infer(
        "object-detection", "infer", _detections(), style="compact", gateway=gateway
    )
    gateway.class_names = SWAPPED_CLASS_NAMES
    gateway.generation += 1
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 5.0)
    joining = asyncio.ensure_future(
        _infer(
            "object-detection",
            "infer",
            _detections(),
            style="compact",
            gateway=gateway,
        )
    )
    await asyncio.sleep(0.05)
    gateway.release.set()
    joined = await asyncio.wait_for(joining, 5)
    later = await _infer(
        "object-detection", "infer", _detections(), style="compact", gateway=gateway
    )

    assert first["class_names"] is None
    assert joined["class_names"] in (None, SWAPPED_CLASS_NAMES)
    assert later["class_names"] == SWAPPED_CLASS_NAMES


@pytest.mark.asyncio
async def test_expired_class_names_of_the_same_load_are_served_and_refreshed_later(
    monkeypatch,
):
    now = [100.0]
    monkeypatch.setattr(model_calls, "_clock", lambda: now[0])
    monkeypatch.setattr(configuration, "LEGACY_ROUTE_METADATA_TTL_S", 30.0)
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 5.0)
    gateway = _Gateway()

    fresh = await _infer(
        "object-detection", "infer", _detections(), style="compact", gateway=gateway
    )
    now[0] += 31.0
    gateway.release = asyncio.Event()
    expired = await asyncio.wait_for(
        _infer(
            "object-detection",
            "infer",
            _detections(),
            style="compact",
            gateway=gateway,
        ),
        1,
    )
    refresh = model_calls._refresh_task
    gateway.release.set()
    await asyncio.wait_for(asyncio.shield(refresh), 5)

    assert fresh["class_names"] == CLASS_NAMES
    assert expired["class_names"] == CLASS_NAMES
    assert gateway.calls == 2
    assert model_calls._expires_at == now[0] + 30.0


@pytest.mark.asyncio
async def test_handler_without_class_names_does_not_ask_for_model_stats():
    gateway = _Gateway()

    item = await _infer(
        "depth-estimation",
        "infer",
        torch.zeros((2, 2)),
        style="compact",
        gateway=gateway,
    )

    assert item["type"] == "roboflow-depth-compact-v1"
    assert gateway.calls == 0


@pytest.mark.asyncio
async def test_reload_during_inference_answers_without_class_names():
    gateway = _Gateway()

    async def _reloading_handler(action, input_data, proxy, hooks):
        gateway.class_names = SWAPPED_CLASS_NAMES
        gateway.generation += 1

        return _detections()

    item = await _infer(
        "object-detection",
        "infer",
        None,
        style="compact",
        gateway=gateway,
        handler=_reloading_handler,
    )

    assert item["class_names"] is None
    assert gateway.calls == 1


@pytest.mark.asyncio
async def test_reload_after_the_refresh_stored_its_names_answers_without_them(
    monkeypatch,
):
    gateway = _Gateway()
    refresh = model_calls._refresh

    async def _refresh_then_reload(*args):
        await refresh(*args)
        gateway.generation += 1

    monkeypatch.setattr(model_calls, "_refresh", _refresh_then_reload)

    item = await _infer(
        "object-detection", "infer", _detections(), style="compact", gateway=gateway
    )

    assert item["class_names"] is None
    assert gateway.calls == 1


@pytest.mark.asyncio
async def test_class_names_are_served_only_for_the_generation_they_were_read_from():
    gateway = _Gateway()
    gateway.generation = 1

    await model_calls.loaded_model_metadata(gateway, MODEL_ID)

    assert model_calls.cached_class_names(MODEL_ID, 1) == CLASS_NAMES
    assert model_calls.cached_class_names(MODEL_ID, 0) is None


@pytest.mark.asyncio
async def test_failed_refresh_scheduled_before_a_reload_does_not_relabel_earlier_names(
    monkeypatch,
):
    now = [100.0]
    monkeypatch.setattr(model_calls, "_clock", lambda: now[0])
    monkeypatch.setattr(configuration, "LEGACY_ROUTE_METADATA_TTL_S", 30.0)
    gateway = _Gateway()
    await model_calls.loaded_model_metadata(gateway, MODEL_ID)
    now[0] += 31.0

    await model_calls.loaded_model_metadata(gateway, MODEL_ID)
    gateway.generation += 1
    gateway.error = RuntimeError("manager down")
    await asyncio.wait_for(asyncio.shield(model_calls._refresh_task), 5)

    assert model_calls.cached_class_names(MODEL_ID, 1) is None


@pytest.mark.asyncio
async def test_labels_filled_for_another_model_survive_a_failed_refresh():
    gateway = _Gateway()
    stats = gateway.stats

    async def _two_models():
        reply = await stats()
        reply["models"]["acme/2"] = {"class_names": CLASS_NAMES}

        return reply

    gateway.stats = _two_models
    await model_calls.loaded_model_metadata(gateway, "acme/2")
    gateway.error = RuntimeError("manager down")

    labels = await model_calls.loaded_model_metadata(gateway, MODEL_ID)

    assert labels == {"class_names": CLASS_NAMES}
    assert model_calls.cached_class_names(MODEL_ID, 0) is None
    assert gateway.calls == 2


@pytest.mark.asyncio
async def test_load_generation_changes_when_a_load_is_scheduled_not_only_when_it_ends():
    started = threading.Event()
    release = threading.Event()

    class _PausedManager(_Manager):
        def load(self, model_id, api_key, **kwargs):
            self.loaded.add(model_id)
            started.set()
            release.wait(5)

    gateway = ModelManagerGateway(_PausedManager())
    before = gateway.load_generation(MODEL_ID)

    loading = asyncio.ensure_future(gateway.ensure_loaded(MODEL_ID))
    await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
    published = gateway.load_generation(MODEL_ID)
    release.set()
    await loading

    assert published != before
    assert gateway.load_generation(MODEL_ID) != published


@pytest.mark.asyncio
async def test_gateway_without_load_generation_answers_without_class_names():
    gateway = _Gateway()
    gateway.load_generation = None

    item = await _infer(
        "object-detection", "infer", _detections(), style="compact", gateway=gateway
    )

    assert item["class_names"] is None
