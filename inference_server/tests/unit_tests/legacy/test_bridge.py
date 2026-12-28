import asyncio
import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from inference_models import ClassificationModel, MultiLabelClassificationModel
from inference_models.errors import (
    ForbiddenModelAccessError,
    ModelInputError,
    ModelNotFoundError,
    ModelPackageAlternativesExhaustedError,
    ModelPackageRestrictedError,
    ModelRetrievalError,
    NoModelPackagesAvailableError,
    PaymentRequiredModelAccessError,
    UnauthorizedModelAccessError,
    UsagePausedModelAccessError,
)
from inference_models.models.base.embeddings import TextImageEmbeddingModel
from inference_models.models.base.image_embeddings import (
    ImageEmbeddingModel,
    OnnxClassifierEmbeddings,
    TorchClassifierEmbeddings,
)
from inference_models.models.base.object_detection import (
    ObjectDetectionModelWithOrientedBoxes,
)
from inference_models.models.vllm_proxy.errors import VLLMConnectionError
from inference_server.framework import model_stat
from inference_server.framework.model_stat import ModelStat
from inference_server.gateway import ModelManagerGateway, ReloadAfterEvictionError
from inference_server.legacy import bridge as bridge_mod
from inference_server.legacy.bridge import (
    LegacyModelBridge,
    LoopBridge,
    SyncLegacyBridge,
    resolved_model_for,
)
from inference_server.legacy.common import ImagePayload
from inference_server.legacy.errors import LegacyHTTPError, legacy_error_response
from inference_server.legacy.load_failures import (
    ModelLoadFailedError,
    load_failure_error,
)
from inference_server.usage.rows import UsageScope, bound_scope
from tests.unit_tests.legacy.conftest import FailingUnloadGateway, FakeGateway
from tests.unit_tests.usage.conftest import FakeUsageCollector


@pytest.mark.asyncio
async def test_resolve_uses_registry_stat_and_fills_metadata(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(
        model_info={
            "ds/1": {
                "class_names": ["a", "b"],
                "actions": {"infer": {}},
                "model_class_name": "X",
            }
        }
    )
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", "key")
    assert (
        route.task_type == "object-detection"
        and route.class_names == ["a", "b"]
        and route.actions == {"infer"}
    )
    assert ("ensure_loaded", "ds/1", "key") in gw.calls
    assert await bridge.resolve("ds/1", "key") is route


@pytest.mark.asyncio
async def test_resolve_reauthorizes_every_call_even_when_cached(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)
    await bridge.resolve("ds/1", "good")
    del fake_stat["ds/1"]
    with pytest.raises(LookupError):
        await bridge.resolve("ds/1", "other")


@pytest.mark.asyncio
async def test_resolve_core_model_prefix_falls_back_to_static_table(fake_stat):
    gw = FakeGateway()
    route = await LegacyModelBridge(gw).resolve(
        "perception_encoder/PE-Core-B16-224", None
    )
    assert (
        route.task_type == "embedding"
        and route.registry_id == "perception-encoder/PE-Core-B16-224"
    )


@pytest.mark.asyncio
async def test_resolve_owlv2_static_fallback_is_object_detection(fake_stat):
    route = await LegacyModelBridge(FakeGateway()).resolve(
        "owlv2/owlv2-base-patch16-ensemble", "k"
    )
    assert (route.task_type, route.action) == ("object-detection", "infer")


@pytest.mark.asyncio
async def test_resolve_applies_sdk_alias(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("yolov8n-640", "k")
    assert (
        route.registry_id == "coco/3" and ("ensure_loaded", "coco/3", "k") in gw.calls
    )
    assert "yolov8n-640" in bridge and "coco/3" in bridge


@pytest.mark.asyncio
async def test_alias_resolves_to_canonical_route_keeping_recorded_requests(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)
    canonical = await bridge.resolve("coco/3", "k")
    bridge.record_request(canonical, "coco/3", "/infer/object_detection")
    alias_route = await bridge.resolve("yolov8n-640", "k")
    assert alias_route is canonical
    bridge.record_request(alias_route, "yolov8n-640", "/yolov8n-640")
    assert set(canonical.requested_at) == {"coco/3", "yolov8n-640"}
    assert {
        path for paths in canonical.request_paths_by_id.values() for path in paths
    } == {"/infer/object_detection", "/yolov8n-640"}


@pytest.mark.asyncio
async def test_concurrent_first_resolutions_share_one_cached_route(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway()
    plain_ensure_loaded = gw.ensure_loaded

    async def suspending_ensure_loaded(model_id, instance="", api_key="", device=""):
        await asyncio.sleep(0)
        return await plain_ensure_loaded(model_id, instance, api_key, device)

    gw.ensure_loaded = suspending_ensure_loaded
    bridge = LegacyModelBridge(gw)
    first, second = await asyncio.gather(
        bridge.resolve("ds/1", None), bridge.resolve("ds/1", None)
    )
    assert first is second
    assert {id(route) for route in bridge._routes.values()} == {id(first)}
    assert await bridge.resolve("ds/1", None) is first


@pytest.mark.asyncio
async def test_resolve_unknown_model_is_404(fake_stat):
    with pytest.raises(LookupError):
        await LegacyModelBridge(FakeGateway()).resolve("nope/1", None)


@pytest.mark.asyncio
async def test_resolve_records_requested_model_before_registry_lookup(fake_stat):
    from inference_server.middlewares.model_load import MODEL_LOAD_EVENTS

    events = []
    MODEL_LOAD_EVENTS.set(events)

    with pytest.raises(LookupError):
        await LegacyModelBridge(FakeGateway()).resolve("nope/1", None)

    assert [model_id for model_id, _, _ in events] == ["nope/1"]


@pytest.mark.asyncio
async def test_resolve_records_requested_model_when_stub_resolution_fails(fake_stat):
    from inference_server.middlewares.model_load import MODEL_LOAD_EVENTS

    events = []
    MODEL_LOAD_EVENTS.set(events)

    with pytest.raises(LegacyHTTPError) as error:
        await LegacyModelBridge(FakeGateway()).resolve("proj/0", None)

    assert error.value.status_code == 400
    assert [model_id for model_id, _, _ in events] == ["proj/0"]


def _load_events():
    from inference_server.middlewares.model_load import MODEL_LOAD_EVENTS

    events = []
    MODEL_LOAD_EVENTS.set(events)

    return events


@pytest.mark.asyncio
async def test_load_can_report_the_canonical_model_id(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    events = _load_events()

    await LegacyModelBridge(FakeGateway()).load(
        "yolov8n-640", "k", report_canonical_model_id=True
    )

    assert {model_id for model_id, _, _ in events} == {"coco/3"}


@pytest.mark.asyncio
async def test_load_reports_the_requested_model_id_by_default(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    events = _load_events()

    await LegacyModelBridge(FakeGateway()).load("yolov8n-640", "k")

    assert {model_id for model_id, _, _ in events} == {"yolov8n-640"}


@pytest.mark.asyncio
async def test_rejected_key_still_records_the_model_without_cache_auth(fake_stat):
    fake_stat["ds/1"] = UnauthorizedModelAccessError("denied")
    events = _load_events()

    with pytest.raises(Exception):
        await LegacyModelBridge(FakeGateway()).resolve("ds/1", "bad")

    assert [model_id for model_id, _, _ in events] == ["ds/1"]


@pytest.mark.asyncio
async def test_cache_auth_records_the_model_only_after_access_is_confirmed(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "MODELS_CACHE_AUTH_ENABLED", True)
    fake_stat["ds/1"] = UnauthorizedModelAccessError("denied")
    events = _load_events()

    with pytest.raises(Exception):
        await LegacyModelBridge(FakeGateway()).resolve("ds/1", "bad")

    assert events == []


@pytest.mark.asyncio
async def test_cache_auth_records_unknown_and_stub_models_only_after_the_stat(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "MODELS_CACHE_AUTH_ENABLED", True)
    events = _load_events()

    with pytest.raises(LookupError):
        await LegacyModelBridge(FakeGateway()).resolve("nope/1", "k")
    with pytest.raises(LegacyHTTPError):
        await LegacyModelBridge(FakeGateway()).resolve("proj/0", None)

    assert events == []


@pytest.mark.asyncio
async def test_cache_auth_records_a_model_that_fails_after_access_is_confirmed(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "MODELS_CACHE_AUTH_ENABLED", True)
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway()
    gw.ensure_results = [("error", 5)]
    events = _load_events()

    with pytest.raises(Exception):
        await LegacyModelBridge(gw).resolve("ds/1", "k")

    assert {model_id for model_id, _, _ in events} == {"ds/1"}


@pytest.mark.asyncio
async def test_cache_auth_is_not_applied_offline(fake_stat, monkeypatch):
    monkeypatch.setattr(bridge_mod, "MODELS_CACHE_AUTH_ENABLED", True)
    monkeypatch.setattr(bridge_mod, "LEGACY_OFFLINE_MODE", True)
    events = _load_events()

    await LegacyModelBridge(FakeGateway()).resolve("ds/1", "k")

    assert {model_id for model_id, _, _ in events} == {"ds/1"}


@pytest.mark.asyncio
async def test_capability_instance_is_recorded_under_its_registration_key(fake_stat):
    fake_stat["ds/1"] = ("classification", "infer")
    events = _load_events()

    await LegacyModelBridge(FakeGateway()).resolve(
        "ds/1", "k", instance="capabilities=image_embeddings;output_type=logits"
    )

    assert {model_id for model_id, _, _ in events} == {
        "ds/1:capabilities=image_embeddings:output_type=logits"
    }


@pytest.mark.asyncio
async def test_stat_task_type_records_the_model_before_the_stat_fails(fake_stat):
    events = _load_events()

    with pytest.raises(LookupError):
        await LegacyModelBridge(FakeGateway()).stat_task_type(
            "nope/1", "k", instance="capabilities=image_embeddings"
        )

    assert [model_id for model_id, _, _ in events] == [
        "nope/1:capabilities=image_embeddings"
    ]


@pytest.mark.asyncio
async def test_describe_lists_models_loaded_outside_the_bridge(fake_stat):
    gw = FakeGateway(
        model_info={
            "other/2": {"model_mro_names": ["YOLOv8", "ObjectDetectionModel", "object"]}
        }
    )
    await gw.load("other/2")
    routes = await LegacyModelBridge(gw).describe()
    assert [(r.model_id, r.task_type) for r in routes] == [
        ("other/2", "object-detection")
    ]


@pytest.mark.asyncio
async def test_describe_excludes_unloaded_directory_entries(fake_stat):
    class _DirectoryGateway(FakeGateway):
        async def stats(self):
            return {
                "models": {
                    "ds/1": {"state": "loaded", "loaded": True},
                    "ds/2": {"state": "loading", "loaded": False, "loading": True},
                    "ds/3": {"state": "unloaded", "loaded": False, "loading": False},
                }
            }

    bridge = LegacyModelBridge(_DirectoryGateway())
    routes = await bridge.describe()
    assert [r.model_id for r in routes] == ["ds/1", "ds/2"]
    assert bridge._loaded_ids == {"ds/1", "ds/2"}
    assert "ds/3" not in bridge


@pytest.mark.asyncio
async def test_offline_mode_skips_registry_and_uses_mro(fake_stat, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", True)
    gw = FakeGateway(
        model_info={
            "ds/1": {"model_mro_names": ["ClassificationModel"], "class_names": ["a"]}
        }
    )
    route = await LegacyModelBridge(gw).resolve("ds/1", None)
    assert route.task_type == "classification" and fake_stat == {}


@pytest.mark.asyncio
async def test_offline_mode_load_failure_is_404(fake_stat, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", True)
    gw = FakeGateway()
    gw.ensure_results = [("error", 5)]
    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gw).resolve("ds/1", None)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_model_layer_offline_skips_registry_when_server_setting_is_online(
    fake_stat, monkeypatch
):
    monkeypatch.setattr("inference_server.configuration.OFFLINE_MODE", False)
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", True)
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(
        model_info={
            "ds/1": {"model_mro_names": ["ClassificationModel"], "class_names": ["a"]}
        }
    )

    route = await LegacyModelBridge(gw).resolve("ds/1", None)

    assert route.task_type == "classification"


@pytest.mark.asyncio
async def test_model_layer_online_consults_registry_when_server_setting_is_offline(
    fake_stat, monkeypatch
):
    monkeypatch.setattr("inference_server.configuration.OFFLINE_MODE", True)
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", False)
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(
        model_info={
            "ds/1": {"model_mro_names": ["ClassificationModel"], "class_names": ["a"]}
        }
    )

    route = await LegacyModelBridge(gw).resolve("ds/1", None)

    assert route.task_type == "object-detection"


@pytest.mark.asyncio
async def test_metadata_refreshes_after_ttl(fake_stat, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_ROUTE_METADATA_TTL_S", 0)
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(model_info={"ds/1": {"class_names": ["old"]}})
    bridge = LegacyModelBridge(gw)
    assert (await bridge.resolve("ds/1", None)).class_names == ["old"]
    gw.loaded["ds/1"]["class_names"] = ["new"]
    assert (await bridge.resolve("ds/1", None)).class_names == ["new"]


@pytest.mark.asyncio
async def test_eviction_invalidates_cached_metadata(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(model_info={"ds/1": {"class_names": ["old"]}})
    bridge = LegacyModelBridge(gw)
    assert (await bridge.resolve("ds/1", None)).class_names == ["old"]

    gw.loaded.pop("ds/1")
    gw.model_info["ds/1"] = {"class_names": ["new"]}
    assert await bridge.describe() == []

    stats_reads = []
    plain_stats = gw.stats

    async def counting_stats():
        stats_reads.append(1)
        return await plain_stats()

    gw.stats = counting_stats
    route = await bridge.resolve("ds/1", None)
    assert stats_reads and route.class_names == ["new"]


_LOADING_ENTRIES = [
    {"state": "loading"},
    {"loaded": False, "loading": True, "class_names": None},
]


@pytest.mark.parametrize("loading_entry", _LOADING_ENTRIES)
@pytest.mark.asyncio
async def test_describe_during_a_reload_keeps_cached_metadata(fake_stat, loading_entry):
    fake_stat["kp/1"] = ("keypoint-detection", "infer")
    loaded_entry = {
        "state": "loaded",
        "class_names": ["person"],
        "key_points_classes": [["nose", "left_eye"]],
        "actions": {"infer": {}},
        "model_class_name": "KeypointsModel",
        "input_height": 640,
        "input_width": 640,
    }
    gw = FakeGateway(model_info={"kp/1": dict(loaded_entry)})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("kp/1", None)

    gw.loaded["kp/1"] = dict(loading_entry)
    listed = await bridge.describe()

    assert len(listed) == 1 and listed[0] is route
    assert route.class_names == ["person"]
    assert route.key_points_classes == [["nose", "left_eye"]]
    assert route.actions == {"infer"}
    assert route.model_class_name == "KeypointsModel"
    assert (route.input_height, route.input_width) == (640, 640)

    gw.loaded["kp/1"] = dict(loaded_entry, class_names=["athlete"])
    assert (await bridge.resolve("kp/1", None)).class_names == ["athlete"]


@pytest.mark.parametrize("loading_entry", _LOADING_ENTRIES)
@pytest.mark.asyncio
async def test_metadata_refresh_skips_an_entry_that_is_still_loading(
    fake_stat, monkeypatch, loading_entry
):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_ROUTE_METADATA_TTL_S", 0)
    fake_stat["ds/1"] = ("classification", "infer")
    gw = FakeGateway(model_info={"ds/1": {"class_names": ["a", "b", "c"]}})
    bridge = LegacyModelBridge(gw)
    assert (await bridge.resolve("ds/1", None)).class_names == ["a", "b", "c"]

    gw.loaded["ds/1"] = dict(loading_entry)
    route = await bridge.resolve("ds/1", None)

    assert route.class_names == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_ensure_loaded_polls_until_ready(fake_stat, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_LOAD_POLL_INTERVAL_S", 0)
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway()
    gw.ensure_results = [("load_timeout", 10), ("load_timeout", 10)]
    route = await LegacyModelBridge(gw).resolve("ds/1", None)
    assert route.task_type == "object-detection"
    assert sum(1 for c in gw.calls if c[0] == "ensure_loaded") == 3


@pytest.mark.asyncio
async def test_ensure_loaded_times_out_with_503(fake_stat, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_LOAD_POLL_INTERVAL_S", 0)
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_LOAD_TIMEOUT_S", 0)
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway()
    gw.ensure_results = [("load_timeout", 10)] * 5
    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gw).resolve("ds/1", None)
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_infer_fans_out_per_image(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): lambda img, p: ("pred", img)})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", None)
    out = await bridge.infer(
        route,
        None,
        "infer",
        [ImagePayload(b"a", 1, 1), ImagePayload(b"b", 1, 1)],
        {"confidence": 0.5},
    )
    assert out == [("pred", b"a"), ("pred", b"b")]


class _DurationGateway(FakeGateway):
    async def infer_with_duration(self, **kwargs):
        result = await self.infer(**kwargs)

        return result, float(len(kwargs["image"]))


@pytest.mark.asyncio
async def test_infer_collects_model_duration_per_image(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = _DurationGateway(predictions={("ds/1", "infer"): lambda img, p: img})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", None)

    results, durations = await bridge._infer(
        route,
        None,
        "infer",
        [ImagePayload(b"a", 1, 1), ImagePayload(b"bbb", 1, 1)],
        {},
        model_monitoring=True,
        record=False,
    )

    assert results == [b"a", b"bbb"]
    assert durations == [1.0, 3.0]


class _FailFastGateway(FakeGateway):
    def __init__(self):
        super().__init__()
        self.slow_finished = False

    async def infer_with_duration(self, **kwargs):
        if kwargs["image"] == b"slow":
            await asyncio.sleep(5)
            self.slow_finished = True

            return kwargs["image"], 1.0
        if kwargs["image"] == b"bad":
            error = RuntimeError("bad")
            error.model_duration_s = 7.0
            raise error
        await asyncio.sleep(0.05)
        raise ValueError("late")


@pytest.mark.asyncio
async def test_first_failure_in_time_wins_without_waiting_for_siblings(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = _FailFastGateway()
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", None)
    loop = asyncio.get_running_loop()
    started = loop.time()

    with pytest.raises(RuntimeError) as raised:
        await bridge._infer(
            route,
            None,
            "infer",
            [
                ImagePayload(b"slow", 1, 1),
                ImagePayload(b"late", 1, 1),
                ImagePayload(b"bad", 1, 1),
            ],
            {},
            model_monitoring=True,
            record=False,
        )

    assert loop.time() - started < 1
    assert raised.value.model_duration_s == 7.0
    assert gw.slow_finished is False


@pytest.mark.asyncio
async def test_infer_reports_no_model_duration_when_gateway_lacks_the_extension(
    fake_stat,
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): "pred"})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", None)

    results, durations = await bridge._infer(
        route,
        None,
        "infer",
        [ImagePayload(b"a", 1, 1)],
        {},
        model_monitoring=True,
        record=False,
    )

    assert results == ["pred"]
    assert durations == [None]


def _raising(error):
    def _raise(image, params):
        raise error

    return _raise


@pytest.mark.asyncio
async def test_infer_wraps_a_gateway_value_error_as_a_model_input_error(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): _raising(ValueError("bad shape"))})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", None)

    with pytest.raises(ModelInputError) as exc:
        await bridge.infer(route, None, "infer", [ImagePayload(b"a", 1, 1)], {})

    assert str(exc.value) == "bad shape"
    assert exc.value.help_url is None


@pytest.mark.asyncio
async def test_infer_raises_the_model_input_error_a_gateway_value_error_was_caused_by(
    fake_stat,
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    original = ModelInputError("bad", help_url="https://x")
    try:
        raise ValueError(str(original)) from original
    except ValueError as error:
        raised = error
    gw = FakeGateway(predictions={("ds/1", "infer"): _raising(raised)})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", None)

    with pytest.raises(ModelInputError) as exc:
        await bridge.infer(route, None, "infer", [ImagePayload(b"a", 1, 1)], {})

    assert exc.value is original


@pytest.mark.asyncio
async def test_infer_leaves_other_gateway_errors_unchanged(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): _raising(RuntimeError("boom"))})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", None)

    with pytest.raises(RuntimeError, match="boom"):
        await bridge.infer(route, None, "infer", [ImagePayload(b"a", 1, 1)], {})


@pytest.mark.asyncio
async def test_unload_drops_routes(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)
    await bridge.resolve("ds/1", None)
    await bridge.unload("ds/1")
    assert "ds/1" not in bridge and [r.model_id for r in await bridge.describe()] == []


@pytest.mark.asyncio
async def test_unload_resolves_alias_when_route_is_not_cached(fake_stat):
    gw = FakeGateway()
    await LegacyModelBridge(gw).unload("yolov8n-640")
    assert ("unload", "coco/3") in gw.calls


@pytest.mark.asyncio
async def test_sync_bridge_runs_from_plain_thread_pool_worker(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    loop = asyncio.get_running_loop()
    sync = SyncLegacyBridge(LegacyModelBridge(FakeGateway()), LoopBridge(loop))
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = await loop.run_in_executor(pool, lambda: sync.resolve("ds/1", None))
    assert result.task_type == "object-detection"
    with pytest.raises(RuntimeError):
        sync.resolve("ds/1", None)


class _StampingGateway(FakeGateway):
    def __init__(self, clock, **kwargs):
        super().__init__(**kwargs)
        self.clock = clock

    async def ensure_loaded(self, model_id, instance="", api_key="", device=""):
        fresh = model_id not in self.loaded
        result = await super().ensure_loaded(model_id, instance, api_key, device)
        if fresh:
            self.loaded[model_id]["loaded_monotonic"] = self.clock["now"]
        return result


@pytest.fixture
def server_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop, thread
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def test_sync_bridge_records_the_request_on_the_loop_thread(
    fake_stat, monkeypatch, server_loop
):
    loop, loop_thread = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    recording_threads = []

    def _clock():
        recording_threads.append(threading.get_ident())
        return 10.0

    monkeypatch.setattr(bridge_mod, "_clock", _clock)
    sync = SyncLegacyBridge(LegacyModelBridge(FakeGateway()), LoopBridge(loop))

    def _step():
        route = sync.resolve("ds/1", "k")
        sync.record_request(route, "alias-1", "/workflows/run", alias="ds/1")
        return route, bridge_mod._CURRENT_REQUEST.get()

    route, current = contextvars.copy_context().run(_step)

    assert route.requested_at == {"alias-1": 10.0}
    assert route.request_paths_by_id == {"alias-1": {"/workflows/run": 10.0}}
    assert route.request_aliases_by_id == {"alias-1": {"ds/1": 10.0}}
    assert current == {
        ("ds/1", "alias-1"): (route, "alias-1", "/workflows/run", "ds/1")
    }
    assert recording_threads == [loop_thread.ident]
    assert loop_thread.ident != threading.get_ident()
    assert bridge_mod._CURRENT_REQUEST.get() is None


def test_sync_bridge_ignores_a_request_without_model_id(fake_stat, server_loop):
    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    sync = SyncLegacyBridge(LegacyModelBridge(FakeGateway()), LoopBridge(loop))

    def _step():
        route = sync.resolve("ds/1", "k")
        sync.record_request(route, "", "/workflows/run")
        return route, bridge_mod._CURRENT_REQUEST.get()

    route, current = contextvars.copy_context().run(_step)

    assert route.requested_at == {} and current is None


def test_sync_bridge_row_survives_a_reload_triggered_by_a_later_infer(
    fake_stat, monkeypatch, server_loop
):
    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    clock = {"now": 10.0}
    monkeypatch.setattr(bridge_mod, "_clock", lambda: clock["now"])
    gateway = _StampingGateway(clock, predictions={("ds/1", "infer"): "pred"})
    bridge = LegacyModelBridge(gateway)
    sync = SyncLegacyBridge(bridge, LoopBridge(loop))

    def _step():
        route = sync.resolve("ds/1", "k")
        sync.record_request(route, "ds/1", "/workflows/run")
        gateway.loaded.pop("ds/1")
        clock["now"] = 20.0
        return sync.infer(route, "k", "infer", [ImagePayload(b"a", 1, 1)], {})

    assert contextvars.copy_context().run(_step) == ["pred"]

    routes = asyncio.run_coroutine_threadsafe(bridge.describe(), loop).result(5)
    assert gateway.loaded["ds/1"]["loaded_monotonic"] == 20.0
    assert [
        (route.registry_id, route.requested_at, route.request_paths_by_id)
        for route in routes
    ] == [("ds/1", {"ds/1": 20.0}, {"ds/1": {"/workflows/run": 20.0}})]


def _row(routes, registry_id):
    return next(route for route in routes if route.registry_id == registry_id)


def test_sync_bridge_does_not_refresh_an_earlier_model_when_a_later_one_loads(
    fake_stat, monkeypatch, server_loop
):
    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    fake_stat["ds/2"] = ("object-detection", "infer")
    clock = {"now": 10.0}
    monkeypatch.setattr(bridge_mod, "_clock", lambda: clock["now"])
    gateway = _StampingGateway(clock)
    bridge = LegacyModelBridge(gateway)
    sync = SyncLegacyBridge(bridge, LoopBridge(loop))

    def _step():
        route_a = sync.resolve("ds/1", "k")
        sync.record_request(route_a, "ds/1", "/workflows/run")
        gateway.loaded["ds/1"]["loaded_monotonic"] = 15.0
        clock["now"] = 20.0
        route_b = sync.resolve("ds/2", "k")
        sync.record_request(route_b, "ds/2", "/workflows/run")

    contextvars.copy_context().run(_step)

    routes = asyncio.run_coroutine_threadsafe(bridge.describe(), loop).result(5)
    assert _row(routes, "ds/1").request_paths_by_id.get("ds/1", {}) == {}
    assert _row(routes, "ds/2").request_paths_by_id == {
        "ds/2": {"/workflows/run": 20.0}
    }


def test_sync_bridge_reload_of_an_earlier_model_keeps_its_row_and_leaves_others(
    fake_stat, monkeypatch, server_loop
):
    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    fake_stat["ds/2"] = ("object-detection", "infer")
    clock = {"now": 10.0}
    monkeypatch.setattr(bridge_mod, "_clock", lambda: clock["now"])
    gateway = _StampingGateway(
        clock, predictions={("ds/1", "infer"): "pred", ("ds/2", "infer"): "pred"}
    )
    bridge = LegacyModelBridge(gateway)
    sync = SyncLegacyBridge(bridge, LoopBridge(loop))

    def _step():
        route_a = sync.resolve("ds/1", "k")
        sync.record_request(route_a, "ds/1", "/workflows/run")
        route_b = sync.resolve("ds/2", "k")
        sync.record_request(route_b, "ds/2", "/workflows/run")
        gateway.loaded.pop("ds/1")
        clock["now"] = 20.0
        return sync.infer(route_a, "k", "infer", [ImagePayload(b"a", 1, 1)], {})

    assert contextvars.copy_context().run(_step) == ["pred"]

    routes = asyncio.run_coroutine_threadsafe(bridge.describe(), loop).result(5)
    assert _row(routes, "ds/1").request_paths_by_id == {
        "ds/1": {"/workflows/run": 20.0}
    }
    assert _row(routes, "ds/2").request_paths_by_id == {
        "ds/2": {"/workflows/run": 10.0}
    }


def test_sync_bridge_reload_keeps_every_id_requested_for_the_same_model(
    fake_stat, monkeypatch, server_loop
):
    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    clock = {"now": 10.0}
    monkeypatch.setattr(bridge_mod, "_clock", lambda: clock["now"])
    gateway = _StampingGateway(clock, predictions={("ds/1", "infer"): "pred"})
    bridge = LegacyModelBridge(gateway)
    sync = SyncLegacyBridge(bridge, LoopBridge(loop))

    def _step():
        route = sync.resolve("ds/1", "k")
        sync.record_request(route, "ds/1", "/workflows/run")
        sync.record_request(route, "alias-1", "/infer/object_detection")
        gateway.loaded.pop("ds/1")
        clock["now"] = 20.0
        return sync.infer(route, "k", "infer", [ImagePayload(b"a", 1, 1)], {})

    assert contextvars.copy_context().run(_step) == ["pred"]

    routes = asyncio.run_coroutine_threadsafe(bridge.describe(), loop).result(5)
    assert _row(routes, "ds/1").request_paths_by_id == {
        "ds/1": {"/workflows/run": 20.0},
        "alias-1": {"/infer/object_detection": 20.0},
    }


def test_recorded_requests_are_copy_on_write_across_contexts(fake_stat, server_loop):
    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    fake_stat["ds/2"] = ("object-detection", "infer")
    sync = SyncLegacyBridge(LegacyModelBridge(FakeGateway()), LoopBridge(loop))

    def _step():
        route_a = sync.resolve("ds/1", "k")
        sync.record_request(route_a, "ds/1", "/workflows/run")
        snapshot = contextvars.copy_context()
        route_b = sync.resolve("ds/2", "k")
        sync.record_request(route_b, "ds/2", "/workflows/run")
        return snapshot, bridge_mod._CURRENT_REQUEST.get()

    snapshot, current = contextvars.copy_context().run(_step)

    assert sorted(key for key in current) == [("ds/1", "ds/1"), ("ds/2", "ds/2")]
    assert list(snapshot.run(bridge_mod._CURRENT_REQUEST.get)) == [("ds/1", "ds/1")]


@pytest.mark.asyncio
async def test_resolved_model_for_falls_back_to_registry_id(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    route = await bridge.resolve("yolov8n-640", "k")
    assert resolved_model_for(route).model_dump(exclude_none=True) == {
        "model_id": "coco/3"
    }
    route.resolved_model = {"model_id": "coco/3", "backend": "onnx"}
    assert resolved_model_for(route).backend == "onnx"


@pytest.mark.asyncio
async def test_route_carries_resolved_model_from_stats(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(
        model_info={
            "ds/1": {
                "resolved_model": {
                    "model_id": "ds/1",
                    "model_package_id": "pkg",
                    "backend": "trt",
                    "quantization": "fp16",
                }
            }
        }
    )
    route = await LegacyModelBridge(gw).resolve("ds/1", None)
    assert route.resolved_model["backend"] == "trt"


def _recording_stat(monkeypatch, table, calls):
    from inference_models.errors import ModelNotFoundError
    from inference_server.framework import model_stat

    def _metadata(model_id, api_key=None, **_):
        calls.append((model_id, api_key or ""))
        if model_id.startswith("pp_ocr"):
            raise AssertionError(f"synthetic id statted: {model_id}")
        outcome = table.get(model_id)
        if outcome is None:
            raise ModelNotFoundError(message=model_id, help_url="")
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(task_type=outcome[0])

    monkeypatch.setattr(model_stat, "get_one_page_of_model_metadata", _metadata)
    monkeypatch.setattr(model_stat, "_get_model_stat", _metadata)


@pytest.mark.asyncio
async def test_resolve_pipeline_id_stats_every_stage_with_the_callers_key(monkeypatch):
    calls = []
    _recording_stat(
        monkeypatch,
        {
            "pp-ocrv6-det/small": ("object-detection", "infer"),
            "pp-ocrv6-rec/medium": ("text-only-ocr", "infer"),
        },
        calls,
    )
    route = await LegacyModelBridge(FakeGateway()).resolve(
        "pp_ocr/small-medium", "key-1"
    )
    assert route.task_type == "structured-ocr" and route.action == "infer"
    assert route.registry_id == "pp_ocr/small-medium"
    assert sorted(calls) == [
        ("pp-ocrv6-det/small", "key-1"),
        ("pp-ocrv6-rec/medium", "key-1"),
    ]


@pytest.mark.asyncio
async def test_resolve_pipeline_id_is_lookup_error_when_a_stage_is_missing(monkeypatch):
    calls = []
    _recording_stat(
        monkeypatch, {"pp-ocrv6-det/small": ("object-detection", "infer")}, calls
    )
    with pytest.raises(LookupError):
        await LegacyModelBridge(FakeGateway()).resolve("pp_ocr/small-small", "k")
    assert ("pp-ocrv6-rec/small", "k") in calls


@pytest.mark.asyncio
async def test_resolve_pipeline_id_is_permission_error_when_a_stage_is_denied(
    monkeypatch,
):
    from inference_models.errors import UnauthorizedModelAccessError

    _recording_stat(
        monkeypatch,
        {
            "pp-ocrv6-det/small": ("object-detection", "infer"),
            "pp-ocrv6-rec/small": UnauthorizedModelAccessError(
                message="pp-ocrv6-rec/small", help_url=""
            ),
        },
        [],
    )
    with pytest.raises(PermissionError):
        await LegacyModelBridge(FakeGateway()).resolve("pp_ocr/small-small", "k")


@pytest.mark.asyncio
async def test_resolve_pipeline_id_skips_a_disabled_stage(monkeypatch):
    calls = []
    _recording_stat(
        monkeypatch, {"pp-ocrv6-det/small": ("object-detection", "infer")}, calls
    )
    route = await LegacyModelBridge(FakeGateway()).resolve("pp_ocr/small-none", "k")
    assert route.task_type == "structured-ocr"
    assert calls == [("pp-ocrv6-det/small", "k")]


@pytest.mark.asyncio
async def test_loaded_pipeline_is_reauthorized_on_every_resolve(monkeypatch):
    calls = []
    outcome = [ModelStat("structured-ocr", "infer")]

    async def _stat(common, **_):
        calls.append((common.model_id, common.api_key))
        if isinstance(outcome[0], Exception):
            raise outcome[0]
        return outcome[0]

    monkeypatch.setattr(
        "inference_server.legacy.bridge.stat_model_details_while_checking_auth", _stat
    )
    bridge = LegacyModelBridge(FakeGateway())
    await bridge.resolve("pp_ocr/small-small", "good")
    assert "pp_ocr/small-small" in bridge
    outcome[0] = PermissionError("revoked")
    with pytest.raises(PermissionError):
        await bridge.resolve("pp_ocr/small-small", "good")
    assert calls == [
        ("pp_ocr/small-small", "good"),
        ("pp_ocr/small-small", "good"),
    ]


def _rows(routes):
    rows = {
        row_key: (
            sorted(route.request_paths_by_id.get(row_key, {})),
            sorted(route.request_aliases_by_id.get(row_key, {})),
        )
        for route in routes
        for row_key in route.requested_at
    }
    return rows


async def _failed_resolve(bridge, model_id, **row):
    bridge.gateway.ensure_results.append(("error", 3))
    with pytest.raises(LegacyHTTPError):
        await bridge.resolve(model_id, "k", **row)


async def _recorded_resolve(bridge, model_id, path, alias=None):
    route = await bridge.resolve(
        model_id, "k", row_key=model_id, path=path, alias=alias
    )
    bridge.record_request(route, model_id, path, alias=alias)
    return route


@pytest.mark.asyncio
async def test_request_whose_load_failed_alone_creates_no_row(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())

    await _failed_resolve(bridge, "coco/3", row_key="coco/3", path="/p1")

    assert await bridge.describe() == []


@pytest.mark.asyncio
async def test_request_whose_load_failed_joins_the_row_of_its_own_key(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())

    await _failed_resolve(
        bridge, "yolov8n-640", row_key="yolov8n-640", path="/p1", alias="coco/3"
    )
    await _recorded_resolve(bridge, "yolov8n-640", "/p2")

    assert _rows(await bridge.describe()) == {
        "yolov8n-640": (["/p1", "/p2"], ["coco/3"])
    }


@pytest.mark.asyncio
async def test_request_whose_load_failed_stays_off_another_row_of_the_model(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())

    await _failed_resolve(
        bridge, "yolov8n-640", row_key="yolov8n-640", path="/p1", alias="coco/3"
    )
    await _recorded_resolve(bridge, "coco/3", "/p2")

    assert _rows(await bridge.describe()) == {"coco/3": (["/p2"], [])}

    await _recorded_resolve(bridge, "yolov8n-640", "/p3")

    assert _rows(await bridge.describe()) == {
        "coco/3": (["/p2"], []),
        "yolov8n-640": (["/p1", "/p3"], ["coco/3"]),
    }


@pytest.mark.asyncio
async def test_request_failing_the_model_lookup_keeps_the_request(fake_stat):
    bridge = LegacyModelBridge(FakeGateway())

    with pytest.raises(LookupError):
        await bridge.resolve("coco/3", "k", row_key="coco/3", path="/p1")

    assert bridge._pending_requests == {"coco/3": ({"/p1"}, set())}
    assert await bridge.describe() == []

    fake_stat["coco/3"] = ("object-detection", "infer")
    model_stat._negative_cache.clear()
    await _recorded_resolve(bridge, "coco/3", "/p2")

    assert _rows(await bridge.describe()) == {"coco/3": (["/p1", "/p2"], [])}


@pytest.mark.asyncio
async def test_request_refused_in_the_model_lookup_keeps_the_request(fake_stat):
    from inference_models.errors import UnauthorizedModelAccessError

    fake_stat["coco/3"] = UnauthorizedModelAccessError(message="coco/3", help_url="")
    bridge = LegacyModelBridge(FakeGateway())

    with pytest.raises(PermissionError):
        await bridge.resolve(
            "coco/3", "k", row_key="coco/3", path="/p1", alias="alias-1"
        )

    assert bridge._pending_requests == {"coco/3": ({"/p1"}, {"alias-1"})}
    assert await bridge.describe() == []

    fake_stat["coco/3"] = ("object-detection", "infer")
    await _recorded_resolve(bridge, "coco/3", "/p2")

    assert _rows(await bridge.describe()) == {"coco/3": (["/p1", "/p2"], ["alias-1"])}


def test_pending_request_bounds_are_fixed():
    assert bridge_mod._MAX_PENDING_REQUEST_KEYS == 256
    assert bridge_mod._MAX_PENDING_VALUES_PER_KEY == 64


def test_pending_requests_drop_the_least_recently_held_keys(monkeypatch):
    monkeypatch.setattr(bridge_mod, "_MAX_PENDING_REQUEST_KEYS", 4)
    bridge = LegacyModelBridge(FakeGateway())

    for index in range(4 + 5):
        bridge._hold_pending_request(f"m/{index}", "/p", None)

    assert list(bridge._pending_requests) == [f"m/{index}" for index in range(5, 9)]


def test_pending_request_held_again_moves_to_the_newest_position(monkeypatch):
    monkeypatch.setattr(bridge_mod, "_MAX_PENDING_REQUEST_KEYS", 3)
    bridge = LegacyModelBridge(FakeGateway())
    bridge._hold_pending_request("m/0", "/p1", None)
    bridge._hold_pending_request("m/1", "/p1", None)
    bridge._hold_pending_request("m/2", "/p1", None)

    bridge._hold_pending_request("m/0", "/p2", None)
    bridge._hold_pending_request("m/3", "/p1", None)

    assert list(bridge._pending_requests) == ["m/2", "m/0", "m/3"]
    assert bridge._pending_requests["m/0"] == ({"/p1", "/p2"}, set())


def test_pending_request_values_per_key_are_bounded(monkeypatch):
    monkeypatch.setattr(bridge_mod, "_MAX_PENDING_VALUES_PER_KEY", 3)
    bridge = LegacyModelBridge(FakeGateway())

    for index in range(3 + 5):
        bridge._hold_pending_request("m/0", f"/p{index}", f"a{index}")

    assert bridge._pending_requests == {
        "m/0": ({"/p0", "/p1", "/p2"}, {"a0", "a1", "a2"})
    }


@pytest.mark.asyncio
async def test_request_whose_load_failed_survives_unload_remove_and_unload_all(
    fake_stat,
):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())

    await _failed_resolve(bridge, "coco/3", row_key="coco/3", path="/p1")
    await bridge.remove("coco/3")
    await bridge.unload("coco/3")
    await bridge.unload_all()
    await _recorded_resolve(bridge, "coco/3", "/p2")

    assert _rows(await bridge.describe()) == {"coco/3": (["/p1", "/p2"], [])}


@pytest.mark.asyncio
async def test_request_whose_load_failed_leaves_with_the_removed_row(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())

    await _failed_resolve(bridge, "coco/3", row_key="coco/3", path="/p1")
    await _recorded_resolve(bridge, "coco/3", "/p2")
    await bridge.remove("coco/3")
    await _recorded_resolve(bridge, "coco/3", "/p3")

    assert _rows(await bridge.describe()) == {"coco/3": (["/p3"], [])}


@pytest.mark.asyncio
async def test_load_failing_in_the_gateway_load_keeps_the_request(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")

    class _FailingLoadGateway(FakeGateway):
        async def load(self, model_id, api_key="", timeout_s=None, pinned=True):
            return ("error", 3)

    bridge = LegacyModelBridge(_FailingLoadGateway())

    with pytest.raises(LegacyHTTPError):
        await bridge.load("coco/3", "k", row_key="coco/3", path="/model/add")

    assert _rows(await bridge.describe()) == {}

    await _recorded_resolve(bridge, "coco/3", "/p2")

    assert _rows(await bridge.describe()) == {"coco/3": (["/model/add", "/p2"], [])}


@pytest.mark.asyncio
async def test_load_failing_in_resolve_keeps_the_request_once(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    bridge.gateway.ensure_results.append(("error", 3))

    with pytest.raises(LegacyHTTPError):
        await bridge.load("coco/3", "k", row_key="coco/3", path="/model/add")
    route = await bridge.load("coco/3", "k", row_key="coco/3", path="/start/coco/3")
    bridge.record_request(route, "coco/3", "/start/coco/3")

    assert _rows(await bridge.describe()) == {
        "coco/3": (["/model/add", "/start/coco/3"], [])
    }


@pytest.mark.asyncio
async def test_offline_load_failure_keeps_the_request(fake_stat, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", True)
    bridge = LegacyModelBridge(FakeGateway())
    bridge.gateway.ensure_results.append(("error", 5))

    with pytest.raises(LegacyHTTPError) as error:
        await bridge.resolve("ds/1", None, row_key="ds/1", path="/p1")
    await _recorded_resolve(bridge, "ds/1", "/p2")

    assert error.value.status_code == 404
    assert _rows(await bridge.describe()) == {"ds/1": (["/p1", "/p2"], [])}


@pytest.mark.asyncio
async def test_failed_reload_inside_infer_does_not_join_a_failed_request(
    fake_stat, monkeypatch
):
    fake_stat["coco/3"] = ("object-detection", "infer")
    clock = {"now": 10.0}
    monkeypatch.setattr(bridge_mod, "_clock", lambda: clock["now"])
    gateway = FakeGateway(predictions={("coco/3", "infer"): "pred"})
    bridge = LegacyModelBridge(gateway)
    route = await _recorded_resolve(bridge, "coco/3", "/p2")
    await _failed_resolve(bridge, "coco/3", row_key="coco/3", path="/p1")

    clock["now"] = 20.0
    gateway.ensure_results.append(("error", 3))
    with pytest.raises(LegacyHTTPError):
        await bridge.infer(route, "k", "infer", [ImagePayload(b"a", 1, 1)], {})

    assert route.request_paths_by_id == {"coco/3": {"/p2": 20.0}}

    clock["now"] = 30.0
    await _recorded_resolve(bridge, "coco/3", "/p3")

    assert route.request_paths_by_id == {
        "coco/3": {"/p1": 30.0, "/p2": 30.0, "/p3": 30.0}
    }


@pytest.mark.asyncio
async def test_successful_reload_inside_infer_leaves_a_failed_request_pending(
    fake_stat, monkeypatch
):
    fake_stat["coco/3"] = ("object-detection", "infer")
    clock = {"now": 10.0}
    monkeypatch.setattr(bridge_mod, "_clock", lambda: clock["now"])
    gateway = _StampingGateway(clock, predictions={("coco/3", "infer"): "pred"})
    bridge = LegacyModelBridge(gateway)
    route = await _recorded_resolve(bridge, "coco/3", "/p2")
    await _failed_resolve(bridge, "coco/3", row_key="coco/3", path="/p1")
    gateway.loaded.pop("coco/3")

    clock["now"] = 20.0
    await bridge.infer(route, "k", "infer", [ImagePayload(b"a", 1, 1)], {})

    assert bridge._pending_requests == {"coco/3": ({"/p1"}, set())}
    assert _rows(await bridge.describe()) == {"coco/3": (["/p2"], [])}

    await _recorded_resolve(bridge, "coco/3", "/p3")

    assert bridge._pending_requests == {}
    assert _rows(await bridge.describe()) == {"coco/3": (["/p1", "/p2", "/p3"], [])}


def test_workflow_rerecording_a_discarded_route_leaves_the_failed_request_for_the_new_route(
    fake_stat, server_loop
):
    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = FakeGateway()
    bridge = LegacyModelBridge(gateway)
    sync = SyncLegacyBridge(bridge, LoopBridge(loop))

    def _failed_request():
        gateway.ensure_results.append(("error", 3))
        with pytest.raises(LegacyHTTPError):
            sync.resolve("ds/1", "k", row_key="ds/1", path="/failed")

    def _workflow():
        first = sync.resolve("ds/1", "k", row_key="ds/1", path="/workflows/run")
        sync.record_request(first, "ds/1", "/workflows/run")
        asyncio.run_coroutine_threadsafe(bridge.unload("ds/1"), loop).result(5)
        contextvars.copy_context().run(_failed_request)
        second = sync.resolve("ds/1", "k", row_key="ds/1", path="/workflows/run")
        sync.record_request(second, "ds/1", "/workflows/run")

    contextvars.copy_context().run(_workflow)
    routes = asyncio.run_coroutine_threadsafe(bridge.describe(), loop).result(5)

    assert _rows(routes) == {"ds/1": (["/failed", "/workflows/run"], [])}
    assert bridge._pending_requests == {}


@pytest.mark.asyncio
async def test_pending_request_stays_until_the_current_route_records(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    await _failed_resolve(bridge, "coco/3", row_key="coco/3", path="/p1")
    first = await bridge.resolve("coco/3", "k")
    await bridge.unload("coco/3")
    second = await bridge.resolve("coco/3", "k")

    bridge.record_request(first, "coco/3", "/p2")

    assert bridge._pending_requests == {"coco/3": ({"/p1"}, set())}

    bridge.record_request(second, "coco/3", "/p3")

    assert bridge._pending_requests == {}
    assert _rows([second]) == {"coco/3": (["/p1", "/p3"], [])}


@pytest.mark.asyncio
async def test_cancelled_resolve_keeps_the_request(fake_stat, monkeypatch):
    fake_stat["coco/3"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    started = asyncio.Event()
    real_stat = bridge._stat

    async def blocking_stat(model_id, registry_id, api_key):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(bridge, "_stat", blocking_stat)
    task = asyncio.ensure_future(
        bridge.resolve("coco/3", "k", row_key="coco/3", path="/cancelled")
    )
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert bridge._pending_requests == {"coco/3": ({"/cancelled"}, set())}

    monkeypatch.setattr(bridge, "_stat", real_stat)
    await _recorded_resolve(bridge, "coco/3", "/p2")

    assert _rows(await bridge.describe()) == {"coco/3": (["/cancelled", "/p2"], [])}


@pytest.mark.asyncio
async def test_cancelled_load_keeps_the_request(fake_stat):
    fake_stat["coco/3"] = ("object-detection", "infer")
    started = asyncio.Event()

    class _BlockingLoadGateway(FakeGateway):
        async def load(self, model_id, api_key="", timeout_s=None, pinned=True):
            started.set()
            await asyncio.Event().wait()

    bridge = LegacyModelBridge(_BlockingLoadGateway())
    task = asyncio.ensure_future(
        bridge.load("coco/3", "k", row_key="coco/3", path="/cancelled")
    )
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert bridge._pending_requests == {"coco/3": ({"/cancelled"}, set())}


def test_workflow_registration_whose_load_failed_joins_the_alias_row(
    fake_stat, server_loop
):
    from inference_server.workflows.models_provider import GatewayModelsProvider

    loop, _ = server_loop
    fake_stat["ds/1"] = ("object-detection", "infer")
    fake_stat["ds/2"] = ("object-detection", "infer")
    gateway = FakeGateway()
    bridge = LegacyModelBridge(gateway)
    sync = SyncLegacyBridge(bridge, LoopBridge(loop))

    def _failed_workflow():
        provider = GatewayModelsProvider(sync, "k", "/workflows/run")
        gateway.ensure_results.append(("error", 3))
        with pytest.raises(LegacyHTTPError):
            provider.add_model("ds/1", "k", model_id_alias="alias-1")
        provider.add_model("ds/2", "k")

    def _workflow():
        provider = GatewayModelsProvider(sync, "k", "/infer/workflows/ws/wf")
        provider.add_model("ds/1", "k", model_id_alias="alias-1")

    contextvars.copy_context().run(_failed_workflow)
    routes = asyncio.run_coroutine_threadsafe(bridge.describe(), loop).result(5)

    assert _rows(routes) == {"ds/2": (["/workflows/run"], [])}

    contextvars.copy_context().run(_workflow)
    routes = asyncio.run_coroutine_threadsafe(bridge.describe(), loop).result(5)

    assert _rows(routes) == {
        "ds/2": (["/workflows/run"], []),
        "alias-1": (["/infer/workflows/ws/wf", "/workflows/run"], ["ds/1"]),
    }


HELP_URL = "https://help.example/errors"


def _failure(error_type, message="boom", **detail):
    return ("error", 5, {"error_type": error_type, "message": message, **detail})


@pytest.mark.parametrize(
    "error_class,status_code",
    [
        (UnauthorizedModelAccessError, None),
        (ModelNotFoundError, None),
        (PaymentRequiredModelAccessError, 402),
        (ForbiddenModelAccessError, 403),
        (UsagePausedModelAccessError, 423),
        (NoModelPackagesAvailableError, None),
        (ModelPackageRestrictedError, None),
    ],
)
def test_load_failure_error_rebuilds_the_described_class(error_class, status_code):
    error = load_failure_error(
        _failure(
            error_class.__name__,
            "boom",
            help_url=HELP_URL,
            status_code=status_code,
            restricted=False,
        )
    )

    assert type(error) is error_class
    assert error.args == ("boom",)
    assert error.help_url == HELP_URL
    assert str(error) == f"boom - VISIT {HELP_URL} FOR FURTHER SUPPORT"
    assert getattr(error, "status_code", None) == status_code


def test_load_failure_error_keeps_a_status_the_class_does_not_carry():
    error = load_failure_error(_failure("ModelRetrievalError", status_code=403))

    assert type(error) is ModelRetrievalError
    assert error.status_code == 403
    assert str(error) == "boom"


@pytest.mark.parametrize("status_code", [503, 504])
def test_load_failure_error_rebuilds_a_vllm_connection_error_with_its_status(
    status_code,
):
    error = load_failure_error(
        _failure(
            "VLLMConnectionError",
            "sidecar down",
            help_url=HELP_URL,
            status_code=status_code,
        )
    )

    assert type(error) is VLLMConnectionError
    assert error.args == ("sidecar down",)
    assert error.help_url == HELP_URL
    assert error.status_code == status_code


def test_load_failure_error_of_a_vllm_connection_error_without_a_status_is_503():
    error = load_failure_error(_failure("VLLMConnectionError", "sidecar down"))

    assert type(error) is VLLMConnectionError
    assert error.status_code == 503


@pytest.mark.parametrize("restricted", [True, False])
def test_load_failure_error_rebuilds_exhausted_alternatives(restricted):
    error = load_failure_error(
        _failure(
            "ModelPackageAlternativesExhaustedError",
            help_url=HELP_URL,
            restricted=restricted,
        )
    )

    assert type(error) is ModelPackageAlternativesExhaustedError
    assert error.help_url == HELP_URL
    assert [type(alternative) for alternative in error.alternatives_errors] == (
        [ModelPackageRestrictedError] if restricted else []
    )


@pytest.mark.parametrize(
    "error_type",
    ["RuntimeError", "PermissionError", "LookupError", "Optional", "List", "x" * 64],
)
def test_load_failure_error_of_an_unknown_kind_is_a_load_failure_named_after_it(
    error_type,
):
    error = load_failure_error(_failure(error_type))

    assert type(error) is not ModelLoadFailedError
    assert isinstance(error, ModelLoadFailedError)
    assert type(error).__name__ == error_type
    assert type(error) is type(load_failure_error(_failure(error_type)))
    assert str(error) == "boom"
    assert not isinstance(error, (RuntimeError, LookupError, PermissionError))


@pytest.mark.parametrize(
    "error_type",
    [None, 7, "", "not an identifier", "a.b", "class", "None", "x" * 65],
)
def test_load_failure_error_with_an_unusable_class_name_is_a_plain_load_failure(
    error_type,
):
    error = load_failure_error(_failure(error_type))

    assert type(error) is ModelLoadFailedError
    assert str(error) == "boom"


def test_load_failure_error_class_names_are_bounded(monkeypatch):
    from inference_server.legacy import load_failures

    monkeypatch.setattr(load_failures, "_LOAD_FAILURE_CLASSES", {})
    monkeypatch.setattr(load_failures, "_MAX_LOAD_FAILURE_CLASSES", 2)

    names = [
        type(load_failure_error(_failure(error_type))).__name__
        for error_type in ["FirstError", "SecondError", "ThirdError", "FirstError"]
    ]

    assert names == ["FirstError", "SecondError", "ModelLoadFailedError", "FirstError"]
    assert sorted(load_failures._LOAD_FAILURE_CLASSES) == ["FirstError", "SecondError"]


@pytest.mark.parametrize(
    "result", [("error",), ("error", 5), ("error", 5, None), ("error", 5, "text")]
)
def test_load_failure_error_without_a_description_is_none(result):
    assert load_failure_error(result) is None


def _route(registry_id="ds/1"):
    return SimpleNamespace(registry_id=registry_id)


def _assert_not_ready(error, refusal):
    expected_headers = {"Retry-After": "1"}
    if refusal is not None:
        expected_headers["X-Inference-Refusal"] = refusal
    assert error.status_code == 503
    assert error.message == "Model is temporarily not ready - retry request."
    assert error.extra == {}
    assert error.headers == expected_headers


@pytest.mark.asyncio
async def test_ensure_loaded_raises_the_error_the_gateway_described():
    gateway = FakeGateway()
    gateway.ensure_results = [_failure("ModelNotFoundError", "missing")]

    with pytest.raises(ModelNotFoundError) as exc:
        await LegacyModelBridge(gateway).ensure_loaded(_route(), None)

    assert str(exc.value) == "missing"


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [("error", 5), ("error", 3), ("error",), ()])
async def test_ensure_loaded_failure_without_a_description_is_a_broken_package(result):
    gateway = FakeGateway()
    gateway.ensure_loaded = lambda *args: _returning(result)

    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gateway).ensure_loaded(_route(), None)

    assert exc.value.status_code == 500
    assert exc.value.message == "Model package is broken."
    assert exc.value.extra == {}
    assert exc.value.headers == {}


async def _returning(result):
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result", [("error", 6), ("error", 6, {"error_type": "KeyError", "message": "m"})]
)
async def test_ensure_loaded_not_loaded_code_is_not_ready_with_retry_after(result):
    gateway = FakeGateway()
    gateway.ensure_results = [result]

    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gateway).ensure_loaded(_route(), None)

    _assert_not_ready(exc.value, None)


@pytest.mark.asyncio
async def test_ensure_loaded_server_full_is_not_ready_without_polling(monkeypatch):
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_POLL_INTERVAL_S", 0)
    gateway = FakeGateway()
    gateway.ensure_results = [("server_full", 1)] * 5

    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gateway).ensure_loaded(_route(), None)

    _assert_not_ready(exc.value, "no_room")
    assert sum(1 for c in gateway.calls if c[0] == "ensure_loaded") == 1


@pytest.mark.asyncio
async def test_ensure_loaded_deadline_is_not_ready_with_retry_after(monkeypatch):
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_POLL_INTERVAL_S", 0)
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_TIMEOUT_S", 0)
    gateway = FakeGateway()
    gateway.ensure_results = [("load_timeout", 10)]

    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gateway).ensure_loaded(_route(), None)

    _assert_not_ready(exc.value, "load_timeout")


@pytest.mark.asyncio
async def test_explicit_load_timeout_is_not_ready_with_retry_after(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")

    class _TimingOutGateway(FakeGateway):
        async def load(self, model_id, api_key="", timeout_s=None, pinned=True):
            raise asyncio.TimeoutError()

    bridge = LegacyModelBridge(_TimingOutGateway())

    with pytest.raises(LegacyHTTPError) as exc:
        await bridge.load("ds/1", "k", row_key="ds/1", path="/model/add")

    _assert_not_ready(exc.value, "load_timeout")
    assert bridge._pending_requests == {"ds/1": ({"/model/add"}, set())}


@pytest.mark.asyncio
async def test_explicit_load_answered_busy_is_not_ready_with_retry_after(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")

    class _BusyGateway(FakeGateway):
        async def load(self, model_id, api_key="", timeout_s=None, pinned=True):
            return ("load_timeout", 1)

    bridge = LegacyModelBridge(_BusyGateway())

    with pytest.raises(LegacyHTTPError) as exc:
        await bridge.load("ds/1", "k", row_key="ds/1", path="/model/add")

    _assert_not_ready(exc.value, "load_timeout")
    assert bridge._pending_requests == {"ds/1": ({"/model/add"}, set())}


@pytest.mark.asyncio
async def test_explicit_load_server_full_is_not_ready_with_retry_after(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")

    class _FullGateway(FakeGateway):
        async def load(self, model_id, api_key="", timeout_s=None, pinned=True):
            return ("server_full", 1)

    bridge = LegacyModelBridge(_FullGateway())

    with pytest.raises(LegacyHTTPError) as exc:
        await bridge.load("ds/1", "k", row_key="ds/1", path="/model/add")

    _assert_not_ready(exc.value, "no_room")
    assert bridge._pending_requests == {"ds/1": ({"/model/add"}, set())}


@pytest.mark.asyncio
async def test_reload_after_eviction_without_a_recorded_failure_has_no_reason(
    fake_stat,
):
    fake_stat["ds/1"] = ("object-detection", "infer")

    def _fail_to_reload(image, params):
        raise ReloadAfterEvictionError("reload after eviction failed")

    bridge = LegacyModelBridge(
        FakeGateway(predictions={("ds/1", "infer"): _fail_to_reload})
    )
    route = await bridge.resolve("ds/1", None)

    with pytest.raises(LegacyHTTPError) as exc:
        await bridge.infer(route, None, "infer", [ImagePayload(b"a", 1, 1)], {})

    _assert_not_ready(exc.value, None)


@pytest.mark.asyncio
async def test_inference_timeout_is_not_turned_into_not_ready(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")

    def _time_out(image, params):
        raise asyncio.TimeoutError()

    bridge = LegacyModelBridge(FakeGateway(predictions={("ds/1", "infer"): _time_out}))
    route = await bridge.resolve("ds/1", None)

    with pytest.raises(asyncio.TimeoutError):
        await bridge.infer(route, None, "infer", [ImagePayload(b"a", 1, 1)], {})


@pytest.mark.asyncio
async def test_explicit_load_raises_the_error_the_gateway_described(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")

    class _FailingLoadGateway(FakeGateway):
        async def load(self, model_id, api_key="", timeout_s=None, pinned=True):
            return _failure("PaymentRequiredModelAccessError", "no credits")

    bridge = LegacyModelBridge(_FailingLoadGateway())

    with pytest.raises(PaymentRequiredModelAccessError) as exc:
        await bridge.load("ds/1", "k", row_key="ds/1", path="/model/add")

    assert exc.value.status_code == 402
    assert bridge._pending_requests == {"ds/1": ({"/model/add"}, set())}


class _SlowFailingManager:
    def __init__(self, error, fail_after_s):
        self.error = error
        self.fail_after_s = fail_after_s
        self.load_calls = 0
        self.executor = None

    def __contains__(self, key):
        return False

    def load(self, key, api_key, **kwargs):
        import time

        self.load_calls += 1
        time.sleep(self.fail_after_s)
        raise self.error


@pytest.mark.asyncio
async def test_load_failing_between_two_polls_is_reported_and_not_started_again(
    monkeypatch,
):
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_POLL_INTERVAL_S", 0.4)
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_TIMEOUT_S", 3)
    manager = _SlowFailingManager(ModelNotFoundError("missing"), fail_after_s=0.2)
    bridge = LegacyModelBridge(ModelManagerGateway(manager, load_wait_s=0.05))

    with pytest.raises(ModelNotFoundError) as exc:
        await bridge.ensure_loaded(_route(), None)

    assert str(exc.value) == "missing"
    assert manager.load_calls == 1


@pytest.mark.asyncio
async def test_poll_ignores_a_gateway_that_reports_no_last_failure(monkeypatch):
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_POLL_INTERVAL_S", 0)
    gateway = FakeGateway()
    gateway.ensure_results = [("load_timeout", 10)]
    gateway.last_load_failure = lambda model_id, instance="": None

    await LegacyModelBridge(gateway).ensure_loaded(_route(), None)

    assert [call[0] for call in gateway.calls] == ["ensure_loaded", "ensure_loaded"]


def test_workflow_thread_gets_the_error_the_gateway_described(server_loop):
    loop, _ = server_loop
    manager = _SlowFailingManager(UnauthorizedModelAccessError("denied"), 0)
    bridge = LegacyModelBridge(ModelManagerGateway(manager))
    sync = SyncLegacyBridge(bridge, LoopBridge(loop))

    with pytest.raises(UnauthorizedModelAccessError) as exc:
        sync.ensure_loaded(_route(), "k")

    assert str(exc.value) == "denied"


@pytest.mark.asyncio
async def test_route_carries_the_architecture_and_variant_of_the_registry(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer", "yolov8", "yolov8-n")

    route = await LegacyModelBridge(FakeGateway()).resolve("ds/1", "k")

    assert (route.model_architecture, route.model_variant) == ("yolov8", "yolov8-n")


@pytest.mark.asyncio
async def test_route_without_registry_labels_carries_none(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")

    route = await LegacyModelBridge(FakeGateway()).resolve("ds/1", "k")

    assert (route.model_architecture, route.model_variant) == (None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id,architecture,variant",
    [
        ("clip/ViT-B-16", "clip", "ViT-B-16"),
        (
            "grounding_dino/groundingdino_swint_ogc",
            "grounding-dino",
            "groundingdino_swint_ogc",
        ),
        ("yolo_world/l", "yolo-world", "l"),
        (
            "smolvlm2/smolvlm-2.2b-instruct",
            "smolvlm-2.2b-instruct",
            "smolvlm-2.2b-instruct",
        ),
        ("perception_encoder/PE-Core-L14-336", "perception_encoder", "PE-Core-L14-336"),
        ("sam2/hiera_large", "sam2", "hiera_large"),
        ("owlv2/owlv2-base-patch16-ensemble", "owlv2", "owlv2-base-patch16-ensemble"),
    ],
)
async def test_core_model_fallback_reports_the_legacy_architecture_and_variant(
    fake_stat, model_id, architecture, variant
):
    route = await LegacyModelBridge(FakeGateway()).resolve(model_id, "k")

    assert (route.model_architecture, route.model_variant) == (architecture, variant)


def _scope():
    collector = FakeUsageCollector()
    scope = UsageScope(collector=collector, api_key="scope-key")

    return scope, collector


class _TimedGateway(FakeGateway):
    def __init__(self, durations, **kwargs):
        super().__init__(**kwargs)
        self.durations = list(durations)

    async def infer_with_duration(self, **kwargs):
        duration = self.durations.pop(0)
        try:
            result = await self.infer(**kwargs)
        except Exception as error:
            if duration is not None:
                error.model_duration_s = duration
            raise

        return result, duration


@pytest.mark.asyncio
async def test_infer_records_one_model_row_on_the_scope_collector(
    fake_stat, monkeypatch
):
    fake_stat["coco/3"] = ("object-detection", "infer", "yolov8", "yolov8-n")
    gw = FakeGateway(
        predictions={("coco/3", "infer"): lambda img, p: ("pred", img)},
        model_info={"coco/3": {"input_height": 640, "input_width": 480}},
    )
    bridge = LegacyModelBridge(gw)
    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: next(ticks))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("yolov8n-640", "k")
        await bridge.infer(
            route,
            "k",
            "infer",
            [ImagePayload(b"a", 1, 1), ImagePayload(b"b", 1, 1)],
            {},
        )

    assert collector.rows == [
        {
            "api_key": "k",
            "category": "model",
            "resource_id": "yolov8n-640",
            "resource_details": {
                "model_architecture": "yolov8",
                "model_variant": "yolov8-n",
                "task_type": "object-detection",
                "model_input_height": 640,
                "model_input_width": 480,
            },
            "frames": 2,
            "execution_duration": 0.25,
            "fps": 0.0,
            "source_duration": 0.0,
            "billable": True,
            "is_preview": False,
            "error_type": None,
            "error_status_code": None,
            "roboflow_service_name": None,
            "roboflow_internal_secret": None,
            "megapixel_buckets": {
                "0.25-0.5": {"processed_frames": 2, "execution_duration": 0.25}
            },
        }
    ]


_PP_OCR_STAGES = {
    "pp-ocrv6-det/small": ("object-detection", "infer"),
    "pp-ocrv6-rec/small": ("text-only-ocr", "infer"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id,stats,expected",
    [
        (
            "catdog/28",
            {
                "catdog/28": (
                    "multi-label-classification",
                    "infer",
                    "vit",
                    "base-patch16-224",
                )
            },
            ("vit", "base-patch16-224", "classification"),
        ),
        (
            "multilabel_face-rcu3l/5",
            {
                "multilabel_face-rcu3l/5": (
                    "multi-label-classification",
                    "infer",
                    "dinov3_probe",
                    "vit_small_patch16_dinov3.lvd1689m",
                )
            },
            ("dinov3_probe", "vit_small_patch16_dinov3.lvd1689m", "classification"),
        ),
        (
            "flower-classification--multi-label-format/29",
            {
                "flower-classification--multi-label-format/29": (
                    "multi-label-classification",
                    "infer",
                    "resnet",
                    None,
                )
            },
            ("resnet", None, "classification"),
        ),
        (
            "trocr/trocr-base-printed",
            {
                "trocr/trocr-base-printed": (
                    "text-only-ocr",
                    "infer",
                    "tr-ocr",
                    "base",
                )
            },
            ("trocr", "trocr-base-printed", "ocr"),
        ),
        ("trocr/trocr-base-printed", {}, ("trocr", "trocr-base-printed", "ocr")),
        (
            "easy_ocr/english_g2",
            {"easy_ocr/english_g2": ("structured-ocr", "infer", "easy-ocr", "craft")},
            ("easy_ocr", "english_g2", "ocr"),
        ),
        (
            "doctr/default",
            {
                "doctr/default": (
                    "structured-ocr",
                    "infer",
                    "doctr",
                    "dbnet-rn50/crnn-vgg16",
                )
            },
            ("doctr", "default", "ocr"),
        ),
        ("pp_ocr/small-small", _PP_OCR_STAGES, ("pp_ocr", "small-small", "ocr")),
        (
            "pp_ocr/none-small",
            {"pp-ocrv6-rec/small": ("text-only-ocr", "infer")},
            ("pp_ocr", "none-small", "ocr"),
        ),
        (
            "sam/vit_h",
            {
                "sam/vit_h": (
                    "interactive-instance-segmentation",
                    "embed",
                    "sam",
                    "vit_h",
                )
            },
            ("sam", "vit_h", "unsupervised-segmentation"),
        ),
        (
            "sam2/hiera_tiny",
            {
                "sam2/hiera_tiny": (
                    "interactive-instance-segmentation",
                    "embed",
                    "sam2",
                    "hiera-tiny",
                )
            },
            ("sam2", "hiera_tiny", "unsupervised-segmentation"),
        ),
        (
            "perception_encoder/PE-Core-L14-336",
            {
                "perception-encoder/PE-Core-L14-336": (
                    "embedding",
                    "embed_images",
                    "perception-encoder",
                    "core-l14-336",
                )
            },
            ("perception_encoder", "PE-Core-L14-336", "embedding"),
        ),
        (
            "grounding_dino/default",
            {
                "grounding_dino/default": (
                    "open-vocabulary-object-detection",
                    "infer",
                    "grounding-dino",
                    "swin-t",
                )
            },
            ("grounding-dino", "default", "object-detection"),
        ),
        (
            "owlv2/owlv2-large-patch14-ensemble",
            {
                "owlv2/owlv2-large-patch14-ensemble": (
                    "open-vocabulary-object-detection",
                    "infer",
                    "owlv2",
                    "large/patch14",
                )
            },
            ("owlv2", "owlv2-large-patch14-ensemble", "object-detection"),
        ),
        (
            "clip/ViT-B-16",
            {"clip/ViT-B-16": ("embedding", "embed_images", "clip", "vit-b-16")},
            ("clip", "ViT-B-16", "embedding"),
        ),
        (
            "ds/1",
            {"ds/1": ("object-detection", "infer", "yolov8", "yolov8-n")},
            ("yolov8", "yolov8-n", "object-detection"),
        ),
        (
            "florence-2-base",
            {"florence-pretrains/3": ("vlm", "prompt", "florence-2", "base")},
            ("florence-2", "base", "lmm"),
        ),
        (
            "image-text/229",
            {"image-text/229": ("vlm", "prompt", "florence-2", "base-peft")},
            ("florence-2", "base-peft", "lmm"),
        ),
        (
            "image-text/226",
            {"image-text/226": ("vlm", "prompt", "paligemma-2", "3b-pt-224-peft")},
            ("paligemma-2", "3b-pt-224-peft", "lmm"),
        ),
        (
            "image-text/214",
            {"image-text/214": ("vlm", "prompt", "qwen25vl", "7b-peft")},
            ("qwen25vl", "7b-peft", "lmm"),
        ),
        (
            "image-text/218",
            {"image-text/218": ("vlm", "prompt", "qwen3vl", "2b-peft")},
            ("qwen3vl", "2b-peft", "lmm"),
        ),
        (
            "image-text/223",
            {"image-text/223": ("vlm", "prompt", "qwen3_5", "0.8b-peft")},
            ("qwen3_5", "0.8b-peft", "lmm"),
        ),
        (
            "qwen3_5-0.8b",
            {"qwen3_5-0.8b": ("vlm", "prompt", "qwen3_5", "qwen3_5-0.8b")},
            ("qwen3_5-0.8b", None, "lmm"),
        ),
        (
            "qwen3_8-27b",
            {"qwen3_8-27b": ("vlm", "prompt", "qwen3_8", "qwen3_8-27b")},
            ("qwen3_8-27b", None, "lmm"),
        ),
        (
            "image-text/224",
            {"image-text/224": ("vlm", "prompt", "smolvlm-v2", "256m-peft")},
            ("smolvlm-v2", "256m-peft", "lmm"),
        ),
        (
            "smolvlm2/smolvlm-2.2b-instruct",
            {
                "smolvlm2/smolvlm-2.2b-instruct": (
                    "vlm",
                    "prompt",
                    "smolvlm-v2",
                    "2.2b-instruct",
                )
            },
            ("smolvlm-2.2b-instruct", "smolvlm-2.2b-instruct", "lmm"),
        ),
        (
            "moondream2/moondream2_2b_jul24",
            {
                "moondream2/moondream2_2b_jul24": (
                    "vlm",
                    "prompt",
                    "moondream2",
                    "2b-jul24",
                )
            },
            ("moondream2", "moondream2_2b_jul24", "llm"),
        ),
        (
            "moondream2/moondream2_2b_jul24",
            {},
            ("moondream2", "moondream2_2b_jul24", "llm"),
        ),
        (
            "glm-ocr-ds/1",
            {"glm-ocr-ds/1": ("vlm", "prompt", "glm-ocr", None)},
            ("glm-ocr", None, "lmm"),
        ),
        (
            "cosmos-vlm/2",
            {"cosmos-vlm/2": ("vlm", "prompt", "cosmos3-edge", "edge-peft")},
            ("cosmos3-edge", "edge-peft", "lmm"),
        ),
    ],
)
async def test_model_row_carries_the_descriptor_the_legacy_server_reports(
    fake_stat, model_id, stats, expected
):
    fake_stat.update(stats)
    bridge = LegacyModelBridge(FakeGateway(predictions=_AnyPrediction()))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve(model_id, "k")
        runtime_task_type = route.task_type
        await bridge.infer(route, "k", route.action, [ImagePayload(b"a", 1, 1)], {})

    (row,) = collector.rows
    assert row["resource_id"] == model_id
    details = row["resource_details"]
    assert (
        details["model_architecture"],
        details.get("model_variant"),
        details["task_type"],
    ) == expected
    assert route.task_type == runtime_task_type


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "registry_latency, expected",
    [(12.5, 12.5), (7, 7.0)],
)
async def test_model_row_carries_the_latency_the_registry_reports(
    fake_stat, registry_latency, expected
):
    fake_stat["ds/1"] = (
        "object-detection",
        "infer",
        "yolo-nas",
        "yolo-nas-s",
        registry_latency,
    )
    bridge = LegacyModelBridge(FakeGateway(predictions=_AnyPrediction()))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        await bridge.infer(route, "k", route.action, [ImagePayload(b"a", 1, 1)], {})

    (row,) = collector.rows
    latency = row["resource_details"]["model_latency_ms"]
    assert type(latency) is float
    assert latency == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "registry_latency", [None, 0, -3.0, float("inf"), float("nan"), True, "12.5"]
)
async def test_model_row_leaves_out_a_latency_the_registry_omits_or_garbles(
    fake_stat, registry_latency
):
    fake_stat["ds/1"] = (
        "object-detection",
        "infer",
        "yolo-nas",
        "yolo-nas-s",
        registry_latency,
    )
    bridge = LegacyModelBridge(FakeGateway(predictions=_AnyPrediction()))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        await bridge.infer(route, "k", route.action, [ImagePayload(b"a", 1, 1)], {})

    (row,) = collector.rows
    assert "model_latency_ms" not in row["resource_details"]


class _AnyPrediction(dict):
    def __bool__(self):
        return True

    def __missing__(self, key):
        return "pred"


@pytest.mark.asyncio
async def test_infer_sums_the_model_side_durations_of_the_fanned_out_calls(
    fake_stat, monkeypatch
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = _TimedGateway(
        [0.1, 0.3], predictions={("ds/1", "infer"): lambda img, p: ("pred", img)}
    )
    bridge = LegacyModelBridge(gw)
    ticks = iter([10.0, 12.0])
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: next(ticks))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        await bridge.infer(
            route,
            "k",
            "infer",
            [ImagePayload(b"a", 100, 100), ImagePayload(b"b", 2000, 3000)],
            {},
        )

    (row,) = collector.rows
    assert row["frames"] == 2
    assert row["execution_duration"] == pytest.approx(0.4)
    assert row["megapixel_buckets"] == {
        "0-0.25": {"processed_frames": 1, "execution_duration": pytest.approx(0.1)},
        "4-8": {"processed_frames": 1, "execution_duration": pytest.approx(0.3)},
    }


@pytest.mark.asyncio
async def test_infer_falls_back_to_the_round_trip_when_a_call_has_no_duration(
    fake_stat, monkeypatch
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = _TimedGateway(
        [0.1, None], predictions={("ds/1", "infer"): lambda img, p: ("pred", img)}
    )
    bridge = LegacyModelBridge(gw)
    ticks = iter([10.0, 12.0])
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: next(ticks))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        await bridge.infer(
            route,
            "k",
            "infer",
            [ImagePayload(b"a", 100, 100), ImagePayload(b"b", 100, 100)],
            {},
        )

    (row,) = collector.rows
    assert row["execution_duration"] == 2.0
    assert row["megapixel_buckets"] == {
        "0-0.25": {"processed_frames": 2, "execution_duration": 2.0}
    }


@pytest.mark.asyncio
async def test_text_only_call_counts_one_frame_in_the_unknown_bucket(fake_stat):
    gw = FakeGateway(predictions={("clip/ViT-B-16", "embed_text"): [[1.0]]})
    bridge = LegacyModelBridge(gw)
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("clip/ViT-B-16", "k")
        await bridge.infer_params_only(route, "k", "embed_text", {"texts": ["a"]})

    (row,) = collector.rows
    assert row["frames"] == 1
    assert row["resource_id"] == "clip/ViT-B-16"
    assert "model_input_height" not in row["resource_details"]
    assert "model_input_width" not in row["resource_details"]
    assert list(row["megapixel_buckets"]) == ["unknown"]
    assert row["megapixel_buckets"]["unknown"]["processed_frames"] == 1


@pytest.mark.asyncio
async def test_infer_without_a_key_attributes_the_row_to_the_scope_key(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): lambda img, p: ("pred", img)})
    bridge = LegacyModelBridge(gw)
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        await bridge.infer(route, None, "infer", [ImagePayload(b"a", 1, 1)], {})

    assert collector.rows[0]["api_key"] == "scope-key"


@pytest.mark.asyncio
async def test_infer_without_a_scope_records_nothing(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): lambda img, p: ("pred", img)})
    bridge = LegacyModelBridge(gw)
    route = await bridge.resolve("ds/1", "k")

    assert bridge_mod.USAGE_SCOPE.get() is None
    await bridge.infer(route, "k", "infer", [ImagePayload(b"a", 1, 1)], {})
    assert bridge_mod.USAGE_SCOPE.get() is None


@pytest.mark.asyncio
async def test_failed_infer_records_the_attempted_call_with_its_error_and_reraises(
    fake_stat, monkeypatch
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): _raising(ValueError("bad shape"))})
    bridge = LegacyModelBridge(gw)
    ticks = iter([10.0, 10.5])
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: next(ticks))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        with pytest.raises(ModelInputError):
            await bridge.infer(
                route,
                "k",
                "infer",
                [ImagePayload(b"a", 1, 1), ImagePayload(b"b", 1, 1)],
                {},
            )

    (row,) = collector.rows
    assert row["resource_id"] == "ds/1"
    assert row["resource_details"] == {
        "task_type": "object-detection",
        "error": "ModelInputError: bad shape",
        "error_type": "ModelInputError",
    }
    assert row["error_type"] == "ModelInputError"
    assert row["frames"] == 2
    assert row["execution_duration"] == 0.5
    assert row["megapixel_buckets"] == {
        "0-0.25": {"processed_frames": 2, "execution_duration": 0.5}
    }


@pytest.mark.asyncio
async def test_failed_infer_records_the_round_trip_of_the_whole_call(
    fake_stat, monkeypatch
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    outcomes = iter([("pred", None), RuntimeError("broke")])

    def _second_fails(image, params):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    gw = _TimedGateway([0.2, 0.1], predictions={("ds/1", "infer"): _second_fails})
    bridge = LegacyModelBridge(gw)
    ticks = iter([10.0, 10.5])
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: next(ticks))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        with pytest.raises(RuntimeError):
            await bridge.infer(
                route,
                "k",
                "infer",
                [ImagePayload(b"a", 1, 1), ImagePayload(b"b", 1, 1)],
                {},
            )

    (row,) = collector.rows
    assert row["frames"] == 2
    assert row["execution_duration"] == 0.5
    assert row["error_type"] == "RuntimeError"
    assert row["megapixel_buckets"] == {
        "0-0.25": {"processed_frames": 2, "execution_duration": 0.5}
    }


@pytest.mark.asyncio
async def test_unrecorded_infer_records_nothing_outside_a_usage_call(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(predictions={("ds/1", "infer"): lambda img, p: ("pred", img)})
    bridge = LegacyModelBridge(gw)
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("ds/1", "k")
        await bridge.infer(
            route, "k", "infer", [ImagePayload(b"a", 1, 1)], {}, record=False
        )

    assert collector.rows == []


@pytest.mark.asyncio
async def test_usage_call_records_one_row_for_its_unrecorded_fragments(
    fake_stat, monkeypatch
):
    gw = _TimedGateway(
        [0.1, 0.2, 0.3],
        predictions={
            ("clip/ViT-B-16", "embed_images"): lambda img, p: [[1.0]],
            ("clip/ViT-B-16", "embed_text"): lambda img, p: [[1.0]],
        },
    )
    bridge = LegacyModelBridge(gw)
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: 10.0)
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("clip/ViT-B-16", "k")
        with bridge.usage_call(route, "k"):
            await bridge.infer_params_only(
                route, "k", "embed_text", {"texts": ["a"]}, record=False
            )
            await bridge.infer(
                route,
                "k",
                "embed_images",
                [ImagePayload(b"a", 100, 100)],
                {},
                record=False,
            )
            await bridge.infer(
                route,
                "k",
                "embed_images",
                [ImagePayload(b"b", 2000, 3000)],
                {},
                record=False,
            )

    (row,) = collector.rows
    assert row["resource_id"] == "clip/ViT-B-16"
    assert row["frames"] == 2
    assert row["execution_duration"] == pytest.approx(0.6)
    assert row["error_type"] is None
    assert row["megapixel_buckets"] == {
        "0-0.25": {"processed_frames": 1, "execution_duration": pytest.approx(0.24)},
        "4-8": {"processed_frames": 1, "execution_duration": pytest.approx(0.36)},
    }


@pytest.mark.asyncio
async def test_usage_call_records_a_failing_fragment_with_the_round_trip(
    fake_stat, monkeypatch
):
    gw = FakeGateway(
        predictions={("clip/ViT-B-16", "embed_text"): _raising(RuntimeError("down"))}
    )
    bridge = LegacyModelBridge(gw)
    ticks = iter([10.0, 10.1, 10.25])
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: next(ticks))
    scope, collector = _scope()
    with bound_scope(scope):
        route = await bridge.resolve("clip/ViT-B-16", "k")
        with pytest.raises(RuntimeError):
            with bridge.usage_call(route, "k"):
                await bridge.infer_params_only(
                    route, "k", "embed_text", {"texts": ["a"]}, record=False
                )

    (row,) = collector.rows
    assert row["frames"] == 1
    assert row["execution_duration"] == 0.25
    assert row["error_type"] == "RuntimeError"
    assert row["megapixel_buckets"] == {
        "unknown": {"processed_frames": 1, "execution_duration": 0.25}
    }


class _BlockingGateway(FakeGateway):
    def __init__(self, blocked_image, **kwargs):
        super().__init__(**kwargs)
        self.blocked_image = blocked_image
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()

    async def infer(self, *, model_id, image=None, action=None, **kwargs):
        if image == self.blocked_image:
            self.blocked.set()
            await self.release.wait()
        result = await super().infer(
            model_id=model_id, image=image, action=action, **kwargs
        )

        return result


@pytest.mark.asyncio
async def test_cancelled_usage_call_records_the_completed_work(fake_stat):
    gw = _BlockingGateway(
        b"b", predictions={("clip/ViT-B-16", "embed_images"): lambda img, p: [[1.0]]}
    )
    bridge = LegacyModelBridge(gw)
    scope, collector = _scope()
    payloads = [ImagePayload(data, 100, 100) for data in (b"a", b"b", b"c")]

    async def _call():
        with bound_scope(scope):
            route = await bridge.resolve("clip/ViT-B-16", "k")
            with bridge.usage_call(route, "k", images=payloads):
                for payload in payloads:
                    await bridge.infer(
                        route, "k", "embed_images", [payload], {}, record=False
                    )

    task = asyncio.create_task(_call())
    await gw.blocked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    (row,) = collector.rows
    assert row["resource_id"] == "clip/ViT-B-16"
    assert row["frames"] == 3
    assert row["error_type"] == "CancelledError"
    assert row["execution_duration"] >= 0
    assert row["megapixel_buckets"]["0-0.25"]["processed_frames"] == 3


@pytest.mark.asyncio
async def test_cancelled_infer_records_the_attempted_call(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = _BlockingGateway(
        b"b", predictions={("ds/1", "infer"): lambda img, p: ("pred", img)}
    )
    bridge = LegacyModelBridge(gw)
    scope, collector = _scope()

    async def _call():
        with bound_scope(scope):
            route = await bridge.resolve("ds/1", "k")
            await bridge.infer(
                route,
                "k",
                "infer",
                [ImagePayload(b"a", 1, 1), ImagePayload(b"b", 1, 1)],
                {},
            )

    task = asyncio.create_task(_call())
    await gw.blocked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    (row,) = collector.rows
    assert row["resource_id"] == "ds/1"
    assert row["frames"] == 2
    assert row["error_type"] == "CancelledError"


@pytest.mark.asyncio
async def test_usage_call_counts_every_image_of_the_call_when_a_fragment_fails(
    fake_stat, monkeypatch
):
    gw = FakeGateway(
        predictions={("clip/ViT-B-16", "embed_images"): _raising(RuntimeError("down"))}
    )
    bridge = LegacyModelBridge(gw)
    ticks = iter([10.0, 10.1, 10.5])
    monkeypatch.setattr(bridge_mod.time, "perf_counter", lambda: next(ticks))
    scope, collector = _scope()
    payloads = [ImagePayload(data, 100, 100) for data in (b"a", b"b", b"c")]
    with bound_scope(scope):
        route = await bridge.resolve("clip/ViT-B-16", "k")
        with pytest.raises(RuntimeError):
            with bridge.usage_call(route, "k", images=payloads):
                for payload in payloads:
                    await bridge.infer(
                        route, "k", "embed_images", [payload], {}, record=False
                    )

    (row,) = collector.rows
    assert row["frames"] == 3
    assert row["execution_duration"] == 0.5
    assert row["error_type"] == "RuntimeError"
    assert row["megapixel_buckets"] == {
        "0-0.25": {"processed_frames": 3, "execution_duration": pytest.approx(0.5)}
    }


def test_task_type_from_mro_covers_registry():
    from inference_model_manager.registry_defaults import _ACTION_CONFIGS

    unmapped = [
        name
        for name, configs in _ACTION_CONFIGS.items()
        if name not in bridge_mod._TASK_TYPE_BY_MRO
        and name not in bridge_mod._NO_HTTP_ROUTE
        and any(config[2] for config in configs)
    ]

    assert unmapped == []
    assert "ImageEmbeddingModel" in _ACTION_CONFIGS


@pytest.mark.asyncio
async def test_resolve_with_an_instance_stats_the_model_and_loads_the_instance(
    fake_stat,
):
    fake_stat["ds/1"] = ("classification", "infer")
    instance = "capabilities=image_embeddings;output_type=logits"
    gw = FakeGateway(
        model_info={
            f"ds/1:{instance}": {
                "class_names": ["a"],
                "actions": {"infer": {}, "embed_images": {}},
                "model_class_name": "ResNetForClassificationOnnx",
            }
        }
    )
    bridge = LegacyModelBridge(gw)

    route = await bridge.resolve("ds/1", "key", instance=instance)

    assert route.registry_id == f"ds/1:{instance}"
    assert route.model_id == "ds/1"
    assert route.task_type == "classification"
    assert route.actions == {"infer", "embed_images"}
    assert ("ensure_loaded", f"ds/1:{instance}", "key") in gw.calls
    assert f"ds/1:{instance}" in bridge and "ds/1" not in bridge
    assert await bridge.resolve("ds/1", "key", instance=instance) is route


@pytest.mark.asyncio
async def test_resolve_keeps_plain_and_instance_routes_apart(fake_stat):
    fake_stat["ds/1"] = ("classification", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)

    plain = await bridge.resolve("ds/1", "key")
    embedding = await bridge.resolve(
        "ds/1", "key", instance="capabilities=image_embeddings"
    )

    assert plain is not embedding
    assert plain.registry_id == "ds/1"
    assert embedding.registry_id == "ds/1:capabilities=image_embeddings"
    assert [call[1] for call in gw.calls if call[0] == "ensure_loaded"] == [
        "ds/1",
        "ds/1:capabilities=image_embeddings",
    ]


@pytest.mark.asyncio
async def test_resolve_keeps_named_instances_usable(fake_stat, monkeypatch):
    monkeypatch.setattr(bridge_mod, "LEGACY_OFFLINE_MODE", True)
    gw = FakeGateway(
        model_info={
            "ds/1:blue": {
                "class_names": ["a"],
                "actions": {"infer": {}},
                "model_mro_names": ["ClassificationModel"],
            }
        }
    )
    await gw.load("ds/1:blue")
    bridge = LegacyModelBridge(gw)

    route = await bridge.resolve("ds/1:blue", "key")

    assert route.registry_id == "ds/1:blue"
    assert route.task_type == "classification"
    assert ("ensure_loaded", "ds/1:blue", "key") in gw.calls
    assert "ds/1:blue" in bridge
    assert bridge_mod.requested_model_id_for("ds/1:blue") == "ds/1:blue"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id",
    [
        "ds/1:capabilities=image_embeddings",
        "ds/1:capabilities=image_embeddings;output_type=logits",
        "ds/1:capabilities=image_embeddings:output_type=logits",
        "ds/1:b:capabilities=image_embeddings",
    ],
)
async def test_resolve_refuses_model_ids_carrying_a_capability_instance(
    fake_stat, model_id
):
    fake_stat[model_id] = ("classification", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)

    with pytest.raises(LegacyHTTPError) as error:
        await bridge.resolve(model_id, "key")
    with pytest.raises(LegacyHTTPError):
        await bridge.stat_task_type(model_id, "key")
    with pytest.raises(LegacyHTTPError):
        await bridge.load(model_id, "key")

    assert error.value.status_code == 404
    assert gw.calls == []
    assert model_id not in bridge


@pytest.mark.asyncio
async def test_stat_task_type_reports_the_registry_task_without_loading(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)

    task_type = await bridge.stat_task_type("ds/1", "key")

    assert task_type == "object-detection"
    assert gw.calls == []


@pytest.mark.asyncio
async def test_stat_task_type_is_unknown_offline(fake_stat, monkeypatch):
    monkeypatch.setattr(bridge_mod, "LEGACY_OFFLINE_MODE", True)
    bridge = LegacyModelBridge(FakeGateway())

    assert await bridge.stat_task_type("ds/1", "key") is None


def test_requested_model_id_for_strips_the_instance_of_a_routing_key():
    from inference_server.middlewares.model_load import set_requested_model_id

    def _resolve_ids():
        set_requested_model_id("classifiers/4", requested_model_id="resnet101")
        return (
            bridge_mod.requested_model_id_for("classifiers/4"),
            bridge_mod.requested_model_id_for(
                "classifiers/4:capabilities=image_embeddings"
            ),
            bridge_mod.requested_model_id_for("other/1:capabilities=image_embeddings"),
        )

    assert contextvars.copy_context().run(_resolve_ids) == (
        "resnet101",
        "resnet101",
        "other/1",
    )


@pytest.mark.parametrize(
    "name", ["Qwen3VLVLLMProxy", "Qwen35VLLMProxy", "Qwen38VLLMProxy"]
)
def test_task_type_from_mro_maps_vllm_proxies_to_vlm(name):
    assert (
        bridge_mod._task_type_from_mro([name, "QwenVLLMProxyBase", "object"]) == "vlm"
    )


def test_task_type_from_mro_prefers_the_concrete_class():
    assert (
        bridge_mod._task_type_from_mro(
            ["OWLv2HF", "OpenVocabularyObjectDetectionModel"]
        )
        == "open-vocabulary-object-detection"
    )
    assert bridge_mod._task_type_from_mro(["Qwen35HF", "object"]) == "vlm"
    assert bridge_mod._task_type_from_mro(["L2CSNetOnnx", "object"]) == "gaze-detection"


# Stand-ins named like the real model classes, with the same bases in the same
# order: _TASK_TYPE_BY_MRO matches class names, and the real ONNX classes need
# onnxruntime, which this test environment does not install.
_EMBEDDING_MODEL_MROS = [
    (
        "pretrained_image_embeddings.pretrained_image_embeddings_onnx",
        "PretrainedImageEmbeddingOnnx",
        (ImageEmbeddingModel,),
        "embedding",
    ),
    ("clip.clip_onnx", "ClipOnnx", (TextImageEmbeddingModel,), "embedding"),
    (
        "resnet.resnet_classification_onnx",
        "ResNetForClassificationOnnx",
        (OnnxClassifierEmbeddings, ClassificationModel),
        "classification",
    ),
    (
        "resnet.resnet_classification_onnx",
        "ResNetForMultiLabelClassificationOnnx",
        (OnnxClassifierEmbeddings, MultiLabelClassificationModel),
        "multi-label-classification",
    ),
    (
        "resnet.resnet_classification_torch",
        "ResNetForClassificationTorch",
        (TorchClassifierEmbeddings, ClassificationModel),
        "classification",
    ),
    (
        "vit.vit_classification_onnx",
        "VITForClassificationOnnx",
        (OnnxClassifierEmbeddings, ClassificationModel),
        "classification",
    ),
    (
        "dinov3.dinov3_classification_onnx",
        "DinoV3ForClassificationOnnx",
        (OnnxClassifierEmbeddings, ClassificationModel),
        "classification",
    ),
    (
        "dinov3.dinov3_classification_torch",
        "DinoV3ForMultiLabelClassificationTorch",
        (TorchClassifierEmbeddings, MultiLabelClassificationModel),
        "multi-label-classification",
    ),
]


def _stand_in_mro_names(class_name, bases):
    return [cls.__name__ for cls in type(class_name, bases, {}).__mro__]


@pytest.mark.parametrize(
    "module_name,class_name,bases,task_type", _EMBEDDING_MODEL_MROS
)
def test_task_type_from_mro_types_embedding_models_without_retyping_classifiers(
    module_name, class_name, bases, task_type
):
    mro_names = _stand_in_mro_names(class_name, bases)

    assert bridge_mod._task_type_from_mro(mro_names) == task_type


@pytest.mark.parametrize(
    "module_name,class_name,bases,task_type", _EMBEDDING_MODEL_MROS
)
def test_embedding_model_stand_ins_match_the_real_class_mros(
    module_name, class_name, bases, task_type
):
    pytest.importorskip("onnxruntime")
    import importlib

    module = importlib.import_module(f"inference_models.models.{module_name}")
    real_mro_names = [cls.__name__ for cls in getattr(module, class_name).__mro__]

    assert real_mro_names == _stand_in_mro_names(class_name, bases)


@pytest.mark.parametrize(
    "model_id", ["dinov2/small", "dinov3/vits16", "siglip2/base-patch16-224"]
)
@pytest.mark.asyncio
async def test_pretrained_embedding_ids_resolve_as_requested(fake_stat, model_id):
    fake_stat[model_id] = ("embedding", "embed_images")
    instance = "capabilities=image_embeddings"
    gw = FakeGateway(
        model_info={
            f"{model_id}:{instance}": {
                "actions": {"embed_images": {}},
                "model_mro_names": [
                    "PretrainedImageEmbeddingOnnx",
                    "ImageEmbeddingModel",
                    "object",
                ],
            }
        }
    )
    bridge = LegacyModelBridge(gw)

    task_type = await bridge.stat_task_type(model_id, "key", instance)
    route = await bridge.resolve(model_id, "key", instance=instance)

    assert bridge_mod.registry_id_for(model_id) == model_id
    assert bridge_mod.request_alias_for(model_id) is None
    assert task_type == "embedding"
    assert route.registry_id == f"{model_id}:{instance}"
    assert route.task_type == "embedding"
    assert ("ensure_loaded", f"{model_id}:{instance}", "key") in gw.calls


@pytest.mark.parametrize(
    "model_id", ["dinov2/small", "dinov3/vits16", "siglip2/base-patch16-224"]
)
@pytest.mark.asyncio
async def test_disabled_pretrained_embedding_ids_answer_as_unregistered_in_legacy(
    fake_stat, monkeypatch, model_id
):
    monkeypatch.setattr(
        bridge_mod, "CORE_MODEL_PRETRAINED_IMAGE_EMBEDDINGS_ENABLED", False
    )
    fake_stat[model_id] = ("embedding", "embed_images")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)

    for call in (
        bridge.stat_task_type(model_id, "key"),
        bridge.resolve(model_id, "key"),
        bridge.load(model_id, "key"),
    ):
        with pytest.raises(LegacyHTTPError) as error:
            await call
        assert error.value.status_code == 500
        assert error.value.message == "Service misconfiguration."

    assert gw.calls == []


@pytest.mark.asyncio
async def test_disabled_pretrained_embeddings_leave_other_models_alone(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(
        bridge_mod, "CORE_MODEL_PRETRAINED_IMAGE_EMBEDDINGS_ENABLED", False
    )
    fake_stat["dinov3/2"] = ("classification", "infer")

    task_type = await LegacyModelBridge(FakeGateway()).stat_task_type("dinov3/2", "key")

    assert task_type == "classification"


@pytest.mark.parametrize(
    "mro_names",
    [
        ["Cosmos3EdgeActionRecognition", "ActionRecognitionModel", "ABC", "object"],
        ["SomeFineTune", "ActionRecognitionModel", "ABC", "object"],
    ],
)
def test_task_type_from_mro_maps_action_recognition(mro_names):
    assert bridge_mod._task_type_from_mro(mro_names) == "action-recognition"


@pytest.mark.parametrize(
    "class_name",
    ["RFDetrForOrientedObjectDetectionONNX", "RFDetrForOrientedObjectDetectionTRT"],
)
def test_task_type_from_mro_maps_oriented_box_models(class_name):
    mro_names = [
        class_name,
        *(cls.__name__ for cls in ObjectDetectionModelWithOrientedBoxes.__mro__),
    ]

    assert bridge_mod._task_type_from_mro(mro_names) == "oriented-object-detection"


@pytest.mark.asyncio
async def test_resolve_fills_video_sampling_from_metadata(fake_stat):
    fake_stat["clips/1"] = ("action-recognition", "infer")
    sampling = {
        "window_seconds": 8.0,
        "sample_fps": 2.0,
        "min_frames": 4,
        "max_frame_side": 720,
        "mode": "sliding_window",
        "max_frames": 16,
    }
    gw = FakeGateway(
        model_info={
            "clips/1": {
                "class_names": None,
                "actions": {"infer": {}},
                "model_class_name": "Cosmos3EdgeActionRecognition",
                "video_sampling": sampling,
            }
        }
    )
    bridge = LegacyModelBridge(gw)

    route = await bridge.resolve("clips/1", "key")

    assert route.task_type == "action-recognition"
    assert route.action == "infer"
    assert route.video_sampling == sampling


@pytest.mark.asyncio
async def test_resolve_leaves_video_sampling_none_for_other_models(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(
        model_info={"ds/1": {"class_names": ["a"], "actions": {"infer": {}}}}
    )
    bridge = LegacyModelBridge(gw)

    route = await bridge.resolve("ds/1", "key")

    assert route.video_sampling is None


@pytest.mark.asyncio
async def test_offline_stream_only_model_is_400(fake_stat, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", True)
    gw = FakeGateway(
        model_info={
            "sam2-rt/1": {
                "model_mro_names": ["SAM2ForStream", "object"],
                "model_class_name": "SAM2ForStream",
            }
        }
    )
    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gw).resolve("sam2-rt/1", None)
    assert exc.value.status_code == 400
    assert "streaming" in exc.value.message


@pytest.mark.asyncio
async def test_route_reads_the_stream_pipeline_depth_from_stats(fake_stat):
    fake_stat["seg/1"] = ("instance-segmentation", "infer")
    fake_stat["ds/1"] = ("object-detection", "infer")
    gw = FakeGateway(model_info={"seg/1": {"stream_pipeline_depth": 2}, "ds/1": {}})
    bridge = LegacyModelBridge(gw)

    pipelined = await bridge.resolve("seg/1", "key")
    plain = await bridge.resolve("ds/1", "key")

    assert pipelined.stream_pipeline_depth == 2
    assert plain.stream_pipeline_depth == 1


@pytest.mark.asyncio
async def test_bridge_forwards_flush_and_shutdown_to_the_gateway(fake_stat):
    gw = FakeGateway(
        model_info={
            "seg/1": {"stream_pipeline_depth": 2, "stream_pipeline_flush": ["t"]}
        }
    )
    await gw.ensure_loaded("seg/1")
    bridge = LegacyModelBridge(gw)

    flushed = await bridge.flush_model_stream_pipeline("seg/1")
    shut = await bridge.shutdown_model_stream_pipeline("seg/1")

    assert flushed == ["t"] and shut is None
    assert ("flush_model_stream_pipeline", "seg/1") in gw.calls
    assert ("shutdown_model_stream_pipeline", "seg/1") in gw.calls


def test_sync_bridge_runs_flush_and_shutdown_through_the_loop(fake_stat, server_loop):
    loop, _ = server_loop
    gw = FakeGateway(
        model_info={
            "seg/1": {"stream_pipeline_depth": 2, "stream_pipeline_flush": ["t"]}
        }
    )
    asyncio.run_coroutine_threadsafe(gw.ensure_loaded("seg/1"), loop).result(5)
    sync = SyncLegacyBridge(LegacyModelBridge(gw), LoopBridge(loop))

    flushed = sync.flush_model_stream_pipeline("seg/1")
    shut = sync.shutdown_model_stream_pipeline("seg/1")

    assert flushed == ["t"] and shut is None
    assert gw.calls[-2:] == [
        ("flush_model_stream_pipeline", "seg/1"),
        ("shutdown_model_stream_pipeline", "seg/1"),
    ]


@pytest.mark.asyncio
async def test_unload_all_unloads_the_rest_and_answers_an_error_when_one_fails(
    fake_stat,
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    fake_stat["ds/2"] = ("object-detection", "infer")
    gw = FailingUnloadGateway({"ds/1"})
    bridge = LegacyModelBridge(gw)
    await bridge.resolve("ds/1", None)
    await bridge.resolve("ds/2", None)

    with pytest.raises(LegacyHTTPError) as raised:
        await bridge.unload_all()

    assert raised.value.status_code == 500
    assert [call for call in gw.calls if call[0] == "unload"] == [
        ("unload", "ds/1"),
        ("unload", "ds/2"),
    ]
    assert "ds/1" not in bridge and "ds/2" not in bridge
    assert not bridge._routes


def test_loop_bridge_cancels_the_coroutine_when_the_wait_times_out(server_loop):
    loop, _ = server_loop
    cancelled = threading.Event()

    async def _never_finishes():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with pytest.raises(asyncio.TimeoutError) as raised:
        LoopBridge(loop).run(_never_finishes(), 0.05)

    assert legacy_error_response(raised.value).status_code == 504
    assert cancelled.wait(5)


@pytest.mark.asyncio
async def test_routes_keep_only_the_most_recently_resolved_models(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "_MAX_ROUTES", 2)
    for model_id in ("ds/1", "ds/2", "ds/3"):
        fake_stat[model_id] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    await bridge.resolve("ds/1", None)
    await bridge.resolve("ds/2", None)
    await bridge.resolve("ds/1", None)

    await bridge.resolve("ds/3", None)

    assert set(bridge._routes) == {"ds/1", "ds/3"}

    await bridge.unload("ds/3")

    assert set(bridge._routes) == {"ds/1"}


@pytest.mark.asyncio
async def test_routes_evict_an_unrequested_model_behind_protected_ones(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "_MAX_ROUTES", 4)
    for model_id in ("ds/1", "ds/2", "ds/3", "ds/4", "ds/5", "ds/6"):
        fake_stat[model_id] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    for model_id in ("ds/1", "ds/2", "ds/3", "ds/4"):
        await _recorded_resolve(bridge, model_id, "/p")

    await bridge.resolve("ds/5", None)
    await bridge.resolve("ds/6", None)

    assert set(bridge._routes) == {"ds/1", "ds/2", "ds/3", "ds/4", "ds/6"}


@pytest.mark.asyncio
async def test_route_being_recorded_survives_a_full_cache_of_protected_routes(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "_MAX_ROUTES", 3)
    for model_id in ("ds/1", "ds/2", "ds/3", "ds/4"):
        fake_stat[model_id] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    for model_id in ("ds/1", "ds/2", "ds/3", "ds/4"):
        await _recorded_resolve(bridge, model_id, f"/{model_id}")

    assert _rows(await bridge.describe())["ds/4"] == (["/ds/4"], [])


@pytest.mark.asyncio
async def test_alias_registration_survives_a_full_cache_of_protected_routes(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "_MAX_ROUTES", 4)
    for model_id in ("ds/1", "ds/2", "ds/3", "ds/4", "coco/3"):
        fake_stat[model_id] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    for model_id in ("ds/1", "ds/2", "ds/3", "ds/4"):
        await _recorded_resolve(bridge, model_id, f"/{model_id}")

    await _recorded_resolve(bridge, "yolov8n-640", "/alias")

    assert _rows(await bridge.describe())["yolov8n-640"] == (["/alias"], [])


@pytest.mark.asyncio
async def test_full_cache_evicts_back_to_the_bound_past_protected_routes(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "_MAX_ROUTES", 8)
    ids = [f"ds/{n}" for n in range(1, 10)]
    for model_id in ids:
        fake_stat[model_id] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FakeGateway())
    for model_id in ids[:4]:
        await _recorded_resolve(bridge, model_id, f"/{model_id}")
    for model_id in ids[4:8]:
        await bridge.resolve(model_id, None)

    await bridge.resolve(ids[8], None)

    assert len(bridge._routes) == 8
    assert set(ids[:4]) | {ids[8]} <= set(bridge._routes)
    assert set(_rows(await bridge.describe())) == set(ids[:4])


@pytest.mark.asyncio
async def test_failed_unload_answers_an_error_and_forgets_the_route(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    bridge = LegacyModelBridge(FailingUnloadGateway({"ds/1"}))
    await bridge.resolve("ds/1", None)

    with pytest.raises(LegacyHTTPError) as raised:
        await bridge.unload("ds/1")

    assert raised.value.status_code == 500
    assert not bridge._routes and "ds/1" not in bridge


@pytest.mark.asyncio
async def test_route_with_rows_of_a_resident_model_outlives_the_route_bound(
    fake_stat, monkeypatch
):
    monkeypatch.setattr(bridge_mod, "_MAX_ROUTES", 2)
    for model_id in ("coco/3", "ds/1", "ds/2", "ds/3"):
        fake_stat[model_id] = ("object-detection", "infer")
    gw = FakeGateway()
    bridge = LegacyModelBridge(gw)
    await _recorded_resolve(bridge, "yolov8n-640", "/p1")
    await _recorded_resolve(bridge, "coco/3", "/p2")
    for model_id in ("ds/1", "ds/2", "ds/3"):
        await bridge.resolve(model_id, None)

    await bridge.remove("coco/3")

    assert _rows(await bridge.describe()) == {"yolov8n-640": (["/p1"], [])}
    assert [call for call in gw.calls if call[0] == "unload"] == []


@pytest.mark.asyncio
async def test_load_poll_ends_within_its_deadline(monkeypatch):
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(bridge_mod, "LEGACY_LOAD_TIMEOUT_S", 1.0)
    gateway = FakeGateway()

    async def _waiting_ensure_loaded(model_id, instance="", api_key="", device=""):
        await asyncio.sleep(0.8)
        return ("load_timeout", 1)

    gateway.ensure_loaded = _waiting_ensure_loaded
    started = time.monotonic()

    with pytest.raises(LegacyHTTPError) as exc:
        await LegacyModelBridge(gateway).ensure_loaded(_route(), None)

    _assert_not_ready(exc.value, "load_timeout")
    assert time.monotonic() - started < 1.15
