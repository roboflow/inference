"""Unit tests for ModelManager.

Uses mock backends — no real models, no GPU, no torch. Fast.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import logging
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from inference_model_manager.backends.direct import DirectBackend
from inference_model_manager.errors import ModelNotLoadedError
from inference_model_manager.model_manager import ModelManager
from inference_model_manager.registry_defaults import registry as _registry
from inference_model_manager.serializers_typed import serialize_passthrough
from inference_model_manager.validators import validate_passthrough

# ─── Fake model + backend ──────────────────────────────────────────


REQUEST_ID: contextvars.ContextVar = contextvars.ContextVar("request_id", default=None)


@pytest.fixture(autouse=True)
def _default_device_is_cpu(monkeypatch):
    import inference_models.configuration as models_cfg

    monkeypatch.setattr(models_cfg, "DEFAULT_DEVICE_STR", "cpu")


class FakeModel:
    """Minimal model for unit tests. No base class needed."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._inference_count = 0
        self.seen_request_ids: list = []

    def infer(self, images=None, **kwargs) -> Any:
        self._inference_count += 1
        self.seen_request_ids.append(REQUEST_ID.get())
        return {"prediction": "fake", "model_id": self.model_id}


# Register FakeModel in registry so dispatch can find it.
_registry.register(
    FakeModel,
    "infer",
    method="infer",
    default=True,
    params=["images"],
    validator=validate_passthrough,
    serializer=serialize_passthrough,
    response_type="roboflow-generic-v1",
)


class FakeBackend:
    """Minimal Backend stand-in for unit tests."""

    def __init__(self, model_id: str, **kwargs):
        self._fake_model = FakeModel(model_id)
        self._state = "loaded"
        self._unloaded = False
        self.last_used_ts = None

    @property
    def model(self) -> FakeModel:
        return self._fake_model

    # Lifecycle
    def unload(self, drain: bool = False, drain_timeout_s: float = 30.0) -> None:
        self._state = "unhealthy"
        self._unloaded = True

    # Observability
    @property
    def device(self) -> str:
        return "cpu"

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_healthy(self) -> bool:
        return self._state == "loaded"

    @property
    def is_accepting(self) -> bool:
        return self._state == "loaded"

    @property
    def queue_depth(self) -> int:
        return 0

    @property
    def max_batch_size(self) -> Optional[int]:
        return None

    def record_inference(self, t0: float, error: bool = False) -> None:
        pass

    def drain_and_unload(self, timeout_s: float = 30.0) -> None:
        self.unload()

    def stats(self) -> Dict[str, Any]:
        return {
            "backend_type": "fake",
            "state": self.state,
            "is_accepting": self.is_accepting,
            "inference_count": self._fake_model._inference_count,
            "error_count": 0,
        }

    @property
    def class_names(self) -> Optional[List[str]]:
        return ["cat", "dog"]


def _patch_create_backend(manager: ModelManager, backends: Dict[str, FakeBackend]):
    """Monkey-patch _create_backend to return FakeBackend instances."""
    original = manager._create_backend

    def fake_create(model_id, api_key, backend, **kwargs):
        fb = FakeBackend(model_id)
        backends[model_id] = fb
        return fb

    manager._create_backend = fake_create


# ─── Tests ──────────────────────────────────────────────────────────


class TestModelManagerLifecycle:

    def test_load_and_contains(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        assert "model-a" in mm
        assert len(mm) == 1
        assert mm.loaded_models == ["model-a"]

    def test_load_duplicate_raises(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})

        mm.load("model-a", api_key="")
        with pytest.raises(ValueError, match="already loaded"):
            mm.load("model-a", api_key="")

    def test_unload(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        mm.unload("model-a")

        assert "model-a" not in mm
        assert len(mm) == 0
        assert backends["model-a"]._unloaded is True

    @pytest.mark.parametrize(
        "call",
        [
            lambda mm: mm.unload("nonexistent"),
            lambda mm: mm.pin("nonexistent"),
            lambda mm: mm.process("nonexistent", images="image"),
            lambda mm: mm.model_stats("nonexistent"),
        ],
        ids=["unload", "pin", "process", "model_stats"],
    )
    def test_missing_model_raises_model_not_loaded_error(self, call):
        mm = ModelManager()

        with pytest.raises(ModelNotLoadedError) as raised:
            call(mm)

        assert isinstance(raised.value, KeyError)
        assert raised.value.args == ("Model 'nonexistent' is not loaded",)

    def test_unload_missing_raises(self):
        mm = ModelManager()
        with pytest.raises(KeyError, match="not loaded"):
            mm.unload("nonexistent")

    def test_load_multiple_models(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})

        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")
        mm.load("model-c", api_key="")

        assert len(mm) == 3
        assert set(mm.loaded_models) == {"model-a", "model-b", "model-c"}

    def test_shutdown_unloads_all(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")
        mm.shutdown()

        assert len(mm) == 0
        assert backends["model-a"]._unloaded is True
        assert backends["model-b"]._unloaded is True


class TestModelManagerInference:

    def test_process(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        result = mm.process("model-a", images="some_image")

        assert result == {
            "type": "roboflow-generic-v1",
            "data": {"prediction": "fake", "model_id": "model-a"},
        }
        assert backends["model-a"]._fake_model._inference_count == 1

    def test_process_missing_model_raises(self):
        mm = ModelManager()
        with pytest.raises(KeyError, match="not loaded"):
            mm.process("nonexistent", images="image")

    def test_submit(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        future = mm.submit("model-a", images="some_image")
        result = future.result(timeout=5)

        assert result is not None

    def test_submit_records_inference_stats(self):
        """submit() direct path must call backend.record_inference (P3 #1)."""
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        fb = backends["model-a"]
        recorded: list[bool] = []
        original = fb.record_inference

        def _spy(t0: float, error: bool = False) -> None:
            recorded.append(error)
            original(t0, error=error)

        fb.record_inference = _spy

        mm.submit("model-a", images="img").result(timeout=5)
        assert recorded == [False]

    def test_submit_validates_action(self):
        """submit() direct path must raise on unknown action before queuing."""
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")

        with pytest.raises(ValueError):
            mm.submit("model-a", action="nonexistent-action", images="img")

    def test_process_async(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        result = asyncio.run(mm.process_async("model-a", images="some_image"))

        assert result == {
            "type": "roboflow-generic-v1",
            "data": {"prediction": "fake", "model_id": "model-a"},
        }

    def test_process_async_carries_the_callers_context_into_the_model(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")

        async def _call():
            REQUEST_ID.set("req-1")
            await mm.process_async("model-a", images="some_image")

        asyncio.run(_call())

        assert backends["model-a"].model.seen_request_ids == ["req-1"]

    @pytest.mark.parametrize("cap, expected_max", [(1, 1), (0, 2)])
    def test_process_async_per_model_cap_limits_overlap(
        self, monkeypatch, cap, expected_max
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", cap)
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")
        counter = {"now": 0, "max": 0}
        lock = threading.Lock()

        def slow_infer(images=None, **kwargs):
            with lock:
                counter["now"] += 1
                counter["max"] = max(counter["max"], counter["now"])
            threading.Event().wait(0.2)
            with lock:
                counter["now"] -= 1
            return {"prediction": "fake"}

        backends["model-a"].model.infer = slow_infer

        async def _run():
            await asyncio.gather(
                mm.process_async("model-a", images="i"),
                mm.process_async("model-a", images="i"),
            )

        asyncio.run(_run())

        assert counter["max"] == expected_max

    def test_process_async_per_model_cap_does_not_block_other_models(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 2)
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")
        release = threading.Event()
        entered = threading.Event()

        def blocking_infer(images=None, **kwargs):
            entered.set()
            release.wait(5)
            return {"prediction": "fake"}

        backends["model-a"].model.infer = blocking_infer

        async def _run():
            slow = asyncio.create_task(mm.process_async("model-a", images="i"))
            queued = asyncio.create_task(mm.process_async("model-a", images="i"))
            while not entered.is_set():
                await asyncio.sleep(0.01)
            other = await asyncio.wait_for(
                mm.process_async("model-b", images="i"), timeout=2
            )
            release.set()
            await asyncio.gather(slow, queued)
            return other

        other = asyncio.run(_run())

        assert other["data"]["model_id"] == "model-b"

    def test_process_async_per_model_cap_survives_successive_event_loops(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")

        async def _run():
            await asyncio.gather(
                mm.process_async("model-a", images="i"),
                mm.process_async("model-a", images="i"),
            )

        asyncio.run(_run())
        asyncio.run(_run())

    def test_process_async_per_model_cap_holds_permit_after_caller_cancellation(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 2)
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")
        release = threading.Event()
        first_entered = threading.Event()
        second_entered = threading.Event()
        calls = []

        def blocking_infer(images=None, **kwargs):
            calls.append(images)
            if images == "first":
                first_entered.set()
                release.wait(5)
            else:
                second_entered.set()
            return {"prediction": "fake"}

        backends["model-a"].model.infer = blocking_infer

        async def _run():
            first = asyncio.create_task(mm.process_async("model-a", images="first"))
            while not first_entered.is_set():
                await asyncio.sleep(0.005)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(mm.process_async("model-a", images="second"))
            await asyncio.sleep(0.2)
            started_while_blocked = second_entered.is_set()
            release.set()
            result = await asyncio.wait_for(second, timeout=5)
            return started_while_blocked, result

        started_while_blocked, result = asyncio.run(_run())

        assert started_while_blocked is False
        assert result["data"]["prediction"] == "fake"
        assert calls == ["first", "second"]

    def test_process_async_per_model_cap_drops_a_queued_job_on_caller_cancellation(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")
        mm._executor.shutdown(wait=False)
        mm._executor = ThreadPoolExecutor(max_workers=1)
        gate = threading.Event()
        mm._executor.submit(gate.wait)
        calls = []

        def recording_infer(images=None, **kwargs):
            calls.append(images)
            return {"prediction": "fake"}

        backends["model-a"].model.infer = recording_infer

        async def _run():
            first = asyncio.create_task(mm.process_async("model-a", images="first"))
            for _ in range(5):
                await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            permit_free = not mm._inflight_semaphores["model-a"].locked()
            second = asyncio.create_task(mm.process_async("model-a", images="second"))
            gate.set()
            await asyncio.wait_for(second, timeout=5)
            return permit_free

        try:
            permit_free = asyncio.run(_run())
        finally:
            gate.set()
            mm._executor.shutdown(wait=True)

        assert permit_free is True
        assert calls == ["second"]

    def test_process_async_per_model_cap_does_not_retain_finished_event_loops(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        loops = []

        async def _run():
            loops.append(weakref.ref(asyncio.get_running_loop()))
            await asyncio.gather(
                mm.process_async("model-a", images="i"),
                mm.process_async("model-a", images="i"),
            )

        asyncio.run(_run())
        asyncio.run(_run())
        gc.collect()

        assert loops[0]() is None

    def test_infer_routes_to_correct_model(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")

        r_a = mm.process("model-a", images="img")
        r_b = mm.process("model-b", images="img")

        assert r_a["data"]["model_id"] == "model-a"
        assert r_b["data"]["model_id"] == "model-b"
        assert backends["model-a"]._fake_model._inference_count == 1
        assert backends["model-b"]._fake_model._inference_count == 1


class TestModelManagerObservability:

    def test_stats_empty(self):
        mm = ModelManager()
        s = mm.stats()

        assert s["models_loaded"] == []
        assert s["models"] == []
        assert isinstance(s["gpus"], list)

    def test_stats_with_models(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")
        mm.process("model-a", images="img")

        s = mm.stats()

        assert set(s["models_loaded"]) == {"model-a", "model-b"}
        assert len(s["models"]) == 2

        model_stats = {m["model_id"]: m for m in s["models"]}
        assert model_stats["model-a"]["inference_count"] == 1
        assert model_stats["model-b"]["inference_count"] == 0

    def test_stats_carry_model_description_keys_on_every_entry(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})

        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")

        for entry in mm.stats()["models"]:
            for key in (
                "input_height",
                "input_width",
                "vram_bytes",
                "loaded_monotonic",
            ):
                assert key in entry
                assert entry[key] is None

    def test_stats_report_cuda_device_total_memory(self):
        import torch

        props = MagicMock(spec=["name", "total_memory"])
        props.name = "Fake GPU"
        props.total_memory = 8 * 1024 * 1024 * 1024
        mm = ModelManager()

        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "device_count", return_value=1
        ), patch.object(
            torch.cuda, "get_device_properties", return_value=props
        ), patch.object(
            torch.cuda, "memory_allocated", return_value=0
        ), patch.object(
            torch.cuda, "memory_reserved", return_value=0
        ):
            gpus = mm.stats()["gpus"]

        assert gpus == [
            {
                "device": "cuda:0",
                "name": "Fake GPU",
                "total_mb": 8192.0,
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
            }
        ]

    def test_total_vram_bytes_sums_reported_models(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")
        original_stats = backends["model-a"].stats
        backends["model-a"].stats = lambda: {**original_stats(), "vram_bytes": 250}

        s = mm.stats()

        assert s["total_vram_bytes"] == 250
        model_stats = {m["model_id"]: m for m in s["models"]}
        assert model_stats["model-a"]["vram_bytes"] == 250
        assert model_stats["model-b"]["vram_bytes"] is None

    def test_total_vram_bytes_is_none_when_no_model_reports_it(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        mm.load("model-b", api_key="")

        assert mm.stats()["total_vram_bytes"] is None

    def test_model_stats(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)

        mm.load("model-a", api_key="")
        s = mm.model_stats("model-a")

        assert s["model_id"] == "model-a"
        assert s["backend_type"] == "fake"
        assert s["state"] == "loaded"

    def test_model_stats_missing_raises(self):
        mm = ModelManager()
        with pytest.raises(KeyError, match="not loaded"):
            mm.model_stats("nonexistent")


class TestActionRecognitionDispatch:

    def _load_action_model(self, mm: ModelManager, model):
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("clips/1", api_key="")
        backends["clips/1"]._fake_model = model
        return backends["clips/1"]

    def test_frames_reach_infer_as_one_list(self):
        from inference_models.models.base.action_recognition import (
            ActionRecognitionModel,
            ActionRecognitionPrediction,
        )

        calls = []

        class FakeActionRecognition(ActionRecognitionModel):
            _inference_count = 0

            @classmethod
            def from_pretrained(cls, model_name_or_path, **kwargs):
                return cls()

            @property
            def class_names(self):
                return ["wave", "jump"]

            def infer(self, frames, class_names=None, fps=None, **kwargs):
                calls.append((frames, class_names, fps))
                return [ActionRecognitionPrediction(0, 1, "wave")]

        mm = ModelManager()
        self._load_action_model(mm, FakeActionRecognition())
        frames = [object(), object(), object(), object()]

        mm.process(
            "clips/1",
            action="infer",
            serialize=False,
            wire_marshalling=True,
            frames=frames,
            class_names=["wave"],
            fps=2.0,
        )

        assert calls == [(frames, ["wave"], 2.0)]
        assert calls[0][0] is frames

    def test_stats_report_video_sampling_as_plain_dict(self):
        from inference_models.models.base.action_recognition import (
            ActionRecognitionModel,
            VideoSampling,
        )

        class FakeActionRecognition(ActionRecognitionModel):
            _inference_count = 0

            @classmethod
            def from_pretrained(cls, model_name_or_path, **kwargs):
                return cls()

            @property
            def class_names(self):
                return None

            @property
            def video_sampling(self):
                return VideoSampling(window_seconds=8.0, sample_fps=2.0, max_frames=16)

            def infer(self, frames, class_names=None, fps=None, **kwargs):
                return []

        from inference_model_manager.backends.direct import DirectBackend

        backend = DirectBackend.__new__(DirectBackend)
        backend._model = FakeActionRecognition()

        assert backend.video_sampling == {
            "window_seconds": 8.0,
            "sample_fps": 2.0,
            "min_frames": 4,
            "max_frame_side": None,
            "mode": "sliding_window",
            "max_frames": 16,
            "requires_regular_sampling": False,
            "max_sample_lateness_seconds": 0.0,
            "fixed_sample_fps": False,
            "overlap_frames": 0,
            "end_aligned": False,
        }

        mm = ModelManager()
        fake_backend = self._load_action_model(mm, FakeActionRecognition())
        fake_backend.video_sampling = backend.video_sampling

        entry = next(m for m in mm.stats()["models"] if m["model_id"] == "clips/1")

        assert entry["video_sampling"] == backend.video_sampling

    def test_stats_report_no_video_sampling_without_one(self):
        from inference_model_manager.backends.direct import DirectBackend

        backend = DirectBackend.__new__(DirectBackend)
        backend._model = FakeModel("plain")

        assert backend.video_sampling is None

        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("plain/1", api_key="")

        entry = next(m for m in mm.stats()["models"] if m["model_id"] == "plain/1")

        assert entry["video_sampling"] is None


class TestOrientedObjectDetectionDispatch:

    def test_infer_returns_the_raw_detections_with_numpy_fields(self):
        import torch

        from inference_models.models.auto_loaders.entities import PreProcessingOverrides
        from inference_models.models.base.object_detection import (
            ObjectDetectionModelWithOrientedBoxes,
            OrientedDetections,
        )

        received = []

        class FakeOrientedBoxes(ObjectDetectionModelWithOrientedBoxes):
            _inference_count = 0

            @classmethod
            def from_pretrained(cls, model_name_or_path, **kwargs):
                return cls()

            @property
            def class_names(self):
                return ["forklift", "scissor-lift"]

            def pre_process(self, images, **kwargs):
                return images, None

            def forward(self, pre_processed_images, **kwargs):
                return pre_processed_images

            def post_process(self, model_results, pre_processing_meta, **kwargs):
                received.append(kwargs)
                return [
                    OrientedDetections(
                        obb=torch.tensor([[10.0, 20.0, 4.0, 2.0, 0.5]]),
                        class_id=torch.tensor([1], dtype=torch.int32),
                        confidence=torch.tensor([0.75]),
                        heading=torch.tensor([True]),
                        image_metadata={"class_heading": {"forklift": True}},
                    )
                ]

        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("obb/1", api_key="")
        backends["obb/1"]._fake_model = FakeOrientedBoxes()

        result = mm.process(
            "obb/1",
            action="infer",
            serialize=False,
            wire_marshalling=True,
            images=np.zeros((4, 4, 3), dtype=np.uint8),
            confidence=0.5,
            max_detections=10,
            disable_preproc_static_crop=True,
        )

        assert isinstance(result, OrientedDetections)
        assert all(
            isinstance(field, np.ndarray)
            for field in (
                result.obb,
                result.class_id,
                result.confidence,
                result.heading,
            )
        )
        assert result.obb.tolist() == [[10.0, 20.0, 4.0, 2.0, 0.5]]
        assert result.class_id.tolist() == [1]
        assert result.confidence.tolist() == [0.75]
        assert result.heading.tolist() == [True]
        assert result.image_metadata == {"class_heading": {"forklift": True}}
        assert received == [
            {
                "confidence": 0.5,
                "max_detections": 10,
                "pre_processing_overrides": PreProcessingOverrides(
                    disable_contrast_enhancement=False,
                    disable_grayscale=False,
                    disable_static_crop=True,
                ),
            }
        ]


class TestAnomalyClassificationDefaultProcess:
    def test_two_image_anomaly_prediction_serializes_per_image(self):
        import torch

        from inference_models import ClassificationModel
        from inference_models.models.common.anomaly_detection import (
            AnomalyCalibration,
            AnomalyRawPrediction,
            post_process_anomaly_scores,
        )

        class FakeAnomalyModel(ClassificationModel):
            _inference_count = 0

            @classmethod
            def from_pretrained(cls, model_name_or_path, **kwargs):
                return cls()

            @property
            def class_names(self):
                return ["normal", "anomalous"]

            def pre_process(self, images, **kwargs):
                return images

            def forward(self, pre_processed_images, **kwargs):
                return AnomalyRawPrediction(
                    scores=torch.tensor([0.5, 3.0]),
                    maps=torch.zeros((2, 2, 2)),
                    original_sizes_hw=[(8, 8), (8, 8)],
                )

            def post_process(
                self,
                model_results,
                include_anomaly_map=False,
                confidence="best",
                **kwargs,
            ):
                return post_process_anomaly_scores(
                    model_results,
                    calibration=AnomalyCalibration(threshold=2.0, scale=1.0),
                    include_anomaly_map=include_anomaly_map,
                    confidence=confidence,
                    recommended_parameters=None,
                )

        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("anomaly/1", api_key="")
        backends["anomaly/1"]._fake_model = FakeAnomalyModel()

        out = mm.process("anomaly/1", images=["a", "b"], include_anomaly_map=True)

        assert out["type"] == "roboflow-classification-compact-v1"
        assert [item["anomaly_score"] for item in out["batch"]] == [0.5, 3.0]
        assert [item["is_anomalous"] for item in out["batch"]] == [False, True]
        assert all(item["anomaly_map"].shape == (2, 2) for item in out["batch"])


class TestParamsOnlyWireMarshalling:

    def _process(self, returned, **kwargs):
        class ReturningModel(FakeModel):
            def infer(self, images=None, **infer_kwargs):
                return returned

        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("plain/1", api_key="")
        backends["plain/1"]._fake_model = ReturningModel("plain/1")
        return mm.process(
            "plain/1", action="infer", serialize=False, wire_marshalling=True, **kwargs
        )

    def test_params_only_list_result_is_returned_whole(self):
        assert self._process(["s1", "s2", "s3"], fps=2.0) == ["s1", "s2", "s3"]

    def test_params_only_empty_list_result_is_returned_whole(self):
        assert self._process([], fps=2.0) == []

    def test_params_only_array_result_is_returned_whole(self):
        import numpy as np

        result = self._process(np.arange(6).reshape(3, 2), fps=2.0)

        assert result.shape == (3, 2)

    def test_params_only_result_is_converted_to_numpy(self):
        import torch

        result = self._process([torch.ones(2)], fps=2.0)

        assert type(result[0]).__name__ == "ndarray"

    def test_single_image_one_element_list_is_still_unwrapped(self):
        assert self._process(["only"], images=object()) == "only"

    def test_single_image_list_of_one_is_still_unwrapped(self):
        assert self._process(["only"], images=[object()]) == "only"

    def test_batch_of_images_is_still_split_per_image(self):
        assert self._process(["a", "b"], images=[object(), object()]) == ["a", "b"]


class _ColorFormatInferModel(FakeModel):
    def infer(self, images=None, input_color_format=None, **kwargs):
        self.seen_kwargs = {"input_color_format": input_color_format, **kwargs}
        return ["result"] * (len(images) if isinstance(images, list) else 1)


class _ColorFormatPreProcessModel(FakeModel):
    def infer(self, images=None, **kwargs):
        self.seen_kwargs = kwargs
        return ["result"] * (len(images) if isinstance(images, list) else 1)

    def pre_process(self, images, input_color_format=None, **kwargs):
        return images, None


class _NoColorFormatModel(FakeModel):
    def infer(self, images=None, **kwargs):
        self.seen_kwargs = kwargs
        return ["result"] * (len(images) if isinstance(images, list) else 1)


class TestDecodedImageColorFormat:

    def _process(self, model, decoded, **kwargs):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("plain/1", api_key="")
        backend = backends["plain/1"]
        backend._fake_model = model
        decoded_iter = iter(decoded)
        backend._decode_input = lambda raw: next(decoded_iter)
        mm.process(
            "plain/1", action="infer", serialize=False, wire_marshalling=True, **kwargs
        )

        return model.seen_kwargs

    def test_decoded_tensor_is_declared_rgb(self):
        import torch

        seen = self._process(
            _ColorFormatInferModel("plain/1"),
            [torch.zeros((3, 4, 4), dtype=torch.uint8)],
            images=b"jpeg",
        )

        assert seen["input_color_format"] == "rgb"

    def test_decoded_ndarray_is_declared_bgr(self):
        seen = self._process(
            _ColorFormatInferModel("plain/1"),
            [np.zeros((4, 4, 3), dtype=np.uint8)],
            images=b"jpeg",
        )

        assert seen["input_color_format"] == "bgr"

    def test_declared_on_pre_process_only_is_still_set(self):
        import torch

        seen = self._process(
            _ColorFormatPreProcessModel("plain/1"),
            [torch.zeros((3, 4, 4), dtype=torch.uint8)] * 2,
            images=[b"a", b"b"],
        )

        assert seen["input_color_format"] == "rgb"

    def test_caller_supplied_format_is_preserved(self):
        import torch

        seen = self._process(
            _ColorFormatInferModel("plain/1"),
            [torch.zeros((3, 4, 4), dtype=torch.uint8)],
            images=b"jpeg",
            input_color_format="bgr",
        )

        assert seen["input_color_format"] == "bgr"

    def test_model_without_the_param_is_not_given_it(self):
        seen = self._process(
            _NoColorFormatModel("plain/1"),
            [np.zeros((4, 4, 3), dtype=np.uint8)],
            images=b"jpeg",
        )

        assert "input_color_format" not in seen

    def test_mixed_tensor_and_ndarray_batch_is_rejected(self):
        import torch

        model = _ColorFormatInferModel("plain/1")
        decoded = [
            torch.zeros((3, 4, 4), dtype=torch.uint8),
            np.zeros((4, 4, 3), dtype=np.uint8),
        ]

        with pytest.raises(ValueError, match="input_color_format"):
            self._process(model, decoded, images=[b"a", b"b"])

        assert not hasattr(model, "seen_kwargs")

    def test_mixed_batch_with_caller_supplied_format_is_left_to_the_caller(self):
        import torch

        decoded = [
            torch.zeros((3, 4, 4), dtype=torch.uint8),
            np.zeros((4, 4, 3), dtype=np.uint8),
        ]

        seen = self._process(
            _ColorFormatInferModel("plain/1"),
            decoded,
            images=[b"a", b"b"],
            input_color_format="rgb",
        )

        assert seen["input_color_format"] == "rgb"


class TestModelManagerThreadSafety:

    def test_concurrent_loads(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        errors = []

        def load_model(name):
            try:
                mm.load(name, api_key="")
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=load_model, args=(f"model-{i}",)) for i in range(10)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(mm) == 10

    def test_concurrent_infer(self):
        mm = ModelManager()
        backends = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")

        results = []

        def infer():
            r = mm.process("model-a", images="img")
            results.append(r)

        threads = [threading.Thread(target=infer) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 20
        assert backends["model-a"]._fake_model._inference_count == 20


class TestModelManagerBackendCreation:

    def test_unknown_backend_raises(self):
        mm = ModelManager()
        with pytest.raises(ValueError, match="Unknown backend"):
            mm.load("model-a", api_key="", backend="nonexistent")

    @patch("inference_model_manager.model_manager.ModelManager._create_backend")
    def test_load_passes_kwargs_to_backend(self, mock_create):
        fb = FakeBackend("model-a")
        mock_create.return_value = fb

        mm = ModelManager()
        mm.load(
            "model-a",
            api_key="test-key",
            backend="direct",
            device="cuda:1",
            batch_max_size=16,
            batch_max_delay_ms=50.0,
        )

        mock_create.assert_called_once_with(
            model_id="model-a",
            api_key="test-key",
            backend="direct",
            device="cuda:1",
            use_gpu=None,
            use_cuda_ipc=None,
            batch_max_size=16,
            batch_max_delay_ms=50.0,
        )

    @patch("inference_model_manager.model_manager.ModelManager._create_backend")
    def test_warmup_calls_process(self, mock_create):
        fb = FakeBackend("model-a")
        mock_create.return_value = fb

        mm = ModelManager()
        mm.load("model-a", api_key="", warmup_iters=3)

        assert fb._fake_model._inference_count == 3


class TestRawProcessContract:
    def test_process_serialize_false_returns_raw_prediction(self):
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")
        raw = mm.process("model-a", serialize=False, images="img")
        assert raw == {"prediction": "fake", "model_id": "model-a"}

    def test_process_async_forwards_serialize_flag(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        raw = asyncio.run(mm.process_async("model-a", serialize=False, images="img"))
        assert raw == {"prediction": "fake", "model_id": "model-a"}

    def test_process_reports_model_duration_into_the_timing_sink(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        timing: dict = {}

        mm.process("model-a", serialize=False, timing=timing, images="img")

        assert timing["model_s"] >= 0.0

    def test_process_leaves_timing_unset_when_the_action_is_unknown(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        timing: dict = {}

        with pytest.raises(ValueError):
            mm.process("model-a", action="nonexistent-action", timing=timing)

        assert timing == {}

    @staticmethod
    def _synthetic_clock(monkeypatch):
        import time as real_time
        from types import SimpleNamespace

        from inference_model_manager import model_manager as mm_mod

        now = [0.0]
        monkeypatch.setattr(
            mm_mod,
            "time",
            SimpleNamespace(perf_counter=lambda: now[0], monotonic=real_time.monotonic),
        )

        return now

    def test_model_duration_counts_decode_and_retries_but_not_marshalling_or_accounting(
        self, monkeypatch
    ):
        from inference_model_manager import model_manager as mm_mod

        now = self._synthetic_clock(monkeypatch)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")
        backend = backends["model-a"]

        original_decode = mm._wire_marshal_inputs

        def _decode(backend_, kwargs):
            now[0] += 2
            return original_decode(backend_, kwargs)

        def _infer(images=None, **kwargs):
            now[0] += 3
            return {"prediction": "fake"}

        def _to_numpy(result):
            now[0] += 10
            return result

        def _record(t0, error=False):
            now[0] += 40

        real_registry = mm_mod._get_registry()

        class _Registry:
            def validate(self, *args):
                return real_registry.validate(*args)

            def serialize(self, *args):
                now[0] += 20
                return real_registry.serialize(*args)

        monkeypatch.setattr(mm, "_wire_marshal_inputs", _decode)
        monkeypatch.setattr(backend.model, "infer", _infer)
        monkeypatch.setattr(mm_mod, "tensors_to_numpy", _to_numpy)
        monkeypatch.setattr(backend, "record_inference", _record)
        monkeypatch.setattr(mm_mod, "_get_registry", lambda: _Registry())
        timing: dict = {}

        mm.process(
            "model-a",
            wire_marshalling=True,
            timing=timing,
            images=["a", "b"],
        )

        assert timing["model_s"] == 2 + 3 + 3 + 3

    def test_model_duration_is_recorded_when_validation_fails_after_decode(
        self, monkeypatch
    ):
        from inference_model_manager import model_manager as mm_mod

        now = self._synthetic_clock(monkeypatch)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        original_decode = mm._wire_marshal_inputs

        def _decode(backend_, kwargs):
            now[0] += 2
            return original_decode(backend_, kwargs)

        class _Registry:
            def validate(self, *args):
                raise ValueError("classes missing")

        monkeypatch.setattr(mm, "_wire_marshal_inputs", _decode)
        monkeypatch.setattr(mm_mod, "_get_registry", lambda: _Registry())
        timing: dict = {}

        with pytest.raises(ValueError):
            mm.process("model-a", wire_marshalling=True, timing=timing, images="img")

        assert timing["model_s"] == 2

    def test_model_duration_is_recorded_when_the_model_fails(self, monkeypatch):
        now = self._synthetic_clock(monkeypatch)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("model-a", api_key="")

        def _infer(images=None, **kwargs):
            now[0] += 3
            raise RuntimeError("boom")

        monkeypatch.setattr(backends["model-a"].model, "infer", _infer)
        timing: dict = {}

        with pytest.raises(RuntimeError):
            mm.process("model-a", timing=timing, images="img")

        assert timing["model_s"] == 3

    def test_process_async_reports_model_duration_per_call(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        first: dict = {}
        second: dict = {}

        async def _call():
            await asyncio.gather(
                mm.process_async("model-a", timing=first, images="img"),
                mm.process_async("model-a", timing=second, images="img"),
            )

        asyncio.run(_call())

        assert first["model_s"] >= 0.0
        assert second["model_s"] >= 0.0


class TestLoadLockScope:
    def test_concurrent_load_not_blocked_by_slow_backend_construction(self):
        import time as _time

        mm = ModelManager()
        started = threading.Event()
        release = threading.Event()

        def create(model_id, api_key, backend, **kw):
            if model_id == "slow":
                started.set()
                release.wait(timeout=5)
            return FakeBackend(model_id)

        mm._create_backend = create
        t = threading.Thread(target=lambda: mm.load("slow", api_key=""))
        t.start()
        try:
            assert started.wait(timeout=2)
            t0 = _time.monotonic()
            mm.load("fast", api_key="")  # must not wait on slow
            assert _time.monotonic() - t0 < 1.0
            assert "fast" in mm
        finally:
            release.set()
            t.join(timeout=5)
        assert "slow" in mm

    def test_duplicate_load_while_loading_raises(self):
        mm = ModelManager()
        started = threading.Event()
        release = threading.Event()

        def create(model_id, api_key, backend, **kw):
            started.set()
            release.wait(timeout=5)
            return FakeBackend(model_id)

        mm._create_backend = create
        t = threading.Thread(target=lambda: mm.load("dup", api_key=""))
        t.start()
        try:
            assert started.wait(timeout=2)
            with pytest.raises(ValueError, match="already loaded"):
                mm.load("dup", api_key="")
        finally:
            release.set()
            t.join(timeout=5)


class TestDirectDrain:
    def test_drain_waits_for_inflight(self):
        import time as _time

        from inference_model_manager.backends.direct import DirectBackend

        b = DirectBackend.__new__(DirectBackend)
        b._model_id = "m"
        b._state_value = "loaded"
        b._inflight = 1
        b._inflight_lock = threading.Lock()
        b._model = object()

        def _finish_soon():
            _time.sleep(0.2)
            b.inflight_end()

        threading.Thread(target=_finish_soon).start()
        t0 = _time.monotonic()
        b.drain_and_unload(timeout_s=5.0)
        assert _time.monotonic() - t0 >= 0.15
        assert b._model is None


class TestCudaReleaseOnUnload:
    def test_unload_releases_cuda_cache(self, monkeypatch):
        import inference_model_manager.model_manager as mm_mod

        calls = []
        monkeypatch.setattr(mm_mod, "_try_release_cuda_memory", lambda: calls.append(1))
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("model-a", api_key="")
        mm.unload("model-a")
        assert calls == [1]


class TestCapacityEviction:
    def _mm_at_cap(self, monkeypatch, cap):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", cap)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        return mm, backends

    def test_lru_evicted_at_capacity(self, monkeypatch):
        mm, backends = self._mm_at_cap(monkeypatch, 2)
        mm.load("old", api_key="")
        mm.load("hot", api_key="")
        backends["old"].last_used_ts = 1.0
        backends["hot"].last_used_ts = 2.0
        mm.load("new", api_key="")
        assert "old" not in mm
        assert set(mm.loaded_models) == {"hot", "new"}
        assert backends["old"]._unloaded is True

    def test_pinned_model_survives_eviction(self, monkeypatch):
        mm, backends = self._mm_at_cap(monkeypatch, 2)
        mm.load("keep", api_key="", pinned=True)
        mm.load("bye", api_key="")
        backends["keep"].last_used_ts = 1.0
        backends["bye"].last_used_ts = 2.0
        mm.load("new", api_key="")
        assert "keep" in mm
        assert "bye" not in mm

    def test_all_pinned_proceeds_over_cap(self, monkeypatch):
        mm, _ = self._mm_at_cap(monkeypatch, 2)
        mm.load("a", api_key="", pinned=True)
        mm.load("b", api_key="", pinned=True)
        mm.load("c", api_key="")
        assert len(mm) == 3

    def test_pin_after_load(self, monkeypatch):
        mm, backends = self._mm_at_cap(monkeypatch, 2)
        mm.load("a", api_key="")
        mm.pin("a")
        mm.load("b", api_key="")
        backends["a"].last_used_ts = 1.0
        backends["b"].last_used_ts = 2.0
        mm.load("c", api_key="")
        assert "a" in mm
        assert "b" not in mm

    def test_pin_missing_raises(self):
        mm = ModelManager()
        with pytest.raises(KeyError):
            mm.pin("nope")

    def test_zero_cap_is_unbounded(self, monkeypatch):
        mm, _ = self._mm_at_cap(monkeypatch, 0)
        for i in range(12):
            mm.load(f"m{i}", api_key="")
        assert len(mm) == 12


class _RejectingModel(FakeModel):
    pass


def _reject_invalid_images(kwargs: dict) -> dict:
    if kwargs.get("images") == "INVALID":
        raise ValueError("invalid input")

    return kwargs


_registry.register(
    _RejectingModel,
    "infer",
    method="infer",
    default=True,
    params=["images"],
    validator=_reject_invalid_images,
    serializer=serialize_passthrough,
    response_type="roboflow-generic-v1",
)


class _RecordingBackend(FakeBackend):
    def __init__(self, model_id: str, **kwargs):
        super().__init__(model_id, **kwargs)
        self._fake_model = _RejectingModel(model_id)

    def record_inference(self, t0: float, error: bool = False) -> None:
        self.last_used_ts = t0


class _ParkingExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, fn):
        future = Future()
        self.jobs.append((fn, future))
        return future

    def shutdown(self, *args, **kwargs):
        pass


class TestUnservedModelProtection:
    def _mm(self, monkeypatch, cap, grace_s=30.0):
        import time as real_time

        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", cap)
        monkeypatch.setattr(
            cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", grace_s, raising=False
        )
        clock = [100.0]
        monkeypatch.setattr(
            mm_mod,
            "time",
            SimpleNamespace(
                monotonic=lambda: clock[0], perf_counter=real_time.perf_counter
            ),
        )
        mm = ModelManager()
        backends: dict = {}

        def create_loaded_now(model_id, api_key, backend, **kwargs):
            fb = _RecordingBackend(model_id)
            fb.last_used_ts = clock[0]
            backends[model_id] = fb
            return fb

        mm._create_backend = create_loaded_now
        return mm, backends, clock

    @staticmethod
    def _load(mm, clock, model_id, **kwargs):
        clock[0] += 1.0
        mm.load(model_id, api_key="", **kwargs)

    @staticmethod
    def _serve(mm, clock, model_id):
        clock[0] += 1.0
        mm.process(model_id, images="image")

    def test_served_model_evicted_instead_of_unserved_within_grace(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"b", "c", "d"}

    def test_repeated_unserved_loads_do_not_displace_hot_models(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 5)
        hot = ("h1", "h2", "h3")
        for model_id in hot:
            self._load(mm, clock, model_id)
            self._serve(mm, clock, model_id)
        for i in range(5):
            self._load(mm, clock, f"cold{i}")
            for model_id in hot:
                self._serve(mm, clock, model_id)
            assert set(hot) <= set(mm.loaded_models)

    def test_only_newest_unserved_model_is_protected(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 3)
        for model_id in ("hot", "old", "new"):
            self._load(mm, clock, model_id)
        self._serve(mm, clock, "hot")
        self._load(mm, clock, "incoming")
        assert set(mm.loaded_models) == {"hot", "new", "incoming"}

    def test_unserved_model_evicted_in_lru_order_after_grace(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        clock[0] += 30.0
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"a", "b", "d"}

    def test_never_served_models_stop_displacing_served_models_after_grace(
        self, monkeypatch
    ):
        mm, backends, clock = self._mm(monkeypatch, 3)
        for model_id in ("junk0", "junk1", "junk2", "junk3"):
            self._load(mm, clock, model_id)
        clock[0] += 30.0
        cold_loads = 0
        for i in range(60):
            model_id = "ab"[i % 2]
            if model_id not in mm:
                self._load(mm, clock, model_id)
                cold_loads += 1
            self._serve(mm, clock, model_id)
        assert cold_loads == 2

    def test_all_unserved_within_grace_evicts_oldest_loaded(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 2)
        for model_id in ("y", "x", "z"):
            self._load(mm, clock, model_id)
        assert set(mm.loaded_models) == {"x", "z"}
        assert backends["y"]._unloaded is True

    def test_model_without_timestamp_is_protected(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 2)
        create_loaded_now = mm._create_backend
        _patch_create_backend(mm, backends)
        self._load(mm, clock, "unknown")
        mm._create_backend = create_loaded_now
        self._load(mm, clock, "served")
        self._serve(mm, clock, "served")
        self._load(mm, clock, "new")
        assert set(mm.loaded_models) == {"unknown", "new"}

    def test_memory_pressure_takes_served_first_then_unserved(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 0)
        for model_id in ("a", "b", "x", "y"):
            self._load(mm, clock, model_id)
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        first = mm._select_and_pop_victims(incoming="new", pressure=True, count=3)
        second = mm._select_and_pop_victims(incoming="new", pressure=True, count=3)
        assert [victim for victim, _, _ in first] == ["x", "a", "b"]
        assert [victim for victim, _, _ in second] == ["y"]

    def test_unserved_model_evicted_when_no_other_candidate(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 2)
        self._load(mm, clock, "keep", pinned=True)
        self._load(mm, clock, "fresh")
        self._load(mm, clock, "new")
        assert set(mm.loaded_models) == {"keep", "new"}

    def test_zero_grace_restores_plain_lru(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 3, grace_s=0.0)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"a", "b", "d"}

    def test_load_time_dropped_on_eviction_and_unload(self, monkeypatch):
        mm, backends, clock = self._mm(monkeypatch, 2)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        assert set(mm._loaded_ts) == {"b", "c"}
        mm.unload("b")
        assert set(mm._loaded_ts) == {"c"}

    def test_direct_backend_counts_as_served_after_first_inference(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 3)
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: (
            _direct_backend(model_id, FakeModel(model_id))
        )
        for model_id in ("a", "b", "c"):
            mm.load(model_id, api_key="")
        mm.process("a", images="image")
        mm.process("b", images="image")
        mm.load("d", api_key="")
        assert set(mm.loaded_models) == {"b", "c", "d"}

    @pytest.mark.parametrize(
        ("offset", "expected_victim"), [(-0.5, "served"), (0.0, "fresh")]
    )
    def test_unserved_protection_ends_exactly_at_grace_deadline(
        self, monkeypatch, offset, expected_victim
    ):
        mm, backends, clock = self._mm(monkeypatch, 0)
        self._load(mm, clock, "fresh")
        registered = clock[0]
        self._load(mm, clock, "served")
        self._serve(mm, clock, "served")
        clock[0] = registered + 30.0 + offset
        victims = mm._select_and_pop_victims("other", True, 1)
        assert [mid for mid, _, _ in victims] == [expected_victim]

    def test_failed_first_request_ends_protection(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        clock[0] += 1.0
        with pytest.raises(ValueError):
            mm.process("c", images="INVALID")
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"a", "b", "d"}

    def test_first_request_for_unknown_action_ends_protection(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        with pytest.raises(ValueError):
            mm.process("c", action="no_such_action", images="image")
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"a", "b", "d"}

    def test_submit_counts_as_first_request(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        clock[0] += 1.0
        mm.submit("c", images="image").result(timeout=5)
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"a", "b", "d"}

    def test_request_waiting_for_a_worker_keeps_protection(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "b", "c"):
            self._load(mm, clock, model_id)
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")
        mm._executor.shutdown(wait=False)
        mm._executor = _ParkingExecutor()

        async def scenario():
            task = asyncio.ensure_future(mm.process_async("c", images="image"))
            for _ in range(5):
                await asyncio.sleep(0)
            assert len(mm._executor.jobs) == 1
            self._load(mm, clock, "d")
            loaded = set(mm.loaded_models)
            fn, future = mm._executor.jobs.pop()
            try:
                future.set_result(fn())
            except Exception as error:
                future.set_exception(error)
            result = await task
            return loaded, result

        loaded, result = asyncio.run(scenario())
        assert loaded == {"b", "c", "d"}
        assert result is not None

    def test_abandoned_loads_cost_the_hot_set_at_most_one_reload_each(
        self, monkeypatch
    ):
        mm, _, clock = self._mm(monkeypatch, 8)
        hot = [f"hot{i}" for i in range(7)]
        for model_id in hot:
            self._load(mm, clock, model_id)
            self._serve(mm, clock, model_id)
        reloads = 0
        for i in range(12):
            clock[0] += 10.0
            mm.load(f"abandoned{i}", api_key="")
            for model_id in hot:
                if model_id not in mm:
                    mm.load(model_id, api_key="")
                    reloads += 1
                self._serve(mm, clock, model_id)
        assert reloads <= 12
        clock[0] += 30.0
        for _ in range(3):
            for model_id in hot:
                assert model_id in mm
                self._serve(mm, clock, model_id)

    def test_backend_without_timestamp_is_spared_only_until_its_first_request(
        self, monkeypatch
    ):
        mm, backends, clock = self._mm(monkeypatch, 2)
        _patch_create_backend(mm, backends)
        self._load(mm, clock, "a")
        self._load(mm, clock, "b")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "c")
        assert set(mm.loaded_models) == {"a", "c"}
        self._serve(mm, clock, "a")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"c", "d"}

    def test_first_request_at_the_registration_clock_reading_ends_protection(
        self, monkeypatch
    ):
        mm, _, clock = self._mm(monkeypatch, 2)
        self._load(mm, clock, "b")
        self._load(mm, clock, "a")
        mm.process("a", images="image")
        self._serve(mm, clock, "b")
        self._load(mm, clock, "c")
        assert set(mm.loaded_models) == {"b", "c"}

    def test_pinned_model_does_not_use_up_the_spared_slot(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 3)
        self._load(mm, clock, "a")
        self._load(mm, clock, "fresh")
        self._load(mm, clock, "pinned", pinned=True)
        self._serve(mm, clock, "a")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"fresh", "pinned", "d"}

    def test_direct_registration_awaits_first_request_and_removal_forgets_it(
        self, monkeypatch
    ):
        mm, _, clock = self._mm(monkeypatch, 0)
        with mm._lifecycle_lock:
            mm._backends["z"] = _RecordingBackend("z")
        assert set(mm._awaiting_first_request) == {"z"}
        mm.process("z", images="image")
        assert not mm._awaiting_first_request
        for remove in (
            lambda: mm._backends.pop("z"),
            lambda: mm._backends.__delitem__("z"),
            lambda: mm._backends.popitem(),
            lambda: mm._backends.clear(),
        ):
            with mm._lifecycle_lock:
                mm._backends["z"] = _RecordingBackend("z")
                assert set(mm._awaiting_first_request) == {"z"}
                remove()
            assert not mm._awaiting_first_request
        self._load(mm, clock, "a")
        mm.unload("a")
        assert not mm._awaiting_first_request

    @staticmethod
    async def _park_first_requests(mm, model_ids):
        mm._executor.shutdown(wait=False)
        mm._executor = _ParkingExecutor()
        tasks = [
            asyncio.ensure_future(mm.process_async(model_id, images="image"))
            for model_id in model_ids
        ]
        for _ in range(5):
            await asyncio.sleep(0)
        return tasks

    @staticmethod
    async def _cancel(tasks):
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def test_every_model_with_a_first_request_waiting_for_a_worker_is_spared(
        self, monkeypatch
    ):
        mm, _, clock = self._mm(monkeypatch, 5)
        for model_id in ("a", "b", "x", "y", "z"):
            self._load(mm, clock, model_id)
        self._serve(mm, clock, "a")
        self._serve(mm, clock, "b")

        async def scenario():
            tasks = await self._park_first_requests(mm, ["x", "y", "z"])
            self._load(mm, clock, "c")
            self._load(mm, clock, "d")
            loaded = set(mm.loaded_models)
            await self._cancel(tasks)
            return loaded

        assert asyncio.run(scenario()) == {"x", "y", "z", "c", "d"}

    def test_first_request_that_never_runs_stops_sparing_after_grace(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "x", "y"):
            self._load(mm, clock, model_id)

        async def scenario():
            tasks = await self._park_first_requests(mm, ["x", "y"])
            clock[0] += 30.0
            self._serve(mm, clock, "a")
            self._load(mm, clock, "c")
            loaded = set(mm.loaded_models)
            await self._cancel(tasks)
            return loaded

        assert asyncio.run(scenario()) == {"a", "y", "c"}

    def test_cancelled_first_requests_stop_sparing(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 8, grace_s=300.0)
        hot = [f"hot{i}" for i in range(6)]
        for model_id in hot:
            self._load(mm, clock, model_id)
            self._serve(mm, clock, model_id)
        self._load(mm, clock, "x")
        self._load(mm, clock, "y")

        async def scenario():
            tasks = await self._park_first_requests(mm, ["x", "y"])
            await self._cancel(tasks)

        asyncio.run(scenario())
        for model_id in hot:
            self._serve(mm, clock, model_id)
        for i in range(5):
            self._load(mm, clock, f"cold{i}")
            assert set(hot) <= set(mm.loaded_models)
            for model_id in hot:
                self._serve(mm, clock, model_id)
        assert "x" not in mm and "y" not in mm

    def test_first_request_timing_out_in_the_worker_queue_stops_sparing(
        self, monkeypatch
    ):
        mm, _, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "x", "b"):
            self._load(mm, clock, model_id)
        mm._executor.shutdown(wait=False)
        mm._executor = ThreadPoolExecutor(max_workers=1)
        gate = threading.Event()
        mm._executor.submit(gate.wait)

        async def scenario():
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    mm.process_async("x", images="image"), timeout=0.05
                )

        try:
            asyncio.run(scenario())
        finally:
            gate.set()
            mm._executor.shutdown(wait=True)
        self._serve(mm, clock, "a")
        self._load(mm, clock, "d")
        assert set(mm.loaded_models) == {"a", "b", "d"}

    def test_model_stays_spared_until_its_last_queued_first_request_is_cancelled(
        self, monkeypatch
    ):
        mm, _, clock = self._mm(monkeypatch, 3)
        for model_id in ("a", "x", "b"):
            self._load(mm, clock, model_id)

        async def scenario():
            first, second = await self._park_first_requests(mm, ["x", "x"])
            await self._cancel([first])
            self._serve(mm, clock, "a")
            self._load(mm, clock, "d")
            one_cancelled = set(mm.loaded_models)
            await self._cancel([second])
            self._load(mm, clock, "e")
            both_cancelled = set(mm.loaded_models)
            return one_cancelled, both_cancelled

        one_cancelled, both_cancelled = asyncio.run(scenario())
        assert one_cancelled == {"x", "b", "d"}
        assert both_cancelled == {"b", "d", "e"}

    def test_cancelled_request_leaves_a_reloaded_model_claim_alone(self, monkeypatch):
        mm, _, clock = self._mm(monkeypatch, 0)
        self._load(mm, clock, "x")

        async def scenario():
            (stale,) = await self._park_first_requests(mm, ["x"])
            mm.unload("x")
            self._load(mm, clock, "x")
            (live,) = await self._park_first_requests(mm, ["x"])
            await self._cancel([stale])
            after_stale = mm._awaiting_first_request["x"]
            await self._cancel([live])
            after_live = mm._awaiting_first_request["x"]
            return after_stale, after_live

        assert asyncio.run(scenario()) == (1, 0)


class TestUnservedGraceConfiguration:
    @pytest.mark.parametrize("value", [float("inf"), float("nan")])
    def test_non_finite_value_rejected(self, value):
        from inference_model_manager.configuration import _require_finite

        with pytest.raises(ValueError, match="INFERENCE_UNSERVED_MODEL_GRACE_S"):
            _require_finite("INFERENCE_UNSERVED_MODEL_GRACE_S", value)

    def test_finite_value_returned(self):
        from inference_model_manager.configuration import _require_finite

        assert _require_finite("INFERENCE_UNSERVED_MODEL_GRACE_S", 0.0) == 0.0


class TestFreshLoadEvictionRank:
    def _mm_at_cap(self, monkeypatch, cap):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", cap)
        monkeypatch.setattr(cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", 0.0)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        return mm, backends

    def test_never_used_models_evicted_in_load_order(self, monkeypatch):
        mm, _ = self._mm_at_cap(monkeypatch, 2)
        mm.load("z", api_key="")
        mm.load("y", api_key="")
        mm.load("x", api_key="")
        assert set(mm.loaded_models) == {"y", "x"}

    def test_just_loaded_model_outranks_older_use(self, monkeypatch):
        mm, backends = self._mm_at_cap(monkeypatch, 0)
        mm.load("b", api_key="")
        backends["b"].last_used_ts = 1.0
        mm.load("a", api_key="")
        victims = mm._select_and_pop_victims("other", True, 1)
        assert [mid for mid, _, _ in victims] == ["b"]

    def test_use_after_load_outranks_later_load(self, monkeypatch):
        import inference_model_manager.model_manager as mm_module

        clock = [10.0]
        monkeypatch.setattr(mm_module.time, "monotonic", lambda: clock[0])
        mm, backends = self._mm_at_cap(monkeypatch, 0)
        mm.load("a", api_key="")
        clock[0] = 20.0
        mm.load("b", api_key="")
        backends["a"].last_used_ts = 25.0
        victims = mm._select_and_pop_victims("other", True, 1)
        assert [mid for mid, _, _ in victims] == ["b"]

    def test_recorded_load_time_dropped_on_eviction_and_unload(self, monkeypatch):
        mm, _ = self._mm_at_cap(monkeypatch, 2)
        mm.load("a", api_key="")
        mm.load("b", api_key="")
        mm.load("c", api_key="")
        assert set(mm._loaded_ts) == {"b", "c"}
        mm.unload("b")
        assert set(mm._loaded_ts) == {"c"}

    def test_subclass_registered_head_survives_older_ordinary_model(self, monkeypatch):
        import inference_model_manager.model_manager as mm_module

        clock = [10.0]
        monkeypatch.setattr(mm_module.time, "monotonic", lambda: clock[0])
        mm, _ = self._mm_at_cap(monkeypatch, 2)
        mm.load("a", api_key="")

        # ServingModelManager.load_shared_head registers directly under this lock.
        clock[0] = 20.0
        with mm._lifecycle_lock:
            mm._backends["z"] = FakeBackend("z")

        clock[0] = 30.0
        mm.load("m", api_key="")
        assert set(mm.loaded_models) == {"z", "m"}
        assert mm._loaded_ts == {"z": 20.0, "m": 30.0}

    def test_direct_removal_and_reload_reset_timestamp(self, monkeypatch):
        import inference_model_manager.model_manager as mm_module

        clock = [10.0]
        monkeypatch.setattr(mm_module.time, "monotonic", lambda: clock[0])
        mm, _ = self._mm_at_cap(monkeypatch, 0)
        with mm._lifecycle_lock:
            mm._backends["z"] = FakeBackend("z")
            mm._backends.pop("z")
            assert mm._loaded_ts == {}
            clock[0] = 20.0
            mm._backends["a"] = FakeBackend("a")
            clock[0] = 30.0
            mm._backends["z"] = FakeBackend("z")

        victims = mm._select_and_pop_victims("other", True, 1)
        assert [mid for mid, _, _ in victims] == ["a"]
        assert mm._loaded_ts == {"z": 30.0}
        with mm._lifecycle_lock:
            mm._backends.clear()
        assert mm._loaded_ts == {}

    def test_unlocked_pop_serializes_with_unload(self, monkeypatch):
        mm, backends = self._mm_at_cap(monkeypatch, 0)
        mm.load("z", api_key="")
        read = threading.Event()
        release = threading.Event()
        checked = threading.Event()
        acquired = []
        cleanup_thread = []
        getitem = type(mm._backends).__getitem__

        def pause_cleanup(registry, model_id):
            backend = getitem(registry, model_id)
            if threading.get_ident() in cleanup_thread:
                read.set()
                assert release.wait(5)
            return backend

        monkeypatch.setattr(type(mm._backends), "__getitem__", pause_cleanup)

        def cleanup():
            cleanup_thread.append(threading.get_ident())
            return mm._backends.pop("z", None)

        def unload():
            locked = mm._lifecycle_lock.acquire(blocking=False)
            acquired.append(locked)
            if locked:
                mm._lifecycle_lock.release()
            checked.set()
            try:
                mm.unload("z")
            except KeyError:
                pass  # Cleanup may have already removed the model.

        with ThreadPoolExecutor(max_workers=2) as pool:
            cleanup_result = pool.submit(cleanup)
            try:
                assert read.wait(5)
                unload_result = pool.submit(unload)
                assert checked.wait(5)
                if acquired == [True]:
                    unload_result.result(timeout=5)
            finally:
                release.set()
            assert cleanup_result.result(timeout=5) is backends["z"]
            unload_result.result(timeout=5)

        assert acquired == [False]
        assert not mm._backends
        assert not mm._loaded_ts


class TestEvictionFailureSafety:
    def test_eviction_failure_does_not_leak_loading_id(self):
        mm = ModelManager()
        _patch_create_backend(mm, {})

        def boom(incoming, **_):
            raise RuntimeError("eviction blew up")

        mm._evict_for_capacity = boom

        with pytest.raises(RuntimeError, match="eviction blew up"):
            mm.load("new", api_key="")

        assert "new" not in mm._loading_ids

        del mm._evict_for_capacity
        mm.load("new", api_key="")
        assert "new" in mm


class TestEvictionConcurrencySafety:
    def test_concurrent_loads_never_exceed_cap(self, monkeypatch):
        import time as _time

        import inference_model_manager.configuration as cfg

        cap = 3
        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", cap)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)

        for i in range(cap):
            mm.load(f"old{i}", api_key="")
            backends[f"old{i}"].last_used_ts = float(i)

        def slow_create(model_id, api_key, backend, **kwargs):
            fb = FakeBackend(model_id)
            backends[model_id] = fb
            _time.sleep(0.2)
            return fb

        mm._create_backend = slow_create

        n_new = cap
        errors: list = []

        def load_model(name):
            try:
                mm.load(name, api_key="")
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=load_model, args=(f"new{i}",)) for i in range(n_new)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(errors) == 0
        assert len(mm) <= cap

    def test_concurrent_cold_loads_keep_the_cap_filled(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        all_registered = threading.Barrier(3)

        def gated_wire(model_id, backend):
            all_registered.wait(timeout=5)

        mm._wire_stream_pipeline = gated_wire
        errors: list = []

        def load_model(name):
            try:
                mm.load(name, api_key="")
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=load_model, args=(f"m{i}",)) for i in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert errors == []
        assert not any(t.is_alive() for t in threads)
        assert len(mm) == 2

    def test_finished_load_reserves_no_slot_and_is_never_refused(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("a", api_key="")
        mm.load("b", api_key="")

        def trim(incoming: str) -> Optional[list]:
            victims = mm._select_and_pop_victims(
                incoming=incoming, pressure=False, count=1, load_finished=True
            )

            return victims

        evicted_meanwhile = trim("gone")
        mm._loading_ids.add("b")
        reloading = trim("b")
        with mm._pending_request("a"), mm._pending_request("b"):
            monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1)
            over_cap_busy = trim("gone")

        assert (evicted_meanwhile, reloading, over_cap_busy) == (None, None, None)
        assert set(mm.loaded_models) == {"a", "b"}

    def test_pin_race_during_eviction_selection(self, monkeypatch):
        import time as _time

        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1)

        pin_result: list = []
        pin_thread_holder: list = []

        def try_pin():
            try:
                mm.pin("old")
                pin_result.append(("ok", None))
            except KeyError as exc:
                pin_result.append(("keyerror", exc))

        def rigged_getter(self):
            value = self.__dict__.get("_last_used_ts_raw")
            if not self.__dict__.get("_hook_fired"):
                self.__dict__["_hook_fired"] = True
                t = threading.Thread(target=try_pin, daemon=True)
                pin_thread_holder.append(t)
                t.start()
                _time.sleep(0.1)
            return value

        def rigged_setter(self, value):
            self.__dict__["_last_used_ts_raw"] = value

        monkeypatch.setattr(
            FakeBackend,
            "last_used_ts",
            property(rigged_getter, rigged_setter),
            raising=False,
        )

        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("old", api_key="")
        backends["old"].last_used_ts = 1.0

        mm.load("new", api_key="")
        pin_thread_holder[0].join(timeout=5)

        assert len(pin_result) == 1
        kind, _ = pin_result[0]
        if kind == "ok":
            assert "old" in mm
            assert "old" in mm._pinned
        else:
            assert kind == "keyerror"


class TestEvictionConvergenceAndDrainSafety:
    def test_cold_burst_converges_to_cap(self, monkeypatch):
        import time as _time

        import inference_model_manager.configuration as cfg

        cap = 3
        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", cap)
        mm = ModelManager()
        backends: dict = {}

        def slow_create(model_id, api_key, backend, **kwargs):
            fb = FakeBackend(model_id)
            backends[model_id] = fb
            _time.sleep(0.1)
            return fb

        mm._create_backend = slow_create

        n = 6
        errors: list = []

        def load_model(name):
            try:
                mm.load(name, api_key="")
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=load_model, args=(f"m{i}",)) for i in range(n)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(errors) == 0
        assert len(mm) <= cap

    def test_drain_failure_does_not_skip_remaining_victims(self, monkeypatch):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        monkeypatch.setattr(cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", 0.0)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)

        for i, name in enumerate(["v1", "v2", "v3"]):
            mm.load(name, api_key="")
            backends[name].last_used_ts = float(i)

        attempted: list = []

        def boom(timeout_s=30.0):
            attempted.append("v1")
            raise RuntimeError("drain exploded")

        backends["v1"].drain_and_unload = boom

        pressure = [True, False, False]
        monkeypatch.setattr(
            mm_mod, "_memory_pressure_detected", lambda *_: pressure.pop(0)
        )

        mm.load("new", api_key="")

        assert attempted == ["v1"]
        assert "new" in mm
        assert not {"v1", "v2", "v3"} & set(mm.loaded_models)
        assert backends["v2"]._unloaded is True
        assert backends["v3"]._unloaded is True


class TestMemoryPressureEviction:
    def test_pressure_evicts_up_to_three(self, monkeypatch):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        pressure = [False] * 8 + [True, False, False]
        monkeypatch.setattr(
            mm_mod, "_memory_pressure_detected", lambda *_: pressure.pop(0)
        )
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        for i, name in enumerate(["a", "b", "c", "d"]):
            mm.load(name, api_key="")
            backends[name].last_used_ts = float(i)
        mm.load("new", api_key="")
        assert "d" in mm and "new" in mm
        assert not {"a", "b", "c"} & set(mm.loaded_models)

    def test_no_pressure_no_eviction(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        mm.load("a", api_key="")
        mm.load("b", api_key="")
        assert len(mm) == 2

    def test_threshold_zero_disables_check(self, monkeypatch):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.0)
        assert mm_mod._memory_pressure_detected() is False


class _DeviceBackend(FakeBackend):
    def __init__(self, model_id: str, device: str = "cpu", **kwargs):
        super().__init__(model_id, **kwargs)
        self._device = device

    @property
    def device(self) -> str:
        return self._device


def _patch_device_backends(manager: ModelManager, backends: Dict[str, Any]):
    def fake_create(model_id, api_key, backend, device=None, **kwargs):
        import inference_models.configuration as models_cfg

        fb = _DeviceBackend(model_id, device=device or models_cfg.DEFAULT_DEVICE_STR)
        backends[model_id] = fb
        return fb

    manager._create_backend = fake_create


def _fake_cuda(monkeypatch, free_ratio_by_device: Dict[str, float]):
    import torch

    calls: List[Any] = []

    def mem_get_info(device=None):
        calls.append(device)
        key = "cuda:0" if device is None else str(device)
        return int(free_ratio_by_device[key] * 1000), 1000

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return calls


class TestPerDeviceMemoryPressure:
    def test_pressure_is_read_on_the_requested_device(self, monkeypatch):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.1)
        calls = _fake_cuda(monkeypatch, {"cuda:0": 0.5, "cuda:1": 0.01})

        assert mm_mod._memory_pressure_detected("cuda:1") is True
        assert calls and all(str(c) == "cuda:1" for c in calls)

        calls.clear()
        assert mm_mod._memory_pressure_detected("cuda:0") is False
        assert calls and all(str(c) == "cuda:0" for c in calls)

    def test_pressure_without_device_reads_the_current_device(self, monkeypatch):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.1)
        calls = _fake_cuda(monkeypatch, {"cuda:0": 0.5, "cuda:1": 0.01})

        assert mm_mod._memory_pressure_detected() is False
        assert calls == [None]

    def test_victims_are_taken_only_from_the_pressured_device(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        monkeypatch.setattr(cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", 0.0)
        mm = ModelManager()
        backends: dict = {}
        _patch_device_backends(mm, backends)
        for i, (name, device) in enumerate(
            [("g0a", "cuda:0"), ("g1a", "cuda:1"), ("g0b", "cuda:0"), ("g1b", "cuda:1")]
        ):
            mm.load(name, api_key="", device=device)
            backends[name].last_used_ts = float(i)

        victims = mm._select_and_pop_victims(
            incoming="new", pressure=True, count=3, device="cuda:1"
        )

        assert sorted(victim for victim, _, _ in victims) == ["g1a", "g1b"]
        assert set(mm.loaded_models) == {"g0a", "g0b"}

    def test_bare_cuda_resolves_without_reading_the_current_device(self, monkeypatch):
        import torch

        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

        assert mm_mod._cuda_device_key("cuda") == "cuda:0"
        assert mm_mod._cuda_device_key("cuda:1") == "cuda:1"
        assert mm_mod._cuda_device_key("cpu") is None

    def test_load_without_device_checks_the_default_device(self, monkeypatch):
        import inference_model_manager.configuration as cfg
        import inference_models.configuration as models_cfg

        monkeypatch.setattr(models_cfg, "DEFAULT_DEVICE_STR", "cuda:1")
        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        monkeypatch.setattr(cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", 0.0)
        monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.0)
        calls = _fake_cuda(monkeypatch, {"cuda:0": 0.5, "cuda:1": 0.01})
        mm = ModelManager()
        backends: dict = {}
        _patch_device_backends(mm, backends)
        mm.load("g0a", api_key="", device="cuda:0")
        mm.load("g1a", api_key="", device="cuda:1")
        backends["g0a"].last_used_ts = 2.0
        backends["g1a"].last_used_ts = 1.0
        monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.1)
        calls.clear()

        mm.load("new", api_key="")

        assert backends["g1a"]._unloaded is True
        assert backends["g0a"]._unloaded is False
        assert {str(c) for c in calls} == {"cuda:1"}

    def test_pressured_device_without_models_still_trims_the_global_cap(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        monkeypatch.setattr(cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", 0.0)
        mm = ModelManager()
        backends: dict = {}
        _patch_device_backends(mm, backends)
        for i, name in enumerate(["g0a", "g0b"]):
            mm.load(name, api_key="", device="cuda:0")
            backends[name].last_used_ts = float(i)

        victims = mm._select_and_pop_victims(
            incoming="new", pressure=True, count=3, device="cuda:1"
        )

        assert [victim for victim, _, _ in victims] == ["g0a"]
        assert set(mm.loaded_models) == {"g0b"}

    def test_pressured_device_without_models_and_no_cap_evicts_nothing(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        mm = ModelManager()
        backends: dict = {}
        _patch_device_backends(mm, backends)
        mm.load("g0a", api_key="", device="cuda:0")

        victims = mm._select_and_pop_victims(
            incoming="new", pressure=True, count=3, device="cuda:1"
        )

        assert victims is None
        assert set(mm.loaded_models) == {"g0a"}

    def test_pressured_device_without_models_does_not_warn_about_pinned_models(
        self, monkeypatch, caplog
    ):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        monkeypatch.setattr(mm_mod, "_memory_pressure_detected", lambda *_: True)
        mm = ModelManager()
        _patch_device_backends(mm, {})
        mm.load("g0a", api_key="", device="cuda:0")
        caplog.clear()

        mm._evict_for_capacity(incoming="new", device="cuda:1")

        assert "pinned" not in caplog.text

    def test_pressured_device_with_only_pinned_models_still_warns(
        self, monkeypatch, caplog
    ):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        monkeypatch.setattr(mm_mod, "_memory_pressure_detected", lambda *_: True)
        mm = ModelManager()
        _patch_device_backends(mm, {})
        mm.load("g1a", api_key="", device="cuda:1", pinned=True)
        caplog.clear()

        mm._evict_for_capacity(incoming="new", device="cuda:1")

        assert "pinned" in caplog.text
        assert "g1a" in mm

    def test_load_on_a_device_evicts_only_models_of_that_device(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.1)
        calls = _fake_cuda(monkeypatch, {"cuda:0": 0.5, "cuda:1": 0.01})
        mm = ModelManager()
        backends: dict = {}
        _patch_device_backends(mm, backends)
        for name, device in [
            ("g0a", "cuda:0"),
            ("g1a", "cuda:1"),
            ("g0b", "cuda:0"),
        ]:
            monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.0)
            mm.load(name, api_key="", device=device)
        monkeypatch.setattr(cfg, "INFERENCE_MEMORY_FREE_THRESHOLD", 0.1)
        calls.clear()
        backends["g1a"].last_used_ts = 1.0
        backends["g0a"].last_used_ts = 2.0
        backends["g0b"].last_used_ts = 3.0

        mm.load("new", api_key="", device="cuda:1")

        assert backends["g1a"]._unloaded is True
        assert backends["g0a"]._unloaded is False
        assert backends["g0b"]._unloaded is False
        assert {"g0a", "g0b", "new"} <= set(mm.loaded_models)
        assert {str(c) for c in calls} == {"cuda:1"}

    def test_cpu_only_load_reads_pressure_without_device(self, monkeypatch):
        import inference_model_manager.model_manager as mm_mod

        seen: list = []

        def detect(*args, **kwargs):
            seen.append((args, kwargs))
            return False

        monkeypatch.setattr(mm_mod, "_memory_pressure_detected", detect)
        mm = ModelManager()
        _patch_device_backends(mm, {})

        mm.load("a", api_key="")
        mm.load("b", api_key="", device="cpu")

        assert seen and all(call == ((None,), {}) for call in seen)


def _occupy_executor(manager: ModelManager) -> threading.Event:
    started = threading.Event()
    release = threading.Event()

    def _block() -> None:
        started.set()
        release.wait()

    manager.executor.submit(_block)
    assert started.wait(timeout=5)

    return release


def _pending_counts(manager: ModelManager) -> Dict[str, int]:
    counts = {
        model_id: len(started)
        for model_id, started in manager._pending_requests.items()
    }

    return counts


def _wait_until(condition, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)


async def _until_pending(manager: ModelManager, expected: Dict[str, int]) -> None:
    while _pending_counts(manager) != expected:
        await asyncio.sleep(0)


class TestCapacityChurn:
    def test_concurrent_loads_evict_only_for_themselves(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("r0", api_key="")
        mm.load("r1", api_key="")
        backends["r0"].last_used_ts = 1.0
        backends["r1"].last_used_ts = 2.0
        resident_sizes: list = []
        evicted: list = []

        def _record_drain(name):
            def _drain(timeout_s=30.0):
                resident_sizes.append(len(mm._backends))
                evicted.append(name)
                backends[name].unload()

            return _drain

        for name in ("r0", "r1"):
            backends[name].drain_and_unload = _record_drain(name)
        both_building = threading.Barrier(2)

        def slow_create(model_id, api_key, backend, **kwargs):
            both_building.wait(timeout=5)
            resident_sizes.append(len(mm._backends))
            fb = FakeBackend(model_id)
            fb.drain_and_unload = _record_drain(model_id)
            backends[model_id] = fb
            return fb

        mm._create_backend = slow_create
        errors: list = []

        def load_model(name):
            try:
                mm.load(name, api_key="")
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=load_model, args=(name,)) for name in ("n0", "n1")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert errors == []
        assert len(evicted) <= 2
        assert min(resident_sizes) >= 1
        assert len(mm) == 2

    def test_model_with_pending_request_is_not_evicted(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("busy", api_key="")
        mm.load("idle", api_key="")
        backends["busy"].last_used_ts = 1.0
        backends["idle"].last_used_ts = 2.0
        release = _occupy_executor(mm)

        async def _scenario() -> Any:
            request = asyncio.ensure_future(mm.process_async("busy", images="i"))
            await _until_pending(mm, {"busy": 1})
            mm.load("new", api_key="")
            resident = set(mm.loaded_models)
            release.set()
            result = await request

            return resident, result

        try:
            resident, result = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert resident == {"busy", "new"}
        assert result["data"]["model_id"] == "busy"

    def test_memory_pressure_evicts_a_busy_model_when_no_idle_one_is_left(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("busy", api_key="")
        release = _occupy_executor(mm)

        async def _scenario() -> set:
            request = asyncio.ensure_future(mm.process_async("busy", images="i"))
            await _until_pending(mm, {"busy": 1})
            pressure = [True, False, False]
            monkeypatch.setattr(
                mm_mod, "_memory_pressure_detected", lambda *_: pressure.pop(0)
            )
            mm.load("new", api_key="")
            resident = set(mm.loaded_models)
            release.set()
            with pytest.raises(KeyError):
                await request

            return resident

        try:
            resident = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert resident == {"new"}
        assert backends["busy"]._unloaded is True

    def test_load_is_refused_while_every_resident_is_busy(self, monkeypatch):
        import inference_model_manager.configuration as cfg
        from inference_model_manager.model_manager import ModelCapacityExhaustedError

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("a", api_key="")
        mm.load("b", api_key="")
        release = _occupy_executor(mm)

        async def _scenario() -> Tuple[List[set], set]:
            requests = [
                asyncio.ensure_future(mm.process_async(name, images="i"))
                for name in ("a", "b")
            ]
            await _until_pending(mm, {"a": 1, "b": 1})
            refused = []
            for name in ("c", "d", "e", "f"):
                with pytest.raises(ModelCapacityExhaustedError):
                    mm.load(name, api_key="")
                assert name not in mm._loading_ids
                refused.append(set(mm.loaded_models))
            release.set()
            await asyncio.gather(*requests)
            mm.load("c", api_key="")
            after = set(mm.loaded_models)

            return refused, after

        try:
            refused, after = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert refused == [{"a", "b"}] * 4
        assert len(after) == 2
        assert "c" in after

    def test_cap_is_restored_when_busy_requests_end_after_a_skipped_trim(
        self, monkeypatch
    ):
        # A load evicts "a". While it builds, "a" is requested again and loads
        # too: the in-progress load holds no slot, so the second load evicts
        # nothing. When the first load registers, every other resident has a
        # request in flight, so its post-load pass cannot trim. Nothing else
        # trims, so the cap stays exceeded after the requests end.
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("a", api_key="")
        mm.load("b", api_key="")
        backends["a"].last_used_ts = 1.0
        backends["b"].last_used_ts = 2.0
        busy = contextlib.ExitStack()
        fake_create = mm._create_backend

        def create_while_a_reloads(model_id, api_key, backend, **kwargs):
            if model_id == "c":
                mm.load("a", api_key="")
                busy.enter_context(mm._pending_request("a"))
                busy.enter_context(mm._pending_request("b"))
            return fake_create(model_id, api_key, backend, **kwargs)

        mm._create_backend = create_while_a_reloads
        try:
            mm.load("c", api_key="")
            assert set(mm.loaded_models) == {"a", "b", "c"}
            busy.close()
            _wait_until(lambda: len(mm) <= 2)
            after = set(mm.loaded_models)
        finally:
            busy.close()
            mm.shutdown()

        assert len(after) == 2
        assert "c" in after

    def test_deferred_trim_waits_while_every_resident_stays_busy(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("a", api_key="")
        mm.load("b", api_key="")
        backends["a"].last_used_ts = 1.0
        backends["b"].last_used_ts = 2.0
        first_a, rest = contextlib.ExitStack(), contextlib.ExitStack()
        fake_create = mm._create_backend

        def create_while_a_reloads(model_id, api_key, backend, **kwargs):
            if model_id == "c":
                mm.load("a", api_key="")
                first_a.enter_context(mm._pending_request("a"))
                rest.enter_context(mm._pending_request("a"))
                rest.enter_context(mm._pending_request("b"))
            return fake_create(model_id, api_key, backend, **kwargs)

        mm._create_backend = create_while_a_reloads
        try:
            mm.load("c", api_key="")
            first_a.close()
            _wait_until(lambda: mm._deferred_trim_for == "c")
            while_busy = set(mm.loaded_models)
            rest.close()
            _wait_until(lambda: len(mm) <= 2)
            after = set(mm.loaded_models)
        finally:
            first_a.close()
            rest.close()
            mm.shutdown()

        assert while_busy == {"a", "b", "c"}
        assert len(after) == 2
        assert "c" in after

    def test_deferred_trim_runs_only_when_the_last_request_of_a_model_ends(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 3)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        for model_id in ("a", "b", "c"):
            mm.load(model_id, api_key="")
        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        retries: list = []
        monkeypatch.setattr(mm, "_run_deferred_trim", retries.append)
        mm._deferred_trim_for = "c"
        first, second = contextlib.ExitStack(), contextlib.ExitStack()
        try:
            first.enter_context(mm._pending_request("a"))
            second.enter_context(mm._pending_request("a"))
            first.close()
            after_first = list(retries)
            second.close()
            _wait_until(lambda: len(retries) == 1)
        finally:
            first.close()
            second.close()
            mm.shutdown()

        assert after_first == []
        assert retries == ["c"]

    def test_finished_load_does_not_trim_after_shutdown_starts(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 3)
        mm = ModelManager()
        _patch_create_backend(mm, {})
        for model_id in ("a", "b", "c"):
            mm.load(model_id, api_key="")
        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        mm._closed = True
        try:
            mm._run_deferred_trim("c")
            after = set(mm.loaded_models)
        finally:
            mm.shutdown()

        assert after == {"a", "b", "c"}

    @pytest.mark.parametrize("pressure", [False, True])
    def test_idle_unserved_model_is_evicted_before_a_busy_one(
        self, monkeypatch, pressure
    ):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0 if pressure else 2)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("busy", api_key="")
        mm.process("busy", images="i")
        mm.load("fresh", api_key="")
        release = _occupy_executor(mm)

        async def _scenario() -> set:
            request = asyncio.ensure_future(mm.process_async("busy", images="i"))
            await _until_pending(mm, {"busy": 1})
            signals = [pressure, False, False]
            monkeypatch.setattr(
                mm_mod, "_memory_pressure_detected", lambda *_: signals.pop(0)
            )
            mm.load("new", api_key="")
            resident = set(mm.loaded_models)
            release.set()
            result = await request
            assert result["data"]["model_id"] == "busy"

            return resident

        try:
            resident = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert resident == {"busy", "new"}

    def test_cancelled_caller_keeps_protection_while_its_work_runs(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("busy", api_key="")
        mm.load("idle", api_key="")
        mm.process("busy", images="i")
        mm.process("idle", images="i")
        backends["busy"].last_used_ts = 1.0
        backends["idle"].last_used_ts = 2.0
        started = threading.Event()
        release = threading.Event()
        plain_infer = backends["busy"].model.infer

        def blocking_infer(images=None, **kwargs) -> Any:
            started.set()
            release.wait()
            result = plain_infer(images=images, **kwargs)

            return result

        backends["busy"].model.infer = blocking_infer

        async def _scenario() -> set:
            request = asyncio.ensure_future(mm.process_async("busy", images="i"))
            await _until_pending(mm, {"busy": 1})
            running = await asyncio.get_running_loop().run_in_executor(
                None, started.wait, 5
            )
            assert running
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            mm.load("new", api_key="")
            resident = set(mm.loaded_models)
            release.set()
            await asyncio.wait_for(_until_pending(mm, {}), timeout=5)

            return resident

        try:
            resident = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert resident == {"busy", "new"}
        assert backends["busy"].model._inference_count == 2

    def test_pending_request_older_than_grace_stops_protecting(self, monkeypatch):
        import time as real_time

        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        monkeypatch.setattr(cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", 30.0)
        clock = [100.0]
        monkeypatch.setattr(
            mm_mod,
            "time",
            SimpleNamespace(
                monotonic=lambda: clock[0], perf_counter=real_time.perf_counter
            ),
        )
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("stuck", api_key="")
        clock[0] += 1.0
        mm.load("idle", api_key="")
        backends["stuck"].last_used_ts = 1.0
        backends["idle"].last_used_ts = 2.0
        release = _occupy_executor(mm)

        async def _scenario() -> set:
            request = asyncio.ensure_future(mm.process_async("stuck", images="i"))
            await _until_pending(mm, {"stuck": 1})
            clock[0] += 31.0
            mm.load("new", api_key="")
            resident = set(mm.loaded_models)
            release.set()
            with pytest.raises(KeyError):
                await request

            return resident

        try:
            resident = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert resident == {"idle", "new"}

    @pytest.mark.parametrize("inflight_cap", [0, 1])
    def test_pending_count_is_released_after_success_error_and_cancel(
        self, monkeypatch, inflight_cap
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", inflight_cap)
        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        mm = ModelManager()
        backends: dict = {}
        _patch_create_backend(mm, backends)
        mm.load("m", api_key="")
        releases: List[threading.Event] = []

        def failing_infer(images=None, **kwargs):
            raise RuntimeError("model failed")

        async def _scenario() -> List[Dict[str, int]]:
            observed = []
            await mm.process_async("m", images="i")
            observed.append(_pending_counts(mm))
            backends["m"].model.infer = failing_infer
            with pytest.raises(RuntimeError, match="model failed"):
                await mm.process_async("m", images="i")
            observed.append(_pending_counts(mm))
            releases.append(_occupy_executor(mm))
            request = asyncio.ensure_future(mm.process_async("m", images="i"))
            await _until_pending(mm, {"m": 1})
            observed.append(_pending_counts(mm))
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            releases[0].set()
            await asyncio.wait_for(_until_pending(mm, {}), timeout=5)
            observed.append(_pending_counts(mm))

            return observed

        try:
            observed = asyncio.run(_scenario())
        finally:
            for release in releases:
                release.set()
            mm.shutdown()

        assert observed == [{}, {}, {"m": 1}, {}]


class _FakeRemoteBackend(FakeBackend):
    _model_mro_names = ["InstanceSegmentationModel", "object"]

    def __init__(self, model_id: str, **kwargs):
        super().__init__(model_id, **kwargs)
        del self._fake_model

    @property
    def model(self):
        raise AttributeError("model")

    def submit_request(self, action=None, raw_input=None, validate=None, **kwargs):
        future: Future = Future()
        future.set_result({"prediction": "remote"})
        return future

    def stats(self) -> Dict[str, Any]:
        return {"backend_type": "remote", "state": self.state}


class _ReloadOnRelease:
    def __init__(self, lock, reload, *, when):
        self._lock = lock
        self._reload = reload
        self._when = when
        self.fired = False

    def __enter__(self):
        return self._lock.__enter__()

    def __exit__(self, *exc):
        self._lock.__exit__(*exc)
        if not self.fired and self._when():
            self.fired = True
            self._reload()


def _direct_backend(model_id: str, model: Any):
    from collections import deque

    from inference_model_manager.backends.direct import DirectBackend

    backend = DirectBackend.__new__(DirectBackend)
    backend._model_id = model_id
    backend._device_str = "cpu"
    backend._state_value = "loaded"
    backend._model = model
    backend._inflight = 0
    backend._inflight_lock = threading.Lock()
    backend._inference_count = 0
    backend._error_count = 0
    backend._last_inference_ts = 0.0
    backend._latencies = deque(maxlen=1000)
    backend._start_ts = 0.0

    return backend


class TestStreamPipeline:

    @pytest.fixture
    def segmentation_manager(self, monkeypatch):
        from inference_model_manager.registry_defaults import lazy_register
        from inference_models.models.base.instance_segmentation import (
            InstanceSegmentationModel,
        )
        from tests.unit_tests.test_stream_pipeline import FakeSegmentationModel

        lazy_register(InstanceSegmentationModel)
        monkeypatch.setenv("RFDETR_PIPELINE_DEPTH", "2")
        mm = ModelManager()
        backends: Dict[str, FakeBackend] = {}
        models: Dict[str, FakeSegmentationModel] = {}
        created: List[FakeSegmentationModel] = []

        def fake_create(model_id, api_key, backend, **kwargs):
            if model_id.startswith("remote"):
                return _FakeRemoteBackend(model_id)
            fb = FakeBackend(model_id)
            fb._fake_model = FakeSegmentationModel(
                supports_stream_pipeline=not model_id.startswith("plain")
            )
            fb._fake_model._inference_count = 0
            backends[model_id] = fb
            models[model_id] = fb._fake_model
            created.append(fb._fake_model)
            return fb

        mm._create_backend = fake_create
        yield mm, backends, models
        for model in created:
            for future in model.futures:
                future.release.set()
        mm.shutdown()

    @staticmethod
    def _frame(mm: ModelManager, model_id: str, context_id: str):
        return mm.process(
            model_id,
            serialize=False,
            wire_marshalling=True,
            images=np.zeros((4, 6, 3), dtype=np.uint8),
            stream_pipeline_context_id=context_id,
            stream_pipeline_producer_id="producer",
        )

    def test_pipelined_call_reports_no_model_duration(self, segmentation_manager):
        mm, _, _ = segmentation_manager
        mm.load("seg/1", api_key="")
        timing: dict = {}

        mm.process(
            "seg/1",
            serialize=False,
            wire_marshalling=True,
            timing=timing,
            images=np.zeros((4, 6, 3), dtype=np.uint8),
            stream_pipeline_context_id="ctx",
            stream_pipeline_producer_id="producer",
        )

        assert timing == {}

    def test_synchronous_call_through_the_pipeline_excludes_the_lock_wait(
        self, segmentation_manager
    ):
        import time as real_time

        mm, _, _ = segmentation_manager
        mm.load("seg/1", api_key="")
        pipeline = mm._stream_pipelines["seg/1"]
        timing: dict = {}
        holding = threading.Event()

        def _hold():
            with pipeline._lock:
                holding.set()
                real_time.sleep(0.3)

        holder = threading.Thread(target=_hold)
        holder.start()
        holding.wait(timeout=5)

        mm.process(
            "seg/1",
            serialize=False,
            wire_marshalling=True,
            timing=timing,
            images=np.zeros((4, 6, 3), dtype=np.uint8),
        )
        holder.join()

        assert timing["model_s"] < 0.15

    def test_load_wires_the_pipeline_for_a_supported_model(self, segmentation_manager):
        mm, _, _ = segmentation_manager

        mm.load("seg/1", api_key="")

        assert mm.model_supports_stream_pipeline("seg/1") is True
        assert mm.get_model_pipeline_depth("seg/1") == 2
        entry = next(m for m in mm.stats()["models"] if m["model_id"] == "seg/1")
        assert entry["stream_pipeline_depth"] == 2

    def test_unsupported_model_reports_depth_one(self, segmentation_manager):
        mm, _, _ = segmentation_manager

        mm.load("plain/1", api_key="")

        assert mm.model_supports_stream_pipeline("plain/1") is False
        assert mm.get_model_pipeline_depth("plain/1") == 1
        entry = next(m for m in mm.stats()["models"] if m["model_id"] == "plain/1")
        assert entry["stream_pipeline_depth"] == 1
        assert mm.flush_model_stream_pipeline("plain/1") is None
        assert mm.shutdown_model_stream_pipeline("plain/1") is None

    def test_unloaded_model_reports_legacy_defaults(self, segmentation_manager):
        mm, _, _ = segmentation_manager

        assert mm.model_supports_stream_pipeline("missing/1") is False
        assert mm.get_model_pipeline_depth("missing/1") == 1
        assert mm.flush_model_stream_pipeline("missing/1") is None
        assert mm.shutdown_model_stream_pipeline("missing/1") is None

    def test_non_direct_backend_raises_not_implemented(self, segmentation_manager):
        mm, _, _ = segmentation_manager
        mm.load("remote/1", api_key="", backend="remote")

        with pytest.raises(NotImplementedError):
            mm.model_supports_stream_pipeline("remote/1")
        with pytest.raises(NotImplementedError):
            mm.get_model_pipeline_depth("remote/1")
        with pytest.raises(NotImplementedError):
            mm.flush_model_stream_pipeline("remote/1")
        with pytest.raises(NotImplementedError):
            mm.shutdown_model_stream_pipeline("remote/1")
        entry = next(m for m in mm.stats()["models"] if m["model_id"] == "remote/1")
        assert entry["stream_pipeline_depth"] == 1

    def test_depth_one_does_not_wire_the_pipeline(
        self, segmentation_manager, monkeypatch
    ):
        mm, _, _ = segmentation_manager
        monkeypatch.setenv("RFDETR_PIPELINE_DEPTH", "1")

        mm.load("seg/1", api_key="")

        assert mm.model_supports_stream_pipeline("seg/1") is False
        assert mm.get_model_pipeline_depth("seg/1") == 1

    def test_process_routes_the_default_action_through_the_pipeline(
        self, segmentation_manager
    ):
        from inference_models.models.base.async_handoff import (
            get_async_response_context_id,
            get_async_response_future,
        )

        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")

        first = self._frame(mm, "seg/1", "ctx-1")
        second = self._frame(mm, "seg/1", "ctx-2")

        model = models["seg/1"]
        assert model.sync_calls == []
        assert [kwargs["mask_format"] for _, kwargs in model.async_calls] == [
            "rle",
            "rle",
        ]
        assert len(first) == 0 and isinstance(first.xyxy, np.ndarray)
        assert get_async_response_future(first) is None
        assert get_async_response_context_id(second) == "ctx-1"
        model.futures[0].release.set()
        result = get_async_response_future(second).result(timeout=5)
        assert int(result[0].xyxy[0][0]) == 1
        model.futures[1].release.set()
        flushed = mm.flush_model_stream_pipeline("seg/1")
        assert [get_async_response_context_id(r) for r in flushed] == ["ctx-2"]

    def test_process_without_context_id_runs_the_model_synchronously(
        self, segmentation_manager
    ):
        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")
        image = np.zeros((4, 6, 3), dtype=np.uint8)

        result = mm.process(
            "seg/1", serialize=False, wire_marshalling=True, images=image
        )

        assert len(result) == 1
        assert len(models["seg/1"].sync_calls) == 1
        assert models["seg/1"].async_calls == []

    def test_process_batches_stay_on_the_model(self, segmentation_manager):
        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")
        images = [np.zeros((4, 6, 3), dtype=np.uint8)] * 2

        result = mm.process(
            "seg/1",
            serialize=False,
            wire_marshalling=True,
            images=images,
            stream_pipeline_context_id="ctx-1",
        )

        assert len(result) == 2
        assert len(models["seg/1"].sync_calls) == 1
        assert models["seg/1"].async_calls == []

    def test_unload_shuts_the_pipeline_down(self, segmentation_manager):
        mm, backends, models = segmentation_manager
        mm.load("seg/1", api_key="")
        self._frame(mm, "seg/1", "ctx-1")
        self._frame(mm, "seg/1", "ctx-2")
        pipeline = mm._stream_pipelines["seg/1"]
        executor = pipeline._response_executor
        for future in models["seg/1"].futures:
            future.release.set()

        mm.unload("seg/1")

        assert executor._shutdown is True
        assert pipeline._response_executor is None
        assert "seg/1" not in mm._stream_pipelines
        assert backends["seg/1"]._unloaded is True
        assert mm.model_supports_stream_pipeline("seg/1") is False
        assert mm.get_model_pipeline_depth("seg/1") == 1
        assert mm.flush_model_stream_pipeline("seg/1") is None

    def test_unload_resolves_an_in_flight_frame(self, segmentation_manager):
        from inference_models.models.base.async_handoff import get_async_response_future

        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")
        self._frame(mm, "seg/1", "ctx-1")
        second = self._frame(mm, "seg/1", "ctx-2")
        future = get_async_response_future(second)
        for model_future in models["seg/1"].futures:
            model_future.release.set()

        mm.unload("seg/1")

        assert future.done()
        assert len(future.result(timeout=0)) == 1
        assert "seg/1" not in mm

    def test_unload_shuts_the_captured_pipeline_down_when_a_reload_interleaves(
        self, segmentation_manager
    ):
        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")
        self._frame(mm, "seg/1", "ctx-1")
        self._frame(mm, "seg/1", "ctx-2")
        old_model = models["seg/1"]
        old_pipeline = mm._stream_pipelines["seg/1"]
        old_executor = old_pipeline._response_executor
        for future in old_model.futures:
            future.release.set()
        mm._lifecycle_lock = _ReloadOnRelease(
            mm._lifecycle_lock,
            lambda: mm.load("seg/1", api_key=""),
            when=lambda: "seg/1" not in mm._backends,
        )

        mm.unload("seg/1")

        assert mm._lifecycle_lock.fired is True
        new_pipeline = mm._stream_pipelines["seg/1"]
        assert new_pipeline is not old_pipeline
        assert new_pipeline.model is models["seg/1"] is not old_model
        assert old_pipeline._response_executor is None
        assert old_executor._shutdown is True
        assert "seg/1" in mm

    def test_eviction_shuts_the_captured_pipeline_down_when_a_reload_interleaves(
        self, segmentation_manager, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1)
        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")
        self._frame(mm, "seg/1", "ctx-1")
        self._frame(mm, "seg/1", "ctx-2")
        old_model = models["seg/1"]
        old_pipeline = mm._stream_pipelines["seg/1"]
        old_executor = old_pipeline._response_executor
        for future in old_model.futures:
            future.release.set()
        mm._lifecycle_lock = _ReloadOnRelease(
            mm._lifecycle_lock,
            lambda: mm.load("seg/1", api_key="", pinned=True),
            when=lambda: "seg/1" not in mm._backends,
        )

        mm.load("seg/2", api_key="")

        assert mm._lifecycle_lock.fired is True
        new_pipeline = mm._stream_pipelines["seg/1"]
        assert new_pipeline is not old_pipeline
        assert new_pipeline.model is models["seg/1"] is not old_model
        assert old_pipeline._response_executor is None
        assert old_executor._shutdown is True
        assert "seg/1" in mm and "seg/2" in mm

    def test_admitted_request_runs_on_the_captured_wrapper_across_a_reload(
        self, segmentation_manager
    ):
        from inference_models.models.base.async_handoff import (
            get_async_response_context_id,
            get_async_response_future,
        )

        mm, backends, models = segmentation_manager
        mm.load("seg/1", api_key="")
        old_backend, old_model = backends["seg/1"], models["seg/1"]
        old_pipeline = mm._stream_pipelines["seg/1"]
        admitted, resume = threading.Event(), threading.Event()

        def inflight_begin():
            admitted.set()
            assert resume.wait(timeout=5)

        old_backend.inflight_begin = inflight_begin
        results: List[Any] = []
        worker = threading.Thread(
            target=lambda: results.append(self._frame(mm, "seg/1", "ctx-1"))
        )
        worker.start()
        assert admitted.wait(timeout=5)

        mm.unload("seg/1")
        mm.load("seg/1", api_key="")
        new_pipeline = mm._stream_pipelines["seg/1"]
        resume.set()
        worker.join(timeout=5)

        assert not worker.is_alive()
        assert new_pipeline is not old_pipeline
        assert old_pipeline._response_executor is None
        assert len(old_model.async_calls) == 1 and old_model.sync_calls == []
        assert models["seg/1"].async_calls == [] and models["seg/1"].sync_calls == []
        assert list(new_pipeline._pending_futures) == []
        assert [f for f, _, _ in old_pipeline._pending_futures] == old_model.futures
        assert get_async_response_context_id(results[0]) == "ctx-1"
        assert get_async_response_future(results[0]) is None

    @pytest.mark.parametrize("evict", [False, True])
    def test_pipeline_is_drained_after_the_last_admitted_frame(
        self, segmentation_manager, monkeypatch, evict
    ):
        import inference_model_manager.configuration as cfg
        from inference_models.models.base.async_handoff import (
            get_async_response_context_id,
        )
        from tests.unit_tests.test_stream_pipeline import (
            FakeSegmentationModel,
            queues_of,
        )

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1 if evict else 0)
        mm, _, _ = segmentation_manager
        model = FakeSegmentationModel()
        backend = _direct_backend("seg/1", model)
        fake_create = mm._create_backend
        mm._create_backend = lambda model_id, api_key, **kwargs: (
            backend if model_id == "seg/1" else fake_create(model_id, api_key, **kwargs)
        )
        mm.load("seg/1", api_key="")
        pipeline = mm._stream_pipelines["seg/1"]
        admitted, resume = threading.Event(), threading.Event()
        lease_begin = backend.inflight_begin

        def paused_begin():
            lease_begin()
            admitted.set()
            assert resume.wait(timeout=5)

        backend.inflight_begin = paused_begin
        shutdown_pipeline = pipeline.shutdown_pipeline

        def recorded_shutdown():
            model.events.append(("shutdown", len(model.async_calls)))
            shutdown_pipeline()

        pipeline.shutdown_pipeline = recorded_shutdown
        results: List[Any] = []
        worker = threading.Thread(
            target=lambda: results.append(self._frame(mm, "seg/1", "ctx-1"))
        )
        worker.start()
        assert admitted.wait(timeout=5)
        removed = threading.Event()

        def remove():
            if evict:
                _pressure_once(monkeypatch)
                mm.load("seg/2", api_key="")
            else:
                mm.unload("seg/1", drain=True, drain_timeout_s=5.0)
            removed.set()

        remover = threading.Thread(target=remove)
        remover.start()
        assert not removed.wait(timeout=0.3)
        resume.set()
        worker.join(timeout=5)
        for future in model.futures:
            future.release.set()
        remover.join(timeout=5)

        assert not worker.is_alive() and removed.is_set()
        assert model.events == [
            ("async-start", 1),
            ("async-return", 1),
            ("shutdown", 1),
        ]
        assert queues_of(pipeline) == ([], [], [])
        assert pipeline._response_executor is None
        assert backend.model is None
        assert "seg/1" not in mm
        assert get_async_response_context_id(results[0]) == "ctx-1"

    def test_shutdown_stops_every_pipeline(self, segmentation_manager):
        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")
        mm.load("seg/2", api_key="")
        for model_id in ("seg/1", "seg/2"):
            self._frame(mm, model_id, "ctx-1")
            self._frame(mm, model_id, "ctx-2")
        pipelines = dict(mm._stream_pipelines)
        executors = {k: p._response_executor for k, p in pipelines.items()}
        for model in models.values():
            for future in model.futures:
                future.release.set()

        mm.shutdown()

        assert all(executor._shutdown for executor in executors.values())
        assert mm._stream_pipelines == {}

    def test_eviction_shuts_the_victim_pipeline_down(
        self, segmentation_manager, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1)
        mm, _, models = segmentation_manager
        mm.load("seg/1", api_key="")
        self._frame(mm, "seg/1", "ctx-1")
        self._frame(mm, "seg/1", "ctx-2")
        pipeline = mm._stream_pipelines["seg/1"]
        executor = pipeline._response_executor
        for future in models["seg/1"].futures:
            future.release.set()

        mm.load("seg/2", api_key="")

        assert "seg/1" not in mm
        assert "seg/1" not in mm._stream_pipelines
        assert executor._shutdown is True


class SAM3Torch:
    """Fake named like the library class so the SAM3 registry config applies."""

    def __init__(self):
        self.calls: List[Tuple[str, dict]] = []

    def segment_with_visual_prompts(self, **kwargs) -> Any:
        self.calls.append(("segment_with_visual_prompts", kwargs))
        return [{"masks": [], "scores": []}]

    def segment_with_text_prompts(self, **kwargs) -> Any:
        import torch

        self.calls.append(("segment_with_text_prompts", kwargs))
        return [[{"prompt_index": 0, "masks": [], "scores": [torch.tensor(0.75)]}]]


class TestRegistryDefaultsAreRequestedExplicitly:
    @pytest.fixture
    def sam3_manager(self):
        mm = ModelManager()
        fake_backend = FakeBackend("sam3")
        fake_backend._fake_model = SAM3Torch()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: fake_backend
        try:
            mm.load("sam3", api_key="")
            yield mm, fake_backend._fake_model
        finally:
            mm.shutdown()

    def test_visual_prompts_get_rle_masks_from_logits_by_default(self, sam3_manager):
        mm, model = sam3_manager
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        mm.process(
            "sam3", action="segment_with_visual_prompts", serialize=False, images=image
        )

        ((_, kwargs),) = model.calls
        assert kwargs["mask_format"] == "rle"
        assert kwargs["return_logits"] is True
        assert kwargs["multi_mask_output"] is True

    def test_text_prompts_get_rle_masks_by_default(self, sam3_manager):
        mm, model = sam3_manager
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        mm.process(
            "sam3",
            action="segment_with_text_prompts",
            serialize=False,
            images=image,
            prompts=[{"text": "cat"}],
        )

        ((_, kwargs),) = model.calls
        assert kwargs["mask_format"] == "rle"
        assert kwargs["output_prob_thresh"] == 0.5

    def test_explicit_values_win_over_registry_defaults(self, sam3_manager):
        mm, model = sam3_manager
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        mm.process(
            "sam3",
            action="segment_with_visual_prompts",
            serialize=False,
            images=image,
            mask_format="dense",
            return_logits=False,
        )

        ((_, kwargs),) = model.calls
        assert kwargs["mask_format"] == "dense"
        assert kwargs["return_logits"] is False

    @pytest.mark.parametrize("wire_marshalling", [False, True])
    def test_raw_text_prompt_scores_are_python_floats(
        self, sam3_manager, wire_marshalling
    ):
        mm, _ = sam3_manager
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        result = mm.process(
            "sam3",
            action="segment_with_text_prompts",
            serialize=False,
            wire_marshalling=wire_marshalling,
            images=image,
            prompts=[{"text": "cat"}],
        )

        per_prompt = result if wire_marshalling else result[0]
        assert per_prompt[0]["scores"] == [0.75]
        assert type(per_prompt[0]["scores"][0]) is float

    def _remote(self):
        import torch

        class _RecordingRemote(_FakeRemoteBackend):
            _model_mro_names = ["SAM3Torch", "object"]

            def __init__(self, model_id: str, **kwargs):
                super().__init__(model_id, **kwargs)
                self.submitted: List[dict] = []

            def submit_request(self, action=None, raw_input=None, **kwargs):
                self.submitted.append({"action": action, "kwargs": kwargs})
                future: Future = Future()
                future.set_result(
                    [[{"prompt_index": 0, "masks": [], "scores": [torch.tensor(0.5)]}]]
                )
                return future

        return _RecordingRemote("sam3-remote")

    def test_submit_request_backends_get_the_same_defaults_and_float_scores(self):
        mm = ModelManager()
        remote = self._remote()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: remote
        try:
            mm.load("sam3-remote", api_key="")
            result = mm.process(
                "sam3-remote",
                action="segment_with_text_prompts",
                serialize=False,
                images=np.zeros((4, 4, 3), dtype=np.uint8),
                prompts=[{"text": "cat"}],
            )
        finally:
            mm.shutdown()

        assert remote.submitted[-1]["kwargs"]["mask_format"] == "rle"
        assert result == [[{"prompt_index": 0, "masks": [], "scores": [0.5]}]]
        assert type(result[0][0]["scores"][0]) is float


class TestSubmitAppliesTheSameBoundaryHandling:
    def test_direct_submit_injects_defaults_and_returns_float_scores(self):
        mm = ModelManager()
        fake_backend = FakeBackend("sam3")
        fake_backend._fake_model = SAM3Torch()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: fake_backend
        try:
            mm.load("sam3", api_key="")
            result = mm.submit(
                "sam3",
                action="segment_with_text_prompts",
                images=np.zeros((4, 4, 3), dtype=np.uint8),
                prompts=[{"text": "cat"}],
            ).result(timeout=5)
        finally:
            mm.shutdown()

        ((_, kwargs),) = fake_backend._fake_model.calls
        assert kwargs["mask_format"] == "rle"
        assert result == [[{"prompt_index": 0, "masks": [], "scores": [0.75]}]]
        assert type(result[0][0]["scores"][0]) is float

    def test_direct_submit_requests_rle_masks_from_logits_for_visual_prompts(self):
        mm = ModelManager()
        fake_backend = FakeBackend("sam3")
        fake_backend._fake_model = SAM3Torch()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: fake_backend
        try:
            mm.load("sam3", api_key="")
            mm.submit(
                "sam3",
                action="segment_with_visual_prompts",
                images=np.zeros((4, 4, 3), dtype=np.uint8),
            ).result(timeout=5)
        finally:
            mm.shutdown()

        ((_, kwargs),) = fake_backend._fake_model.calls
        assert kwargs["mask_format"] == "rle" and kwargs["return_logits"] is True

    def test_remote_submit_injects_defaults_and_normalizes_the_future(self):
        remote = TestRegistryDefaultsAreRequestedExplicitly._remote(None)
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: remote
        try:
            mm.load("sam3-remote", api_key="")
            result = mm.submit(
                "sam3-remote",
                action="segment_with_text_prompts",
                images=np.zeros((4, 4, 3), dtype=np.uint8),
                prompts=[{"text": "cat"}],
            ).result(timeout=5)
        finally:
            mm.shutdown()

        assert remote.submitted[-1]["kwargs"]["mask_format"] == "rle"
        assert result == [[{"prompt_index": 0, "masks": [], "scores": [0.5]}]]
        assert type(result[0][0]["scores"][0]) is float


class TestRemoteProcessAsyncDoesNotHoldAWorker:
    def test_abandoned_remote_request_leaves_the_executor_free(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_DIRECT_MAX_WORKERS", 1)
        pending: Future = Future()

        class _NeverAnsweringRemote(_FakeRemoteBackend):
            def submit_request(self, action=None, raw_input=None, **kwargs):
                pending.set_running_or_notify_cancel()
                return pending

        backends = {
            "slow": _NeverAnsweringRemote("slow"),
            "model-a": FakeBackend("model-a"),
        }
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: backends[
            model_id
        ]
        mm.load("slow", api_key="")
        mm.load("model-a", api_key="")

        async def _scenario() -> Any:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(mm.process_async("slow", images="img"), 0.1)
            return await asyncio.wait_for(mm.process_async("model-a", images="img"), 2)

        try:
            result = asyncio.run(_scenario())
        finally:
            pending.set_result({"prediction": "late"})
            mm.shutdown()

        assert result["data"]["model_id"] == "model-a"

    def test_late_remote_failure_after_a_timeout_is_retrieved(self):
        pending: Dict[str, Future] = {"future": Future()}

        class _LateFailingRemote(_FakeRemoteBackend):
            def submit_request(self, action=None, raw_input=None, **kwargs):
                pending["future"].set_running_or_notify_cancel()
                return pending["future"]

        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: (
            _LateFailingRemote(model_id)
        )
        mm.load("slow", api_key="")
        loop_errors: List[dict] = []

        async def _scenario() -> None:
            asyncio.get_running_loop().set_exception_handler(
                lambda loop, context: loop_errors.append(context)
            )
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(mm.process_async("slow", images="img"), 0.1)
            pending.pop("future").set_exception(RuntimeError("late failure"))
            await asyncio.sleep(0.05)
            gc.collect()
            await asyncio.sleep(0)

        try:
            asyncio.run(_scenario())
        finally:
            mm.shutdown()

        assert loop_errors == []

    def test_remote_process_async_serializes_in_the_caller_context(self, monkeypatch):
        import inference_model_manager.model_manager as mm_mod

        entry = SimpleNamespace(
            params=None,
            validator=None,
            serializer=lambda result, backend: {**result, "request": REQUEST_ID.get()},
        )
        monkeypatch.setattr(
            mm_mod, "_remote_action", lambda backend, action: (None, entry)
        )
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: (
            _FakeRemoteBackend(model_id)
        )
        mm.load("remote", api_key="")

        async def _scenario() -> Any:
            REQUEST_ID.set("req-1")
            return await mm.process_async("remote", images="x")

        try:
            serialized = asyncio.run(_scenario())
        finally:
            mm.shutdown()

        assert serialized == {"prediction": "remote", "request": "req-1"}

    def test_remote_process_async_returns_the_raw_result_unserialized(self):
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: (
            _FakeRemoteBackend(model_id)
        )
        mm.load("remote", api_key="")
        try:
            raw = asyncio.run(mm.process_async("remote", serialize=False, images="x"))
        finally:
            mm.shutdown()

        assert raw == {"prediction": "remote"}


def _blocking_direct_manager(monkeypatch, inflight_cap: int, timeout_s: float):
    import inference_model_manager.configuration as cfg

    monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", inflight_cap)
    monkeypatch.setattr(cfg, "INFERENCE_PROCESS_TIMEOUT_S", timeout_s)
    model = FakeModel("m")
    backend = _direct_backend("m", model)
    entered = threading.Event()
    release = threading.Event()
    calls: List[Any] = []

    def blocking_infer(images=None, **kwargs):
        calls.append(images)
        entered.set()
        release.wait(10)
        raise RuntimeError("late failure")

    model.infer = blocking_infer
    mm = ModelManager()
    mm._create_backend = lambda model_id, api_key, **kwargs: backend
    mm.load("m", api_key="")

    return mm, backend, entered, release, calls


async def _until_lease_and_pending_released(manager: ModelManager, backend) -> None:
    while backend._inflight or _pending_counts(manager):
        await asyncio.sleep(0.01)


class _UnansweredRemote(_FakeRemoteBackend):
    def __init__(self, model_id: str, **kwargs):
        super().__init__(model_id, **kwargs)
        self.submitted: List[Future] = []

    def submit_request(self, action=None, raw_input=None, **kwargs):
        future: Future = Future()
        self.submitted.append(future)
        return future


class TestRequestDeadlineAndLease:
    @pytest.mark.parametrize("inflight_cap", [0, 1])
    def test_process_async_cancelled_at_a_caller_deadline_drops_the_late_result(
        self, monkeypatch, inflight_cap
    ):
        mm, backend, entered, release, _ = _blocking_direct_manager(
            monkeypatch, inflight_cap, timeout_s=0.2
        )
        threading.Timer(3.0, release.set).start()
        loop_errors: List[dict] = []

        async def _scenario() -> Tuple[float, int, Dict[str, int]]:
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _, context: loop_errors.append(context))
            started = loop.time()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(mm.process_async("m", images="i"), 0.2)
            elapsed = loop.time() - started
            held = (backend._inflight, _pending_counts(mm))
            release.set()
            await asyncio.wait_for(
                _until_lease_and_pending_released(mm, backend), timeout=5
            )
            await asyncio.sleep(0.05)
            gc.collect()
            await asyncio.sleep(0)

            return elapsed, held

        try:
            elapsed, held = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert entered.is_set()
        assert elapsed < 2.0
        assert held == (1, {"m": 1})
        assert loop_errors == []

    def test_process_async_cancelled_at_a_caller_deadline_while_waiting_for_a_slot(
        self, monkeypatch
    ):
        mm, backend, entered, release, calls = _blocking_direct_manager(
            monkeypatch, inflight_cap=1, timeout_s=0.3
        )
        threading.Timer(3.0, release.set).start()

        async def _scenario() -> float:
            loop = asyncio.get_running_loop()
            first = asyncio.ensure_future(mm.process_async("m", images="first"))
            while not entered.is_set():
                await asyncio.sleep(0.01)
            started = loop.time()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(mm.process_async("m", images="second"), 0.3)
            elapsed = loop.time() - started
            release.set()
            with pytest.raises((TimeoutError, RuntimeError)):
                await first

            return elapsed

        try:
            elapsed = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert elapsed < 2.0
        assert calls == ["first"]

    @pytest.mark.parametrize("inflight_cap", [0, 1])
    def test_cancelled_caller_releases_the_lease_when_the_work_finishes(
        self, monkeypatch, inflight_cap
    ):
        mm, backend, entered, release, _ = _blocking_direct_manager(
            monkeypatch, inflight_cap, timeout_s=30.0
        )

        async def _scenario() -> Tuple[int, Dict[str, int]]:
            request = asyncio.ensure_future(mm.process_async("m", images="i"))
            running = await asyncio.get_running_loop().run_in_executor(
                None, entered.wait, 5
            )
            assert running
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            held = (backend._inflight, _pending_counts(mm))
            release.set()
            await asyncio.wait_for(
                _until_lease_and_pending_released(mm, backend), timeout=5
            )

            return held

        try:
            held = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert held == (1, {"m": 1})
        assert backend._inflight == 0
        assert _pending_counts(mm) == {}

    @pytest.mark.parametrize("inflight_cap", [0, 1])
    @pytest.mark.parametrize(
        "action, result",
        [(None, {"prediction": "remote"}), ("segment_with_text_prompts", [])],
    )
    def test_cancelled_running_remote_request_keeps_the_permit_until_it_returns(
        self, monkeypatch, inflight_cap, action, result
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", inflight_cap)

        class _RunningRemote(_UnansweredRemote):
            def submit_request(self, action=None, raw_input=None, **kwargs):
                future = super().submit_request(action=action, raw_input=raw_input)
                future.set_running_or_notify_cancel()
                return future

        remote = _RunningRemote("remote")
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: remote
        mm.load("remote", api_key="")

        async def _scenario() -> tuple:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(
                    mm.process_async("remote", action=action, images="x"), 0.2
                )
            held = _pending_counts(mm)
            permit = mm._inflight_semaphores.get("remote")
            locked = permit.locked() if permit is not None else None
            remote.submitted[0].set_result(result)
            await asyncio.wait_for(_until_pending(mm, {}), timeout=5)
            await asyncio.sleep(0.05)

            return held, locked, permit

        try:
            held, locked, permit = asyncio.run(_scenario())
        finally:
            mm.shutdown()

        assert held == {"remote": 1}
        assert locked is (True if inflight_cap else None)
        assert permit is None or permit._value == 1

    def test_cancelled_late_submission_keeps_the_permit_until_the_request_returns(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        entered = threading.Event()
        release = threading.Event()

        class _SlowSubmitRemote(_UnansweredRemote):
            def submit_request(self, action=None, raw_input=None, **kwargs):
                entered.set()
                release.wait(10)
                future = super().submit_request(action=action, raw_input=raw_input)
                future.set_running_or_notify_cancel()
                return future

        remote = _SlowSubmitRemote("remote")
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: remote
        mm.load("remote", api_key="")

        async def _scenario() -> tuple:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(mm.process_async("remote", images="x"), 0.2)
            release.set()
            while not remote.submitted:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            permit = mm._inflight_semaphores["remote"]
            held = (_pending_counts(mm), permit.locked())
            remote.submitted[0].set_result({"prediction": "remote"})
            await asyncio.wait_for(_until_pending(mm, {}), timeout=5)
            await asyncio.sleep(0.05)

            return held, permit._value

        try:
            held, permits = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert held == ({"remote": 1}, True)
        assert permits == 1

    def test_permit_is_released_on_the_event_loop_thread(self, monkeypatch):
        mm, backend, entered, release, _ = _blocking_direct_manager(
            monkeypatch, 1, timeout_s=30.0
        )

        async def _scenario() -> tuple:
            loop_thread = threading.get_ident()
            semaphore = mm._inflight_semaphore("m")
            release_permit = semaphore.release
            releasing_threads: List[int] = []

            def _recording_release() -> None:
                releasing_threads.append(threading.get_ident())
                release_permit()

            semaphore.release = _recording_release
            request = asyncio.ensure_future(mm.process_async("m", images="i"))
            await asyncio.get_running_loop().run_in_executor(None, entered.wait, 5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            release.set()
            await asyncio.wait_for(
                _until_lease_and_pending_released(mm, backend), timeout=5
            )
            await asyncio.sleep(0.05)

            return loop_thread, releasing_threads

        try:
            loop_thread, releasing_threads = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert releasing_threads == [loop_thread]

    @pytest.mark.parametrize("stage", ["submission", "serialization"])
    def test_running_remote_stage_keeps_pending_and_permit_until_it_returns(
        self, monkeypatch, stage
    ):
        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_INFLIGHT_PER_MODEL", 1)
        monkeypatch.setattr(cfg, "INFERENCE_PROCESS_TIMEOUT_S", 0.2)
        entered = threading.Event()
        release = threading.Event()
        serialized: List[Any] = []
        submissions: List[Any] = []

        def _block() -> None:
            entered.set()
            release.wait(10)

        class _AnsweringRemote(_UnansweredRemote):
            def submit_request(self, action=None, raw_input=None, **kwargs):
                submissions.append(raw_input)
                if stage == "submission":
                    _block()
                future = super().submit_request(action=action, raw_input=raw_input)
                future.set_result({"prediction": "remote"})
                return future

        def blocking_serialize(backend, action, result, serialize):
            serialized.append(result)
            if stage == "serialization":
                _block()
            return result

        monkeypatch.setattr(mm_mod, "_serialize_remote_result", blocking_serialize)
        remote = _AnsweringRemote("remote")
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: remote
        mm.load("remote", api_key="")

        async def _scenario() -> tuple:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(mm.process_async("remote", images="x"), 0.2)
            assert entered.is_set()
            permit = mm._inflight_semaphores["remote"]
            held = (_pending_counts(mm), permit.locked())
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(mm.process_async("remote", images="x"), 0.2)
            started_while_held = (len(submissions), len(serialized))
            release.set()
            while _pending_counts(mm) or permit.locked():
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)

            return held, started_while_held, permit._value

        try:
            held, started_while_held, permits = asyncio.run(_scenario())
        finally:
            release.set()
            mm.shutdown()

        assert held == ({"remote": 1}, True)
        assert started_while_held == ((1, 0) if stage == "submission" else (1, 1))
        assert permits == 1

    @pytest.mark.parametrize("outcome", ["result", "exception"])
    def test_cancelled_normalized_future_ignores_a_late_outcome(self, caplog, outcome):
        class _RunningRemote(_UnansweredRemote):
            def submit_request(self, action=None, raw_input=None, **kwargs):
                future = super().submit_request(action=action, raw_input=raw_input)
                future.set_running_or_notify_cancel()
                return future

        remote = _RunningRemote("remote")
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: remote
        mm.load("remote", api_key="")
        try:
            normalized = mm.submit(
                "remote", action="segment_with_text_prompts", images="x"
            )
            cancelled = normalized.cancel()
            (source,) = remote.submitted
            with caplog.at_level(logging.ERROR, logger="concurrent.futures"):
                if outcome == "result":
                    source.set_result([])
                else:
                    source.set_exception(RuntimeError("late failure"))
        finally:
            mm.shutdown()

        assert cancelled is True
        assert normalized.cancelled()
        assert [r for r in caplog.records if r.name == "concurrent.futures"] == []

    def test_process_sees_a_model_evicted_before_its_lease_as_not_accepting(self):
        backend = _direct_backend("m", FakeModel("m"))
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, **kwargs: backend
        mm.load("m", api_key="")
        admit = mm._admit

        def _admit_then_evict(model_id, queued=False):
            admitted = admit(model_id, queued)
            admitted[0].drain_and_unload(timeout_s=0)

            return admitted

        mm._admit = _admit_then_evict
        try:
            with pytest.raises(RuntimeError, match="not accepting requests"):
                mm.process("m", images="i")
        finally:
            mm.shutdown()

    def test_submit_sees_a_model_evicted_before_its_lease_as_not_accepting(self):
        from inference_model_manager.backends.direct import DirectBackend

        class _EvictedAfterAcceptanceCheck(DirectBackend):
            @property
            def is_accepting(self) -> bool:
                accepting = super().is_accepting
                self.drain_and_unload(timeout_s=0)

                return accepting

        backend = _direct_backend("m", FakeModel("m"))
        backend.__class__ = _EvictedAfterAcceptanceCheck
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, **kwargs: backend
        mm.load("m", api_key="")
        try:
            with pytest.raises(RuntimeError, match="not accepting requests"):
                mm.submit("m", images="i").result(timeout=5)
        finally:
            mm.shutdown()


class _BlockingDirectBackend(DirectBackend):
    def __init__(self, model_id: str, events: List[Tuple[str, str]]):
        model = FakeModel(model_id)
        self.__dict__.update(_direct_backend(model_id, model).__dict__)
        self.model_id = model_id
        self.events = events
        self.running = threading.Event()
        self.release = threading.Event()
        plain_infer = model.infer

        def blocking_infer(images=None, **kwargs) -> Any:
            self.running.set()
            assert self.release.wait(timeout=10)
            self.events.append(("infer-done", model_id))
            result = plain_infer(images=images, **kwargs)

            return result

        model.infer = blocking_infer

    def unload(self) -> None:
        self.events.append(("unload", self.model_id))
        super().unload()


class _DrainMeetsTheOtherDrain(_BlockingDirectBackend):
    meeting: threading.Barrier

    def drain_and_unload(self, timeout_s: float = 30.0) -> None:
        try:
            self.meeting.wait(timeout=5)
            self.events.append(("drains-overlap", self.model_id))
        except threading.BrokenBarrierError:
            pass
        self.release.set()
        super().drain_and_unload(timeout_s=timeout_s)


def _blocking_manager(backend_class=_BlockingDirectBackend):
    events: List[Tuple[str, str]] = []
    backends: Dict[str, _BlockingDirectBackend] = {}
    mm = ModelManager()

    def create(model_id, api_key, backend, **kwargs):
        backends[model_id] = backend_class(model_id, events)

        return backends[model_id]

    mm._create_backend = create

    return mm, backends, events


def _start_request(
    mm: ModelManager, backend: _BlockingDirectBackend
) -> threading.Thread:
    worker = threading.Thread(
        target=mm.process, args=(backend.model_id,), kwargs={"images": "i"}
    )
    worker.start()
    assert backend.running.wait(timeout=5)

    return worker


def _pressure_once(monkeypatch) -> None:
    import inference_model_manager.model_manager as mm_mod

    signals = iter([True])
    monkeypatch.setattr(
        mm_mod, "_memory_pressure_detected", lambda *_: next(signals, False)
    )


class TestInFlightRequestsAreDrainedNotDropped:
    def test_run_longer_than_the_grace_is_not_an_idle_victim(self, monkeypatch):
        import time as real_time

        import inference_model_manager.configuration as cfg
        import inference_model_manager.model_manager as mm_mod

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 2)
        monkeypatch.setattr(cfg, "INFERENCE_UNSERVED_MODEL_GRACE_S", 30.0)
        clock = [100.0]
        monkeypatch.setattr(
            mm_mod,
            "time",
            SimpleNamespace(
                monotonic=lambda: clock[0], perf_counter=real_time.perf_counter
            ),
        )
        mm, backends, events = _blocking_manager()
        mm.load("long", api_key="")
        clock[0] += 1.0
        mm.load("idle", api_key="")

        async def _scenario() -> set:
            request = asyncio.ensure_future(mm.process_async("long", images="i"))
            running = await asyncio.get_running_loop().run_in_executor(
                None, backends["long"].running.wait, 5
            )
            assert running
            clock[0] += 31.0
            mm.load("new", api_key="")
            resident = set(mm.loaded_models)
            backends["long"].release.set()
            await request

            return resident

        try:
            resident = asyncio.run(_scenario())
        finally:
            backends["long"].release.set()
            mm.shutdown()

        assert resident == {"long", "new"}
        assert events == [("unload", "idle"), ("infer-done", "long")] + [
            ("unload", model_id) for model_id in ("long", "new")
        ]

    def test_memory_pressure_with_only_busy_models_drains_before_unloading(
        self, monkeypatch
    ):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        mm, backends, events = _blocking_manager()
        mm.load("busy", api_key="")
        worker = _start_request(mm, backends["busy"])
        _pressure_once(monkeypatch)
        loader = threading.Thread(target=mm.load, args=("new",), kwargs={"api_key": ""})
        loader.start()
        loader.join(timeout=0.3)
        waited = loader.is_alive()
        backends["busy"].release.set()
        loader.join(timeout=5)
        worker.join(timeout=5)
        mm.shutdown()

        assert waited
        assert events[:2] == [("infer-done", "busy"), ("unload", "busy")]

    def test_unload_does_not_drain_by_default(self):
        mm, backends, events = _blocking_manager()
        mm.load("m", api_key="")
        worker = _start_request(mm, backends["m"])
        unloader = threading.Thread(target=mm.unload, args=("m",))
        unloader.start()
        unloader.join(timeout=2)
        returned = not unloader.is_alive()
        unloaded_mid_run = list(events)
        backends["m"].release.set()
        unloader.join(timeout=5)
        worker.join(timeout=5)
        mm.shutdown()

        assert returned
        assert unloaded_mid_run == [("unload", "m")]
        assert "m" not in mm

    def test_single_victim_drains_on_the_calling_thread(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1)
        threads: List[threading.Thread] = []

        class _RecordsDrainThread(_BlockingDirectBackend):
            def drain_and_unload(self, timeout_s: float = 30.0) -> None:
                threads.append(threading.current_thread())
                super().drain_and_unload(timeout_s=timeout_s)

        mm, _, events = _blocking_manager(backend_class=_RecordsDrainThread)
        mm.load("old", api_key="")
        mm.load("new", api_key="")
        resident = set(mm.loaded_models)
        mm.shutdown()

        assert threads == [threading.current_thread()]
        assert resident == {"new"}
        assert events[0] == ("unload", "old")

    def test_busy_victims_drain_concurrently(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 0)
        mm, backends, events = _blocking_manager(backend_class=_DrainMeetsTheOtherDrain)
        mm.load("a", api_key="")
        mm.load("b", api_key="")
        meeting = threading.Barrier(2)
        for name in ("a", "b"):
            backends[name].meeting = meeting
        workers = [_start_request(mm, backends[name]) for name in ("a", "b")]
        _pressure_once(monkeypatch)
        mm.load("new", api_key="")
        resident = set(mm.loaded_models)
        for worker in workers:
            worker.join(timeout=5)
        mm.shutdown()

        for name in ("a", "b"):
            assert ("drains-overlap", name) in events
            assert events.index(("infer-done", name)) < events.index(("unload", name))
        assert resident == {"new"}


class _DuckTypedBackend:
    device = "cpu"
    state = "loaded"
    is_accepting = True
    last_used_ts = None

    def __init__(self, model_id: str):
        self.model = FakeModel(model_id)
        self.unloaded = False

    def record_inference(self, t0: float, error: bool = False) -> None:
        pass

    def drain_and_unload(self, timeout_s: float = 30.0) -> None:
        self.unloaded = True

    def unload(self) -> None:
        self.unloaded = True


class TestDuckTypedBackend:
    def test_backend_without_lease_methods_serves_and_is_evicted(self, monkeypatch):
        import inference_model_manager.configuration as cfg

        monkeypatch.setattr(cfg, "INFERENCE_MAX_ACTIVE_MODELS", 1)
        duck = _DuckTypedBackend("duck")
        mm = ModelManager()
        mm._create_backend = lambda model_id, api_key, backend, **kwargs: (
            duck if model_id == "duck" else FakeBackend(model_id)
        )
        mm.load("duck", api_key="")
        processed = mm.process("duck", images="i")
        submitted = mm.submit("duck", images="i").result(timeout=5)
        mm.load("next", api_key="")
        resident = set(mm.loaded_models)
        mm.shutdown()

        assert processed["data"]["model_id"] == "duck"
        assert submitted["model_id"] == "duck"
        assert resident == {"next"}
        assert duck.unloaded is True
