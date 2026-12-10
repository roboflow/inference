import gc
import importlib
import sys
import threading
import weakref
from collections import OrderedDict
from types import ModuleType
from typing import Generator, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

_SAM3_PACKAGE_MODULES = [
    "sam3",
    "sam3.eval",
    "sam3.eval.postprocessors",
    "sam3.model",
    "sam3.model.data_misc",
    "sam3.model.sam3_image_processor",
    "sam3.model.utils",
    "sam3.model.utils.misc",
    "sam3.train",
    "sam3.train.masks_ops",
    "sam3.train.data",
    "sam3.train.data.collator",
    "sam3.train.data.sam3_image_dataset",
    "sam3.train.transforms",
    "sam3.train.transforms.basic_for_api",
    "inference_models.models.sam3.chunked_postprocessing",
]

SAM3_TORCH_MODULE = "inference_models.models.sam3.sam3_torch"

try:
    importlib.import_module(SAM3_TORCH_MODULE)
except ImportError:
    pass

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.fixture()
def module() -> Generator[ModuleType, None, None]:
    stubs = {name: MagicMock() for name in _SAM3_PACKAGE_MODULES}
    with patch.dict(sys.modules, stubs):
        sys.modules.pop(SAM3_TORCH_MODULE, None)
        yield importlib.import_module(SAM3_TORCH_MODULE)


def _encode(captions: List[str]) -> torch.Tensor:
    return torch.tensor(
        [[float(ord(c)) for c in caption.ljust(8)[:8]] for caption in captions]
    )


class FakeTextEncoder:
    def __init__(self, device: str = "cpu"):
        self.calls = []
        self._device = device
        self._lock = threading.Lock()

    def __call__(self, captions, input_boxes=None, additional_text=None, device="cuda"):
        with self._lock:
            self.calls.append((list(captions), input_boxes, additional_text, device))
        features = _encode(captions).to(self._device)
        return {
            "language_features": features,
            "language_mask": features > 100,
            "language_embeds": features * 2,
        }

    @property
    def encoded_captions(self) -> List[List[str]]:
        return [call[0] for call in self.calls]


def test_repeated_captions_reuse_the_encoded_features(module: ModuleType) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder)

    with module._text_features_cache_enabled(True):
        first = cache(["person", "car"], device="cpu")
        second = cache(["person", "car"], device="cpu")

    assert encoder.encoded_captions == [["person", "car"]]
    assert set(second) == {"language_features", "language_mask", "language_embeds"}
    for name in first:
        assert second[name] is first[name]
    assert torch.equal(second["language_features"], _encode(["person", "car"]))


def test_cache_key_distinguishes_captions_their_order_and_device(
    module: ModuleType,
) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder)
    calls = [
        (["person"], "cpu"),
        (["car"], "cpu"),
        (["person", "car"], "cpu"),
        (["car", "person"], "cpu"),
        (["person"], "cuda:0"),
    ]

    with module._text_features_cache_enabled(True):
        results = [cache(captions, device=device) for captions, device in calls]
        repeated = [cache(captions, device=device) for captions, device in calls]

    assert encoder.calls == [
        (captions, None, None, device) for captions, device in calls
    ]
    for (captions, _), result, again in zip(calls, results, repeated):
        assert torch.equal(result["language_features"], _encode(captions))
        assert again["language_features"] is result["language_features"]


def test_cache_key_includes_autocast_and_inference_mode_state(
    module: ModuleType,
) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder)

    with module._text_features_cache_enabled(True):
        for _ in range(2):
            with torch.inference_mode():
                cache(["person"], device="cpu")
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    cache(["person"], device="cpu")
                with torch.autocast(device_type="cpu", dtype=torch.float16):
                    cache(["person"], device="cpu")
            with torch.no_grad():
                cache(["person"], device="cpu")

    assert len(encoder.calls) == 4


def test_cache_is_bounded_and_evicts_the_least_recently_used_entry(
    module: ModuleType,
) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder, max_entries=2)

    with module._text_features_cache_enabled(True):
        for captions in (["a"], ["b"], ["a"], ["c"], ["a"], ["b"]):
            cache(captions, device="cpu")

    assert encoder.encoded_captions == [["a"], ["b"], ["c"], ["b"]]
    assert len(cache._entries) == 2


def test_each_call_gets_a_fresh_container(module: ModuleType) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder)

    with module._text_features_cache_enabled(True):
        first = cache(["person"], device="cpu")
        first.pop("language_features")
        first["language_mask"] = None
        second = cache(["person"], device="cpu")
        second.clear()
        third = cache(["person"], device="cpu")

    assert len(encoder.calls) == 1
    assert third is not second and third is not first
    assert torch.equal(third["language_features"], _encode(["person"]))
    assert torch.equal(third["language_mask"], _encode(["person"]) > 100)
    assert torch.equal(third["language_embeds"], _encode(["person"]) * 2)


def test_calls_outside_the_enabled_scope_always_reach_the_text_encoder(
    module: ModuleType,
) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder)

    cache(["person"], device="cpu")
    with module._text_features_cache_enabled(False):
        cache(["person"], device="cpu")
    with module._text_features_cache_enabled(True):
        cache(["person"], [1], None, "cpu")
        cache(["person"], additional_text=["car"], device="cpu")
    cache(["person"], device="cpu")

    assert encoder.calls == [
        (["person"], None, None, "cpu"),
        (["person"], None, None, "cpu"),
        (["person"], [1], None, "cpu"),
        (["person"], None, ["car"], "cpu"),
        (["person"], None, None, "cpu"),
    ]


def test_enabled_scope_is_restored_after_an_exception_and_nested_scopes(
    module: ModuleType,
) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder)

    with pytest.raises(RuntimeError):
        with module._text_features_cache_enabled(True):
            cache(["person"], device="cpu")
            raise RuntimeError()
    cache(["person"], device="cpu")
    with module._text_features_cache_enabled(True):
        with module._text_features_cache_enabled(False):
            cache(["person"], device="cpu")
        with pytest.raises(RuntimeError):
            with module._text_features_cache_enabled(False):
                raise RuntimeError()
        cache(["person"], device="cpu")
    cache(["person"], device="cpu")

    assert len(encoder.calls) == 4


def _remove_get_autocast_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(torch, "get_autocast_dtype")


def _is_autocast_enabled_without_device_type(monkeypatch: pytest.MonkeyPatch) -> None:
    original = torch.is_autocast_enabled

    def is_autocast_enabled(*args):
        if args:
            raise TypeError("is_autocast_enabled() takes 0 positional arguments")
        return original()

    monkeypatch.setattr(torch, "is_autocast_enabled", is_autocast_enabled)


@pytest.mark.parametrize(
    "simulate_old_torch",
    [_remove_get_autocast_dtype, _is_autocast_enabled_without_device_type],
)
def test_cache_is_bypassed_when_torch_cannot_report_the_autocast_state(
    module: ModuleType, monkeypatch: pytest.MonkeyPatch, simulate_old_torch
) -> None:
    simulate_old_torch(monkeypatch)
    returned = []

    def forward_text(captions, input_boxes=None, additional_text=None, device="cuda"):
        returned.append({"language_features": _encode(captions)})
        return returned[-1]

    cache = module._CachedTextFeatures(forward_text)

    with module._text_features_cache_enabled(True), torch.inference_mode():
        results = [cache(["person"], device="cpu") for _ in range(2)]

    assert len(returned) == 2
    assert results[0] is returned[0] and results[1] is returned[1]


def test_enabled_scope_is_local_to_the_thread(module: ModuleType) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder)

    with module._text_features_cache_enabled(True):
        cache(["person"], device="cpu")
        other = threading.Thread(
            target=cache, args=(["person"],), kwargs={"device": "cpu"}
        )
        other.start()
        other.join()

    assert len(encoder.calls) == 2


class BlockingTextEncoder(FakeTextEncoder):
    def __init__(self, blocked: List[str]):
        super().__init__()
        self.entered = {name: threading.Semaphore(0) for name in blocked}
        self.gates = {name: threading.Semaphore(0) for name in blocked}

    def __call__(self, captions, input_boxes=None, additional_text=None, device="cuda"):
        name = captions[0]
        if name in self.gates:
            self.entered[name].release()
            assert self.gates[name].acquire(timeout=10)
        return super().__call__(captions, input_boxes, additional_text, device)


def _call_in_thread(cache, captions: List[str], module: ModuleType, results: list):
    def run() -> None:
        with module._text_features_cache_enabled(True):
            results.append(cache(captions, device="cpu"))

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def _cached_captions(cache) -> List[tuple]:
    return [key[0] for key in cache._entries]


def test_concurrent_first_lookups_of_one_key_each_get_complete_features(
    module: ModuleType,
) -> None:
    encoder = BlockingTextEncoder(blocked=["person"])
    cache = module._CachedTextFeatures(encoder)
    results = []

    first = _call_in_thread(cache, ["person"], module, results)
    assert encoder.entered["person"].acquire(timeout=10)
    second = _call_in_thread(cache, ["person"], module, results)
    assert encoder.entered["person"].acquire(timeout=10)
    assert _cached_captions(cache) == []
    encoder.gates["person"].release(2)
    first.join(timeout=10)
    second.join(timeout=10)

    assert len(results) == 2
    for result in results:
        assert torch.equal(result["language_features"], _encode(["person"]))
    assert _cached_captions(cache) == [("person",)]
    with module._text_features_cache_enabled(True):
        cache(["person"], device="cpu")
    assert len(encoder.calls) == 2


def test_lookups_never_see_an_entry_whose_encoding_is_still_running(
    module: ModuleType,
) -> None:
    encoder = BlockingTextEncoder(blocked=["slow"])
    cache = module._CachedTextFeatures(encoder, max_entries=2)
    results = []

    pending = _call_in_thread(cache, ["slow"], module, results)
    assert encoder.entered["slow"].acquire(timeout=10)
    with module._text_features_cache_enabled(True):
        cache(["fast"], device="cpu")
    assert _cached_captions(cache) == [("fast",)]
    encoder.gates["slow"].release()
    pending.join(timeout=10)

    assert _cached_captions(cache) == [("fast",), ("slow",)]
    assert torch.equal(results[0]["language_features"], _encode(["slow"]))


def test_an_encoding_finishing_after_evictions_keeps_the_cache_bounded_and_ordered(
    module: ModuleType,
) -> None:
    encoder = BlockingTextEncoder(blocked=["late"])
    cache = module._CachedTextFeatures(encoder, max_entries=2)
    results = []

    pending = _call_in_thread(cache, ["late"], module, results)
    assert encoder.entered["late"].acquire(timeout=10)
    with module._text_features_cache_enabled(True):
        for captions in (["a"], ["b"], ["c"]):
            cache(captions, device="cpu")
    assert _cached_captions(cache) == [("b",), ("c",)]
    encoder.gates["late"].release()
    pending.join(timeout=10)

    assert _cached_captions(cache) == [("c",), ("late",)]
    assert torch.equal(results[0]["language_features"], _encode(["late"]))


def test_the_lock_is_held_for_every_cache_lookup_insert_and_eviction(
    module: ModuleType,
) -> None:
    cache = module._CachedTextFeatures(FakeTextEncoder(), max_entries=1)

    class LockCheckedEntries(OrderedDict):
        def _check(self) -> None:
            assert cache._lock.locked()

        def get(self, *args):
            self._check()
            return super().get(*args)

        def move_to_end(self, *args, **kwargs):
            self._check()
            return super().move_to_end(*args, **kwargs)

        def __setitem__(self, *args):
            self._check()
            return super().__setitem__(*args)

        def popitem(self, *args, **kwargs):
            self._check()
            return super().popitem(*args, **kwargs)

        def __len__(self):
            self._check()
            return super().__len__()

    cache._entries = LockCheckedEntries()

    with module._text_features_cache_enabled(True):
        for captions in (["a"], ["a"], ["b"], ["a"]):
            cache(captions, device="cpu")

    assert [key[0] for key in cache._entries.keys()] == [("a",)]


def test_a_hit_cannot_be_evicted_between_its_lookup_and_its_lru_update(
    module: ModuleType,
) -> None:
    encoder = FakeTextEncoder()
    cache = module._CachedTextFeatures(encoder, max_entries=2)
    paused, resume = threading.Event(), threading.Event()

    class PausingLock:
        def __init__(self, lock):
            self._lock = lock
            self.pause_thread = None

        def __enter__(self):
            return self._lock.__enter__()

        def __exit__(self, *args):
            self._lock.__exit__(*args)
            if threading.current_thread() is self.pause_thread:
                self.pause_thread = None
                paused.set()
                assert resume.wait(timeout=10)

    with module._text_features_cache_enabled(True):
        cache(["a"], device="cpu")
        cache(["b"], device="cpu")
    pausing_lock = PausingLock(cache._lock)
    cache._lock = pausing_lock
    hit, errors = [], []

    def lookup() -> None:
        try:
            with module._text_features_cache_enabled(True):
                hit.append(cache(["a"], device="cpu"))
        except Exception as error:
            errors.append(repr(error))

    reader = threading.Thread(target=lookup)
    pausing_lock.pause_thread = reader
    reader.start()
    assert paused.wait(timeout=10)
    with module._text_features_cache_enabled(True):
        cache(["c"], device="cpu")
        cache(["d"], device="cpu")
    resume.set()
    reader.join(timeout=10)

    assert errors == []
    assert torch.equal(hit[0]["language_features"], _encode(["a"]))
    assert len(cache._entries) == 2
    assert [key[0] for key in cache._entries] == [("c",), ("d",)]


def _segmentation_model(module: ModuleType, encoder: FakeTextEncoder):
    cache = module._CachedTextFeatures(encoder)

    def run_model(batch):
        cache(["person"], device="cpu")
        cache(["person"], device="cpu")
        return MagicMock()

    model = module.SAM3Torch.__new__(module.SAM3Torch)
    model._model = MagicMock(side_effect=run_model)
    model._transform = MagicMock()
    model._device = torch.device("cpu")
    model._image_size = 1008
    return model


def test_text_only_prompts_use_the_text_features_cache(module: ModuleType) -> None:
    encoder = FakeTextEncoder()
    model = _segmentation_model(module, encoder)

    model.segment_with_text_prompts(
        images=np.zeros((8, 8, 3), dtype=np.uint8), prompts=[{"text": "person"}]
    )

    assert len(encoder.calls) == 1


def test_prompts_with_boxes_bypass_the_text_features_cache(
    module: ModuleType,
) -> None:
    encoder = FakeTextEncoder()
    model = _segmentation_model(module, encoder)

    model.segment_with_text_prompts(
        images=np.zeros((8, 8, 3), dtype=np.uint8),
        prompts=[{"text": "person"}, {"boxes": [[1, 1, 5, 5]], "box_labels": [1]}],
    )

    assert len(encoder.calls) == 2


def test_from_pretrained_installs_the_cache_on_the_text_encoder(
    module: ModuleType, tmp_path
) -> None:
    (tmp_path / "weights.pt").touch()
    (tmp_path / "bpe_simple_vocab_16e6.txt.gz").touch()
    built = module.build_sam3_image_model.return_value
    original_forward_text = built.backbone.forward_text
    original_forward_text.return_value = {"language_features": torch.zeros(1)}

    model = module.SAM3Torch.from_pretrained(
        model_name_or_path=str(tmp_path), device=torch.device("cpu")
    )

    installed = model._model.backbone.forward_text
    assert isinstance(installed, module._CachedTextFeatures)
    with module._text_features_cache_enabled(True):
        installed(["person"], device="cpu")
        installed(["person"], device="cpu")
    original_forward_text.assert_called_once_with(["person"], device="cpu")


class FakeBackbone:
    def __init__(self):
        self.encoder = FakeTextEncoder()

    def forward_text(
        self, captions, input_boxes=None, additional_text=None, device="cuda"
    ):
        features = self.encoder(captions, input_boxes, additional_text, device)

        return features


def test_a_cached_backbone_is_freed_without_a_garbage_collection_pass(
    module: ModuleType,
) -> None:
    backbone = FakeBackbone()
    encoder = backbone.encoder
    module._cache_text_features(backbone)
    with module._text_features_cache_enabled(True):
        backbone.forward_text(["person"], device="cpu")
        backbone.forward_text(["person"], device="cpu")
    backbone_reference = weakref.ref(backbone)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        del backbone
        freed = backbone_reference() is None
    finally:
        if gc_was_enabled:
            gc.enable()

    assert freed
    assert encoder.encoded_captions == [["person"]]


class SlowCudaTextEncoder(FakeTextEncoder):
    def __init__(self, value: float):
        super().__init__(device="cuda")
        self._value = value

    def __call__(self, captions, input_boxes=None, additional_text=None, device="cuda"):
        self.calls.append(list(captions))
        torch.cuda._sleep(int(2e8))
        features = torch.full((64,), self._value, device="cuda")
        return {
            "language_features": features,
            "language_mask": features > 0,
            "language_embeds": features * 2,
        }


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
def test_cached_features_are_complete_before_another_stream_reads_them(
    module: ModuleType,
) -> None:
    cache = module._CachedTextFeatures(SlowCudaTextEncoder(value=7.0))
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (producer, consumer):
        with torch.cuda.stream(stream):
            # first cudaMalloc or kernel load synchronizes the device, hiding the race
            warm = torch.full((64,), 1.0, device="cuda")
            (warm > 0, warm * 2, warm.clone())
            torch.cuda._sleep(10)
    torch.cuda.synchronize()

    with module._text_features_cache_enabled(True), torch.inference_mode():
        with torch.cuda.stream(producer):
            cache(["person"], device="cuda")
        with torch.cuda.stream(consumer):
            read = cache(["person"], device="cuda")["language_features"].clone()
    torch.cuda.synchronize()

    assert torch.equal(read, torch.full((64,), 7.0, device="cuda"))


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
def test_evicted_features_stay_allocated_until_another_stream_has_read_them(
    module: ModuleType,
) -> None:
    cache = module._CachedTextFeatures(SlowCudaTextEncoder(value=7.0), max_entries=1)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()

    with module._text_features_cache_enabled(True), torch.inference_mode():
        with torch.cuda.stream(producer):
            cache(["person"], device="cuda")
            torch.cuda.synchronize()
        with torch.cuda.stream(consumer):
            features = cache(["person"], device="cuda")["language_features"]
            torch.cuda._sleep(int(1e9))
            read = features.clone()
        del features
        with torch.cuda.stream(producer):
            cache(["car"], device="cuda")
            overwrite = [torch.full((64,), -1.0, device="cuda") for _ in range(8)]
    torch.cuda.synchronize()

    assert len(overwrite) == 8
    assert torch.equal(read, torch.full((64,), 7.0, device="cuda"))
