"""_tensors_to_numpy must handle frozen dataclasses (SAM predictions)."""

import copy
import dataclasses
import gc
import random
from dataclasses import dataclass

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from inference_model_manager.marshalling import tensors_to_numpy as _tensors_to_numpy


@dataclass(frozen=True)
class _FrozenPrediction:
    masks: torch.Tensor
    scores: torch.Tensor


@dataclass
class _MutablePrediction:
    boxes: torch.Tensor


def test_frozen_dataclass_tensors_converted():
    prediction = _FrozenPrediction(masks=torch.ones(2, 4, 4), scores=torch.zeros(2))
    result = _tensors_to_numpy(prediction)
    assert isinstance(result.masks, np.ndarray)
    assert isinstance(result.scores, np.ndarray)


def test_bfloat16_tensor_upcast_to_float32():
    result = _tensors_to_numpy({"scores": torch.ones(2, dtype=torch.bfloat16)})
    assert isinstance(result["scores"], np.ndarray)
    assert result["scores"].dtype == np.float32


def test_mutable_dataclass_and_containers():
    result = _tensors_to_numpy(
        {"a": [_MutablePrediction(boxes=torch.ones(1, 4))], "b": (torch.zeros(3),)}
    )
    assert isinstance(result["a"][0].boxes, np.ndarray)
    assert isinstance(result["b"][0], np.ndarray)


def _reference_tensors_to_numpy(result):
    Tensor = torch.Tensor
    copies = {}

    def _walk(obj):
        if isinstance(obj, Tensor):
            t = obj.detach()
            if t.dtype == torch.bfloat16:
                t = t.float()
            return t.cpu().numpy()
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            if id(obj) in copies:
                return copies[id(obj)]
            converted = copy.copy(obj)
            copies[id(obj)] = converted
            for f in dataclasses.fields(obj):
                object.__setattr__(converted, f.name, _walk(getattr(obj, f.name)))
            return converted
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_walk(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        return obj

    return _walk(result)


@dataclass
class _Pair:
    first: object
    second: object


@dataclass(frozen=True)
class _FrozenPair:
    first: object
    second: object


_CUDA_AVAILABLE = torch.cuda.is_available()
_requires_cuda = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is required")
_DTYPES = (
    torch.float32,
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
)


def _random_tensor(rng, generator, devices, side_stream):
    dtype = _DTYPES[rng.randrange(len(_DTYPES))]
    shape = [rng.choice([0, 1, 3, 5]) for _ in range(rng.randint(0, 3))]
    if dtype == torch.bool:
        cpu = torch.rand(shape, generator=generator) > 0.5
    elif dtype.is_floating_point:
        cpu = (torch.randn(shape, generator=generator) * 100).to(dtype)
    else:
        cpu = torch.randint(0, 200, shape, generator=generator).to(dtype)
    device = devices[rng.randrange(len(devices))]
    if device.type == "cuda" and side_stream is not None and rng.random() < 0.5:
        with torch.cuda.stream(side_stream):
            tensor = cpu.to(device)
        torch.cuda.current_stream().wait_stream(side_stream)
        tensor.record_stream(torch.cuda.current_stream())
    else:
        tensor = cpu.to(device)
    view = rng.randrange(5)
    if view == 1 and tensor.ndim >= 2:
        tensor = tensor.transpose(0, 1)
    elif view == 2 and tensor.ndim >= 1:
        tensor = tensor[..., ::2]
    elif view == 3 and tensor.ndim >= 2 and tensor.shape[1] > 0:
        tensor = tensor[:, 0]
    elif view == 4 and tensor.ndim >= 1 and tensor.dtype.is_floating_point:
        tensor = tensor.clone().requires_grad_(True) * 1
    return tensor


def _random_structure(seed, devices, side_stream=None):
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    pool = []

    def build(depth):
        kind = rng.randrange(10 if depth < 4 else 3)
        if kind == 0:
            return _random_tensor(rng, generator, devices, side_stream)
        if kind == 1:
            return rng.choice([None, 7, "label", 2.5])
        if kind == 2:
            if pool and rng.random() < 0.5:
                return pool[rng.randrange(len(pool))]
            tensor = _random_tensor(rng, generator, devices, side_stream)
            pool.append(tensor)
            return tensor
        if kind == 3:
            return [build(depth + 1) for _ in range(rng.randint(0, 4))]
        if kind == 4:
            return tuple(build(depth + 1) for _ in range(rng.randint(0, 4)))
        if kind == 5:
            return {f"k{i}": build(depth + 1) for i in range(rng.randint(0, 4))}
        if kind in (6, 7):
            cls = _Pair if kind == 6 else _FrozenPair
            instance = cls(first=build(depth + 1), second=build(depth + 1))
            pool.append(instance)
            return instance
        if kind == 8 and pool:
            return pool[rng.randrange(len(pool))]
        return [_random_tensor(rng, generator, devices, side_stream) for _ in range(3)]

    return [build(0) for _ in range(6)]


def _flatten(obj, path, arrays, objects):
    objects.append((path, obj))
    if isinstance(obj, np.ndarray):
        arrays.append(obj)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _flatten(getattr(obj, f.name), path + (f.name,), arrays, objects)
    elif isinstance(obj, (list, tuple)):
        for index, item in enumerate(obj):
            _flatten(item, path + (index,), arrays, objects)
    elif isinstance(obj, dict):
        for key, item in obj.items():
            _flatten(item, path + (key,), arrays, objects)


def _dataclass_ids(obj):
    objects = []
    _flatten(obj, (), [], objects)
    return [id(o) for _, o in objects if dataclasses.is_dataclass(o)]


def _assert_equivalent(actual, expected, actual_input_ids, expected_input_ids):
    actual_arrays, actual_objects = [], []
    expected_arrays, expected_objects = [], []
    _flatten(actual, (), actual_arrays, actual_objects)
    _flatten(expected, (), expected_arrays, expected_objects)
    assert [p for p, _ in actual_objects] == [p for p, _ in expected_objects]
    for (path, a), (_, e) in zip(actual_objects, expected_objects):
        assert type(a) is type(e), path
        if isinstance(e, np.ndarray):
            assert a.dtype == e.dtype, path
            assert a.shape == e.shape, path
            assert a.strides == e.strides, path
            assert a.tobytes() == e.tobytes(), path
        elif isinstance(e, dict):
            assert list(a) == list(e), path
        elif not isinstance(e, (list, tuple)) and not dataclasses.is_dataclass(e):
            assert a == e, path
    actual_ids = _dataclass_ids(actual)
    expected_ids = _dataclass_ids(expected)
    assert not set(actual_ids) & set(actual_input_ids)
    assert not set(expected_ids) & set(expected_input_ids)
    assert [actual_ids.index(i) for i in actual_ids] == [
        expected_ids.index(i) for i in expected_ids
    ]
    n = len(expected_arrays)
    for i in range(n):
        for j in range(i + 1, n):
            assert np.shares_memory(
                actual_arrays[i], actual_arrays[j]
            ) == np.shares_memory(expected_arrays[i], expected_arrays[j]), (i, j)


def _tensor_count(obj):
    objects = []
    _flatten(obj, (), [], objects)
    return sum(isinstance(o, torch.Tensor) for _, o in objects)


def _check_seed(seed, devices, side_stream=None):
    actual_input = _random_structure(seed, devices, side_stream)
    expected_input = _random_structure(seed, devices, side_stream)
    actual_input_ids = _dataclass_ids(actual_input)
    expected_input_ids = _dataclass_ids(expected_input)
    tensors_before = _tensor_count(actual_input)

    actual = _tensors_to_numpy(actual_input)
    expected = _reference_tensors_to_numpy(expected_input)

    _assert_equivalent(actual, expected, actual_input_ids, expected_input_ids)
    assert _dataclass_ids(actual_input) == actual_input_ids
    assert _tensor_count(actual_input) == tensors_before


@pytest.mark.parametrize("seed", range(40))
def test_cpu_structures_match_reference(seed):
    _check_seed(seed, [torch.device("cpu")])


@pytest.mark.cuda
@_requires_cuda
@pytest.mark.parametrize("seed", range(40))
def test_mixed_device_structures_match_reference(seed):
    side_stream = torch.cuda.Stream()
    _check_seed(seed, [torch.device("cpu"), torch.device("cuda:0")], side_stream)


@pytest.mark.cuda
@_requires_cuda
def test_cuda_detections_list_matches_reference():
    def build():
        generator = torch.Generator().manual_seed(5)
        return [
            _Pair(
                first=torch.randint(0, 768, (n, 4), generator=generator).int().cuda(),
                second=(torch.rand(n, generator=generator).cuda(), None),
            )
            for n in [0, 1, 7, 300, 0, 12] * 6
        ]

    actual_input, expected_input = build(), build()
    actual_ids = _dataclass_ids(actual_input)
    expected_ids = _dataclass_ids(expected_input)

    actual = _tensors_to_numpy(actual_input)
    expected = _reference_tensors_to_numpy(expected_input)

    _assert_equivalent(actual, expected, actual_ids, expected_ids)


@pytest.mark.cuda
@_requires_cuda
def test_cuda_transfer_waits_for_pending_producer_on_current_stream():
    def build(base):
        values = [torch.full((64,), base + i, device="cuda:0") for i in range(8)]
        values.append(torch.full((3, 5), base, dtype=torch.int32, device="cuda:0").t())
        return values

    _tensors_to_numpy(build(-1))
    torch.cuda.synchronize()
    torch.cuda._sleep(int(3e8))

    result = _tensors_to_numpy(build(4096))

    for i in range(8):
        assert (result[i] == 4096.0 + i).all()
    assert (result[8] == 4096).all()


@pytest.mark.cuda
@_requires_cuda
def test_cuda_transfer_waits_on_caller_side_stream():
    def build(box, score):
        return {
            "boxes": torch.full((10, 4), box, dtype=torch.int32, device="cuda:0"),
            "scores": torch.full((10,), score, dtype=torch.bfloat16, device="cuda:0"),
        }

    side_stream = torch.cuda.Stream()
    _tensors_to_numpy(build(-1, -1.0))
    torch.cuda.synchronize()
    with torch.cuda.stream(side_stream):
        torch.cuda._sleep(int(3e8))

        result = _tensors_to_numpy(build(515, 2.5))

    assert (result["boxes"] == 515).all()
    assert result["scores"].dtype == np.float32
    assert (result["scores"] == 2.5).all()


@pytest.mark.cuda
@_requires_cuda
def test_cuda_arrays_stay_valid_after_later_transfers():
    first = _tensors_to_numpy([torch.full((256,), 3.0, device="cuda:0")])
    for _ in range(20):
        _tensors_to_numpy([torch.full((256,), -1.0, device="cuda:0")])
    gc.collect()

    assert (first[0] == 3.0).all()


@pytest.mark.cuda
@_requires_cuda
def test_cuda_tensors_transfer_with_one_host_wait():
    values = [
        _Pair(
            first=torch.ones((5, 4), dtype=torch.int32, device="cuda:0"),
            second=torch.ones(5, device="cuda:0"),
        )
        for _ in range(35)
    ]
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        _tensors_to_numpy(values)

    waits = [
        e.name
        for e in profile.events()
        if e.name in ("cudaStreamSynchronize", "cudaEventSynchronize")
    ]
    assert len(waits) == 1, waits[:3]


@pytest.mark.cuda
@_requires_cuda
def test_large_cuda_tensors_use_pageable_copies_between_pinned_ones():
    _tensors_to_numpy(
        [torch.zeros(16, device="cuda:0"), torch.zeros(12, device="cuda:0")]
    )
    torch.cuda.synchronize()
    torch.cuda._sleep(int(2e8))
    small_before = torch.full((16,), 11.0, device="cuda:0")
    large = torch.full((1 << 19,), 13.0, device="cuda:0").reshape(512, 1024)
    small_after = torch.full((4, 3), 17, dtype=torch.int32, device="cuda:0").t()

    result = _tensors_to_numpy([small_before, large.t(), small_after])

    assert result[0].base.is_pinned()
    assert not result[1].base.is_pinned()
    assert result[2].base.is_pinned()
    assert (result[0] == 11.0).all()
    assert result[1].shape == (1024, 512)
    assert (result[1] == 13.0).all()
    assert result[2].shape == (3, 4)
    assert (result[2] == 17).all()


@pytest.mark.cuda
@_requires_cuda
def test_dropped_sources_stay_alive_until_pending_copies_finish():
    producer = torch.cuda.Stream()
    numel = 1 << 16
    reused = []

    class _ProducerAllocatesOnWalk(dict):
        def items(self):
            with torch.cuda.stream(producer):
                overwrite = torch.empty(numel, device="cuda:0")
                reused.append(overwrite.data_ptr() == source_ptr)
                overwrite.fill_(-1.0)
            producer.synchronize()
            return {}.items()

    def build():
        with torch.cuda.stream(producer):
            source = torch.full((numel,), 21.0, device="cuda:0")
        producer.synchronize()
        return _Pair(first=source, second=None), source.data_ptr()

    _tensors_to_numpy(_Pair(first=torch.zeros(numel, device="cuda:0"), second=None))
    prediction, source_ptr = build()
    torch.cuda.synchronize()
    torch.cuda._sleep(int(3e8))

    result = _tensors_to_numpy([prediction, _ProducerAllocatesOnWalk()])

    assert (result[0].first == 21.0).all()
    assert reused == [False]
