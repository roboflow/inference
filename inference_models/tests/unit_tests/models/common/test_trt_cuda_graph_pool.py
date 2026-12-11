"""Cover how chunks are dealt to pooled CUDA graphs, without a GPU.

CUDA graph capture and replay are replaced by recorders, so these tests pin
which graph each chunk is sent to and when the graph streams are awaited.
Stream ordering on a real device is covered by test_trt_graph_readiness.py.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from inference_models.errors import InvalidParameterError

DEVICE = torch.device("cpu")
OUTPUTS = ["dets", "labels"]


class _Stream:
    def __init__(self, events, name):
        self._events = events
        self._name = name

    def synchronize(self):
        self._events.append(("synchronize", self._name))


class _GraphRecorder:
    """Stand in for CUDA graph capture and replay, recording every call."""

    def __init__(self, runtime):
        self._runtime = runtime
        self.events = []
        self.states = []

    def capture(self, pre_processed_images, **kwargs):
        name = f"graph-{len(self.states)}"
        state = self._runtime.TRTCudaGraphState(
            cuda_graph=name,
            cuda_stream=_Stream(self.events, name),
            input_buffer=None,
            output_buffers=[],
            execution_context=None,
        )
        self.states.append(state)
        self.events.append(("capture", name, _values(pre_processed_images)))
        results = _engine_outputs(pre_processed_images)

        return results, state

    def replay(self, pre_processed_images, *, trt_cuda_graph_state, **kwargs):
        name = trt_cuda_graph_state.cuda_graph
        self.events.append(("replay", name, _values(pre_processed_images)))
        results = _engine_outputs(pre_processed_images)

        return results


def _values(pre_processed_images):
    values = [int(value) for value in pre_processed_images.flatten().tolist()]

    return values


def _engine_outputs(pre_processed_images):
    outputs = [pre_processed_images * 2, pre_processed_images * 3]

    return outputs


@pytest.fixture
def trt_runtime(monkeypatch):
    class _Logger:
        class Severity:
            pass

    fake_trt = ModuleType("tensorrt")
    fake_trt.ILogger = _Logger
    fake_trt.ICudaEngine = object
    fake_trt.IExecutionContext = object
    fake_pycuda = ModuleType("pycuda")
    fake_pycuda.__path__ = []
    fake_pycuda.driver = ModuleType("pycuda.driver")
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setitem(sys.modules, "pycuda", fake_pycuda)
    monkeypatch.setitem(sys.modules, "pycuda.driver", fake_pycuda.driver)

    import inference_models.models.common

    source = Path(inference_models.models.common.__file__).parent / "trt.py"
    module_name = "_trt_cuda_graph_pool_test_runtime"
    spec = importlib.util.spec_from_file_location(module_name, source)
    runtime = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, runtime)
    spec.loader.exec_module(runtime)

    return runtime


@pytest.fixture
def graph_recorder(trt_runtime, monkeypatch):
    recorder = _GraphRecorder(trt_runtime)
    monkeypatch.setattr(trt_runtime, "_capture_cuda_graph", recorder.capture)
    monkeypatch.setattr(trt_runtime, "_replay_cuda_graph", recorder.replay)

    return recorder


def _images(count):
    images = torch.arange(1, count + 1, dtype=torch.float32).reshape(count, 1)

    return images


def _infer(
    runtime,
    images,
    *,
    cache,
    min_batch_size=1,
    max_batch_size=1,
    synchronize=True,
):
    results = runtime._infer_from_trt_engine_with_batch_size_boundaries(
        pre_processed_images=images,
        engine=None,
        context=None,
        device=DEVICE,
        input_name="images",
        outputs=OUTPUTS,
        min_batch_size=min_batch_size,
        max_batch_size=max_batch_size,
        trt_cuda_graph_cache=cache,
        synchronize=synchronize,
    )

    return results


def _cache_key(batch_size):
    key = ((batch_size, 1), torch.float32, DEVICE)

    return key


def _assert_engine_outputs(results, images):
    dets, labels = results
    torch.testing.assert_close(dets, images * 2)
    torch.testing.assert_close(labels, images * 3)


def test_chunks_are_dealt_to_the_graphs_of_a_shape_in_turn(trt_runtime, graph_recorder):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=2)
    images = _images(5)

    results = _infer(trt_runtime, images, cache=cache)

    _assert_engine_outputs(results, images)
    assert graph_recorder.events == [
        ("capture", "graph-0", [1]),
        ("capture", "graph-1", [2]),
        ("replay", "graph-0", [3]),
        ("replay", "graph-1", [4]),
        ("replay", "graph-0", [5]),
        ("synchronize", "graph-0"),
        ("synchronize", "graph-1"),
    ]
    assert cache.get_current_size() == 1
    first_graph_state = cache[_cache_key(1)]
    assert first_graph_state is graph_recorder.states[0]
    assert first_graph_state.replicas == [graph_recorder.states[1]]


def test_warm_pool_replays_every_chunk_and_waits_once_per_graph(
    trt_runtime, graph_recorder
):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=2)
    images = _images(5)
    _infer(trt_runtime, images, cache=cache)
    graph_recorder.events.clear()

    results = _infer(trt_runtime, images, cache=cache)

    _assert_engine_outputs(results, images)
    assert graph_recorder.events == [
        ("replay", "graph-0", [1]),
        ("replay", "graph-1", [2]),
        ("replay", "graph-0", [3]),
        ("replay", "graph-1", [4]),
        ("replay", "graph-0", [5]),
        ("synchronize", "graph-0"),
        ("synchronize", "graph-1"),
    ]
    assert len(graph_recorder.states) == 2


def test_pool_holds_no_more_graphs_than_a_call_has_chunks(trt_runtime, graph_recorder):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=8)

    _infer(trt_runtime, _images(3), cache=cache)

    assert len(graph_recorder.states) == 3
    assert len(cache[_cache_key(1)].replicas) == 2


def test_pool_grows_when_a_later_call_has_more_chunks(trt_runtime, graph_recorder):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=4)
    _infer(trt_runtime, _images(2), cache=cache)
    graph_recorder.events.clear()
    images = _images(6)

    results = _infer(trt_runtime, images, cache=cache)

    _assert_engine_outputs(results, images)
    assert graph_recorder.events == [
        ("replay", "graph-0", [1]),
        ("replay", "graph-1", [2]),
        ("synchronize", "graph-0"),
        ("synchronize", "graph-1"),
        ("capture", "graph-2", [3]),
        ("capture", "graph-3", [4]),
        ("replay", "graph-0", [5]),
        ("replay", "graph-1", [6]),
        ("synchronize", "graph-0"),
        ("synchronize", "graph-1"),
    ]


def test_queued_replays_finish_before_a_capture_evicts_their_entry(
    trt_runtime, graph_recorder
):
    cache = trt_runtime.TRTCudaGraphCache(capacity=1, graphs_per_shape=2)
    _infer(trt_runtime, _images(4), cache=cache, min_batch_size=1, max_batch_size=2)
    graph_recorder.events.clear()
    images = _images(5)

    # The trailing chunk has a shape of its own, and storing its graph evicts
    # the only other entry, whose two graphs were replayed just before.
    results = _infer(
        trt_runtime, images, cache=cache, min_batch_size=1, max_batch_size=2
    )

    _assert_engine_outputs(results, images)
    assert graph_recorder.events == [
        ("replay", "graph-0", [1, 2]),
        ("replay", "graph-1", [3, 4]),
        ("synchronize", "graph-0"),
        ("synchronize", "graph-1"),
        ("capture", "graph-2", [5]),
    ]
    assert cache.list_keys() == [_cache_key(1)]
    assert not hasattr(graph_recorder.states[0], "cuda_graph")
    assert not hasattr(graph_recorder.states[1], "cuda_graph")


def test_trailing_chunk_of_another_shape_gets_its_own_entry(
    trt_runtime, graph_recorder
):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=4)
    images = _images(5)

    results = _infer(
        trt_runtime, images, cache=cache, min_batch_size=1, max_batch_size=2
    )

    _assert_engine_outputs(results, images)
    assert graph_recorder.events == [
        ("capture", "graph-0", [1, 2]),
        ("capture", "graph-1", [3, 4]),
        ("capture", "graph-2", [5]),
    ]
    assert cache.get_current_size() == 2
    assert cache[_cache_key(2)].replicas == [graph_recorder.states[1]]
    assert cache[_cache_key(1)].replicas == []


def test_padded_trailing_chunk_shares_the_pool_of_its_shape(
    trt_runtime, graph_recorder
):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=2)
    images = _images(5)

    results = _infer(
        trt_runtime, images, cache=cache, min_batch_size=2, max_batch_size=2
    )

    _assert_engine_outputs(results, images)
    assert graph_recorder.events == [
        ("capture", "graph-0", [1, 2]),
        ("capture", "graph-1", [3, 4]),
        ("replay", "graph-0", [5, 0]),
        ("synchronize", "graph-0"),
    ]
    assert cache.get_current_size() == 1


@pytest.mark.parametrize(
    "graphs_per_shape, synchronize",
    [(1, True), (4, False)],
    ids=["one-graph-per-shape", "asynchronous-call"],
)
def test_chunks_run_one_after_another_without_a_usable_pool(
    trt_runtime, graph_recorder, monkeypatch, graphs_per_shape, synchronize
):
    sequential_calls = []

    def execute_sequentially(pre_processed_images, **kwargs):
        sequential_calls.append((_values(pre_processed_images), kwargs["synchronize"]))
        results = _engine_outputs(pre_processed_images)

        return results

    monkeypatch.setattr(trt_runtime, "_execute_trt_engine", execute_sequentially)
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=graphs_per_shape)
    images = _images(3)

    results = _infer(trt_runtime, images, cache=cache, synchronize=synchronize)

    _assert_engine_outputs(results, images)
    assert sequential_calls == [
        ([1], synchronize),
        ([2], synchronize),
        ([3], synchronize),
    ]
    assert graph_recorder.events == []


def test_evicting_an_entry_releases_every_graph_of_its_pool(
    trt_runtime, graph_recorder
):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=3)
    _infer(trt_runtime, _images(3), cache=cache)
    first_graph_state = cache[_cache_key(1)]

    cache.purge()

    assert cache.get_current_size() == 0
    assert first_graph_state.replicas == []
    for state in graph_recorder.states:
        for released in (
            "cuda_graph",
            "input_buffer",
            "output_buffers",
            "execution_context",
        ):
            assert not hasattr(state, released)


def test_cache_keeps_one_graph_per_shape_by_default(trt_runtime):
    cache = trt_runtime.TRTCudaGraphCache(capacity=4)

    assert cache.graphs_per_shape == 1


@pytest.mark.parametrize("graphs_per_shape", [0, -1])
def test_cache_rejects_less_than_one_graph_per_shape(trt_runtime, graphs_per_shape):
    with pytest.raises(InvalidParameterError):
        trt_runtime.TRTCudaGraphCache(capacity=4, graphs_per_shape=graphs_per_shape)


def test_automatic_cache_reads_graphs_per_shape_from_environment(
    trt_runtime, monkeypatch
):
    monkeypatch.setenv("ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND", "True")
    monkeypatch.setenv("AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND", "6")

    cache = trt_runtime.establish_trt_cuda_graph_cache(default_cuda_graph_cache_size=8)

    assert cache.graphs_per_shape == 6


def test_automatic_cache_keeps_one_graph_per_shape_by_default(trt_runtime, monkeypatch):
    monkeypatch.setenv("ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND", "True")
    monkeypatch.delenv("AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND", raising=False)

    cache = trt_runtime.establish_trt_cuda_graph_cache(default_cuda_graph_cache_size=8)

    assert cache.graphs_per_shape == 1


def test_caller_provided_cache_keeps_its_own_graphs_per_shape(trt_runtime, monkeypatch):
    monkeypatch.setenv("ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND", "True")
    monkeypatch.setenv("AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND", "6")
    own_cache = trt_runtime.TRTCudaGraphCache(capacity=2, graphs_per_shape=3)

    cache = trt_runtime.establish_trt_cuda_graph_cache(
        default_cuda_graph_cache_size=8,
        cuda_graph_cache=own_cache,
    )

    assert cache is own_cache
    assert cache.graphs_per_shape == 3
