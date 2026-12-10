import functools
import inspect
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from inference_models.configuration import (
    AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND_ENV_NAME,
    DEFAULT_AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND,
    DEFAULT_ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND,
    ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND_ENV_NAME,
)
from inference_models.errors import (
    CorruptedModelPackageError,
    InvalidParameterError,
    MissingDependencyError,
    ModelRuntimeError,
)
from inference_models.logger import LOGGER
from inference_models.models.common.roboflow.model_packages import TRTConfig
from inference_models.utils.environment import (
    get_boolean_from_env,
    get_integer_from_env,
)

try:
    try:
        import tensorrt as trt
    except ImportError:
        import tensorrt_lean as trt
except ImportError as import_error:
    raise MissingDependencyError(
        message=f"Running model with TRT backend on GPU requires trt which is not installed in the environment. "
        f"If you see this error running locally, "
        "please follow our installation guide: https://inference-models.roboflow.com/getting-started/installation/"
        " If you see this error using Roboflow infrastructure, make sure the service you use does support the "
        f"model, You can also contact Roboflow to get support. "
        "Additionally - if AutoModel.from_pretrained(...) "
        f"automatically selects model package which does not match your environment - that's a serious problem and "
        f"we will really appreciate letting us know - https://github.com/roboflow/inference/issues",
        help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
    ) from import_error


try:
    import pycuda.driver as cuda
except ImportError as import_error:
    raise MissingDependencyError(
        message="Running model with TRT backend on GPU requires pycuda installation, which is brought with "
        "`trt-*` extras of `inference-models` library. If you see this error running locally, "
        "please follow our installation guide: https://inference-models.roboflow.com/getting-started/installation/"
        " If you see this error using Roboflow infrastructure, make sure the service you use does support the "
        f"model, You can also contact Roboflow to get support.",
        help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
    ) from import_error


_CUDA_GRAPH_CAPTURE_LOCK = threading.Lock()


def _torch_cuda_graph_supports_capture_error_mode() -> bool:
    try:
        return "capture_error_mode" in inspect.signature(torch.cuda.graph).parameters
    except Exception:
        # Introspection can fail on exotic builds; fall back to the legacy
        # global capture mode instead of risking a TypeError at capture time.
        return False


_CUDA_GRAPH_CAPTURE_KWARGS: Dict[str, str] = (
    {"capture_error_mode": "thread_local"}
    if _torch_cuda_graph_supports_capture_error_mode()
    else {}
)


class InferenceTRTLogger(trt.ILogger):
    def __init__(self, with_memory: bool = False):
        super().__init__()
        self._memory: List[Tuple[trt.ILogger.Severity, str]] = []
        self._with_memory = with_memory

    def log(self, severity: trt.ILogger.Severity, msg: str) -> None:
        if self._with_memory:
            self._memory.append((severity, msg))
        severity_str = str(severity)
        if severity_str == str(trt.Logger.VERBOSE):
            log_function = LOGGER.debug
        elif severity_str == str(trt.Logger.INFO):
            log_function = LOGGER.info
        elif severity_str == str(trt.Logger.WARNING):
            log_function = LOGGER.warning
        else:
            log_function = LOGGER.error
        log_function(msg)

    def get_memory(self) -> List[Tuple[trt.ILogger.Severity, str]]:
        return self._memory


@functools.lru_cache(maxsize=None)
def _trt_runtime_logger():
    # A Python ILogger here can deadlock against the GIL.
    logger = trt.Logger(trt.Logger.WARNING)

    return logger


@dataclass
class TRTCudaGraphState:
    cuda_graph: torch.cuda.CUDAGraph
    cuda_stream: torch.cuda.Stream
    input_buffer: torch.Tensor
    output_buffers: List[torch.Tensor]
    execution_context: trt.IExecutionContext
    consumer_done_event: Optional[torch.cuda.Event] = None
    # Further graphs captured for the same input shape. Only the state stored
    # in the cache holds them, so they are evicted together with it.
    replicas: List["TRTCudaGraphState"] = field(default_factory=list)


class TRTCudaGraphCache:
    """LRU cache for captured CUDA graphs used in TensorRT inference.

    Stores captured ``torch.cuda.CUDAGraph`` objects keyed by input
    ``(shape, dtype, device)`` tuples. When the cache exceeds its capacity,
    the least recently used entry is evicted and its GPU resources are released.

    An entry can hold more than one graph for its shape. When an inference call
    has to split its input into several chunks, because it carries more images
    than the engine accepts in one batch, the chunks are queued on those graphs
    and awaited together instead of running one after another on a single graph.

    The cache is thread-safe — all mutating operations acquire an internal
    ``threading.RLock``.

    Args:
        capacity: Maximum number of input shapes to store. Each graph of an
            entry holds a dedicated TensorRT execution context and GPU memory
            buffers, so higher values increase VRAM usage.
        graphs_per_shape: Maximum number of CUDA graphs captured for one input
            shape. Graphs beyond the first are captured only when a call splits
            its input into that many chunks. The default of ``1`` runs the
            chunks one after another on a single graph.

    Raises:
        InvalidParameterError: If ``graphs_per_shape`` is lower than 1.

    Examples:
        Create a cache and pass it to a model:

        >>> from inference_models.developer_tools import TRTCudaGraphCache
        >>> from inference_models import AutoModel
        >>> import torch
        >>>
        >>> cache = TRTCudaGraphCache(capacity=16)
        >>> model = AutoModel.from_pretrained(
        ...     model_id_or_path="rfdetr-nano",
        ...     device=torch.device("cuda:0"),
        ...     backend="trt",
        ...     trt_cuda_graph_cache=cache,
        ... )

        Keep up to 8 graphs per shape, for calls that carry several images
        to an engine built for a batch of one:

        >>> cache = TRTCudaGraphCache(capacity=16, graphs_per_shape=8)

    See Also:
        - ``establish_trt_cuda_graph_cache()``: Factory that creates a cache
          based on environment configuration
        - ``infer_from_trt_engine()``: Uses the cache during TRT inference
    """

    def __init__(self, capacity: int, *, graphs_per_shape: int = 1):
        if graphs_per_shape < 1:
            raise InvalidParameterError(
                message="TRTCudaGraphCache requires `graphs_per_shape` to be at least 1 "
                f"- received value `{graphs_per_shape}`.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#invalidparametererror",
            )

        self._cache: OrderedDict[
            Tuple[Tuple[int, ...], torch.dtype, torch.device], TRTCudaGraphState
        ] = OrderedDict()
        self._capacity = capacity
        self._graphs_per_shape = graphs_per_shape
        self._state_lock = threading.RLock()

    @property
    def graphs_per_shape(self) -> int:
        """Return the maximum number of CUDA graphs kept for one input shape.

        Returns:
            Number of graphs a single cache entry may hold.
        """
        return self._graphs_per_shape

    def get_current_size(self) -> int:
        """Return the number of entries currently stored in the cache.

        An entry stands for one input shape, whatever the number of graphs
        captured for it.

        Returns:
            Number of cached entries.

        Examples:
            >>> cache = TRTCudaGraphCache(capacity=16)
            >>> cache.get_current_size()
            0
        """
        with self._state_lock:
            return len(self._cache)

    def list_keys(self) -> List[Tuple[Tuple[int, ...], torch.dtype, torch.device]]:
        """Return a list of all keys currently in the cache.

        Each key is a ``(shape, dtype, device)`` tuple representing a cached
        CUDA graph. Keys are returned in insertion order (oldest first), which
        reflects eviction priority.

        Returns:
            List of ``(shape, dtype, device)`` tuples for all cached entries.

        Examples:
            >>> cache = TRTCudaGraphCache(capacity=16)
            >>> # ... after some forward passes ...
            >>> for shape, dtype, device in cache.list_keys():
            ...     print(f"Cached: shape={shape}, dtype={dtype}")
        """
        with self._state_lock:
            return list(self._cache.keys())

    def safe_remove(
        self, key: Tuple[Tuple[int, ...], torch.dtype, torch.device]
    ) -> None:
        """Remove a single entry from the cache by its key.

        If the key exists, the associated CUDA graph, execution context, and
        GPU buffers are released and ``torch.cuda.empty_cache()`` is called.
        If the key does not exist, this method is a no-op.

        Args:
            key: A ``(shape, dtype, device)`` tuple identifying the entry
                to remove.

        Examples:
            Remove a cached graph for a specific input shape:

            >>> import torch
            >>> key = ((1, 3, 384, 384), torch.float16, torch.device("cuda:0"))
            >>> cache.safe_remove(key)

            Safe to call with a non-existent key:

            >>> cache.safe_remove(((99, 99), torch.float32, torch.device("cuda:0")))
            >>> # no error raised

        See Also:
            - ``purge()``: Remove multiple entries at once with batched
              GPU memory cleanup
        """
        with self._state_lock:
            if key not in self._cache:
                return None
            evicted = self._cache.pop(key)
            self._evict(evicted=evicted)
            return None

    def purge(self, n_oldest: Optional[int] = None) -> None:
        """Remove entries from the cache, starting with the least recently used.

        When called without arguments, clears the entire cache. When
        ``n_oldest`` is specified, only that many entries are evicted
        (or all entries if the cache contains fewer).

        GPU memory cleanup (``torch.cuda.empty_cache()``) is called once
        after all evictions, making this more efficient than calling
        ``safe_remove()`` in a loop.

        Args:
            n_oldest: Number of least recently used entries to evict.
                When ``None`` (default), all entries are removed.

        Examples:
            Evict the 4 oldest entries:

            >>> cache.purge(n_oldest=4)

            Clear the entire cache:

            >>> cache.purge()
            >>> cache.get_current_size()
            0

        Note:
            - Eviction order follows LRU policy — entries that haven't been
              accessed recently are removed first
            - Each evicted entry's CUDA graph, execution context, and GPU
              buffers are released

        See Also:
            - ``safe_remove()``: Remove a single entry by key
        """
        with self._state_lock:
            if n_oldest is None:
                n_oldest = len(self._cache)
            to_evict = min(len(self._cache), n_oldest)
            for _ in range(to_evict):
                _, evicted = self._cache.popitem(last=False)
                self._evict(evicted=evicted, empty_cuda_cache=False)
            torch.cuda.empty_cache()

    def __contains__(
        self, key: Tuple[Tuple[int, ...], torch.dtype, torch.device]
    ) -> bool:
        with self._state_lock:
            return key in self._cache

    def __getitem__(
        self, key: Tuple[Tuple[int, ...], torch.dtype, torch.device]
    ) -> TRTCudaGraphState:
        with self._state_lock:
            value = self._cache[key]
            self._cache.move_to_end(key)
            return value

    def __setitem__(
        self,
        key: Tuple[Tuple[int, ...], torch.dtype, torch.device],
        value: TRTCudaGraphState,
    ):
        with self._state_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            if len(self._cache) > self._capacity:
                _, evicted = self._cache.popitem(last=False)
                self._evict(evicted=evicted)

    def _evict(self, evicted: TRTCudaGraphState, empty_cuda_cache: bool = True) -> None:
        for state in (evicted, *evicted.replicas):
            del state.cuda_graph
            del state.input_buffer
            del state.output_buffers
            del state.execution_context
        evicted.replicas.clear()
        if empty_cuda_cache:
            torch.cuda.empty_cache()


def establish_trt_cuda_graph_cache(
    default_cuda_graph_cache_size: int,
    cuda_graph_cache: Optional[TRTCudaGraphCache] = None,
) -> Optional[TRTCudaGraphCache]:
    """Establish a CUDA graph cache for TensorRT inference acceleration.

    Resolves which CUDA graph cache to use for a TRT model. If the caller
    provides a cache instance, it is returned as-is. Otherwise, the function
    checks the ``ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND`` environment variable
    to decide whether to create a new cache automatically. When the environment
    variable is disabled (the default), no cache is created and CUDA graphs
    are not used.

    A cache created here keeps as many graphs per input shape as the
    ``AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND`` environment variable says
    (``1`` by default).

    This function is typically called inside ``from_pretrained()`` of TRT model
    classes. End users who want explicit control should create a
    ``TRTCudaGraphCache`` themselves and pass it to ``AutoModel.from_pretrained``.

    Args:
        default_cuda_graph_cache_size: Maximum number of input shapes to cache
            when a new cache is created automatically. Each graph of an entry
            holds a dedicated TensorRT execution context and GPU memory buffers,
            so higher values increase VRAM usage.

        cuda_graph_cache: Optional pre-existing cache instance. When provided,
            it is returned directly and the environment variable is ignored.
            This allows callers to share a single cache across multiple models
            or to configure capacity explicitly.

    Returns:
        A ``TRTCudaGraphCache`` instance if CUDA graphs should be used, or
        ``None`` if they are disabled. When ``None`` is returned, the model
        falls back to standard TensorRT execution without graph capture.

    Examples:
        Automatic cache creation via environment variable:

        >>> import os
        >>> os.environ["ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND"] = "True"
        >>>
        >>> from inference_models.developer_tools import (
        ...     establish_trt_cuda_graph_cache,
        ... )
        >>>
        >>> cache = establish_trt_cuda_graph_cache(default_cuda_graph_cache_size=8)
        >>> print(type(cache))  # <class 'TRTCudaGraphCache'>

        Caller-provided cache takes priority:

        >>> from inference_models.models.common.trt import (
        ...     TRTCudaGraphCache,
        ...     establish_trt_cuda_graph_cache,
        ... )
        >>>
        >>> my_cache = TRTCudaGraphCache(capacity=32)
        >>> result = establish_trt_cuda_graph_cache(
        ...     default_cuda_graph_cache_size=8,
        ...     cuda_graph_cache=my_cache,
        ... )
        >>> assert result is my_cache  # returned as-is

        Typical usage inside a model's from_pretrained:

        >>> cache = establish_trt_cuda_graph_cache(
        ...     default_cuda_graph_cache_size=8,
        ...     cuda_graph_cache=None,  # let env var decide
        ... )
        >>> # cache is None when env var is disabled (default)

    Note:
        - The environment variable ``ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND``
          defaults to ``False``
        - The environment variable ``AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND``
          defaults to ``1``
        - When a caller-provided cache is given, the environment variables
          are not checked
        - CUDA graphs require TensorRT and a CUDA-capable GPU
        - Each cached graph consumes VRAM proportional to the model's
          execution context size

    See Also:
        - ``TRTCudaGraphCache``: The LRU cache class for CUDA graph state
        - ``infer_from_trt_engine()``: Uses the cache during TRT inference
    """
    if cuda_graph_cache is not None:
        return cuda_graph_cache
    auto_cuda_graphs_enabled = get_boolean_from_env(
        variable_name=ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND_ENV_NAME,
        default=DEFAULT_ENABLE_AUTO_CUDA_GRAPHS_FOR_TRT_BACKEND,
    )
    if not auto_cuda_graphs_enabled:
        return None

    graphs_per_shape = get_integer_from_env(
        variable_name=AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND_ENV_NAME,
        default=DEFAULT_AUTO_CUDA_GRAPHS_PER_SHAPE_FOR_TRT_BACKEND,
    )
    trt_cuda_graph_cache = TRTCudaGraphCache(
        capacity=default_cuda_graph_cache_size,
        graphs_per_shape=graphs_per_shape,
    )

    return trt_cuda_graph_cache


def get_trt_engine_inputs_and_outputs(
    engine: trt.ICudaEngine,
) -> Tuple[List[str], List[str]]:
    """Extract input and output tensor names from a TensorRT engine.

    Inspects a TensorRT engine to determine which tensors are inputs and which
    are outputs. This is useful for setting up inference execution contexts and
    understanding the engine's interface.

    Args:
        engine: TensorRT CUDA engine (ICudaEngine) to inspect.

    Returns:
        Tuple of (input_names, output_names) where:
            - input_names: List of input tensor names
            - output_names: List of output tensor names

    Examples:
        Inspect TensorRT engine:

        >>> from inference_models.developer_tools import (
        ...     load_trt_model,
        ...     get_trt_engine_inputs_and_outputs
        ... )
        >>>
        >>> engine = load_trt_model("model.plan")
        >>> inputs, outputs = get_trt_engine_inputs_and_outputs(engine)
        >>>
        >>> print(f"Inputs: {inputs}")   # ['images']
        >>> print(f"Outputs: {outputs}") # ['output0', 'output1']

        Use for setting up inference:

        >>> inputs, outputs = get_trt_engine_inputs_and_outputs(engine)
        >>> context = engine.create_execution_context()
        >>>
        >>> # Set input tensor
        >>> input_name = inputs[0]
        >>> context.set_input_shape(input_name, (1, 3, 640, 640))

    Note:
        - Requires TensorRT to be installed
        - Works with TensorRT 10.x engines
        - Tensor names are defined during engine building/export

    See Also:
        - `load_trt_model()`: Load TensorRT engine from file
        - `infer_from_trt_engine()`: Run inference with TensorRT engine
    """
    num_inputs = engine.num_io_tensors
    inputs = []
    outputs = []
    for i in range(num_inputs):
        name = engine.get_tensor_name(i)
        io_mode = engine.get_tensor_mode(name)
        if io_mode == trt.TensorIOMode.INPUT:
            inputs.append(name)
        elif io_mode == trt.TensorIOMode.OUTPUT:
            outputs.append(name)
    return inputs, outputs


def infer_from_trt_engine(
    pre_processed_images: torch.Tensor,
    trt_config: TRTConfig,
    engine: trt.ICudaEngine,
    context: trt.IExecutionContext,
    device: torch.device,
    input_name: str,
    outputs: List[str],
    stream: Optional[torch.cuda.Stream] = None,
    trt_cuda_graph_cache: Optional[TRTCudaGraphCache] = None,
    synchronize: bool = True,
) -> List[torch.Tensor]:
    """Run inference using a TensorRT engine, optionally with CUDA graph acceleration.

    Executes inference on preprocessed images using a TensorRT engine. Handles both
    static and dynamic batch sizes, automatically splitting large batches if needed.

    When ``trt_cuda_graph_cache`` is provided, CUDA graphs are captured and replayed
    for improved performance on repeated inference with the same input shape. Each
    graph is keyed by (shape, dtype, device) and stored in the cache. The cache
    itself must be created by the caller (typically in the model class).

    A batch larger than the engine accepts is split into chunks. With a cache
    that keeps more than one graph per shape (``graphs_per_shape``), the chunks
    are queued on those graphs, each with its own execution context and CUDA
    stream, and awaited together; otherwise they run one after another.

    When ``trt_cuda_graph_cache`` is ``None``, inference runs through the standard
    TRT execution path using the provided ``context``.

    Args:
        pre_processed_images: Preprocessed input tensor on CUDA device.
            Shape: (batch_size, channels, height, width).

        trt_config: TensorRT configuration object containing batch size settings
            and other engine-specific parameters.

        engine: TensorRT CUDA engine (ICudaEngine) to use for inference.

        device: PyTorch CUDA device to use for inference.

        input_name: Name of the input tensor in the TensorRT engine.

        outputs: List of output tensor names to retrieve from the engine.

        context: TensorRT execution context (IExecutionContext) for running inference.
            Required when ``trt_cuda_graph_cache`` is ``None``. Ignored when using
            CUDA graphs (each cached graph owns its own execution context).

        trt_cuda_graph_cache: Optional CUDA graph cache. When provided, CUDA graphs
            are used for inference. When ``None``, standard TRT execution is used.

        stream: CUDA stream to use for inference. Defaults to the current stream
            for the given device.

    Returns:
        List of output tensors from the TensorRT engine, in the order specified
        by the outputs parameter.

    Examples:
        Run TensorRT inference (standard path):

        >>> from inference_models.developer_tools import (
        ...     load_trt_model,
        ...     get_trt_engine_inputs_and_outputs,
        ...     infer_from_trt_engine
        ... )
        >>> from inference_models.models.common.roboflow.model_packages import (
        ...     parse_trt_config
        ... )
        >>> import torch
        >>>
        >>> # Load engine and config
        >>> engine = load_trt_model("model.plan")
        >>> trt_config = parse_trt_config("trt_config.json")
        >>> context = engine.create_execution_context()
        >>>
        >>> # Get input/output names
        >>> inputs, outputs = get_trt_engine_inputs_and_outputs(engine)
        >>>
        >>> # Prepare input
        >>> images = torch.randn(1, 3, 640, 640, device="cuda:0")
        >>>
        >>> # Run inference
        >>> results = infer_from_trt_engine(
        ...     pre_processed_images=images,
        ...     trt_config=trt_config,
        ...     engine=engine,
        ...     context=context,
        ...     device=torch.device("cuda:0"),
        ...     input_name=inputs[0],
        ...     outputs=outputs,
        ... )

        Handle large batches:

        >>> # Large batch will be automatically split
        >>> large_batch = torch.randn(100, 3, 640, 640, device="cuda:0")
        >>>
        >>> results = infer_from_trt_engine(
        ...     pre_processed_images=large_batch,
        ...     trt_config=trt_config,
        ...     engine=engine,
        ...     context=context,
        ...     device=torch.device("cuda:0"),
        ...     input_name=inputs[0],
        ...     outputs=outputs,
        ... )
        >>> # Results are automatically concatenated

        Run with CUDA graph acceleration:

        >>> from inference_models.models.common.trt import TRTCudaGraphCache
        >>> cache = TRTCudaGraphCache(capacity=16)
        >>>
        >>> results = infer_from_trt_engine(
        ...     pre_processed_images=images,
        ...     trt_config=trt_config,
        ...     engine=engine,
        ...     device=torch.device("cuda:0"),
        ...     input_name=inputs[0],
        ...     outputs=outputs,
        ...     trt_cuda_graph_cache=cache,
        ... )

    Note:
        - Requires TensorRT and PyCUDA to be installed
        - Input must be on CUDA device
        - Automatically handles batch size constraints from trt_config
        - Uses asynchronous execution with CUDA streams

    Raises:
        ModelRuntimeError: If inference execution fails.

    See Also:
        - `load_trt_model()`: Load TensorRT engine from file
        - `get_trt_engine_inputs_and_outputs()`: Get engine tensor names
    """
    if stream is None:
        stream = torch.cuda.current_stream(device)
    with torch.cuda.stream(stream):
        pre_processed_images.record_stream(stream)
        results = _infer_from_trt_engine(
            pre_processed_images=pre_processed_images,
            trt_config=trt_config,
            engine=engine,
            context=context,
            device=device,
            input_name=input_name,
            outputs=outputs,
            trt_cuda_graph_cache=trt_cuda_graph_cache,
            synchronize=synchronize,
        )
    if synchronize:
        stream.synchronize()
    return results


def _infer_from_trt_engine(
    pre_processed_images: torch.Tensor,
    trt_config: TRTConfig,
    engine: trt.ICudaEngine,
    context: trt.IExecutionContext,
    device: torch.device,
    input_name: str,
    outputs: List[str],
    trt_cuda_graph_cache: Optional[TRTCudaGraphCache] = None,
    synchronize: bool = True,
) -> List[torch.Tensor]:
    if trt_config.static_batch_size is not None:
        min_batch_size = trt_config.static_batch_size
        max_batch_size = trt_config.static_batch_size
    else:
        min_batch_size = trt_config.dynamic_batch_size_min
        max_batch_size = trt_config.dynamic_batch_size_max
    return _infer_from_trt_engine_with_batch_size_boundaries(
        pre_processed_images=pre_processed_images,
        engine=engine,
        context=context,
        device=device,
        input_name=input_name,
        outputs=outputs,
        min_batch_size=min_batch_size,
        max_batch_size=max_batch_size,
        trt_cuda_graph_cache=trt_cuda_graph_cache,
        synchronize=synchronize,
    )


def _infer_from_trt_engine_with_batch_size_boundaries(
    pre_processed_images: torch.Tensor,
    engine: trt.ICudaEngine,
    context: trt.IExecutionContext,
    device: torch.device,
    input_name: str,
    outputs: List[str],
    min_batch_size: int,
    max_batch_size: int,
    trt_cuda_graph_cache: Optional[TRTCudaGraphCache] = None,
    synchronize: bool = True,
) -> List[torch.Tensor]:
    if pre_processed_images.shape[0] <= max_batch_size:
        reminder = min_batch_size - pre_processed_images.shape[0]
        if reminder > 0:
            pre_processed_images = torch.cat(
                (
                    pre_processed_images,
                    torch.zeros(
                        (reminder,) + pre_processed_images.shape[1:],
                        dtype=pre_processed_images.dtype,
                        device=pre_processed_images.device,
                    ),
                ),
                dim=0,
            )
        results = _execute_trt_engine(
            pre_processed_images=pre_processed_images,
            engine=engine,
            context=context,
            device=device,
            input_name=input_name,
            outputs=outputs,
            trt_cuda_graph_cache=trt_cuda_graph_cache,
            synchronize=synchronize,
        )
        if reminder > 0:
            results = [r[:-reminder] for r in results]
        return results
    all_results = []
    for _ in outputs:
        all_results.append([])
    # A caller that does not synchronize receives the graph's own output buffers
    # and events. Pooled chunks need clones, so that path keeps a single graph.
    graph_pool_round = None
    if (
        trt_cuda_graph_cache is not None
        and trt_cuda_graph_cache.graphs_per_shape > 1
        and synchronize
    ):
        graph_pool_round = _TRTCudaGraphPoolRound(
            trt_cuda_graph_cache,
            engine=engine,
            device=device,
            input_name=input_name,
            outputs=outputs,
        )
    for i in range(0, pre_processed_images.shape[0], max_batch_size):
        batch = pre_processed_images[i : i + max_batch_size].contiguous()
        reminder = min_batch_size - batch.shape[0]
        if reminder > 0:
            batch = torch.cat(
                (
                    batch,
                    torch.zeros(
                        (reminder,) + batch.shape[1:],
                        dtype=pre_processed_images.dtype,
                        device=pre_processed_images.device,
                    ),
                ),
                dim=0,
            )
        if graph_pool_round is not None:
            results = graph_pool_round.execute(batch)
        else:
            results = _execute_trt_engine(
                pre_processed_images=batch,
                engine=engine,
                context=context,
                device=device,
                input_name=input_name,
                outputs=outputs,
                trt_cuda_graph_cache=trt_cuda_graph_cache,
                synchronize=synchronize,
            )
        if reminder > 0:
            results = [r[:-reminder] for r in results]
        for partial_result, all_result_element in zip(results, all_results):
            all_result_element.append(partial_result)
    if graph_pool_round is not None:
        graph_pool_round.synchronize()
    return [torch.cat(e, dim=0).contiguous() for e in all_results]


class _TRTCudaGraphPoolRound:
    """Queue the chunks of one inference call on the pooled CUDA graphs.

    Chunks of one shape go to the graphs of that shape in turn, and a graph
    that is missing is captured from the chunk that first needs it. Replays
    do not wait for each other, so ``synchronize()`` must run before the
    results are read.
    """

    def __init__(
        self,
        trt_cuda_graph_cache: TRTCudaGraphCache,
        *,
        engine: trt.ICudaEngine,
        device: torch.device,
        input_name: str,
        outputs: List[str],
    ) -> None:
        self._trt_cuda_graph_cache = trt_cuda_graph_cache
        self._engine = engine
        self._device = device
        self._input_name = input_name
        self._outputs = outputs
        self._chunks_seen: Dict[
            Tuple[Tuple[int, ...], torch.dtype, torch.device], int
        ] = {}
        self._pending_states: Dict[int, TRTCudaGraphState] = {}

    def execute(self, pre_processed_images: torch.Tensor) -> List[torch.Tensor]:
        cache_key = (
            tuple(pre_processed_images.shape),
            pre_processed_images.dtype,
            self._device,
        )
        chunk_index = self._chunks_seen.get(cache_key, 0)
        self._chunks_seen[cache_key] = chunk_index + 1
        graph_index = chunk_index % self._trt_cuda_graph_cache.graphs_per_shape

        if cache_key not in self._trt_cuda_graph_cache:
            results, trt_cuda_graph_state = self._capture(pre_processed_images)
            self._trt_cuda_graph_cache[cache_key] = trt_cuda_graph_state
            return results

        first_graph_state = self._trt_cuda_graph_cache[cache_key]
        graph_states = [first_graph_state, *first_graph_state.replicas]
        if graph_index >= len(graph_states):
            results, trt_cuda_graph_state = self._capture(pre_processed_images)
            first_graph_state.replicas.append(trt_cuda_graph_state)
            return results

        trt_cuda_graph_state = graph_states[graph_index]
        results = _replay_cuda_graph(
            pre_processed_images,
            trt_cuda_graph_state=trt_cuda_graph_state,
            device=self._device,
            clone_outputs=True,
        )
        self._pending_states[id(trt_cuda_graph_state)] = trt_cuda_graph_state

        return results

    def synchronize(self) -> None:
        # A capture waits for its own stream, so only replays are still pending.
        for trt_cuda_graph_state in self._pending_states.values():
            trt_cuda_graph_state.cuda_stream.synchronize()
        self._pending_states.clear()

    def _capture(
        self, pre_processed_images: torch.Tensor
    ) -> Tuple[List[torch.Tensor], TRTCudaGraphState]:
        # Storing a new entry can evict another one, whose graphs must not be
        # released while they still run. Captures are rare, so every one of
        # them waits for the replays queued so far.
        self.synchronize()
        LOGGER.debug(
            "Capturing pooled CUDA graph for shape %s",
            tuple(pre_processed_images.shape),
        )
        captured = _capture_cuda_graph(
            pre_processed_images=pre_processed_images,
            engine=self._engine,
            device=self._device,
            input_name=self._input_name,
            outputs=self._outputs,
        )

        return captured


def _execute_trt_engine(
    pre_processed_images: torch.Tensor,
    engine: trt.ICudaEngine,
    context: trt.IExecutionContext,
    device: torch.device,
    input_name: str,
    outputs: List[str],
    trt_cuda_graph_cache: Optional[TRTCudaGraphCache] = None,
    synchronize: bool = True,
) -> List[torch.Tensor]:
    if trt_cuda_graph_cache is not None:
        input_shape = tuple(pre_processed_images.shape)
        input_dtype = pre_processed_images.dtype
        cache_key = (input_shape, input_dtype, device)

        if cache_key not in trt_cuda_graph_cache:
            LOGGER.debug("Capturing CUDA graph for shape %s", input_shape)

            use_external = getattr(
                pre_processed_images, "_trt_reuse_as_input_buffer", False
            )
            results, trt_cuda_graph = _capture_cuda_graph(
                pre_processed_images=pre_processed_images,
                engine=engine,
                device=device,
                input_name=input_name,
                outputs=outputs,
                use_pre_processed_images_as_input_buffer=bool(use_external),
                clone_outputs=synchronize,
            )
            trt_cuda_graph_cache[cache_key] = trt_cuda_graph
            return results

        else:
            trt_cuda_graph_state = trt_cuda_graph_cache[cache_key]
            results = _replay_cuda_graph(
                pre_processed_images,
                trt_cuda_graph_state=trt_cuda_graph_state,
                device=device,
                clone_outputs=synchronize,
            )
            if synchronize:
                trt_cuda_graph_state.cuda_stream.synchronize()
            return results

    else:
        status = context.set_input_shape(input_name, tuple(pre_processed_images.shape))
        if not status:
            raise ModelRuntimeError(
                message="Failed to set TRT model input shape during forward pass from the model.",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
        status = context.set_tensor_address(input_name, pre_processed_images.data_ptr())
        if not status:
            raise ModelRuntimeError(
                message="Failed to set input tensor data pointer during forward pass from the model.",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
        results = []
        for output in outputs:
            output_tensor_shape = context.get_tensor_shape(output)
            output_tensor_type = _trt_dtype_to_torch(engine.get_tensor_dtype(output))
            result = torch.empty(
                tuple(output_tensor_shape),
                dtype=output_tensor_type,
                device=device,
            )
            context.set_tensor_address(output, result.data_ptr())
            results.append(result)
        stream = torch.cuda.current_stream(device)
        status = context.execute_async_v3(stream_handle=stream.cuda_stream)
        if not status:
            raise ModelRuntimeError(
                message="Failed to complete inference from TRT model",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
        return results


def _replay_cuda_graph(
    pre_processed_images: torch.Tensor,
    *,
    trt_cuda_graph_state: TRTCudaGraphState,
    device: torch.device,
    clone_outputs: bool,
) -> List[torch.Tensor]:
    """Queue one replay of a captured graph on its stream, without waiting for it."""
    stream = trt_cuda_graph_state.cuda_stream
    # The caller stream may own readiness waits without a tensor event.
    # Preserve those dependencies before copying or replaying on this stream.
    stream.wait_stream(torch.cuda.current_stream(device))
    pre_processed_images.record_stream(stream)
    consumer_done = trt_cuda_graph_state.consumer_done_event
    if consumer_done is not None:
        stream.wait_event(consumer_done)
    input_ready = getattr(pre_processed_images, "_trt_ready_event", None)
    with torch.cuda.stream(stream):
        if input_ready is not None:
            stream.wait_event(input_ready)
        if (
            trt_cuda_graph_state.input_buffer.data_ptr()
            != pre_processed_images.data_ptr()
        ):
            trt_cuda_graph_state.input_buffer.copy_(pre_processed_images)
            input_consumed_event = torch.cuda.Event()
            input_consumed_event.record(stream)
            pre_processed_images._trt_consumed_event = (  # type: ignore[attr-defined]
                input_consumed_event
            )
        trt_cuda_graph_state.cuda_graph.replay()
        if (
            trt_cuda_graph_state.input_buffer.data_ptr()
            == pre_processed_images.data_ptr()
        ):
            input_consumed_event = torch.cuda.Event()
            input_consumed_event.record(stream)
            pre_processed_images._trt_consumed_event = (  # type: ignore[attr-defined]
                input_consumed_event
            )
        if clone_outputs:
            results = [buf.clone() for buf in trt_cuda_graph_state.output_buffers]
        else:
            results = list(trt_cuda_graph_state.output_buffers)
        produce_event = torch.cuda.Event()
        produce_event.record(stream)
    _attach_trt_graph_metadata(
        results=results,
        trt_cuda_graph_state=trt_cuda_graph_state,
        produce_event=produce_event,
    )

    return results


def _capture_cuda_graph(
    pre_processed_images: torch.Tensor,
    engine: trt.ICudaEngine,
    device: torch.device,
    input_name: str,
    outputs: List[str],
    use_pre_processed_images_as_input_buffer: bool = False,
    clone_outputs: bool = True,
) -> Tuple[List[torch.Tensor], TRTCudaGraphState]:
    # Each CUDA graph needs its own execution context. Sharing a single context
    # across graphs for different input shapes causes TRT to reallocate internal
    # workspace buffers, invalidating GPU addresses baked into earlier graphs.
    graph_context = engine.create_execution_context()

    stream = torch.cuda.Stream(device=device)
    # Capture uses a private stream, so inherit the caller's preprocessing waits
    # before either copying the input or executing with an external input buffer.
    stream.wait_stream(torch.cuda.current_stream(device))
    pre_processed_images.record_stream(stream)
    input_ready = getattr(pre_processed_images, "_trt_ready_event", None)
    if use_pre_processed_images_as_input_buffer:
        input_buffer = pre_processed_images
    else:
        input_buffer = torch.empty_like(pre_processed_images, device=device)
        with torch.cuda.stream(stream):
            if input_ready is not None:
                stream.wait_event(input_ready)
            input_buffer.copy_(pre_processed_images)

    status = graph_context.set_input_shape(
        input_name, tuple(pre_processed_images.shape)
    )
    if not status:
        raise ModelRuntimeError(
            message="Failed to set TRT model input shape during CUDA graph capture.",
            help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
        )
    status = graph_context.set_tensor_address(input_name, input_buffer.data_ptr())
    if not status:
        raise ModelRuntimeError(
            message="Failed to set input tensor data pointer during CUDA graph capture.",
            help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
        )

    output_buffers = []
    for output in outputs:
        output_tensor_shape = graph_context.get_tensor_shape(output)
        output_tensor_type = _trt_dtype_to_torch(engine.get_tensor_dtype(output))
        output_buffer = torch.empty(
            tuple(output_tensor_shape),
            dtype=output_tensor_type,
            device=device,
        )
        graph_context.set_tensor_address(output, output_buffer.data_ptr())
        output_buffers.append(output_buffer)

    if use_pre_processed_images_as_input_buffer and input_ready is not None:
        with torch.cuda.stream(stream):
            stream.wait_event(input_ready)
    with torch.cuda.stream(stream):
        status = graph_context.execute_async_v3(stream_handle=stream.cuda_stream)
        if not status:
            raise ModelRuntimeError(
                message="Failed to execute TRT model warmup before CUDA graph capture.",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
    stream.synchronize()

    cuda_graph = torch.cuda.CUDAGraph()
    with _CUDA_GRAPH_CAPTURE_LOCK:
        with torch.cuda.graph(cuda_graph, stream=stream, **_CUDA_GRAPH_CAPTURE_KWARGS):
            status = graph_context.execute_async_v3(stream_handle=stream.cuda_stream)
            if not status:
                raise ModelRuntimeError(
                    message="Failed to capture CUDA graph from TRT model execution.",
                    help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
                )
    with torch.cuda.stream(stream):
        results = [buf.clone() for buf in output_buffers]
    stream.synchronize()

    # in order to avoid drift of results - it's better to replay to get the results
    with torch.cuda.stream(stream):
        cuda_graph.replay()
        if clone_outputs:
            results = [buf.clone() for buf in output_buffers]
        else:
            results = list(output_buffers)
        produce_event = torch.cuda.Event()
        produce_event.record(stream)
    stream.synchronize()

    trt_cuda_graph_state = TRTCudaGraphState(
        cuda_graph=cuda_graph,
        cuda_stream=stream,
        input_buffer=input_buffer,
        output_buffers=output_buffers,
        execution_context=graph_context,
    )
    _attach_trt_graph_metadata(
        results=results,
        trt_cuda_graph_state=trt_cuda_graph_state,
        produce_event=produce_event,
    )

    return results, trt_cuda_graph_state


def _attach_trt_graph_metadata(
    results: List[torch.Tensor],
    trt_cuda_graph_state: TRTCudaGraphState,
    produce_event: torch.cuda.Event,
) -> None:
    for result in results:
        result._trt_graph_state = trt_cuda_graph_state  # type: ignore[attr-defined]
        result._trt_produce_event = produce_event  # type: ignore[attr-defined]


def _trt_dtype_to_torch(trt_dtype):
    return {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT8: torch.int8,
        trt.DataType.BOOL: torch.bool,
    }[trt_dtype]


def load_trt_model(
    model_path: str,
    engine_host_code_allowed: bool = False,
) -> trt.ICudaEngine:
    """Load a TensorRT engine from a serialized engine file.

    Deserializes a TensorRT engine from a .plan file and returns the engine
    object ready for inference. Handles errors during deserialization and
    provides detailed error messages.

    Args:
        model_path: Path to the serialized TensorRT engine file (.plan).

        engine_host_code_allowed: Allow the engine to execute host code.
            **Security risk** - only enable if you trust the engine source.
            Default: False.

    Returns:
        TensorRT CUDA engine (ICudaEngine) ready for creating execution contexts
        and running inference.

    Raises:
        CorruptedModelPackageError: If the engine file cannot be loaded due to:
            - File not found
            - Incompatible TensorRT version
            - Incompatible CUDA version
            - Corrupted engine file
            - Runtime deserialization errors

        MissingDependencyError: If TensorRT is not installed.

    Examples:
        Load TensorRT engine:

        >>> from inference_models.developer_tools import load_trt_model
        >>>
        >>> engine = load_trt_model("model.plan")
        >>> print(f"Engine loaded: {engine.name}")
        >>>
        >>> # Create execution context
        >>> context = engine.create_execution_context()

        Load engine with host code allowed:

        >>> # Only if you trust the engine source!
        >>> engine = load_trt_model(
        ...     "custom_model.plan",
        ...     engine_host_code_allowed=True
        ... )

        Complete inference setup:

        >>> from inference_models.developer_tools import (
        ...     load_trt_model,
        ...     get_trt_engine_inputs_and_outputs
        ... )
        >>>
        >>> # Load engine
        >>> engine = load_trt_model("yolov8n.plan")
        >>>
        >>> # Get input/output info
        >>> inputs, outputs = get_trt_engine_inputs_and_outputs(engine)
        >>> print(f"Inputs: {inputs}")
        >>> print(f"Outputs: {outputs}")
        >>>
        >>> # Create context for inference
        >>> context = engine.create_execution_context()

    Note:
        - Requires TensorRT to be installed (TensorRT 10.x recommended)
        - Engine files are platform and TensorRT version specific
        - Engines built on one GPU architecture may not work on another
        - Engine files typically have .plan or .engine extension
        - Provides detailed error messages from TensorRT runtime

    See Also:
        - `get_trt_engine_inputs_and_outputs()`: Inspect engine inputs/outputs
        - `infer_from_trt_engine()`: Run inference with loaded engine
    """
    try:
        with open(model_path, "rb") as f, trt.Runtime(_trt_runtime_logger()) as runtime:
            runtime.engine_host_code_allowed = engine_host_code_allowed
            engine = runtime.deserialize_cuda_engine(f.read())
            if engine is None:
                raise CorruptedModelPackageError(
                    message="Could not load TRT engine due to runtime error. This error is usually caused "
                    "by model package incompatibility with runtime environment. If you selected model with "
                    "specific model package to be run - verify that your environment is compatible with your "
                    "package. If the package was selected automatically by the library - this error indicate bug. "
                    "You can help us solving this problem describing the issue: "
                    "https://github.com/roboflow/inference/issues\nTensorRT runtime messages are "
                    "available in the server process output.",
                    help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
                )
            return engine
    except OSError as error:
        raise CorruptedModelPackageError(
            message="Could not load TRT engine - file not found. This error may be caused by "
            "corrupted model package or invalid model path that was provided. If you "
            "initialized the model manually, running the code locally - make sure that provided "
            "path is correct. Otherwise, contact Roboflow to solve the problem: "
            "https://github.com/roboflow/inference/issues",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        ) from error
