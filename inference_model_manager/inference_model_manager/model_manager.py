from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import logging
import threading
import time
from collections.abc import Iterator, MutableMapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from inference_model_manager import configuration as cfg
from inference_model_manager.backends.base import Backend, BackendState
from inference_model_manager.dispatch import (
    _build_pre_processing_overrides,
    _get_registry,
    apply_action_defaults,
    invoke_action,
    resolve_action,
)
from inference_model_manager.errors import ModelNotLoadedError
from inference_model_manager.marshalling import (
    model_supports_rle,
    sam3_text_scores_to_floats,
    split_batched_result,
    tensors_to_numpy,
    with_decoded_color_format,
)

if TYPE_CHECKING:
    from inference_model_manager.stream_pipeline import StreamPipelinedModel

logger = logging.getLogger(__name__)


def _try_release_cuda_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        logger.warning("CUDA cache release after unload failed", exc_info=True)


def _cuda_device_key(device: Optional[str]) -> Optional[str]:
    if not device or not str(device).startswith("cuda"):
        return None
    device = str(device)
    return device if ":" in device else "cuda:0"


def _effective_device_key(device: Optional[str]) -> Optional[str]:
    if not device:
        try:
            from inference_models.configuration import DEFAULT_DEVICE_STR

            device = DEFAULT_DEVICE_STR
        except Exception:
            return None
    return _cuda_device_key(device)


def _memory_pressure_detected(device: Optional[str] = None) -> bool:
    threshold = cfg.INFERENCE_MEMORY_FREE_THRESHOLD
    if not threshold:
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        free, total = torch.cuda.mem_get_info(device)
        if free / total >= threshold:
            return False
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        return free / total < threshold
    except Exception:
        logger.warning("GPU memory pressure check failed", exc_info=True)
        return False


BACKEND_FACTORIES: Dict[str, Callable[..., "Backend"]] = {}
_ENTRY_POINT_BACKENDS_LOADED = False


def register_backend_factory(name: str, factory: Callable[..., "Backend"]) -> None:
    BACKEND_FACTORIES[name] = factory


def _normalize_raw_result(action_name: Optional[str], result: Any) -> Any:
    if action_name == "segment_with_text_prompts":
        return sam3_text_scores_to_floats(result)
    return result


def _normalized_future(future: Future, action_name: Optional[str]) -> Future:
    if action_name != "segment_with_text_prompts":
        return future
    normalized: Future = Future()

    def _copy(done: Future) -> None:
        if done.cancelled():
            normalized.cancel()
            return
        if not normalized.set_running_or_notify_cancel():
            return
        error = done.exception()
        if error is not None:
            normalized.set_exception(error)
            return
        normalized.set_result(_normalize_raw_result(action_name, done.result()))

    future.add_done_callback(_copy)
    return normalized


def _retrieve_exception(future: "asyncio.Future") -> None:
    if not future.cancelled():
        future.exception()


def _release_when_done(cleanup: contextlib.ExitStack, job: Future) -> None:
    release = cleanup.pop_all()
    job.add_done_callback(lambda _: release.close())


def _release_after_submission(release: contextlib.ExitStack, submitted: Future) -> None:
    if submitted.cancelled() or submitted.exception() is not None:
        release.close()
        return
    submitted.result().add_done_callback(lambda _: release.close())


def _release_permit(
    loop: asyncio.AbstractEventLoop, semaphore: asyncio.Semaphore
) -> None:
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        semaphore.release()
    elif not loop.is_closed():
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(semaphore.release)


_DRAIN_TIMEOUT_S = 30.0

_INFLIGHT_FALLBACKS: Dict[str, Any] = {
    "inflight_begin": lambda: None,
    "inflight_end": lambda: None,
    "inflight_count": 0,
}


def _inflight(backend: Any, name: str) -> Any:
    return getattr(backend, name, _INFLIGHT_FALLBACKS[name])


def _drain_inline(backend: Any) -> Future:
    drained: Future = Future()
    try:
        backend.drain_and_unload(timeout_s=_DRAIN_TIMEOUT_S)
    except Exception as error:
        drained.set_exception(error)
    else:
        drained.set_result(None)

    return drained


def _serialize_remote_result(
    backend: Any, action: Optional[str], result: Any, serialize: bool
) -> Any:
    if not serialize:
        return result
    _, entry = _remote_action(backend, action)
    if entry is not None:
        return entry.serializer(result, backend)
    return result


def _remote_action(backend: Any, action: Optional[str]) -> Tuple[Optional[str], Any]:
    """Resolve (action_name, registry entry) for an out-of-process backend.

    The model lives elsewhere, so the entry comes from the MRO class names the
    backend reports; the entry is None when nothing is registered for them.
    """
    mro_names = getattr(backend, "_model_mro_names", [])
    if not mro_names:
        return action, None
    reg = _get_registry()
    action_name = action or reg.get_default_action_by_mro_names(mro_names) or "infer"
    entry = reg.get_entry_by_mro_names(mro_names, action_name)
    return action_name, entry


def _direct_backend_factory(model_id, api_key, *, manager, **kwargs):
    from inference_model_manager.backends.direct import DirectBackend

    kwargs.setdefault(
        "torchscript_state_global_lock", manager.torchscript_state_global_lock
    )
    return DirectBackend(model_id, api_key, executor=manager.executor, **kwargs)


register_backend_factory("direct", _direct_backend_factory)


_ENTRY_POINT_BACKENDS_LOCK = threading.Lock()


def _load_entry_point_backends() -> None:
    global _ENTRY_POINT_BACKENDS_LOADED
    if _ENTRY_POINT_BACKENDS_LOADED:
        return
    with _ENTRY_POINT_BACKENDS_LOCK:
        if _ENTRY_POINT_BACKENDS_LOADED:
            return
        import importlib.metadata as md

        for ep in md.entry_points(group="inference_model_manager.backends"):
            if ep.name not in BACKEND_FACTORIES:
                register_backend_factory(ep.name, ep.load())
        _ENTRY_POINT_BACKENDS_LOADED = True


def _reset_entry_point_backends_for_tests() -> None:
    global _ENTRY_POINT_BACKENDS_LOADED
    with _ENTRY_POINT_BACKENDS_LOCK:
        _ENTRY_POINT_BACKENDS_LOADED = False


class ModelCapacityExhaustedError(RuntimeError):
    """Raised when a load would exceed the model cap and every model that could
    make room still has requests in flight."""


class _BackendRegistry(MutableMapping[str, Backend]):
    """Keep load timestamps with registrations, including subclass insertions.

    Mutations take the manager's reentrant lifecycle lock, including calls from
    plugins that do not already hold it. Compound removals hold it throughout.
    """

    def __init__(
        self,
        loaded_ts: Dict[str, float],
        awaiting_first_request: Dict[str, int],
        lock: threading.RLock,
    ) -> None:
        self._data: Dict[str, Backend] = {}
        self._loaded_ts = loaded_ts
        self._awaiting_first_request = awaiting_first_request
        self._lock = lock

    def __getitem__(self, model_id: str) -> Backend:
        return self._data[model_id]

    def __setitem__(self, model_id: str, backend: Backend) -> None:
        with self._lock:
            loaded_ts = time.monotonic()
            self._data[model_id] = backend
            self._loaded_ts[model_id] = loaded_ts
            self._awaiting_first_request[model_id] = 0

    def __delitem__(self, model_id: str) -> None:
        with self._lock:
            del self._data[model_id]
            self._loaded_ts.pop(model_id, None)
            self._awaiting_first_request.pop(model_id, None)

    def pop(self, model_id: str, *args):
        with self._lock:
            return super().pop(model_id, *args)

    def popitem(self):
        with self._lock:
            return super().popitem()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._loaded_ts.clear()
            self._awaiting_first_request.clear()

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class ModelManager:
    """Unified model management layer.

    Owns a collection of Backend instances, routes inference calls by model_id,
    and exposes lifecycle + observability for all loaded models.

    Backends fall into two kinds:
      - **Direct**: the model instance lives in-process; ModelManager dispatches
        actions against it through the action registry.
      - **submit_request**: the model does not live in-process; ModelManager
        routes ``process()``/``submit()`` through the backend's
        ``submit_request()`` method instead. Community/plugin backends
        registered via the ``inference_model_manager.backends`` entry point
        can implement either kind.

    Usage::

        manager = ModelManager()
        manager.load("yolov8n-640", api_key=key, backend="direct")
        result = manager.process("yolov8n-640", images=image)

    Thread safety: all public methods are safe to call from multiple threads.
    The manager serializes load/unload operations internally. Inference calls
    are concurrent. ``process_async()`` on direct backends is bounded by the
    shared worker pool (``INFERENCE_DIRECT_MAX_WORKERS``) and by
    ``INFERENCE_MAX_INFLIGHT_PER_MODEL`` when above 0. ``process()`` runs the
    model of a direct backend on the caller's thread; for a
    ``submit_request`` backend it submits the request and waits for the
    result up to ``INFERENCE_PROCESS_TIMEOUT_S``.
    """

    def __init__(self) -> None:
        self._lifecycle_lock = threading.RLock()
        self._loaded_ts: Dict[str, float] = {}
        self._awaiting_first_request: Dict[str, int] = {}
        self._backends = _BackendRegistry(
            self._loaded_ts,
            self._awaiting_first_request,
            self._lifecycle_lock,
        )
        self.torchscript_state_global_lock = threading.Lock()
        # model_ids reserved by an in-progress load (built outside the lock)
        self._loading_ids: set[str] = set()
        self._pinned: set[str] = set()
        self._pending_requests: Dict[str, Dict[object, float]] = {}
        self._stream_pipelines: Dict[str, "StreamPipelinedModel"] = {}
        # Set by shutdown() before draining — closes admission so nothing new
        # is queued while in-flight work finishes.
        self._closed = False
        # The newest model whose post-load pass could not trim to the cap
        # because every candidate was busy. When the last request of a model
        # ends, a retry trims to the cap in one pass.
        self._deferred_trim_for: Optional[str] = None

        self._inflight_loop: Optional[asyncio.AbstractEventLoop] = None
        self._inflight_semaphores: Dict[str, asyncio.Semaphore] = {}

        # Shared thread pool for DirectBackends and infer_async
        self._executor = ThreadPoolExecutor(
            max_workers=cfg.INFERENCE_DIRECT_MAX_WORKERS,
            thread_name_prefix="mm-worker",
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(
        self,
        model_id: str,
        api_key: str,
        *,
        model_id_or_path: Optional[str] = None,
        backend: str = "direct",
        device: Optional[str] = None,
        use_gpu: Optional[bool] = None,
        use_cuda_ipc: Optional[bool] = None,
        batch_max_size: int = 0,
        batch_max_delay_ms: float = 10.0,
        warmup_iters: int = 0,
        pinned: bool = False,
        **kwargs,
    ) -> None:
        """Load a model and create its backend.

        Blocks until the model is loaded, warmed up, and ready to serve.

        Args:
            model_id: Unique key for routing (``process(model_id, ...)``,
                ``submit(model_id, ...)``). Also used as the model to load
                unless ``model_id_or_path`` is set.
            model_id_or_path: What to pass to ``AutoModel.from_pretrained``.
                Defaults to ``model_id``. Set this to load multiple
                instances of the same model under different routing keys::

                    mm.load("yolov8n-0", key, model_id_or_path="yolov8n-640")
                    mm.load("yolov8n-1", key, model_id_or_path="yolov8n-640")
            device: Device to run the model on (e.g. ``"cpu"``,
                ``"cuda:0"``, ``"cuda:1"``). For multi-GPU pods, this
                selects which GPU the model runs on. ``None`` uses the
                backend's own default (CUDA if available for DirectBackend).

        Raises:
            ValueError: If model_id is already loaded.
            ModelCapacityExhaustedError: If the model cap is reached and every
                loaded model that is not pinned has requests in flight.
            RuntimeError: If loading fails (bad weights, OOM, download error).
        """
        self._check_open()
        load_target = model_id_or_path or model_id

        # Reserve under the lock; build OUTSIDE it. Holding the lock across
        # _create_backend (weight download + load, seconds to minutes) blocked
        # unload/stats/list_models and every other load for the duration.
        with self._lifecycle_lock:
            if model_id in self._backends or model_id in self._loading_ids:
                raise ValueError(f"Model '{model_id}' is already loaded")
            self._loading_ids.add(model_id)

        logger.info(
            "Loading '%s' (model=%s) with backend=%s, device=%s, batch_max_size=%d",
            model_id,
            load_target,
            backend,
            device,
            batch_max_size,
        )

        try:
            requested_device = _effective_device_key(device)
            self._evict_for_capacity(
                incoming=model_id,
                device=requested_device,
            )
            b = self._create_backend(
                model_id=load_target,
                api_key=api_key,
                backend=backend,
                device=device,
                use_gpu=use_gpu,
                use_cuda_ipc=use_cuda_ipc,
                batch_max_size=batch_max_size,
                batch_max_delay_ms=batch_max_delay_ms,
                **kwargs,
            )
            loaded_device = _cuda_device_key(str(b.device or ""))
            # Register model class in registry for action dispatch + serialization.
            from inference_model_manager.registry_defaults import (
                lazy_register,
                lazy_register_by_names,
            )

            if hasattr(b, "model") and b.model is not None:
                # DirectBackend — model instance available in-process.
                lazy_register(type(b.model))
            elif hasattr(b, "_model_mro_names") and b._model_mro_names:
                # Out-of-process backend — reports MRO class names instead of a model instance.
                lazy_register_by_names(b._model_mro_names)
            with self._lifecycle_lock:
                self._backends[model_id] = b
                if pinned:
                    self._pinned.add(model_id)
        finally:
            self._loading_ids.discard(model_id)

        # Warmup outside the lock — model is registered, other models can load
        if warmup_iters > 0:
            self._warmup(model_id, warmup_iters)
        if backend == "direct":
            self._wire_stream_pipeline(model_id, b)

        logger.info(
            "Model '%s' loaded (state=%s, device=%s)",
            model_id,
            b.state,
            b.device,
        )

        self._evict_for_capacity(
            incoming=model_id,
            load_finished=True,
            device=loaded_device,
        )

    @property
    def executor(self) -> ThreadPoolExecutor:
        return self._executor

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ModelManager is shutting down")

    def _create_backend(
        self,
        model_id: str,
        api_key: str,
        backend: str,
        **kwargs,
    ) -> Backend:
        factory = BACKEND_FACTORIES.get(backend)
        if factory is None:
            _load_entry_point_backends()
            factory = BACKEND_FACTORIES.get(backend)
        if factory is None:
            raise ValueError(
                f"Unknown backend '{backend}'. Known: {sorted(BACKEND_FACTORIES)}"
            )
        return factory(model_id, api_key, manager=self, **kwargs)

    def _warmup(self, model_id: str, iters: int) -> None:
        """Run synthetic inferences to warm up the model."""
        logger.info("Warming up '%s' with %d iterations", model_id, iters)
        try:
            import numpy as np

            dummy = np.zeros((64, 64, 3), dtype=np.uint8)
            for i in range(iters):
                self.process(model_id, images=dummy)
            logger.info("Warmup complete for '%s'", model_id)
        except Exception:
            logger.error(
                "Warmup failed for '%s' — model is loaded but may not perform optimally",
                model_id,
                exc_info=True,
            )

    def _wire_stream_pipeline(self, model_id: str, backend: Backend) -> None:
        from inference_model_manager.stream_pipeline import stream_pipeline_for

        pipeline = stream_pipeline_for(getattr(backend, "model", None))
        if pipeline is None:
            return None
        with self._lifecycle_lock:
            if self._backends.get(model_id) is backend:
                self._stream_pipelines[model_id] = pipeline

        return None

    def unload(
        self,
        model_id: str,
        *,
        drain: bool = False,
        drain_timeout_s: float = _DRAIN_TIMEOUT_S,
    ) -> None:
        """Unload a model, releasing all GPU and CPU resources.

        Args:
            drain: If True, wait for in-flight requests to complete before
                killing the backend. If False (default), cancel immediately.
            drain_timeout_s: Max seconds to wait when draining.
        """
        with self._lifecycle_lock:
            backend = self._backends.pop(model_id, None)
            if backend is None:
                raise ModelNotLoadedError(f"Model '{model_id}' is not loaded")
            self._pinned.discard(model_id)
            pipeline = self._stream_pipelines.pop(model_id, None)

        if drain:
            logger.info(
                "Draining and unloading model '%s' (timeout=%.1fs)",
                model_id,
                drain_timeout_s,
            )
            backend.drain_and_unload(timeout_s=drain_timeout_s)
        else:
            logger.info("Unloading model '%s'", model_id)
            backend.unload()
        if pipeline is not None:
            pipeline.shutdown_pipeline()

        _try_release_cuda_memory()

    def pin(self, model_id: str) -> None:
        """Protect a loaded model from LRU eviction."""
        with self._lifecycle_lock:
            if model_id not in self._backends:
                raise ModelNotLoadedError(f"Model '{model_id}' is not loaded")
            self._pinned.add(model_id)

    def _evict_for_capacity(
        self,
        incoming: str,
        *,
        load_finished: bool = False,
        device: Optional[str] = None,
    ) -> None:
        while True:
            pressure = _memory_pressure_detected(device)
            popped = self._select_and_pop_victims(
                incoming=incoming,
                pressure=pressure,
                count=3 if pressure else 1,
                load_finished=load_finished,
                device=device,
            )
            if popped is None:
                return
            if not popped:
                logger.warning(
                    "Cannot make room for '%s' — every other loaded model is "
                    "pinned; proceeding without eviction",
                    incoming,
                )
                return
            for victim, _, _ in popped:
                logger.info(
                    "Evicting '%s' (LRU) to make room for '%s'", victim, incoming
                )
            if len(popped) == 1:
                drained = [_drain_inline(popped[0][1])]
            else:
                with ThreadPoolExecutor(
                    max_workers=len(popped), thread_name_prefix="mm-evict"
                ) as drains:
                    drained = [
                        drains.submit(
                            backend.drain_and_unload, timeout_s=_DRAIN_TIMEOUT_S
                        )
                        for _, backend, _ in popped
                    ]
            for (victim, _, pipeline), drain in zip(popped, drained):
                if drain.exception() is not None:
                    logger.warning(
                        "Draining '%s' during eviction failed",
                        victim,
                        exc_info=drain.exception(),
                    )
                if pipeline is not None:
                    pipeline.shutdown_pipeline()
                _try_release_cuda_memory()
            gc.collect()

    def _select_and_pop_victims(
        self,
        incoming: str,
        pressure: bool,
        count: int,
        *,
        load_finished: bool = False,
        device: Optional[str] = None,
    ) -> Optional[List[Tuple[str, Backend, Optional["StreamPipelinedModel"]]]]:
        """Atomically decide whether eviction is needed and, if so, remove the
        victims from ``_backends`` in the same lock acquisition used to select
        them — so a concurrent ``pin()`` cannot land between selection and
        removal.

        Capacity counts loaded models plus one slot for ``incoming``, except
        in the pass a load runs after registering its model
        (``load_finished``). Other loads still in ``_loading_ids`` are not
        counted, so concurrent loads never evict on each other's behalf; the
        cap may be exceeded by the number of concurrent loads until each
        load's post-registration pass trims back to it. Pinned models are
        never chosen.

        Models with direct-dispatch requests in flight (``inflight_count``,
        0 when the backend does not report it), or with a pending
        request younger than the unserved grace period, are busy; victims
        come from the idle ones. Among idle models, those
        still within their unserved grace period (with queued first requests,
        and the newest unrequested one) are spared while another idle model
        remains. Busy models are taken only under memory pressure with no
        idle model left. Over the cap without pressure and with every
        candidate busy, a load still in progress is refused.

        Returns None if nothing needs to be evicted this pass, if the
        pressured device holds no other model, pinned or not (and the cap is not exceeded), or if a
        finished load of ``incoming`` cannot trim because every candidate
        is busy (the end of the last request of a model retries that trim),
        or if a finished load runs after ``shutdown()`` starts, otherwise
        the list of (model_id, backend, stream pipeline or None) triples
        already popped from ``_backends`` and ``_stream_pipelines`` (empty if
        every other model is pinned).

        Raises:
            ModelCapacityExhaustedError: If ``incoming`` is still loading,
                the cap is reached without memory pressure, and every
                candidate is busy.
        """
        with self._lifecycle_lock:
            if load_finished and self._closed:
                # shutdown() unloads every model, and a pop here races with it.
                return None
            max_active = cfg.INFERENCE_MAX_ACTIVE_MODELS
            incoming_slots = 0 if load_finished else 1
            total_reserved = len(self._backends) + incoming_slots
            over_capacity = max_active > 0 and total_reserved > max_active
            if not over_capacity and not pressure:
                return None

            def _pool(only_device: Optional[str]):
                return sorted(
                    (
                        max(
                            getattr(b, "last_used_ts", None) or 0.0,
                            self._loaded_ts.get(mid, 0.0),
                        ),
                        mid,
                    )
                    for mid, b in self._backends.items()
                    if mid != incoming
                    and mid not in self._pinned
                    and (
                        only_device is None
                        or _cuda_device_key(getattr(b, "device", None)) == only_device
                    )
                )

            pool = _pool(device if pressure else None)
            if pressure and device is not None and not pool and over_capacity:
                pressure = False
                count = 1
                pool = _pool(None)
            elif (
                pressure
                and device is not None
                and not pool
                and not any(
                    mid != incoming
                    and _cuda_device_key(getattr(b, "device", None)) == device
                    for mid, b in self._backends.items()
                )
            ):
                return None
            now = time.monotonic()
            busy = {
                mid
                for mid, started in self._pending_requests.items()
                if any(
                    now - ts < cfg.INFERENCE_UNSERVED_MODEL_GRACE_S
                    for ts in started.values()
                )
            }
            busy.update(
                mid
                for _, mid in pool
                if _inflight(self._backends[mid], "inflight_count")
            )
            idle = [c for c in pool if c[1] not in busy]
            if not idle and pool and not pressure:
                if load_finished:
                    self._deferred_trim_for = incoming
                    return None
                raise ModelCapacityExhaustedError(
                    f"Cannot load '{incoming}': INFERENCE_MAX_ACTIVE_MODELS="
                    f"{max_active} reached and every other loaded model that is "
                    "not pinned has requests in flight"
                )
            idle_ids = {mid for _, mid in idle}
            awaiting = sorted(
                (self._loaded_ts[mid], mid)
                for mid in self._awaiting_first_request
                if mid in idle_ids
                and now - self._loaded_ts[mid] < cfg.INFERENCE_UNSERVED_MODEL_GRACE_S
            )
            queued = {
                mid for _, mid in awaiting if self._awaiting_first_request[mid] > 0
            }
            unrequested = [mid for _, mid in awaiting if mid not in queued]
            spared = queued.union(unrequested[-1:])
            candidates = [c for c in idle if c[1] not in spared] or idle or pool
            popped: List[Tuple[str, Backend, Optional["StreamPipelinedModel"]]] = []
            for _, mid in candidates[:count]:
                backend = self._backends.pop(mid, None)
                if backend is None:
                    continue
                self._pinned.discard(mid)
                popped.append((mid, backend, self._stream_pipelines.pop(mid, None)))
            return popped

    # ------------------------------------------------------------------
    # Processing — unified action dispatch
    # ------------------------------------------------------------------

    def _wire_marshal_inputs(self, backend: Any, kwargs: dict) -> tuple:
        """Direct-backend half of the subprocess worker's input handling:
        decode encoded image bytes and inject mask_format=rle for models
        that support it. Returns (kwargs, n_images) for result mapping;
        n_images is None for a params-only call."""
        images = kwargs.get("images")
        if images is None:
            n_images = None
        else:
            n_images = len(images) if isinstance(images, list) else 1
        if images is None:
            # The worker invokes params-only requests WITHOUT an images kwarg
            # (zero-byte slot); mirror that exactly.
            kwargs.pop("images", None)
        else:
            decode = getattr(backend, "_decode_input", None)
            if decode is not None:
                if isinstance(images, list):
                    kwargs["images"] = [decode(image) for image in images]
                else:
                    kwargs["images"] = decode(images)
        if model_supports_rle(backend.model) and "mask_format" not in kwargs:
            kwargs["mask_format"] = "rle"
        return kwargs, n_images

    @contextlib.contextmanager
    def _pending_request(self, model_id: str) -> Iterator[None]:
        token = object()
        with self._lifecycle_lock:
            self._pending_requests.setdefault(model_id, {})[token] = time.monotonic()
        try:
            yield None
        finally:
            with self._lifecycle_lock:
                started = self._pending_requests[model_id]
                del started[token]
                trim_for = None
                if not started:
                    del self._pending_requests[model_id]
                    trim_for = self._claim_deferred_trim()
            if trim_for is not None:
                threading.Thread(
                    target=self._run_deferred_trim,
                    args=(trim_for,),
                    name="mm-trim",
                    daemon=True,
                ).start()

    def _claim_deferred_trim(self) -> Optional[str]:
        """Claim the trim that a post-load pass skipped, once it can run.

        A finished load does not evict a busy model. The end of the last
        request of a model is the first moment that model can become idle, so
        it retries the trim. The caller holds the lifecycle lock.

        Returns:
            The model the skipped pass loaded, or None if no trim is due.
        """
        incoming = self._deferred_trim_for
        if incoming is None or self._loading_ids or self._closed:
            return None
        self._deferred_trim_for = None
        max_active = cfg.INFERENCE_MAX_ACTIVE_MODELS
        if max_active <= 0 or len(self._backends) <= max_active:
            return None
        return incoming

    def _run_deferred_trim(self, incoming: str) -> None:
        try:
            self._evict_for_capacity(incoming=incoming, load_finished=True)
        except Exception:
            logger.warning("Deferred trim to the model cap failed", exc_info=True)

    def _admit(
        self, model_id: str, queued: bool = False
    ) -> Tuple[Backend, Optional["StreamPipelinedModel"]]:
        with self._lifecycle_lock:
            backend = self._backends.get(model_id)
            if backend is None:
                raise ModelNotLoadedError(f"Model '{model_id}' is not loaded")
            if not queued:
                self._awaiting_first_request.pop(model_id, None)
            elif model_id in self._awaiting_first_request:
                self._awaiting_first_request[model_id] += 1
            pipeline = self._stream_pipelines.get(model_id)

        return backend, pipeline

    def _release_queued_claim(self, model_id: str, backend: Backend) -> None:
        with self._lifecycle_lock:
            if self._backends.get(model_id) is not backend:
                return

            if self._awaiting_first_request.get(model_id, 0) > 0:
                self._awaiting_first_request[model_id] -= 1

    @staticmethod
    def _invoke(
        model: Any,
        pipeline: Optional["StreamPipelinedModel"],
        action: Optional[str],
        kwargs: dict,
        clock: Optional[List[float]] = None,
    ) -> Any:
        if pipeline is not None:
            _action_name, entry = resolve_action(model, action)
            if entry.default:
                if entry.param_aliases:
                    kwargs = {
                        entry.param_aliases.get(k, k): v for k, v in kwargs.items()
                    }
                kwargs = _build_pre_processing_overrides(kwargs, entry)
                if clock is not None:
                    kwargs["model_clock"] = clock
                result = pipeline.infer(**kwargs)

                return result

        started = time.perf_counter()
        try:
            result = invoke_action(model, action=action, **kwargs)
        finally:
            if clock is not None:
                clock[0] += time.perf_counter() - started

        return result

    @staticmethod
    def _is_stream_pipelined(kwargs: dict) -> bool:
        return isinstance(kwargs.get("stream_pipeline_context_id"), str)

    @staticmethod
    def _wire_marshal_result(
        raw_out: Any, n_images: Optional[int], retry_single: Optional[Callable] = None
    ) -> Any:
        """Direct-backend half of the worker's result handling: the same
        per-image mapping as the worker's sub_results block (including the
        per-image retry when a batched call returns a mismatched shape),
        then tensors -> CPU numpy. A params-only call (n_images None) has no
        per-image semantics: the result is returned whole."""
        if n_images is None:
            return tensors_to_numpy(raw_out)
        results = split_batched_result(raw_out, n_images, retry_single=retry_single)
        results = [tensors_to_numpy(result) for result in results]
        return results[0] if n_images == 1 else results

    def process(
        self,
        model_id: str,
        action: Optional[str] = None,
        *,
        serialize: bool = True,
        wire_marshalling: bool = False,
        timing: Optional[dict] = None,
        **kwargs: Any,
    ) -> Any:
        """Process an action on a loaded model. Blocks until result is ready.

        Uses the model registry to resolve ``action`` to the correct method.
        If ``action`` is None, the default action is used.

        ``serialize=False`` returns the raw prediction object without the
        registry-typed envelope — used by proxies whose callers serialize at
        the HTTP layer (keeps bundled and MMP modes on one contract).

        For direct backends, calls the model method in-process.
        For backends implementing ``submit_request`` (community/plugin
        backends), submits and waits for the result.

        Args:
            model_id: Loaded model key.
            action: Action name (e.g. ``"infer"``, ``"embed_text"``, ``"caption"``).
                None → default action for this model.
            serialize: Return the registry-typed envelope instead of the raw
                prediction.
            wire_marshalling: Apply the worker-equivalent input decode and
                result marshalling.
            timing: Per-call sink. For an in-process model it receives
                ``model_s``: seconds spent decoding inputs and running the model
                with its pre/post-processing and retries, success or failure.
                Excludes queueing, transport, output marshalling,
                serialization and accounting. Not written for
                ``submit_request`` backends or calls carrying a stream pipeline
                context id.
            **kwargs: Passed to the model method (images, texts, classes, prompt, etc.).

        Returns:
            Whatever the model method returns.

        Raises:
            KeyError: If model_id is not loaded.
            ValueError: If action is not supported by the model.
        """
        self._check_open()
        backend, pipeline = self._admit(model_id)

        if hasattr(backend, "submit_request"):
            raw_input = kwargs.pop("images", None)
            future = self.submit(model_id, action=action, raw_input=raw_input, **kwargs)
            result = future.result(timeout=cfg.INFERENCE_PROCESS_TIMEOUT_S)
            return _serialize_remote_result(backend, action, result, serialize)

        model = backend.model
        if model is None:
            raise RuntimeError(
                f"Backend '{model_id}' not accepting requests (state={backend.state})"
            )
        # Resolve action (validates it exists, raises ValueError if not)
        action_name, entry = resolve_action(model, action)
        kwargs = apply_action_defaults(entry, kwargs)

        clock = [0.0]
        measured = timing is not None and not self._is_stream_pipelined(kwargs)
        n_images = 1
        try:
            if wire_marshalling:
                decode_started = time.perf_counter()
                try:
                    kwargs, n_images = self._wire_marshal_inputs(backend, kwargs)
                finally:
                    clock[0] += time.perf_counter() - decode_started
                kwargs = with_decoded_color_format(model, entry.method, kwargs)

            # Validate kwargs through registry (if entry exists)
            kwargs = _get_registry().validate(model, action_name, kwargs)
        except Exception:
            if measured:
                timing["model_s"] = clock[0]
            raise

        t0 = time.monotonic()
        _inflight(backend, "inflight_begin")()
        try:
            result = self._invoke(backend.model, pipeline, action, kwargs, clock)
            if wire_marshalling:
                # Inside the inflight/accounting window: per-image retries are
                # inference too — unload drains must wait for them and their
                # failures must count as errors.
                images = kwargs.get("images")

                def _retry_single(index: int) -> Any:
                    single_kwargs = dict(kwargs)
                    single_kwargs["images"] = images[index]
                    return self._invoke(
                        backend.model, pipeline, action, single_kwargs, clock
                    )

                result = self._wire_marshal_result(
                    result,
                    n_images,
                    retry_single=(_retry_single if isinstance(images, list) else None),
                )
            result = _normalize_raw_result(action_name, result)
            if serialize:
                # Inside the in-flight lease: serialization still reads
                # backend.model, which an unload would drop underneath it.
                typed = _get_registry().serialize(backend.model, action_name, result)
                if typed is not None:
                    result = typed
        except Exception:
            if measured:
                timing["model_s"] = clock[0]
            backend.record_inference(t0, error=True)
            raise
        finally:
            _inflight(backend, "inflight_end")()
        backend.record_inference(t0, error=False)
        if measured:
            timing["model_s"] = clock[0]
        return result

    async def process_async(
        self,
        model_id: str,
        action: Optional[str] = None,
        *,
        serialize: bool = True,
        wire_marshalling: bool = False,
        timing: Optional[dict] = None,
        **kwargs: Any,
    ) -> Any:
        """Process an action asynchronously.

        Same as ``process()`` but non-blocking in an async context, including
        the ``timing`` sink.

        Raises:
            KeyError: If model_id is not loaded.
            ValueError: If action is not supported by the model.
        """
        if cfg.INFERENCE_MAX_INFLIGHT_PER_MODEL <= 0:
            return await self._process_async(
                model_id,
                action,
                serialize=serialize,
                wire_marshalling=wire_marshalling,
                timing=timing,
                **kwargs,
            )

        self._check_open()
        semaphore = self._inflight_semaphore(model_id)
        await semaphore.acquire()

        return await self._process_async(
            model_id,
            action,
            serialize=serialize,
            wire_marshalling=wire_marshalling,
            timing=timing,
            inflight_permit=semaphore,
            **kwargs,
        )

    def _inflight_semaphore(self, model_id: str) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if loop is not self._inflight_loop:
            self._inflight_loop = loop
            self._inflight_semaphores = {}

        semaphore = self._inflight_semaphores.get(model_id)
        if semaphore is None:
            semaphore = asyncio.Semaphore(cfg.INFERENCE_MAX_INFLIGHT_PER_MODEL)
            self._inflight_semaphores[model_id] = semaphore

        return semaphore

    async def _process_async(
        self,
        model_id: str,
        action: Optional[str] = None,
        *,
        serialize: bool = True,
        wire_marshalling: bool = False,
        timing: Optional[dict] = None,
        inflight_permit: Optional[asyncio.Semaphore] = None,
        **kwargs: Any,
    ) -> Any:
        loop = asyncio.get_running_loop()
        context = contextvars.copy_context()
        with contextlib.ExitStack() as cleanup:
            if inflight_permit is not None:
                cleanup.callback(_release_permit, loop, inflight_permit)
            self._check_open()
            cleanup.enter_context(self._pending_request(model_id))
            backend, _ = self._admit(model_id, queued=True)
            cleanup.callback(self._release_queued_claim, model_id, backend)
            if hasattr(backend, "submit_request"):
                raw_input = kwargs.pop("images", None)
                submitted = self._executor.submit(
                    lambda: context.run(
                        self.submit,
                        model_id,
                        action=action,
                        raw_input=raw_input,
                        **kwargs,
                    )
                )
                try:
                    future = await asyncio.wrap_future(submitted)
                except asyncio.CancelledError:
                    release = cleanup.pop_all()
                    submitted.add_done_callback(
                        lambda done: _release_after_submission(release, done)
                    )
                    raise
                waiter = asyncio.wrap_future(future)
                waiter.add_done_callback(_retrieve_exception)
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(waiter), timeout=cfg.INFERENCE_PROCESS_TIMEOUT_S
                    )
                except (asyncio.CancelledError, TimeoutError):
                    _release_when_done(cleanup, future)
                    raise
                serialized = self._executor.submit(
                    lambda: context.run(
                        _serialize_remote_result, backend, action, result, serialize
                    )
                )
                try:
                    return await asyncio.wrap_future(serialized)
                except asyncio.CancelledError:
                    _release_when_done(cleanup, serialized)
                    raise
            job = self._executor.submit(
                lambda: context.run(
                    self.process,
                    model_id,
                    action=action,
                    serialize=serialize,
                    wire_marshalling=wire_marshalling,
                    timing=timing,
                    **kwargs,
                )
            )
            _release_when_done(cleanup, job)
            result = await asyncio.wrap_future(job)

            return result

    def submit(
        self,
        model_id: str,
        *,
        action: Optional[str] = None,
        raw_input: Any = None,
        **kwargs,
    ) -> Future:
        """Submit for processing. Returns a Future immediately.

        For backends implementing ``submit_request`` (community/plugin
        backends), forwards action + params and returns their Future.
        For direct backends, runs in thread pool via action dispatch.

        Args:
            model_id: Loaded model key.
            action: Action name. None → default.
            raw_input: Passed to ``submit_request`` backends; direct backends
                take images via kwargs instead.
            **kwargs: Additional params (forwarded to the backend's
                submit_request, or passed directly to model method for
                direct backend).

        Raises:
            KeyError: If model_id is not loaded.
        """
        self._check_open()
        backend, pipeline = self._admit(model_id)

        if hasattr(backend, "submit_request"):
            action_name, entry = _remote_action(backend, action)
            kwargs = apply_action_defaults(entry, kwargs)
            if raw_input is None:
                raw_input = kwargs.pop("images", None)
            validate = entry.validator if entry is not None else None
            future = backend.submit_request(
                action=action, raw_input=raw_input, validate=validate, **kwargs
            )
            return _normalized_future(future, action_name)

        # Direct backend: validate sync, run in thread pool, record stats.
        model = backend.model
        if model is None or not backend.is_accepting:
            raise RuntimeError(
                f"Backend '{model_id}' not accepting requests (state={backend.state})"
            )
        action_name, entry = resolve_action(model, action)
        kwargs = apply_action_defaults(entry, kwargs)
        kwargs = _get_registry().validate(model, action_name, kwargs)

        def _run():
            t0 = time.monotonic()
            _inflight(backend, "inflight_begin")()
            try:
                result = _normalize_raw_result(
                    action_name, self._invoke(backend.model, pipeline, action, kwargs)
                )
            except Exception:
                backend.record_inference(t0, error=True)
                raise
            finally:
                _inflight(backend, "inflight_end")()
            backend.record_inference(t0, error=False)
            return result

        return self._executor.submit(_run)

    def get_supported_actions(self, model_id: str) -> Dict[str, Any]:
        """Return supported actions for a loaded model.

        Works for both DirectBackend (has model instance) and backends
        reporting MRO class names instead (community/plugin backends).

        Raises:
            KeyError: If model_id is not loaded.
        """
        backend = self._get_backend(model_id)
        mro_names = getattr(backend, "_model_mro_names", None)
        if mro_names:
            from inference_model_manager.dispatch import list_actions_by_mro_names

            return list_actions_by_mro_names(mro_names)
        from inference_model_manager.dispatch import list_actions

        return list_actions(backend.model)

    def model_supports_stream_pipeline(self, model_id: str) -> bool:
        """Whether the loaded model runs a depth>1 stream pipeline.

        Args:
            model_id: Loaded model key.

        Returns:
            True when the model is loaded and pipelined, False otherwise.

        Raises:
            NotImplementedError: If the model is served by a non-direct backend.
        """
        supported = self.get_model_pipeline_depth(model_id) > 1

        return supported

    def get_model_pipeline_depth(self, model_id: str) -> int:
        """The model's stream pipeline depth.

        Args:
            model_id: Loaded model key.

        Returns:
            The depth, or 1 when the model is not loaded or not pipelined.

        Raises:
            NotImplementedError: If the model is served by a non-direct backend.
        """
        self._ensure_direct_backend(model_id)
        depth = self._stream_pipeline_depth(model_id)

        return depth

    def flush_model_stream_pipeline(self, model_id: str) -> Optional[List[Any]]:
        """Drain the model's in-flight pipeline frames.

        Args:
            model_id: Loaded model key.

        Returns:
            The finished detections of the in-flight frames, oldest first, or
            None when the model is not pipelined.

        Raises:
            NotImplementedError: If the model is served by a non-direct backend.
        """
        self._ensure_direct_backend(model_id)
        pipeline = self._stream_pipelines.get(model_id)
        if pipeline is None:
            return None

        flushed = pipeline.flush()

        return flushed

    def shutdown_model_stream_pipeline(self, model_id: str) -> None:
        """Stop the model's pipeline worker; a no-op when it has none.

        Args:
            model_id: Loaded model key.

        Raises:
            NotImplementedError: If the model is served by a non-direct backend.
        """
        self._ensure_direct_backend(model_id)
        pipeline = self._stream_pipelines.get(model_id)
        if pipeline is not None:
            pipeline.shutdown_pipeline()

        return None

    def _ensure_direct_backend(self, model_id: str) -> None:
        backend = self._backends.get(model_id)
        if backend is not None and getattr(backend, "model", None) is None:
            raise NotImplementedError(
                f"Stream pipelining is not implemented for the backend serving "
                f"'{model_id}'"
            )

        return None

    def _stream_pipeline_depth(self, model_id: str) -> int:
        pipeline = self._stream_pipelines.get(model_id)
        if pipeline is None:
            return 1

        return pipeline.pipeline_depth

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Snapshot of the full manager state.

        Non-blocking — never contends with inference.
        """
        gpu_info = self._gpu_memory_info()
        models = []

        with self._lifecycle_lock:
            backends_snapshot = list(self._backends.items())

        for model_id, backend in backends_snapshot:
            s = backend.stats()
            s["model_id"] = model_id
            # Route-resolution fields the MMP overlays on its stats; kept here
            # too so in-process consumers (ModelManagerGateway) see one shape.
            try:
                mro_names = getattr(backend, "_model_mro_names", None)
                if not mro_names:
                    model = getattr(backend, "model", None)
                    if model is not None:
                        mro_names = [cls.__name__ for cls in type(model).__mro__]
            except Exception:
                mro_names = None
            s["model_mro_names"] = mro_names
            try:
                s["class_names"] = backend.class_names
            except Exception:
                s["class_names"] = None
            try:
                s["key_points_classes"] = getattr(backend, "key_points_classes", None)
            except Exception:
                s["key_points_classes"] = None
            try:
                s["video_sampling"] = getattr(backend, "video_sampling", None)
            except Exception:
                s["video_sampling"] = None
            s["supports_confidence"] = getattr(backend, "supports_confidence", False)
            s["supports_observed_duration"] = getattr(
                backend, "supports_observed_duration", False
            )
            try:
                s["actions"] = self.get_supported_actions(model_id)
            except Exception:
                s["actions"] = {}
            s["stream_pipeline_depth"] = self._stream_pipeline_depth(model_id)
            for key in (
                "input_height",
                "input_width",
                "vram_bytes",
                "loaded_monotonic",
            ):
                s.setdefault(key, None)
            models.append(s)

        vram_values = [s["vram_bytes"] for s in models if s["vram_bytes"] is not None]
        total_vram_bytes = sum(vram_values) if vram_values else None

        return {
            "gpus": gpu_info,
            "models_loaded": self.loaded_models,
            "models": models,
            "total_vram_bytes": total_vram_bytes,
        }

    def model_stats(self, model_id: str) -> Dict[str, Any]:
        """Stats for a single model. Refreshes worker stats for backends that support it."""
        backend = self._get_backend(model_id)
        if hasattr(backend, "refresh_worker_stats"):
            backend.refresh_worker_stats(timeout_s=1.0)
        s = backend.stats()
        s["model_id"] = model_id
        return s

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_ready(self, model_id: str) -> bool:
        """Whether model_id is loaded and accepting requests."""
        backend = self._backends.get(model_id)
        return backend is not None and backend.is_accepting

    def health(self, model_id: str) -> str:
        """Health status for a model.

        Returns one of: 'not_loaded', 'loading', 'loaded', 'draining',
        'unhealthy'.
        """
        backend = self._backends.get(model_id)
        if backend is None:
            return BackendState.NOT_LOADED
        return backend.state

    def list_models(self) -> List[Dict[str, Any]]:
        """List all registered models with state, device, queue depth, health."""
        with self._lifecycle_lock:
            backends_snapshot = list(self._backends.items())

        result = []
        for model_id, backend in backends_snapshot:
            result.append(
                {
                    "model_id": model_id,
                    "state": backend.state,
                    "device": backend.device,
                    "is_accepting": backend.is_accepting,
                    "queue_depth": backend.queue_depth,
                    "worker_pid": backend.worker_pid,
                }
            )
        return result

    def get_backend(self, model_id: str) -> Optional[Backend]:
        """Return Backend for model_id, or None if not loaded."""
        return self._backends.get(model_id)

    def _get_backend(self, model_id: str) -> Backend:
        try:
            return self._backends[model_id]
        except KeyError:
            raise ModelNotLoadedError(f"Model '{model_id}' is not loaded") from None

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._backends

    def __len__(self) -> int:
        return len(self._backends)

    @property
    def loaded_models(self) -> List[str]:
        return [
            mid for mid, b in self._backends.items() if b.state == BackendState.LOADED
        ]

    def is_healthy(self, model_id: str) -> bool:
        backend = self._backends.get(model_id)
        if backend is None:
            return False
        try:
            return bool(backend.is_healthy)
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Close admission, drain in-flight work, then unload all models.

        Call this when the process is exiting. Unloading before the drain tore
        models out from under inference still running in the executor.
        """
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)

        with self._lifecycle_lock:
            model_ids = list(self._backends.keys())

        for model_id in model_ids:
            try:
                self.unload(model_id)
            except Exception:
                logger.warning(
                    "Error unloading '%s' during shutdown", model_id, exc_info=True
                )

        logger.info("ModelManager shut down")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _gpu_memory_info() -> List[Dict[str, Any]]:
        """Get per-GPU memory usage. Returns empty list if CUDA unavailable."""
        try:
            import torch

            if torch.cuda.is_available():
                gpus = []
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    gpus.append(
                        {
                            "device": f"cuda:{i}",
                            "name": props.name,
                            "total_mb": round(props.total_memory / 1024 / 1024, 1),
                            "allocated_mb": round(
                                torch.cuda.memory_allocated(i) / 1024 / 1024,
                                1,
                            ),
                            "reserved_mb": round(
                                torch.cuda.memory_reserved(i) / 1024 / 1024,
                                1,
                            ),
                        }
                    )
                return gpus
        except Exception:
            pass
        return []
