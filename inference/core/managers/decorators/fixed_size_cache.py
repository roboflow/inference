import gc
from collections import deque
from threading import Lock
from time import monotonic
from typing import Any, Dict, List, Optional

from inference.core import logger
from inference.core.entities.requests.inference import InferenceRequest
from inference.core.entities.responses.inference import InferenceResponse
from inference.core.env import (
    DISK_CACHE_CLEANUP,
    HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT,
    MEMORY_FREE_THRESHOLD,
    MODELS_CACHE_AUTH_ENABLED,
    NEW_MODEL_EVICTION_GRACE_SECONDS,
    OFFLINE_MODE,
    USE_INFERENCE_MODELS,
)
from inference.core.exceptions import (
    ModelManagerLockAcquisitionError,
    RoboflowAPINotAuthorizedError,
)
from inference.core.managers.base import Model, ModelManager, acquire_with_timeout
from inference.core.managers.decorators.base import ModelManagerDecorator
from inference.core.managers.entities import ModelDescription
from inference.core.managers.model_load_collector import request_model_ids
from inference.core.models.embeddings import model_cache_key
from inference.core.registries.roboflow import (
    ModelEndpointType,
    _check_if_api_key_has_access_to_model,
)


class WithFixedSizeCache(ModelManagerDecorator):
    def __init__(self, model_manager: ModelManager, max_size: int = 8):
        """Cache decorator, models will be evicted based on the last utilization (`.infer` call). Internally, a [double-ended queue](https://docs.python.org/3/library/collections.html#collections.deque) is used to keep track of model utilization.

        Args:
            model_manager (ModelManager): Instance of a ModelManager.
            max_size (int, optional): Max number of models at the same time. Defaults to 8.
        """
        super().__init__(model_manager)
        self.max_size = max_size
        self._key_queue = deque(self.model_manager.keys())
        self._queue_lock = Lock()
        self._pinned_models: set = set()
        # A model that a request loads, or loaded and did not use yet, is not evicted
        # (see _protected_from_eviction): its id is in the queue before its load ends.
        # Only a full cache with nothing else to evict gives up its oldest unused model
        # (see _evict_oldest_unused_model), so unused models do not pile up past max_size.
        self._protection_lock = Lock()
        self._loading_models: Dict[str, int] = {}
        self._unused_until: Dict[str, float] = {}

    def pin_model(self, model_id: str) -> None:
        """Mark a model as pinned so it won't be evicted by the LRU cache.

        Pinned models (typically preloaded models) are protected from eviction
        when the cache is full or under memory pressure.
        """
        self._pinned_models.add(model_id)
        logger.debug(f"Model '{model_id}' pinned — will not be evicted from cache.")

    def add_model(
        self,
        model_id: str,
        api_key: str,
        model_id_alias: Optional[str] = None,
        endpoint_type: ModelEndpointType = ModelEndpointType.ORT,
        countinference: Optional[bool] = None,
        service_secret: Optional[str] = None,
        required_capabilities: Optional[List[str]] = None,
        output_type: str = "feature_vector",
    ) -> None:
        """Adds a model to the manager and evicts the least recently used if the cache is full.

        Args:
            model_id (str): The identifier of the model.
            model (Model): The model instance.
            endpoint_type (ModelEndpointType, optional): The endpoint type to use for the model.
        """
        if MODELS_CACHE_AUTH_ENABLED and not OFFLINE_MODE:
            if not _check_if_api_key_has_access_to_model(
                api_key=api_key,
                model_id=model_id,
                endpoint_type=endpoint_type,
                countinference=countinference,
                service_secret=service_secret,
            ):
                raise RoboflowAPINotAuthorizedError(
                    f"API key does not have access to model {model_id}"
                )

        queue_id = self._resolve_queue_id(
            model_id=model_id, model_id_alias=model_id_alias
        )
        queue_id = model_cache_key(queue_id, required_capabilities, output_type)
        ids_collector = request_model_ids.get(None)
        if ids_collector is not None:
            ids_collector.add(queue_id)
        if queue_id in self:
            logger.debug(
                f"Detected {queue_id} in WithFixedSizeCache models queue -> marking as most recently used."
            )
            self._refresh_model_position_in_a_queue(model_id=queue_id, used=False)
            self.model_manager.record_request_metadata(
                model_id=queue_id,
                original_model_id=model_id,
                model_id_alias=model_id_alias,
            )
            return None

        logger.debug(f"Current capacity of ModelManager: {len(self)}/{self.max_size}")
        with acquire_with_timeout(
            lock=self._queue_lock, timeout=HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT
        ) as acquired:
            if not acquired:
                raise ModelManagerLockAcquisitionError(
                    "Could not acquire lock on Model Manager state to add model from active models queue."
                )
            cache_full = len(self) >= self.max_size
            memory_pressure = MEMORY_FREE_THRESHOLD and self.memory_pressure_detected()
            while self._key_queue and (cache_full or memory_pressure):
                # To prevent flapping around the threshold, remove up to 3 models to make some space.
                if not self._key_queue:
                    logger.error(
                        "Tried to remove model from cache even though key queue is already empty! "
                        "(max_size: %s, len(self): %s, MEMORY_FREE_THRESHOLD: %s)",
                        self.max_size,
                        len(self),
                        MEMORY_FREE_THRESHOLD,
                    )
                    break
                eviction_reason = "cache_full" if cache_full else "memory_pressure"
                evicted_count = 0
                skipped_pinned = []
                while evicted_count < 3 and self._key_queue:
                    to_remove_model_id = self._key_queue.popleft()
                    if (
                        to_remove_model_id in self._pinned_models
                        or self._protected_from_eviction(to_remove_model_id)
                    ):
                        skipped_pinned.append(to_remove_model_id)
                        continue
                    super().remove(
                        to_remove_model_id, delete_from_disk=DISK_CACHE_CLEANUP
                    )  # LRU model overflow cleanup may or maynot need the weights removed from disk
                    logger.info(
                        "Model evicted from cache: model_id=%s, reason=%s, "
                        "loaded_models=%d, max_active_models=%d, "
                        "memory_free_threshold=%s, evicted_to_make_room_for=%s",
                        to_remove_model_id,
                        eviction_reason,
                        len(self),
                        self.max_size,
                        MEMORY_FREE_THRESHOLD,
                        queue_id,
                    )
                    evicted_count += 1
                # Put pinned models back at the front of the queue
                for mid in reversed(skipped_pinned):
                    self._key_queue.appendleft(mid)
                if evicted_count == 0 and cache_full:
                    evicted_count = self._evict_oldest_unused_model(
                        to_make_room_for=queue_id
                    )
                if evicted_count == 0:
                    logger.warning(
                        "Cannot free model cache space — all remaining models are pinned (preloaded), "
                        "loading or not used yet. Proceeding with cache exceeding max_size."
                    )
                    break
                gc.collect()
                cache_full = len(self) >= self.max_size
                memory_pressure = (
                    MEMORY_FREE_THRESHOLD and self.memory_pressure_detected()
                )
            logger.debug(f"Marking new model {queue_id} as most recently used.")
            self._key_queue.append(queue_id)
            self._mark_loading(queue_id)
        loaded = False
        try:
            result = super().add_model(
                model_id,
                api_key,
                model_id_alias=model_id_alias,
                endpoint_type=endpoint_type,
                countinference=countinference,
                service_secret=service_secret,
                **(
                    {
                        "required_capabilities": required_capabilities,
                        "output_type": output_type,
                    }
                    if required_capabilities
                    else {}
                ),
            )
            loaded = True
            return result
        except Exception as error:
            logger.debug(
                f"Could not initialise model {queue_id}. Removing from WithFixedSizeCache models queue."
            )
            with acquire_with_timeout(
                lock=self._queue_lock, timeout=HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT
            ) as acquired:
                if not acquired:
                    raise ModelManagerLockAcquisitionError(
                        "Could not acquire lock on Model Manager state to remove model from active models queue."
                    )
                self._safe_remove_model_from_queue(queue_id)
            raise error
        finally:
            self._end_loading(queue_id, loaded=loaded)

    def clear(self) -> None:
        """Removes all models from the manager.

        Cached weights are deleted from disk only when ``DISK_CACHE_CLEANUP``
        is enabled, so a persistent model cache survives ``/model/clear``.
        """
        for model_id in list(self.keys()):
            self.remove(model_id, delete_from_disk=DISK_CACHE_CLEANUP)

    def remove(self, model_id: str, delete_from_disk: bool = True) -> Model:
        with acquire_with_timeout(
            lock=self._queue_lock, timeout=HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT
        ) as acquired:
            if not acquired:
                raise ModelManagerLockAcquisitionError(
                    "Could not acquire lock on Model Manager state to remove model from active models queue."
                )
            self._safe_remove_model_from_queue(model_id=model_id)
            with self._protection_lock:
                self._unused_until.pop(model_id, None)
        return super().remove(model_id, delete_from_disk=delete_from_disk)

    async def infer_from_request(
        self, model_id: str, request: InferenceRequest, **kwargs
    ) -> InferenceResponse:
        """Processes a complete inference request and updates the cache.

        Args:
            model_id (str): The identifier of the model.
            request (InferenceRequest): The request to process.

        Returns:
            InferenceResponse: The response from the inference.
        """
        self._refresh_model_position_in_a_queue(model_id=model_id)
        return await super().infer_from_request(model_id, request, **kwargs)

    def infer_from_request_sync(
        self, model_id: str, request: InferenceRequest, **kwargs
    ) -> InferenceResponse:
        """Processes a complete inference request and updates the cache.

        Args:
            model_id (str): The identifier of the model.
            request (InferenceRequest): The request to process.

        Returns:
            InferenceResponse: The response from the inference.
        """
        self._refresh_model_position_in_a_queue(model_id=model_id)
        return super().infer_from_request_sync(model_id, request, **kwargs)

    def run_tensor_native_inference(self, model_id: str, **kwargs) -> Any:
        self._refresh_model_position_in_a_queue(model_id=model_id)
        return super().run_tensor_native_inference(model_id, **kwargs)

    def run_tensor_native_embeddings(self, model_id: str, **kwargs) -> dict:
        """Generate embeddings and keep the active model in the cache.

        Args:
            model_id: Capability-specific model registration key.
            **kwargs: Native images and embedding options.

        Returns:
            Batched embedding tensor and compatibility metadata.
        """
        self._refresh_model_position_in_a_queue(model_id=model_id)
        result = super().run_tensor_native_embeddings(model_id, **kwargs)

        return result

    def infer_only(self, model_id: str, request, img_in, img_dims, batch_size=None):
        """Performs only the inference part of a request and updates the cache.

        Args:
            model_id (str): The identifier of the model.
            request: The request to process.
            img_in: Input image.
            img_dims: Image dimensions.
            batch_size (int, optional): Batch size.

        Returns:
            Response from the inference-only operation.
        """
        self._refresh_model_position_in_a_queue(model_id=model_id)
        return super().infer_only(model_id, request, img_in, img_dims, batch_size)

    def preprocess(self, model_id: str, request):
        """Processes the preprocessing part of a request and updates the cache.

        Args:
            model_id (str): The identifier of the model.
            request (InferenceRequest): The request to preprocess.
        """
        self._refresh_model_position_in_a_queue(model_id=model_id)
        return super().preprocess(model_id, request)

    def describe_models(self) -> List[ModelDescription]:
        return self.model_manager.describe_models()

    def _resolve_queue_id(
        self, model_id: str, model_id_alias: Optional[str] = None
    ) -> str:
        return model_id if model_id_alias is None else model_id_alias

    def _refresh_model_position_in_a_queue(
        self, model_id: str, used: bool = True
    ) -> None:
        with acquire_with_timeout(
            lock=self._queue_lock, timeout=HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT
        ) as acquired:
            if not acquired:
                raise ModelManagerLockAcquisitionError(
                    "Could not acquire lock on Model Manager state to refresh model position in active models queue."
                )
            if not used and model_id in self._key_queue:
                self._keep_until_first_use(model_id)
            self._safe_remove_model_from_queue(model_id=model_id)
            self._key_queue.append(model_id)
            if used:
                with self._protection_lock:
                    self._unused_until.pop(model_id, None)

    def _mark_loading(self, model_id: str) -> None:
        if NEW_MODEL_EVICTION_GRACE_SECONDS <= 0:
            return None
        with self._protection_lock:
            self._loading_models[model_id] = self._loading_models.get(model_id, 0) + 1

    def _end_loading(self, model_id: str, loaded: bool) -> None:
        if loaded and NEW_MODEL_EVICTION_GRACE_SECONDS > 0:
            with acquire_with_timeout(
                lock=self._queue_lock, timeout=HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT
            ) as acquired:
                # A slow eviction can hold the lock for longer than this waits. The model
                # still needs its protection then: that eviction may look at it next.
                if model_id in (self._key_queue if acquired else self):
                    self._keep_until_first_use(model_id)
        with self._protection_lock:
            count = self._loading_models.get(model_id, 0) - 1
            if count > 0:
                self._loading_models[model_id] = count
            else:
                self._loading_models.pop(model_id, None)

    def _keep_until_first_use(self, model_id: str) -> None:
        """Protects a loaded model. Callers hold the queue lock and check that it is in the queue.

        A removal takes the model out of the queue and drops its record under the same lock,
        so a removed model gets no new record.
        """
        if NEW_MODEL_EVICTION_GRACE_SECONDS <= 0:
            return None
        with self._protection_lock:
            self._unused_until[model_id] = (
                monotonic() + NEW_MODEL_EVICTION_GRACE_SECONDS
            )

    def _protected_from_eviction(self, model_id: str) -> bool:
        """True while a request loads the model, and after the load until its first use.

        The id of a new model enters the queue before its load ends, so the eviction of another
        request's add_model could pick it. Its removal then waits for the model lock and drops
        the model just after the load, and the request that loaded it gets InferenceModelNotFound.
        The time after the load is bounded by NEW_MODEL_EVICTION_GRACE_SECONDS, so a model that
        is never used does not stay protected. A full cache can end it earlier, see
        _evict_oldest_unused_model.
        """
        with self._protection_lock:
            if self._loading_models.get(model_id, 0) > 0:
                return True
            until = self._unused_until.get(model_id)
            if until is None:
                return False
            if monotonic() < until:
                return True
            del self._unused_until[model_id]
            return False

    def _evict_oldest_unused_model(self, to_make_room_for: str) -> int:
        """Evicts the oldest loaded model that waits for its first use. Returns the number evicted.

        For a full cache in which nothing else can be evicted; the caller holds the queue lock.
        Models that are loading or pinned stay. The newest unused model stays too, because its
        request is the most likely one to be about to use it, so a cache with room for only one
        evictable model can hold one model above max_size.
        """
        with self._protection_lock:
            unused = [
                model_id
                for model_id in self._key_queue
                if model_id in self._unused_until
                and model_id not in self._loading_models
                and model_id not in self._pinned_models
            ]
            if len(unused) < 2:
                return 0
            oldest = unused[0]
            del self._unused_until[oldest]
        self._key_queue.remove(oldest)
        super().remove(oldest, delete_from_disk=DISK_CACHE_CLEANUP)
        logger.info(
            "Unused model evicted from cache: model_id=%s, reason=cache_full, "
            "loaded_models=%d, max_active_models=%d, evicted_to_make_room_for=%s",
            oldest,
            len(self),
            self.max_size,
            to_make_room_for,
        )
        return 1

    def _safe_remove_model_from_queue(self, model_id: str) -> None:
        try:
            while model_id in self._key_queue:
                self._key_queue.remove(model_id)
        except ValueError:
            logger.warning(
                f"Could not successfully purge model {model_id} from  WithFixedSizeCache models queue - "
                f"model id not found."
            )

    def memory_pressure_detected(self) -> bool:
        return_boolean = False
        try:
            import torch

            if torch.cuda.is_available():
                free_memory, total_memory = torch.cuda.mem_get_info()
                return_boolean = (
                    float(free_memory / total_memory) < MEMORY_FREE_THRESHOLD
                )
                if return_boolean and USE_INFERENCE_MODELS:
                    # we only enable this under condition that USE_INFERENCE_MODELS is True
                    # and we are about to remove a model
                    # just to make sure we are not flapping around the threshold for no reason
                    torch.cuda.empty_cache()
                    free_memory, total_memory = torch.cuda.mem_get_info()
                    return_boolean = (
                        float(free_memory / total_memory) < MEMORY_FREE_THRESHOLD
                    )
                logger.debug(
                    f"Free memory: {free_memory}, Total memory: {total_memory}, threshold: {MEMORY_FREE_THRESHOLD}, return_boolean: {return_boolean}"
                )
            # TODO: Add memory calculation for other non-CUDA devices
        except Exception as e:
            logger.error(
                f"Failed to check CUDA memory pressure: {e}, returning {return_boolean}"
            )
        return return_boolean
