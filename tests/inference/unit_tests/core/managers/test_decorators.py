from queue import Queue
from threading import Event, Lock, Thread, current_thread
from typing import Callable, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from inference.core.managers import base as base_module
from inference.core.managers.base import ModelManager
from inference.core.managers.decorators import fixed_size_cache
from inference.core.managers.decorators.base import ModelManagerDecorator
from inference.core.managers.decorators.fixed_size_cache import WithFixedSizeCache
from inference.core.managers.decorators.locked_load import (
    LockedLoadModelManagerDecorator,
)
from inference.core.managers.model_load_collector import (
    RequestModelIds,
    current_request_path,
    request_model_ids,
)
from inference.core.models.embeddings import model_cache_key

MODEL_ID = "some/1"
ALIAS_ID = "alias/1"
THREAD_TIMEOUT = 2.0
MUTATION_ORDER_OBSERVATION_TIMEOUT = 0.2


class _ObservableLock:
    def __init__(
        self, acquisition_attempts: Queue, observed_thread_name: str = "add-model"
    ) -> None:
        self._lock = Lock()
        self._acquisition_attempts = acquisition_attempts
        self._observed_thread_name = observed_thread_name

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if current_thread().name == self._observed_thread_name:
            self._acquisition_attempts.put("model-lock")
        if not blocking:
            return self._lock.acquire(blocking=False)
        if timeout == -1:
            return self._lock.acquire()
        return self._lock.acquire(timeout=timeout)

    def release(self) -> None:
        self._lock.release()


def _start_thread(
    *, name: str, target: Callable[[], None], errors: List[BaseException]
) -> Thread:
    def run() -> None:
        try:
            target()
        except BaseException as error:
            errors.append(error)

    thread = Thread(name=name, target=run)
    thread.start()
    return thread


def _wait(event: Event, message: str) -> None:
    assert event.wait(timeout=THREAD_TIMEOUT), message


def _join_threads(threads: List[Thread]) -> None:
    for thread in threads:
        thread.join(timeout=THREAD_TIMEOUT)
        assert not thread.is_alive(), f"Thread {thread.name} did not finish"


def _assert_quiescent_model_entry(model_manager: ModelManager, model_id: str) -> None:
    assert model_id in model_manager.models()
    assert model_manager._model_lock_entries[model_id].users == 0


def test_model_manager_decorator_records_request_metadata_for_warm_model() -> None:
    model_manager = ModelManager(model_registry=MagicMock())
    model_manager._models = {"sam3/sam3_final": MagicMock()}
    decorator = ModelManagerDecorator(model_manager)
    request_path_token = current_request_path.set("/sam3/concept_segment")
    ids = RequestModelIds()
    ids_token = request_model_ids.set(ids)

    try:
        decorator.add_model(
            model_id="some/1",
            api_key="key",
            model_id_alias="sam3/sam3_final",
        )
    finally:
        request_model_ids.reset(ids_token)
        current_request_path.reset(request_path_token)

    [description] = model_manager.describe_models()
    assert description.model_id == "sam3/sam3_final"
    assert description.request_aliases == ["some/1"]
    assert description.request_paths == ["/sam3/concept_segment"]
    assert ids.get_ids() == {"sam3/sam3_final"}


def test_model_manager_decorator_loads_alias_when_canonical_model_is_warm() -> None:
    model_manager = ModelManager(model_registry=MagicMock())
    model_manager._models = {"coco-pose-detection/1": MagicMock()}
    decorator = ModelManagerDecorator(model_manager)

    decorator.add_model(
        model_id="coco-pose-detection/1",
        api_key="key",
        model_id_alias="yolov8n-pose-640",
    )

    # The request is served under the alias, so the alias must be a loaded key.
    assert "yolov8n-pose-640" in model_manager
    assert model_manager["yolov8n-pose-640"] is not None
    model_manager.model_registry.get_model.assert_called_once()
    assert (
        model_manager.model_registry.get_model.call_args.args[0] == "yolov8n-pose-640"
    )


def test_fixed_size_cache_serves_alias_after_canonical_model_request() -> None:
    model_manager = ModelManager(model_registry=MagicMock())
    decorator = WithFixedSizeCache(model_manager, max_size=8)

    decorator.add_model(model_id="coco-pose-detection/1", api_key="key")
    decorator.add_model(
        model_id="coco-pose-detection/1",
        api_key="key",
        model_id_alias="yolov8n-pose-640",
    )

    assert set(model_manager.keys()) == {"coco-pose-detection/1", "yolov8n-pose-640"}
    assert decorator["yolov8n-pose-640"] is not None


def test_model_manager_decorator_exposes_owned_artifact_cache() -> None:
    artifact_cache = MagicMock()
    model_manager = ModelManager(
        model_registry=MagicMock(),
        content_addressed_artifact_cache=artifact_cache,
    )

    decorator = ModelManagerDecorator(model_manager)

    assert decorator.content_addressed_artifact_cache is artifact_cache


def test_fixed_size_cache_records_request_metadata_for_warm_model() -> None:
    model_manager = ModelManager(model_registry=MagicMock())
    model_manager._models = {"sam3/sam3_interactive": MagicMock()}
    decorator = WithFixedSizeCache(model_manager, max_size=8)
    token = current_request_path.set("/sam3/embed_image")

    try:
        decorator.add_model(
            model_id="sam3/sam3_final",
            api_key="key",
            model_id_alias="sam3/sam3_interactive",
        )
        decorator.add_model(
            model_id="sam3/sam3_final",
            api_key="key",
            model_id_alias="sam3/sam3_interactive",
        )
    finally:
        current_request_path.reset(token)

    [description] = model_manager.describe_models()
    assert description.model_id == "sam3/sam3_interactive"
    assert description.request_aliases == ["sam3/sam3_final"]
    assert description.request_paths == ["/sam3/embed_image"]


def test_fixed_size_cache_skips_online_authorization_in_offline_mode() -> None:
    model_manager = ModelManager(model_registry=MagicMock())
    decorator = WithFixedSizeCache(model_manager, max_size=8)

    with patch.object(
        fixed_size_cache,
        "MODELS_CACHE_AUTH_ENABLED",
        True,
    ), patch.object(
        fixed_size_cache,
        "OFFLINE_MODE",
        True,
    ), patch.object(
        fixed_size_cache,
        "_check_if_api_key_has_access_to_model",
    ) as access_check_mock:
        decorator.add_model(model_id="some/1", api_key="key")

    access_check_mock.assert_not_called()
    assert "some/1" in model_manager.models()


def test_nested_decorators_refresh_native_embedding_model_cache() -> None:
    embedding_key = model_cache_key("some/1", ["image_embeddings"], "logits")
    model = MagicMock()
    result = {"embeddings": object(), "embedding_info": {"output_type": "logits"}}
    model.run_tensor_native_embeddings.return_value = result
    base_manager = ModelManager(model_registry=MagicMock())
    base_manager._models = {embedding_key: model, "other/1": MagicMock()}
    decorator = WithFixedSizeCache(
        LockedLoadModelManagerDecorator(base_manager), max_size=2
    )
    images = [object()]

    actual = decorator.run_tensor_native_embeddings(
        model_id=embedding_key,
        images=images,
        output_type="logits",
        input_color_format="rgb",
    )

    assert actual is result
    assert list(decorator._key_queue) == ["other/1", embedding_key]
    model.run_tensor_native_embeddings.assert_called_once_with(
        images=images, output_type="logits", input_color_format="rgb"
    )


def test_nested_decorators_record_request_metadata_for_warm_model() -> None:
    base_manager = ModelManager(model_registry=MagicMock())
    base_manager._models = {"some/1": MagicMock()}
    decorator = WithFixedSizeCache(
        LockedLoadModelManagerDecorator(base_manager), max_size=8
    )
    path_token = current_request_path.set("/infer/object_detection")
    ids = RequestModelIds()
    ids_token = request_model_ids.set(ids)

    try:
        decorator.add_model(model_id="some/1", api_key="key")
    finally:
        request_model_ids.reset(ids_token)
        current_request_path.reset(path_token)

    [description] = base_manager.describe_models()
    assert description.model_id == "some/1"
    assert description.request_aliases == []
    assert description.request_paths == ["/infer/object_detection"]
    assert ids.get_ids() == {"some/1"}


@pytest.mark.parametrize(
    "decorate",
    [
        pytest.param(ModelManagerDecorator, id="base-decorator"),
        pytest.param(
            lambda manager: WithFixedSizeCache(manager, max_size=8),
            id="fixed-size-cache",
        ),
    ],
)
@pytest.mark.parametrize("alias", [None, ALIAS_ID])
@pytest.mark.parametrize(
    "capabilities,output_type",
    [
        (None, "feature_vector"),
        (["image_embeddings"], "feature_vector"),
        (["image_embeddings"], "logits"),
    ],
)
def test_warm_add_preserves_an_established_remove_mutation_order(
    monkeypatch: pytest.MonkeyPatch,
    decorate: Callable[[ModelManager], ModelManagerDecorator],
    alias: Optional[str],
    capabilities: Optional[List[str]],
    output_type: str,
) -> None:
    resolved_id = model_cache_key(alias or MODEL_ID, capabilities, output_type)
    removal_started = Event()
    removal_finished = Event()
    allow_removal_to_finish = Event()
    add_returned = Event()
    add_progress: Queue = Queue()

    class LoadedModel:
        task_type = "loaded"

        def clear_cache(self, delete_from_disk: bool = True) -> None:
            removal_started.set()
            if not allow_removal_to_finish.wait(timeout=THREAD_TIMEOUT):
                raise AssertionError("Test did not release model removal")

    class ReplacementModel:
        task_type = "replacement"

        def infer_embeddings_from_request(self, request):
            return None

        def __init__(self, **kwargs) -> None:
            pass

    model_registry = MagicMock()
    model_registry.get_model.return_value = ReplacementModel
    base_manager = ModelManager(
        model_registry=model_registry,
        models={resolved_id: LoadedModel()},
    )
    manager = decorate(base_manager)
    original_record_request_metadata = base_manager.record_request_metadata

    def record_request_metadata(*args, **kwargs) -> None:
        if current_thread().name == "add-model":
            add_progress.put("metadata")
        original_record_request_metadata(*args, **kwargs)

    monkeypatch.setattr(
        base_manager, "record_request_metadata", record_request_metadata
    )
    monkeypatch.setattr(
        base_module,
        "Lock",
        lambda: _ObservableLock(acquisition_attempts=add_progress),
    )
    monkeypatch.setattr(base_module, "_get_cuda_memory_allocated", lambda: None)
    monkeypatch.setattr(base_module, "try_releasing_cuda_memory", lambda: None)

    remove_errors: List[BaseException] = []
    add_errors: List[BaseException] = []

    def remove_model() -> None:
        try:
            manager.remove(resolved_id)
        finally:
            removal_finished.set()

    def add_model() -> None:
        manager.add_model(
            MODEL_ID,
            "api-key",
            model_id_alias=alias,
            required_capabilities=capabilities,
            output_type=output_type,
        )
        add_returned.set()

    threads = [
        _start_thread(
            name="remove-model",
            target=remove_model,
            errors=remove_errors,
        )
    ]
    try:
        _wait(removal_started, "remove() did not start clearing the loaded model")
        threads.append(
            _start_thread(
                name="add-model",
                target=add_model,
                errors=add_errors,
            )
        )
        add_progress.get(timeout=THREAD_TIMEOUT)
        assert not add_returned.wait(timeout=MUTATION_ORDER_OBSERVATION_TIMEOUT)
        assert not removal_finished.is_set()
    finally:
        allow_removal_to_finish.set()
        _join_threads(threads)

    assert remove_errors == []
    assert add_errors == []
    assert removal_finished.is_set()
    assert add_returned.is_set()
    assert isinstance(base_manager.models()[resolved_id], ReplacementModel)
    assert model_registry.get_model.call_count == 1
    _assert_quiescent_model_entry(base_manager, resolved_id)
    if isinstance(manager, WithFixedSizeCache):
        assert list(manager._key_queue) == [resolved_id]


@pytest.mark.parametrize("operation", ["remove", "evict"])
def test_fixed_size_cache_restores_queue_when_model_removal_fails(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    class FailingRemovalModel:
        task_type = "test"

        def clear_cache(self, delete_from_disk: bool = True) -> None:
            raise RuntimeError("model removal failed")

    loaded_model = FailingRemovalModel()
    base_manager = ModelManager(
        model_registry=MagicMock(), models={MODEL_ID: loaded_model}
    )
    manager = WithFixedSizeCache(base_manager, max_size=1)
    monkeypatch.setattr(base_module, "try_releasing_cuda_memory", lambda: None)

    with pytest.raises(RuntimeError, match="model removal failed"):
        if operation == "remove":
            manager.remove(MODEL_ID)
        else:
            manager.add_model("other/1", "api-key")

    assert base_manager.models() == {MODEL_ID: loaded_model}
    assert list(manager._key_queue) == [MODEL_ID]
    _assert_quiescent_model_entry(base_manager, MODEL_ID)


def test_fixed_size_cache_failed_direct_remove_preserves_exact_lru_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_ids = ["older/1", MODEL_ID, "newer/1"]

    class LoadedModel:
        task_type = "test"

        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def clear_cache(self, delete_from_disk: bool = True) -> None:
            if self.model_id == MODEL_ID:
                raise RuntimeError("model removal failed")

    loaded_models = {model_id: LoadedModel(model_id=model_id) for model_id in model_ids}
    base_manager = ModelManager(model_registry=MagicMock(), models=loaded_models)
    manager = WithFixedSizeCache(base_manager, max_size=8)
    monkeypatch.setattr(base_module, "try_releasing_cuda_memory", lambda: None)

    with pytest.raises(RuntimeError, match="model removal failed"):
        manager.remove(MODEL_ID)

    assert base_manager.models() == loaded_models
    assert list(manager._key_queue) == model_ids
    _assert_quiescent_model_entry(base_manager, MODEL_ID)


def test_fixed_size_cache_failed_eviction_restores_skipped_pinned_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_ids = ["pinned-a/1", "pinned-b/1", MODEL_ID, "resident/1"]

    class LoadedModel:
        task_type = "test"

        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def clear_cache(self, delete_from_disk: bool = True) -> None:
            if self.model_id == MODEL_ID:
                raise RuntimeError("model eviction failed")

    loaded_models = {model_id: LoadedModel(model_id=model_id) for model_id in model_ids}
    base_manager = ModelManager(model_registry=MagicMock(), models=loaded_models)
    manager = WithFixedSizeCache(base_manager, max_size=len(model_ids))
    manager.pin_model("pinned-a/1")
    manager.pin_model("pinned-b/1")
    monkeypatch.setattr(base_module, "try_releasing_cuda_memory", lambda: None)

    with pytest.raises(RuntimeError, match="model eviction failed"):
        manager.add_model("new/1", "api-key")

    assert base_manager.models() == loaded_models
    assert list(manager._key_queue) == model_ids
    _assert_quiescent_model_entry(base_manager, MODEL_ID)


def test_fixed_size_cache_failed_multi_eviction_keeps_only_registered_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_ids = ["evicted/1", MODEL_ID, "resident/1"]
    cleared_models = []

    class LoadedModel:
        task_type = "test"

        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def clear_cache(self, delete_from_disk: bool = True) -> None:
            cleared_models.append(self.model_id)
            if self.model_id == MODEL_ID:
                raise RuntimeError("second eviction failed")

    loaded_models = {model_id: LoadedModel(model_id=model_id) for model_id in model_ids}
    base_manager = ModelManager(model_registry=MagicMock(), models=loaded_models)
    manager = WithFixedSizeCache(base_manager, max_size=len(model_ids))
    monkeypatch.setattr(base_module, "try_releasing_cuda_memory", lambda: None)

    with pytest.raises(RuntimeError, match="second eviction failed"):
        manager.add_model("new/1", "api-key")

    assert cleared_models == ["evicted/1", MODEL_ID]
    assert set(base_manager.models()) == {MODEL_ID, "resident/1"}
    assert list(manager._key_queue) == [MODEL_ID, "resident/1"]
    assert "evicted/1" not in base_manager._model_lock_entries
    _assert_quiescent_model_entry(base_manager, MODEL_ID)


def test_fixed_size_cache_keeps_one_queue_entry_for_concurrent_cold_adds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initialization_started = Event()
    allow_initialization_to_finish = Event()
    second_add_lock_attempts: Queue = Queue()

    class BlockingModel:
        task_type = "test"

        def __init__(self, **kwargs) -> None:
            initialization_started.set()
            if not allow_initialization_to_finish.wait(timeout=THREAD_TIMEOUT):
                raise AssertionError("Test did not release model initialization")

    model_registry = MagicMock()
    model_registry.get_model.return_value = BlockingModel
    base_manager = ModelManager(model_registry=model_registry)
    manager = WithFixedSizeCache(base_manager, max_size=8)
    monkeypatch.setattr(
        base_module,
        "Lock",
        lambda: _ObservableLock(
            acquisition_attempts=second_add_lock_attempts,
            observed_thread_name="second-add",
        ),
    )
    monkeypatch.setattr(base_module, "_get_cuda_memory_allocated", lambda: None)

    errors: List[BaseException] = []
    threads = [
        _start_thread(
            name="first-add",
            target=lambda: manager.add_model(MODEL_ID, "api-key"),
            errors=errors,
        )
    ]
    try:
        _wait(initialization_started, "The first model load did not start")
        threads.append(
            _start_thread(
                name="second-add",
                target=lambda: manager.add_model(MODEL_ID, "api-key"),
                errors=errors,
            )
        )
        second_add_lock_attempts.get(timeout=THREAD_TIMEOUT)
    finally:
        allow_initialization_to_finish.set()
        _join_threads(threads)

    assert errors == []
    assert model_registry.get_model.call_count == 1
    assert MODEL_ID in base_manager.models()
    assert list(manager._key_queue) == [MODEL_ID]
    _assert_quiescent_model_entry(base_manager, MODEL_ID)


def test_fixed_size_cache_loads_and_tracks_the_resolved_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Model:
        task_type = "test"

        def __init__(self, model_id: str = MODEL_ID, **kwargs) -> None:
            self.model_id = model_id

    model_registry = MagicMock()
    model_registry.get_model.return_value = Model
    base_manager = ModelManager(
        model_registry=model_registry,
        models={MODEL_ID: Model()},
    )
    manager = WithFixedSizeCache(base_manager, max_size=8)
    monkeypatch.setattr(base_module, "_get_cuda_memory_allocated", lambda: None)

    manager.add_model(MODEL_ID, "api-key", model_id_alias=ALIAS_ID)

    assert set(base_manager.models()) == {MODEL_ID, ALIAS_ID}
    assert list(manager._key_queue) == [MODEL_ID, ALIAS_ID]
    model_registry.get_model.assert_called_once()
    _assert_quiescent_model_entry(base_manager, ALIAS_ID)


def test_fixed_size_cache_eviction_and_reload_keep_registry_and_queue_consistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eviction_started = Event()
    allow_eviction_to_finish = Event()
    reload_lock_attempts: Queue = Queue()

    class LoadedModel:
        task_type = "loaded"

        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def clear_cache(self, delete_from_disk: bool = True) -> None:
            if self.model_id == MODEL_ID:
                eviction_started.set()
                if not allow_eviction_to_finish.wait(timeout=THREAD_TIMEOUT):
                    raise AssertionError("Test did not release cache eviction")

    class ReplacementModel:
        task_type = "replacement"

        def __init__(self, model_id: str, **kwargs) -> None:
            self.model_id = model_id

    model_registry = MagicMock()
    model_registry.get_model.return_value = ReplacementModel
    base_manager = ModelManager(
        model_registry=model_registry,
        models={
            MODEL_ID: LoadedModel(MODEL_ID),
            "resident/1": LoadedModel("resident/1"),
        },
    )
    manager = WithFixedSizeCache(base_manager, max_size=2)
    monkeypatch.setattr(
        base_module,
        "Lock",
        lambda: _ObservableLock(
            acquisition_attempts=reload_lock_attempts,
            observed_thread_name="reload-evicted-model",
        ),
    )
    monkeypatch.setattr(base_module, "_get_cuda_memory_allocated", lambda: None)
    monkeypatch.setattr(base_module, "try_releasing_cuda_memory", lambda: None)

    errors: List[BaseException] = []
    threads = [
        _start_thread(
            name="evict-model",
            target=lambda: manager.add_model("new/1", "api-key"),
            errors=errors,
        )
    ]
    try:
        _wait(eviction_started, "Adding the new model did not start eviction")
        threads.append(
            _start_thread(
                name="reload-evicted-model",
                target=lambda: manager.add_model(MODEL_ID, "api-key"),
                errors=errors,
            )
        )
        reload_lock_attempts.get(timeout=THREAD_TIMEOUT)
    finally:
        allow_eviction_to_finish.set()
        _join_threads(threads)

    assert errors == []
    assert set(base_manager.models()) == {MODEL_ID, "new/1"}
    assert len(manager._key_queue) == 2
    assert set(manager._key_queue) == set(base_manager.models())
    assert model_registry.get_model.call_count == 2
    assert set(base_manager._model_lock_entries) == set(base_manager.models())
    assert all(entry.users == 0 for entry in base_manager._model_lock_entries.values())


@pytest.mark.parametrize("disk_cache_cleanup", [True, False])
def test_fixed_size_cache_clear_passes_disk_cache_cleanup_to_models(
    disk_cache_cleanup: bool,
) -> None:
    # given
    model_manager = ModelManager(model_registry=MagicMock())
    model = MagicMock()
    model_manager._models = {"some/1": model}
    decorator = WithFixedSizeCache(model_manager, max_size=8)

    # when
    with patch.object(fixed_size_cache, "DISK_CACHE_CLEANUP", disk_cache_cleanup):
        decorator.clear()

    # then
    model.clear_cache.assert_called_once_with(delete_from_disk=disk_cache_cleanup)
    assert model_manager.models() == {}


@pytest.mark.parametrize("alias", [None, ALIAS_ID])
@pytest.mark.parametrize("output_type", ["feature_vector", "logits"])
def test_warm_embedding_decorator_uses_registration_key(
    alias: Optional[str], output_type: str
) -> None:
    capabilities = ["image_embeddings"]
    resolved_id = model_cache_key(alias or MODEL_ID, capabilities, output_type)
    manager = ModelManager(
        model_registry=MagicMock(), models={resolved_id: MagicMock()}
    )
    decorator = ModelManagerDecorator(manager)
    ids = RequestModelIds()
    token = request_model_ids.set(ids)
    try:
        with patch.object(manager, "add_model", wraps=manager.add_model) as add_model:
            with patch.object(
                manager, "_acquire_model_lock", wraps=manager._acquire_model_lock
            ) as acquire:
                decorator.add_model(
                    MODEL_ID,
                    "key",
                    model_id_alias=alias,
                    required_capabilities=capabilities,
                    output_type=output_type,
                )
        add_model.assert_not_called()
        acquire.assert_called_once_with(model_id=resolved_id)
        assert ids.get_ids() == {resolved_id}
        assert set(manager._model_lock_entries) == {resolved_id}
        assert manager._model_lock_entries[resolved_id].users == 0
    finally:
        request_model_ids.reset(token)
