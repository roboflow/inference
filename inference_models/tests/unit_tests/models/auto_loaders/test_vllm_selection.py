import importlib
import warnings
from dataclasses import replace
from pathlib import Path
from typing import List
from unittest import mock
from unittest.mock import MagicMock

import numpy as np
import pytest

from inference_models import _offline, configuration
from inference_models.errors import InvalidEnvVariable, ModelRetrievalError
from inference_models.models.auto_loaders import core
from inference_models.models.auto_loaders.access_manager import (
    LiberalModelAccessManager,
)
from inference_models.models.auto_loaders.entities import BackendType
from inference_models.models.auto_loaders.models_registry import (
    REGISTERED_MODELS,
    VLM_TASK,
)
from inference_models.models.vllm_proxy import adapter_manager as adapter_manager_module
from inference_models.models.vllm_proxy import qwen3_5_vllm as qwen3_5_vllm_module
from inference_models.models.vllm_proxy import qwen3_8_vllm as qwen3_8_vllm_module
from inference_models.models.vllm_proxy import qwen3vl_vllm as qwen3vl_vllm_module
from inference_models.models.vllm_proxy.adapter_manager import AdapterManager
from inference_models.models.vllm_proxy.errors import (
    NotServableOnVLLMError,
    VLLMHTTPError,
)
from inference_models.models.vllm_proxy.qwen3_5_vllm import Qwen35VLLMProxy
from inference_models.models.vllm_proxy.qwen3_8_vllm import Qwen38VLLMProxy
from inference_models.models.vllm_proxy.qwen3vl_vllm import Qwen3VLVLLMProxy
from inference_models.weights_providers.entities import (
    FileDownloadSpecs,
    ModelDependency,
    ModelMetadata,
    ModelPackageMetadata,
)
from inference_models.weights_providers.roboflow_offline import (
    ROBOFLOW_OFFLINE_WEIGHTS_PROVIDER,
)
from tests.unit_tests.models.vllm_proxy.common import write_adapter_package


def build_metadata(
    model_id: str = "ws/proj/1",
    model_architecture: str = "qwen3_5",
    task_type: str = VLM_TASK,
    model_variant: str = "qwen3_5-0.8b",
    with_adapter_files: bool = True,
    trusted_source: bool = True,
) -> ModelMetadata:
    artefacts: List[FileDownloadSpecs] = [
        FileDownloadSpecs(
            download_url="https://weights.example/base/model.safetensors",
            file_handle="base/model.safetensors",
            md5_hash="ff01",
        ),
    ]
    if with_adapter_files:
        artefacts.extend(
            [
                FileDownloadSpecs(
                    download_url="https://weights.example/adapter_config.json",
                    file_handle="adapter_config.json",
                    md5_hash="aa01",
                ),
                FileDownloadSpecs(
                    download_url="https://weights.example/adapter_model.safetensors",
                    file_handle="adapter_model.safetensors",
                    md5_hash="aa02",
                ),
            ]
        )
    return ModelMetadata(
        model_id=model_id,
        model_architecture=model_architecture,
        model_packages=[
            ModelPackageMetadata(
                package_id="pkg1",
                backend=BackendType.HF,
                package_artefacts=artefacts,
                trusted_source=trusted_source,
            )
        ],
        task_type=task_type,
        model_variant=model_variant,
    )


@pytest.fixture
def vllm_pool(monkeypatch, tmp_path):
    monkeypatch.setattr(configuration, "VLLM_PROXY_ENABLED", True)
    monkeypatch.setattr(configuration, "INFERENCE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(configuration, "VLLM_SERVED_BASE_VARIANT", "qwen3_5-0.8b")
    monkeypatch.setattr(configuration, "VLLM_SERVED_BASE_NAME", "qwen3_5-0.8b")
    monkeypatch.setattr(configuration, "VLLM_DORA_POLICY", "reject")


@pytest.fixture
def adapter_downloads(monkeypatch) -> list:
    calls = []

    def _fake_download(target_dir: str, files_specs, verbose=True, **kwargs):
        calls.append(sorted(handle for handle, _, _ in files_specs))
        write_adapter_package(target_dir=target_dir)

    monkeypatch.setattr(
        adapter_manager_module, "download_files_to_directory", _fake_download
    )
    return calls


@pytest.fixture
def adapter_manager(monkeypatch) -> AdapterManager:
    manager = AdapterManager(client=MagicMock())
    for module in (qwen3_5_vllm_module, qwen3vl_vllm_module, qwen3_8_vllm_module):
        monkeypatch.setattr(module, "get_adapter_manager", lambda: manager)
    return manager


def test_backend_type_has_vllm_member() -> None:
    assert BackendType("vllm") is BackendType.VLLM


@pytest.mark.parametrize(
    "architecture, expected_class",
    [
        ("qwen3vl", Qwen3VLVLLMProxy),
        ("qwen3_5", Qwen35VLLMProxy),
        ("qwen3_8", Qwen38VLLMProxy),
    ],
)
def test_registry_maps_qwen_architectures_to_proxy_classes(
    architecture: str, expected_class: type
) -> None:
    assert (
        REGISTERED_MODELS[(architecture, VLM_TASK, BackendType.VLLM)].resolve()
        is expected_class
    )


def test_flag_on_returns_proxy_without_negotiation_or_package_download(
    vllm_pool, adapter_downloads, adapter_manager: AdapterManager
) -> None:
    metadata = build_metadata()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ) as provider, mock.patch.object(
        core, "negotiate_model_packages"
    ) as negotiate, mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=None
    ) as cache_load, mock.patch.object(
        core, "download_files_to_directory"
    ) as package_download:
        result = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="tenant-key",
            weights_provider_extra_headers={"X-Extra": "1"},
            allow_vllm_proxy=True,
        )

    assert isinstance(result, Qwen35VLLMProxy)
    assert result.model_id == "ws/proj/1"
    assert result.api_key == "tenant-key"
    provider.assert_called_once_with(
        provider="roboflow",
        model_id="ws/proj/1",
        api_key="tenant-key",
        weights_provider_extra_query_params=None,
        weights_provider_extra_headers={"X-Extra": "1"},
    )
    negotiate.assert_not_called()
    cache_load.assert_called_once()
    package_download.assert_not_called()
    assert adapter_downloads == [["adapter_config.json", "adapter_model.safetensors"]]
    adapter_manager.client.load_lora_adapter.assert_called_once()
    assert adapter_manager.get_registration(result._served_name) is not None


@pytest.mark.parametrize("allow_untrusted_packages", [False, True])
def test_flag_on_applies_allow_untrusted_packages_to_proxy_package_selection(
    vllm_pool,
    adapter_downloads,
    adapter_manager: AdapterManager,
    allow_untrusted_packages: bool,
) -> None:
    metadata = build_metadata(trusted_source=False)

    with mock.patch.object(core, "get_model_from_provider", return_value=metadata):
        if allow_untrusted_packages:
            result = core.AutoModel.from_pretrained(
                "ws/proj/1",
                api_key="tenant-key",
                allow_vllm_proxy=True,
                allow_untrusted_packages=True,
            )
            assert isinstance(result, Qwen35VLLMProxy)
            assert result._allow_untrusted_packages is True
            adapter_manager.client.load_lora_adapter.assert_called_once()
        else:
            with pytest.raises(NotServableOnVLLMError):
                core.AutoModel.from_pretrained(
                    "ws/proj/1", api_key="tenant-key", allow_vllm_proxy=True
                )
            assert adapter_downloads == []


def test_flag_on_forwards_metadata_credentials_and_init_kwargs_to_proxy(
    vllm_pool,
) -> None:
    metadata = build_metadata(model_architecture="qwen3vl")
    sentinel = object()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ), mock.patch.object(
        Qwen3VLVLLMProxy, "from_model_metadata", return_value=sentinel
    ) as from_model_metadata:
        result = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="tenant-key",
            weights_provider_extra_headers={"X-Extra": "1"},
            device="cpu",
            custom_option="kept",
            allow_vllm_proxy=True,
        )

    assert result is sentinel
    from_model_metadata.assert_called_once()
    call_kwargs = from_model_metadata.call_args.kwargs
    assert call_kwargs["model_id"] == "ws/proj/1"
    assert call_kwargs["metadata"] is metadata
    assert call_kwargs["api_key"] == "tenant-key"
    assert call_kwargs["weights_provider_extra_headers"] == {"X-Extra": "1"}
    assert call_kwargs["custom_option"] == "kept"
    assert str(call_kwargs["device"]) == "cpu"


def test_flag_on_base_model_id_short_circuits_without_adapter_registration(
    vllm_pool, adapter_downloads, adapter_manager: AdapterManager
) -> None:
    metadata = build_metadata(model_id="qwen3_5-0.8b", with_adapter_files=False)

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ), mock.patch.object(core, "negotiate_model_packages") as negotiate:
        result = core.AutoModel.from_pretrained(
            "qwen3_5-0.8b", api_key="key", allow_vllm_proxy=True
        )

    assert isinstance(result, Qwen35VLLMProxy)
    assert result._served_name == "qwen3_5-0.8b"
    negotiate.assert_not_called()
    adapter_manager.client.load_lora_adapter.assert_not_called()
    assert adapter_downloads == []


def test_flag_off_takes_hf_path_through_negotiation(monkeypatch) -> None:
    monkeypatch.setattr(configuration, "VLLM_PROXY_ENABLED", False)
    metadata = build_metadata()
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ), mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=None
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ) as negotiate, mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=expected_model
    ):
        result = core.AutoModel.from_pretrained(
            "ws/proj/1", api_key="key", use_auto_resolution_cache=False
        )

    assert result is expected_model
    negotiate.assert_called_once()
    assert negotiate.call_args.kwargs["model_architecture"] == "qwen3_5"


def test_flag_on_non_qwen_architecture_falls_through_with_single_metadata_fetch(
    vllm_pool,
) -> None:
    metadata = build_metadata(
        model_architecture="yolov8",
        task_type="object-detection",
        model_variant=None,
        with_adapter_files=False,
    )
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ) as provider, mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=None
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ) as negotiate, mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=expected_model
    ):
        result = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="key",
            use_auto_resolution_cache=False,
            allow_vllm_proxy=True,
        )

    assert result is expected_model
    negotiate.assert_called_once()
    assert provider.call_count == 1


def test_flag_on_non_qwen_architecture_with_warm_up_fetches_metadata_once(
    vllm_pool, monkeypatch
) -> None:
    monkeypatch.setattr(core, "OFFLINE_MODE_WARM_UP", True)
    metadata = build_metadata(
        model_architecture="yolov8",
        task_type="object-detection",
        model_variant=None,
        with_adapter_files=False,
    )
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ) as provider, mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=None
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ), mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=expected_model
    ):
        result = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="key",
            use_auto_resolution_cache=False,
            allow_vllm_proxy=True,
        )

    assert result is expected_model
    assert provider.call_count == 1


def test_flag_on_local_path_never_touches_the_provider(
    vllm_pool, tmp_path: Path
) -> None:
    local_model_dir = tmp_path / "local-model"
    local_model_dir.mkdir()
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider"
    ) as provider, mock.patch.object(
        core, "attempt_loading_model_from_local_storage", return_value=expected_model
    ):
        result = core.AutoModel.from_pretrained(str(local_model_dir))

    assert result is expected_model
    provider.assert_not_called()


def test_offline_mode_with_flag_keeps_the_package_importable(monkeypatch) -> None:
    monkeypatch.setattr(_offline, "OFFLINE_MODE", True)
    monkeypatch.setenv("VLLM_PROXY_ENABLED", "true")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reloaded = importlib.reload(configuration)
        assert reloaded.VLLM_PROXY_ENABLED is True
        with pytest.raises(
            InvalidEnvVariable,
            match="VLLM_PROXY_ENABLED is not supported while OFFLINE_MODE is enabled",
        ):
            reloaded.validate_vllm_proxy_settings()
    finally:
        monkeypatch.undo()
        importlib.reload(configuration)
    assert configuration.OFFLINE_MODE is _offline.OFFLINE_MODE


def test_offline_mode_with_flag_rejects_remote_loads_when_the_proxy_is_selected(
    monkeypatch,
) -> None:
    monkeypatch.setattr(configuration, "OFFLINE_MODE", True)
    monkeypatch.setattr(configuration, "VLLM_PROXY_ENABLED", True)

    with mock.patch.object(core, "get_model_from_provider") as provider:
        with pytest.raises(InvalidEnvVariable, match="OFFLINE_MODE"):
            core.AutoModel.from_pretrained(
                "qwen3_5-0.8b", api_key="key", allow_vllm_proxy=True
            )

    provider.assert_not_called()


def test_flag_on_without_opt_in_loads_cached_model_without_metadata_fetch(
    vllm_pool,
) -> None:
    cached_model = MagicMock()

    with mock.patch.object(
        core,
        "get_model_from_provider",
        side_effect=ModelRetrievalError(message="network unavailable", help_url=""),
    ) as provider, mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=cached_model
    ) as cache_load, mock.patch.object(
        configuration, "validate_vllm_proxy_settings"
    ) as validate:
        result = core.AutoModel.from_pretrained("ws/yolo/1", api_key="key")

    assert result is cached_model
    cache_load.assert_called_once()
    provider.assert_not_called()
    validate.assert_not_called()


def test_flag_on_without_opt_in_keeps_qwen_model_on_the_regular_path(
    vllm_pool,
) -> None:
    metadata = build_metadata()
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ), mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=None
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ) as negotiate, mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=expected_model
    ), mock.patch.object(
        Qwen35VLLMProxy, "from_model_metadata"
    ) as from_model_metadata:
        result = core.AutoModel.from_pretrained(
            "ws/proj/1", api_key="key", use_auto_resolution_cache=False
        )

    assert result is expected_model
    negotiate.assert_called_once()
    from_model_metadata.assert_not_called()


def test_flag_on_with_offline_mode_and_without_opt_in_uses_offline_registry_only(
    monkeypatch,
) -> None:
    monkeypatch.setattr(core, "OFFLINE_MODE", True)
    monkeypatch.setattr(configuration, "VLLM_PROXY_ENABLED", True)
    metadata = build_metadata()
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ) as provider, mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ) as negotiate, mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=expected_model
    ), mock.patch.object(
        configuration, "validate_vllm_proxy_settings"
    ) as validate, mock.patch.object(
        Qwen35VLLMProxy, "from_model_metadata"
    ) as from_model_metadata:
        result = core.AutoModel.from_pretrained("ws/proj/1", api_key="key")

    assert result is expected_model
    provider.assert_called_once()
    assert (
        provider.call_args.kwargs["provider"] == ROBOFLOW_OFFLINE_WEIGHTS_PROVIDER
    )
    negotiate.assert_called_once()
    validate.assert_not_called()
    from_model_metadata.assert_not_called()


@pytest.mark.parametrize(
    "setting_name, raw_value",
    [
        ("VLLM_PROXY_ENABLED", "maybe"),
        ("VLLM_REQUEST_TIMEOUT_S", "slow"),
        ("VLLM_MAX_LORA_RANK", "big"),
    ],
)
def test_malformed_vllm_setting_fails_only_loads_that_opt_in(
    vllm_pool, monkeypatch, setting_name: str, raw_value: str
) -> None:
    monkeypatch.setattr(configuration, setting_name, raw_value)
    monkeypatch.setenv(setting_name, raw_value)
    cached_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider"
    ) as provider, mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=cached_model
    ):
        result = core.AutoModel.from_pretrained("ws/yolo/1", api_key="key")
        with pytest.raises(InvalidEnvVariable, match=setting_name):
            core.AutoModel.from_pretrained(
                "ws/yolo/1", api_key="key", allow_vllm_proxy=True
            )

    assert result is cached_model
    provider.assert_not_called()


@pytest.mark.parametrize("allow_vllm_proxy", [True, False])
def test_opt_in_is_forwarded_to_cached_load(vllm_pool, allow_vllm_proxy: bool) -> None:
    metadata = build_metadata(
        model_architecture="yolov8",
        task_type="object-detection",
        model_variant=None,
        with_adapter_files=False,
    )
    cached_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ), mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=cached_model
    ) as cache_load:
        result = core.AutoModel.from_pretrained(
            "ws/yolo/1", api_key="key", allow_vllm_proxy=allow_vllm_proxy
        )

    assert result is cached_model
    assert cache_load.call_args.kwargs["allow_vllm_proxy"] is allow_vllm_proxy


@pytest.mark.parametrize("allow_vllm_proxy", [True, False])
def test_opt_in_is_forwarded_to_online_dependency_load(
    vllm_pool, allow_vllm_proxy: bool
) -> None:
    metadata = ModelMetadata(
        model_id="ws/yolo/1",
        model_architecture="yolov8",
        model_packages=[],
        task_type="object-detection",
        model_dependencies=[
            ModelDependency(
                name="encoder",
                model_id="dependency/1",
                model_package_id="dependencyPackage",
            )
        ],
    )
    outer_load = core.AutoModel.from_pretrained

    with mock.patch.object(
        core, "get_model_from_provider", return_value=metadata
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ), mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=MagicMock()
    ), mock.patch.object(
        core.AutoModel, "from_pretrained", return_value=MagicMock()
    ) as dependency_load:
        outer_load(
            "ws/yolo/1",
            api_key="key",
            use_auto_resolution_cache=False,
            allow_vllm_proxy=allow_vllm_proxy,
        )

    dependency_load.assert_called_once()
    assert dependency_load.call_args.kwargs["allow_vllm_proxy"] is allow_vllm_proxy


class RecordingAccessManager(LiberalModelAccessManager):
    def __init__(self) -> None:
        self.events: list = []

    def on_model_access_forbidden(self, model_id, api_key) -> None:
        self.events.append(("forbidden", model_id))

    def on_model_package_access_granted(self, access_identifiers) -> None:
        self.events.append(("granted", access_identifiers.package_id))

    def on_model_loaded(self, model, access_identifiers, model_storage_path) -> None:
        self.events.append(("loaded", access_identifiers.package_id, model))


def build_two_package_metadata() -> ModelMetadata:
    metadata = build_metadata()
    second = ModelPackageMetadata(
        package_id="pkg2",
        backend=BackendType.HF,
        package_artefacts=metadata.model_packages[0].package_artefacts,
        trusted_source=True,
    )
    return replace(metadata, model_packages=[*metadata.model_packages, second])


def test_flag_on_proxy_load_runs_granted_and_loaded_hooks(vllm_pool) -> None:
    access_manager = RecordingAccessManager()
    sentinel = object()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=build_metadata()
    ), mock.patch.object(Qwen35VLLMProxy, "from_model_metadata", return_value=sentinel):
        result = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="key",
            allow_vllm_proxy=True,
            model_access_manager=access_manager,
        )

    assert result is sentinel
    assert access_manager.events == [
        ("granted", "pkg1"),
        ("loaded", "pkg1", sentinel),
    ]


@pytest.mark.parametrize("backend", ["onnx", BackendType.TORCH, ["onnx", "torch"]])
def test_flag_on_pinned_non_vllm_backend_skips_the_proxy(vllm_pool, backend) -> None:
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=build_metadata()
    ), mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=None
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ) as negotiate, mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=expected_model
    ), mock.patch.object(
        Qwen35VLLMProxy, "from_model_metadata"
    ) as from_model_metadata:
        result = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="key",
            backend=backend,
            use_auto_resolution_cache=False,
            allow_vllm_proxy=True,
        )

    assert result is expected_model
    from_model_metadata.assert_not_called()
    negotiate.assert_called_once()


@pytest.mark.parametrize("backend", ["vllm", BackendType.VLLM, ["onnx", "vllm"]])
def test_flag_on_backend_including_vllm_keeps_the_proxy(vllm_pool, backend) -> None:
    sentinel = object()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=build_metadata()
    ), mock.patch.object(Qwen35VLLMProxy, "from_model_metadata", return_value=sentinel):
        result = core.AutoModel.from_pretrained(
            "ws/proj/1", api_key="key", backend=backend, allow_vllm_proxy=True
        )

    assert result is sentinel


def test_flag_on_requested_package_id_selects_that_package(vllm_pool) -> None:
    access_manager = RecordingAccessManager()
    sentinel = object()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=build_two_package_metadata()
    ), mock.patch.object(
        Qwen35VLLMProxy, "from_model_metadata", return_value=sentinel
    ) as from_model_metadata:
        core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="key",
            model_package_id="pkg2",
            allow_vllm_proxy=True,
            model_access_manager=access_manager,
        )

    passed_metadata = from_model_metadata.call_args.kwargs["metadata"]
    assert [p.package_id for p in passed_metadata.model_packages] == ["pkg2"]
    assert ("loaded", "pkg2", sentinel) in access_manager.events


def test_flag_on_unknown_requested_package_id_falls_back_to_regular_path(
    vllm_pool,
) -> None:
    expected_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider", return_value=build_metadata()
    ), mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=None
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ) as negotiate, mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=expected_model
    ), mock.patch.object(
        Qwen35VLLMProxy, "from_model_metadata"
    ) as from_model_metadata:
        result = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="key",
            model_package_id="missing",
            use_auto_resolution_cache=False,
            allow_vllm_proxy=True,
        )

    assert result is expected_model
    from_model_metadata.assert_not_called()
    assert negotiate.call_args.kwargs["requested_model_package_id"] == "missing"


def test_flag_on_cached_model_skips_metadata_fetch_and_proxy(vllm_pool) -> None:
    cached_model = MagicMock()

    with mock.patch.object(
        core, "get_model_from_provider"
    ) as provider, mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", return_value=cached_model
    ), mock.patch.object(
        Qwen35VLLMProxy, "from_model_metadata"
    ) as from_model_metadata:
        result = core.AutoModel.from_pretrained(
            "ws/proj/1", api_key="key", allow_vllm_proxy=True
        )

    assert result is cached_model
    provider.assert_not_called()
    from_model_metadata.assert_not_called()


def test_flag_on_proxy_request_is_not_shadowed_by_an_earlier_local_load(
    vllm_pool,
) -> None:
    local_model = MagicMock()
    sentinel = object()
    cached_hashes = []

    def cache_lookup(**kwargs):
        cached_hashes.append(kwargs["auto_negotiation_hash"])
        if len(cached_hashes) == 1:
            return None
        return (
            local_model if kwargs["auto_negotiation_hash"] == cached_hashes[0] else None
        )

    with mock.patch.object(
        core, "get_model_from_provider", return_value=build_metadata()
    ), mock.patch.object(
        core, "attempt_loading_model_with_auto_load_cache", side_effect=cache_lookup
    ), mock.patch.object(
        core, "negotiate_model_packages", return_value=[]
    ), mock.patch.object(
        core, "attempt_loading_matching_model_packages", return_value=local_model
    ), mock.patch.object(
        Qwen35VLLMProxy, "from_model_metadata", return_value=sentinel
    ):
        first = core.AutoModel.from_pretrained("ws/proj/1", api_key="key")
        second = core.AutoModel.from_pretrained(
            "ws/proj/1", api_key="key", allow_vllm_proxy=True
        )
        third = core.AutoModel.from_pretrained("ws/proj/1", api_key="key")

    assert first is local_model
    assert second is sentinel
    assert third is local_model
    assert cached_hashes[0] == cached_hashes[2]
    assert cached_hashes[1] != cached_hashes[0]


def test_flag_on_recovery_after_lost_registration_keeps_the_requested_package(
    vllm_pool, adapter_downloads, adapter_manager: AdapterManager, monkeypatch
) -> None:
    metadata = build_two_package_metadata()
    monkeypatch.setattr(
        adapter_manager_module, "get_model_from_provider", lambda **kwargs: metadata
    )
    with mock.patch.object(core, "get_model_from_provider", return_value=metadata):
        proxy = core.AutoModel.from_pretrained(
            "ws/proj/1",
            api_key="key",
            model_package_id="pkg2",
            allow_vllm_proxy=True,
        )
    adapter_manager.client.chat_completion.side_effect = [
        VLLMHTTPError(
            message="404",
            status_code=404,
            response_body=f'{{"message":"The model `{proxy._served_name}` does not exist."}}',
        ),
        {"choices": [{"message": {"content": "a cat"}}]},
    ]

    result = proxy.prompt(np.zeros((64, 64, 3), dtype=np.uint8))

    assert result == ["a cat"]
    registered = [
        call.kwargs["name"]
        for call in adapter_manager.client.load_lora_adapter.call_args_list
    ]
    assert len(registered) == 2
    assert all("pkg2" in name for name in registered)
