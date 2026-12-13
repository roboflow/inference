from types import SimpleNamespace
from unittest.mock import patch

import pytest

from inference_model_manager import configuration as cfg
from inference_model_manager.model_manager import ModelManager
from inference_model_manager.pipelines import load_model, with_load_defaults
from inference_models import configuration as models_configuration
from inference_models.models.auto_loaders.core import resolve_models_registry_entry
from inference_models.models.auto_loaders.entities import BackendType

_FROM_PRETRAINED = "inference_models.models.auto_loaders.core.AutoModel.from_pretrained"

_ALL_REQUESTED_BACKENDS = [
    "custom",
    "hugging-face",
    "onnx",
    "torch",
    "torch-script",
    "trt",
    "ultralytics",
]


def _load_kwargs(monkeypatch, disabled, **load_kwargs) -> dict:
    monkeypatch.setattr(cfg, "DISABLED_INFERENCE_MODELS_BACKENDS", disabled)
    with patch(_FROM_PRETRAINED, return_value=SimpleNamespace()) as fp:
        load_model("m-backends", "k", **load_kwargs)

    return fp.call_args.kwargs


def test_manager_load_requests_only_the_default_backends_when_none_are_disabled(
    monkeypatch,
):
    monkeypatch.setattr(cfg, "DISABLED_INFERENCE_MODELS_BACKENDS", set())
    mm = ModelManager()
    try:
        with patch(_FROM_PRETRAINED, return_value=SimpleNamespace()) as fp:
            mm.load("m-backends", api_key="k", warmup_iters=0)
    finally:
        mm.shutdown()

    assert fp.call_args.kwargs["backend"] == _ALL_REQUESTED_BACKENDS


def test_load_requests_the_default_backends_without_the_disabled_ones(monkeypatch):
    kwargs = _load_kwargs(monkeypatch, disabled={"trt", "onnx"})

    assert kwargs["backend"] == [
        "custom",
        "hugging-face",
        "torch",
        "torch-script",
        "ultralytics",
    ]


def test_explicit_backend_wins_over_the_default_backends(monkeypatch):
    kwargs = _load_kwargs(monkeypatch, disabled={"trt"}, backend="coreml")

    assert kwargs["backend"] == "coreml"


def test_explicit_disabled_backends_narrow_the_default_backends(monkeypatch):
    kwargs = _load_kwargs(
        monkeypatch, disabled={"trt"}, disabled_backends=["torch", "onnx"]
    )

    assert kwargs["backend"] == [
        "custom",
        "hugging-face",
        "torch-script",
        "trt",
        "ultralytics",
    ]


def test_vllm_proxy_opt_in_keeps_the_default_backends(monkeypatch):
    monkeypatch.setattr(models_configuration, "VLLM_PROXY_ENABLED", True)

    kwargs = _load_kwargs(monkeypatch, disabled=set())

    assert kwargs["allow_vllm_proxy"] is True
    assert kwargs["backend"] == _ALL_REQUESTED_BACKENDS


def test_pipeline_stage_loads_request_the_default_backends(monkeypatch):
    monkeypatch.setattr(cfg, "DISABLED_INFERENCE_MODELS_BACKENDS", set())

    with patch(_FROM_PRETRAINED, side_effect=RuntimeError("stop")) as fp:
        with pytest.raises(RuntimeError, match="stop"):
            load_model("pp_ocr/small-small", "k")

    assert fp.call_args.args[0] == "pp-ocrv6-det/small"
    assert fp.call_args.kwargs["backend"] == _ALL_REQUESTED_BACKENDS


def test_local_checkpoint_file_keeps_resolving_to_the_torch_backend(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cfg, "DISABLED_INFERENCE_MODELS_BACKENDS", set())
    monkeypatch.setattr(
        cfg, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", True
    )
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"")

    kwargs = with_load_defaults(str(checkpoint), {"model_type": "rfdetr-nano"})
    resolved = resolve_models_registry_entry(
        model_type=kwargs["model_type"], backend_type=kwargs.get("backend")
    )

    assert "backend" not in kwargs
    assert resolved[2] is BackendType.TORCH


def test_local_package_directory_gets_no_default_backends(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cfg, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", True
    )

    kwargs = with_load_defaults(str(tmp_path), {})

    assert "backend" not in kwargs


def test_remote_model_id_gets_the_default_backends_with_local_loading_allowed(
    monkeypatch,
):
    monkeypatch.setattr(cfg, "DISABLED_INFERENCE_MODELS_BACKENDS", set())
    monkeypatch.setattr(
        cfg, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", True
    )

    kwargs = with_load_defaults("project/3", {})

    assert kwargs["backend"] == _ALL_REQUESTED_BACKENDS


def test_path_like_id_is_not_probed_when_local_loading_is_off(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "DISABLED_INFERENCE_MODELS_BACKENDS", set())
    monkeypatch.setattr(
        cfg, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", False
    )

    with patch("os.path.exists") as exists, patch("pathlib.Path.exists") as path_exists:
        kwargs = with_load_defaults(str(tmp_path), {})

    exists.assert_not_called()
    path_exists.assert_not_called()
    assert kwargs["backend"] == _ALL_REQUESTED_BACKENDS


def test_direct_load_does_not_forward_gpu_and_ipc_flags_to_from_pretrained(
    monkeypatch,
):
    monkeypatch.setattr(cfg, "DISABLED_INFERENCE_MODELS_BACKENDS", set())
    mm = ModelManager()
    try:
        with patch(_FROM_PRETRAINED, return_value=SimpleNamespace()) as fp:
            mm.load(
                "m-flags",
                api_key="k",
                use_gpu=True,
                use_cuda_ipc=True,
                model_package_id="pkg-1",
            )
    finally:
        mm.shutdown()

    assert fp.call_args.kwargs["model_package_id"] == "pkg-1"
    assert "use_gpu" not in fp.call_args.kwargs
    assert "use_cuda_ipc" not in fp.call_args.kwargs
