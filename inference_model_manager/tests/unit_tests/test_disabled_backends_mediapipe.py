import importlib
import warnings

import pytest


def _reload(monkeypatch, value):
    from inference_model_manager import configuration as cfg

    monkeypatch.setenv("DISABLED_INFERENCE_MODELS_BACKENDS", value)
    try:
        return importlib.reload(cfg).DISABLED_INFERENCE_MODELS_BACKENDS
    finally:
        monkeypatch.delenv("DISABLED_INFERENCE_MODELS_BACKENDS")
        importlib.reload(cfg)


def test_mediapipe_is_dropped_with_deprecation_warning(monkeypatch):
    with pytest.warns(FutureWarning, match="mediapipe"):
        disabled = _reload(monkeypatch, "onnx,mediapipe")

    assert disabled == {"onnx"}


def test_mediapipe_alone_leaves_no_restriction(monkeypatch):
    with pytest.warns(FutureWarning, match="mediapipe"):
        disabled = _reload(monkeypatch, "mediapipe")

    assert disabled == set()


def test_mediapipe_warning_does_not_abort_when_deprecation_warnings_are_errors(
    monkeypatch,
):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        disabled = _reload(monkeypatch, "onnx,mediapipe")

    assert disabled == {"onnx"}
