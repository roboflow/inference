import importlib.machinery
import importlib.util

import pytest

from tests.conftest import (
    SHADOWED_INFERENCE_MODELS_MESSAGE,
    _shadowed_inference_models_error,
)


def test_shadowed_inference_models_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    # given - a namespace spec: the repo-root project folder, not the real package
    shadowed_spec = importlib.machinery.ModuleSpec("inference_models", loader=None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: shadowed_spec)

    # when
    message = _shadowed_inference_models_error()

    # then
    assert message == SHADOWED_INFERENCE_MODELS_MESSAGE
    assert "editable_mode=compat" in message


def test_regular_inference_models_install_is_not_flagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given - a regular package spec backed by a real __init__.py
    working_spec = importlib.machinery.ModuleSpec(
        "inference_models", loader=None, origin="/repo/inference_models/__init__.py"
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: working_spec)

    # when
    message = _shadowed_inference_models_error()

    # then
    assert message is None


def test_missing_inference_models_is_not_flagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given - inference_models is not installed at all (e.g. SDK-only env)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    # when
    message = _shadowed_inference_models_error()

    # then
    assert message is None
