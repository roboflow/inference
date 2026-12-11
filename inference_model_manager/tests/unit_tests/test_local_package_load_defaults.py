import importlib
from unittest.mock import patch

import pytest

from inference_model_manager import configuration as cfg
from inference_model_manager.pipelines import load_model, with_load_defaults

_FROM_PRETRAINED = "inference_models.models.auto_loaders.core.AutoModel.from_pretrained"


@pytest.fixture
def opt_ins(monkeypatch):
    def _set(*, local_packages: bool, untrusted_packages: bool) -> None:
        monkeypatch.setattr(
            cfg, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", local_packages
        )
        monkeypatch.setattr(
            cfg, "ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES", untrusted_packages
        )

    return _set


def test_local_and_untrusted_packages_are_refused_by_default(opt_ins):
    opt_ins(local_packages=False, untrusted_packages=False)

    result = with_load_defaults("/srv/pkg", {})

    assert result["allow_direct_local_storage_loading"] is False
    assert result["allow_untrusted_packages"] is False


def test_local_and_untrusted_packages_follow_the_configured_opt_ins(opt_ins):
    opt_ins(local_packages=True, untrusted_packages=True)

    result = with_load_defaults("/srv/pkg", {})

    assert result["allow_direct_local_storage_loading"] is True
    assert result["allow_untrusted_packages"] is True


@pytest.mark.parametrize("configured", [False, True])
def test_explicit_package_permissions_win_over_the_configured_opt_ins(
    opt_ins, configured
):
    opt_ins(local_packages=configured, untrusted_packages=configured)

    result = with_load_defaults(
        "/srv/pkg",
        {
            "allow_direct_local_storage_loading": not configured,
            "allow_untrusted_packages": not configured,
        },
    )

    assert result["allow_direct_local_storage_loading"] is (not configured)
    assert result["allow_untrusted_packages"] is (not configured)


def test_load_model_passes_the_package_permissions_to_auto_model(opt_ins):
    opt_ins(local_packages=False, untrusted_packages=False)

    with patch(_FROM_PRETRAINED, return_value=object()) as from_pretrained:
        load_model("/srv/pkg", api_key="k")

    assert (
        from_pretrained.call_args.kwargs["allow_direct_local_storage_loading"] is False
    )
    assert from_pretrained.call_args.kwargs["allow_untrusted_packages"] is False


@pytest.mark.parametrize(
    "variable",
    [
        "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES",
        "ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES",
    ],
)
@pytest.mark.parametrize("raw,expected", [(None, False), ("true", True)])
def test_package_permissions_are_read_from_the_legacy_env_names(
    monkeypatch, variable, raw, expected
):
    if raw is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, raw)

    try:
        value = getattr(importlib.reload(cfg), variable)
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)

    assert value is expected
