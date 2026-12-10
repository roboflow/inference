import os
import subprocess
import sys

import pytest

from inference_server.legacy_env import apply_legacy_env

_CODE = (
    "import inference_server.app; "
    "from inference_models import configuration as m; "
    "from inference_server import configuration as c; "
    "print(m.VLLM_PROXY_ENABLED is True, c.INFER_TIMEOUT_S)"
)
_CHILD_TIMEOUT_S = 240


@pytest.mark.parametrize(
    "value, expected",
    [
        ("true", "True"),
        ("TRUE", "True"),
        ("True", "True"),
        ("1", "True"),
        ("yes", "True"),
        ("Y", "True"),
        ("on", "True"),
        ("ON", "True"),
        (" on ", "True"),
        ("t", "False"),
        ("T", "False"),
        ("disabled", "False"),
        ("none", "False"),
        ("false", "False"),
        ("0", "False"),
        ("no", "False"),
        ("off", "False"),
        ("", "False"),
    ],
)
def test_proxy_flag_is_normalised_with_legacy_spellings(monkeypatch, value, expected):
    monkeypatch.setenv("VLLM_PROXY_ENABLED", value)

    apply_legacy_env()

    assert os.environ["VLLM_PROXY_ENABLED"] == expected


def test_unset_proxy_flag_stays_unset(monkeypatch):
    monkeypatch.delenv("VLLM_PROXY_ENABLED", raising=False)

    apply_legacy_env()

    assert "VLLM_PROXY_ENABLED" not in os.environ


@pytest.mark.parametrize("value", ["on", "disabled"])
def test_normalising_twice_keeps_the_value(monkeypatch, value):
    monkeypatch.setenv("VLLM_PROXY_ENABLED", value)

    apply_legacy_env()
    first = os.environ["VLLM_PROXY_ENABLED"]
    apply_legacy_env()

    assert os.environ["VLLM_PROXY_ENABLED"] == first


def _run(value, offline):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "VLLM_PROXY_ENABLED": value,
        "OFFLINE_MODE": offline,
    }
    return subprocess.run(
        [sys.executable, "-c", _CODE],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )


def test_non_canonical_true_spelling_enables_the_proxy():
    result = _run("ON", "False")

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "120.0"]


def test_non_true_string_leaves_the_proxy_disabled():
    result = _run("disabled", "False")

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "30.0"]


def test_proxy_together_with_offline_mode_refuses_to_start():
    result = _run(" yes ", "True")

    assert result.returncode != 0
    assert "VLLM_PROXY_ENABLED is not supported" in result.stderr


def test_offline_mode_with_a_non_true_proxy_value_starts():
    result = _run("t", "True")

    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[0] == "False"
