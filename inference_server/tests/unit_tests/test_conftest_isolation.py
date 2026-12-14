import os
import subprocess
import sys
from pathlib import Path

import pytest

from inference_server import configuration, pingback

PROBE_ENV = "INFERENCE_SERVER_CONFTEST_ISOLATION_PROBE"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(PROBE_ENV not in os.environ, reason="runs in a subprocess")
def test_probe_that_imports_nothing_from_the_app():
    assert "inference_server.app" not in sys.modules


@pytest.mark.skipif(PROBE_ENV not in os.environ, reason="runs in a subprocess")
def test_probe_cold_import_of_the_app():
    import inference_server.app  # noqa: F401


@pytest.mark.skipif(PROBE_ENV not in os.environ, reason="runs in a subprocess")
def test_probe_app_keeps_the_real_collector_after_a_cold_import():
    from inference_server import app

    assert app.UsageCollector.__name__ == "UsageCollector"


def _run_probes(*names):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *(f"{__file__}::{name}" for name in names),
            "-p",
            "no:cacheprovider",
            "-p",
            "no:warnings",
            "-q",
        ],
        cwd=PACKAGE_ROOT,
        env={**os.environ, PROBE_ENV: "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_unit_conftest_does_not_import_the_app():
    result = _run_probes("test_probe_that_imports_nothing_from_the_app")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


def test_cold_import_of_the_app_in_a_test_does_not_leak_the_inert_collector():
    result = _run_probes(
        "test_probe_cold_import_of_the_app",
        "test_probe_app_keeps_the_real_collector_after_a_cold_import",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


def test_pingback_fixture_stubs_start_sender(monkeypatch):
    monkeypatch.setattr(configuration, "METRICS_ENABLED", True)
    monkeypatch.setattr(pingback, "_SENDER", None)

    sender = pingback.start_sender()
    try:
        assert not isinstance(sender, pingback.PingbackSender)
        assert pingback._SENDER is None
        sender.stop()
    finally:
        if pingback._SENDER is not None:
            pingback._SENDER.stop()
