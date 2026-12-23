import logging
import sys

import pytest

from tests.unit_tests.legacy.conftest import (  # noqa: F401
    FakeGateway,
    fake_stat,
    key_gated_stat,
    legacy_client,
)


@pytest.fixture(autouse=True)
def _active_learning_off(monkeypatch):
    monkeypatch.setattr("inference_server.configuration.ACTIVE_LEARNING_ENABLED", False)


@pytest.fixture(autouse=True)
def _isolated_model_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "inference_server.configuration.MODEL_CACHE_DIR", str(tmp_path / "model_cache")
    )


class _InertUsageCollector:
    def start(self):
        pass

    def record_usage(self, **row):
        pass

    def flush(self):
        pass

    def stop(self, timeout=None):
        return True


@pytest.fixture(autouse=True)
def _usage_reporting_off(monkeypatch):
    from inference_server.usage import collector as collector_module

    app_module = sys.modules.get("inference_server.app")
    if app_module is not None:
        monkeypatch.setattr(app_module, "_start_usage_collector", lambda: None)
    monkeypatch.setattr(collector_module, "UsageCollector", _InertUsageCollector)


@pytest.fixture(autouse=True)
def _pingback_off(monkeypatch):
    monkeypatch.setattr("inference_server.pingback.start_sender", lambda: None)


@pytest.fixture
def caplog(caplog, monkeypatch):
    """Capture application records when server logging bypasses the root logger."""
    logger = logging.getLogger("inference_server")
    if not logger.propagate:
        monkeypatch.setattr(logger, "handlers", [*logger.handlers, caplog.handler])
    return caplog
