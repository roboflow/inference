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


APP_MODULE = "inference_server.app"


@pytest.fixture(autouse=True)
def _usage_reporting_off(monkeypatch):
    from inference_server.usage import collector as collector_module

    real_collector = collector_module.UsageCollector
    app_was_loaded = APP_MODULE in sys.modules
    if app_was_loaded:
        monkeypatch.setattr(
            sys.modules[APP_MODULE], "_start_usage_collector", lambda: None
        )
    monkeypatch.setattr(collector_module, "UsageCollector", _InertUsageCollector)
    yield
    app_module = sys.modules.get(APP_MODULE)
    if (
        not app_was_loaded
        and app_module is not None
        and app_module.UsageCollector is _InertUsageCollector
    ):
        app_module.UsageCollector = real_collector


class _InertPingbackSender:
    def stop(self):
        pass


@pytest.fixture(autouse=True)
def _pingback_off(monkeypatch):
    monkeypatch.setattr(
        "inference_server.pingback.start_sender", lambda: _InertPingbackSender()
    )
