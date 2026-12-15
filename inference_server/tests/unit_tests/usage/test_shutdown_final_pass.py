from unittest import mock

import pytest

from inference_server.usage.collector import UsageCollector
from tests.unit_tests.usage.conftest import SYSTEM_INFO
from tests.unit_tests.usage.test_collector import POST, record


class _StubProxy:
    async def start(self):
        pass

    async def shutdown(self):
        pass


def sent_frames(post_mock):
    frames = sum(
        row["processed_frames"]
        for call in post_mock.call_args_list
        for row in call.kwargs["json"]
    )

    return frames


def unsent_frames(collector):
    delivery = collector._delivery
    queued = sum(
        row["processed_frames"]
        for payload in delivery.dump_queue()
        for rows in payload.values()
        for row in rows.values()
    )
    pending = sum(item.frames for item in delivery._pending)

    return queued + pending


@pytest.mark.asyncio
async def test_shutdown_delivers_recorded_rows_through_stop_alone(monkeypatch):
    import inference_server.app as app_mod

    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)
    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.setattr(
        "inference_server.gateway_resolver.resolve_gateway", lambda: _StubProxy()
    )
    usage_collector = UsageCollector()
    usage_collector._system_info = dict(SYSTEM_INFO)
    usage_collector.start()
    flush = mock.Mock(wraps=usage_collector.flush)
    monkeypatch.setattr(usage_collector, "flush", flush)

    with mock.patch(POST) as post_mock:
        post_mock.return_value.status_code = 200
        async with app_mod._lifespan(app_mod.app):
            app_mod.app.state.usage_collector = usage_collector
            record(usage_collector, resource_id="shutdown-row")

    flush.assert_not_called()
    assert sent_frames(post_mock) == 1
    assert unsent_frames(usage_collector) == 0
