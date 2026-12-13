import threading
import time
from unittest import mock

import pytest

from inference_server import configuration
from inference_server.usage.collector import UsageCollector
from tests.unit_tests.usage.conftest import SYSTEM_INFO
from tests.unit_tests.usage.test_collector import POST, record

KEYS = 6
SLOW_POST_S = 0.4
STOP_TIMEOUT_S = 0.6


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


def slow_post(*args, **kwargs):
    time.sleep(SLOW_POST_S)
    response = mock.Mock()
    response.status_code = 200

    return response


def test_stop_with_a_slow_sender_ends_within_its_deadline_and_keeps_what_it_did_not_send(
    collector, monkeypatch
):
    monkeypatch.setattr(configuration, "TELEMETRY_FLUSH_INTERVAL", 3600)
    for index in range(KEYS):
        record(collector, api_key=f"key-{index}", resource_id=f"model-{index}")

    started = time.monotonic()
    with mock.patch(POST, side_effect=slow_post) as post_mock:
        complete = collector.stop(timeout=STOP_TIMEOUT_S)
    elapsed = time.monotonic() - started

    assert complete is False
    assert elapsed < STOP_TIMEOUT_S + 2 * SLOW_POST_S
    assert 0 < post_mock.call_count < KEYS
    assert sent_frames(post_mock) + unsent_frames(collector) == KEYS
    assert not [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("usage-") and thread.is_alive()
    ]


def test_stop_with_a_fast_sender_delivers_every_row_and_reports_completion(collector):
    for index in range(KEYS):
        record(collector, api_key=f"key-{index}", resource_id=f"model-{index}")

    with mock.patch(POST) as post_mock:
        post_mock.return_value.status_code = 200
        complete = collector.stop(timeout=5)

    assert complete is True
    assert sent_frames(post_mock) == KEYS
    assert unsent_frames(collector) == 0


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
