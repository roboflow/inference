from pathlib import Path

import pytest

from inference_server.prometheus import MODEL_METRICS
from tests.unit_tests.legacy.test_action_recognition import write_clip
from tests.unit_tests.legacy.test_router_action_recognition import (
    MODEL_ID,
    _gateway,
    _request,
    temp_dir,
)
from tests.unit_tests.test_prometheus import _gauge_value

SERIES = "clips_1"


@pytest.fixture(autouse=True)
def _clear_model_metrics():
    MODEL_METRICS.clear()
    yield
    MODEL_METRICS.clear()


@pytest.fixture
def clip(tmp_path) -> Path:
    return write_clip(tmp_path / "clip.mp4")


def _scrape_after_request(legacy_client, fake_stat, clip, **extra):
    gateway = _gateway(fake_stat)
    gateway.loaded[MODEL_ID] = {"state": "loaded"}
    client = legacy_client(gateway)

    response = client.post("/infer/action_recognition", json=_request(clip, **extra))

    return response, client.get("/metrics").text


def test_action_recognition_records_one_observation_per_window(
    legacy_client, fake_stat, clip
):
    response, scraped = _scrape_after_request(legacy_client, fake_stat, clip)

    assert response.status_code == 200, response.text
    windows = response.json()["windows_classified"]
    assert windows >= 1
    assert _gauge_value(scraped, f"num_inferences_{SERIES}") == windows


def test_action_recognition_disable_model_monitoring_records_nothing(
    legacy_client, fake_stat, clip
):
    response, scraped = _scrape_after_request(
        legacy_client, fake_stat, clip, disable_model_monitoring=True
    )

    assert response.status_code == 200, response.text
    assert response.json()["windows_classified"] >= 1
    assert _gauge_value(scraped, f"num_inferences_{SERIES}") == 0.0
    assert _gauge_value(scraped, "num_inferences_total") == 0.0
