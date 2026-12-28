from typing import Dict, List, Optional, Tuple

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from inference_server.prometheus import ModelStateCollector, install_prometheus_metrics

COLD = "inference_model_cold"
IDLE = "inference_model_idle_seconds"


class _FakeManager:
    def __init__(self, stats=None, error: Optional[Exception] = None):
        self.stats_value = stats
        self.error = error

    async def stats(self):
        if self.error is not None:
            raise self.error
        return self.stats_value


def _client(manager=None) -> TestClient:
    app = FastAPI()
    install_prometheus_metrics(app)
    if manager is not None:
        app.state.model_manager = manager
    return TestClient(app)


def _samples(text: str) -> Dict[str, Dict[Tuple[Tuple[str, str], ...], float]]:
    result: Dict[str, Dict[Tuple[Tuple[str, str], ...], float]] = {}
    for family in text_string_to_metric_families(text):
        if family.name not in (COLD, IDLE):
            continue
        result[family.name] = {
            tuple(sorted(s.labels.items())): s.value for s in family.samples
        }
    return result


def _by_model(text: str, name: str) -> Dict[str, float]:
    return {
        dict(labels)["model_id"]: value
        for labels, value in _samples(text)[name].items()
    }


def _scrape_entries(entries: List[Tuple[str, dict]]):
    collector = ModelStateCollector()
    collector.observe(entries)
    families = {family.name: family for family in collector.collect()}
    return {
        name: {s.labels["model_id"]: s.value for s in family.samples}
        for name, family in families.items()
    }


def test_warm_and_cold_entries_report_cold_flag_and_idle_seconds():
    manager = _FakeManager(
        {
            "models": {
                "warm/1": {"loaded": True, "is_cold": False, "idle_s": 1.5},
                "cold/1": {"loaded": True, "is_cold": True, "idle_s": 900},
            }
        }
    )

    text = _client(manager).get("/metrics").text

    assert _by_model(text, COLD) == {"warm/1": 0.0, "cold/1": 1.0}
    assert _by_model(text, IDLE) == {"warm/1": 1.5, "cold/1": 900.0}


def test_entry_without_state_keys_gives_no_sample_but_families_stay():
    manager = _FakeManager({"models": {"plain/1": {"loaded": True}}})

    text = _client(manager).get("/metrics").text

    assert _samples(text) == {COLD: {}, IDLE: {}}


def test_loading_entry_gives_no_cold_sample():
    manager = _FakeManager(
        {"models": {"m/1": {"loading": True, "is_cold": True, "idle_s": 5}}}
    )

    text = _client(manager).get("/metrics").text

    assert _by_model(text, COLD) == {}
    assert _by_model(text, IDLE) == {"m/1": 5.0}


@pytest.mark.parametrize("is_cold", [1, "true", None, 0.0])
def test_non_bool_is_cold_gives_no_sample(is_cold):
    result = _scrape_entries([("m/1", {"is_cold": is_cold})])

    assert result[COLD] == {}


@pytest.mark.parametrize(
    "idle_s", [None, True, False, "3", float("nan"), float("inf"), float("-inf")]
)
def test_invalid_idle_s_gives_no_sample(idle_s):
    result = _scrape_entries([("m/1", {"idle_s": idle_s})])

    assert result[IDLE] == {}


def test_entries_sharing_an_id_are_merged_per_gauge():
    result = _scrape_entries(
        [
            ("m/1", {"is_cold": True, "idle_s": 50}),
            ("m/1", {"is_cold": False, "idle_s": 2}),
            ("m/1", {"is_cold": True, "idle_s": 70}),
            ("n/1", {"is_cold": True}),
            ("n/1", {"idle_s": 9}),
            ("o/1", {"is_cold": True, "idle_s": 40}),
            ("o/1", {"is_cold": True, "idle_s": 60}),
            ("p/1", {"is_cold": True, "idle_s": 50}),
            ("p/1", {"loading": True, "is_cold": False, "idle_s": 1}),
        ]
    )

    assert result[COLD] == {"m/1": 0.0, "n/1": 1.0, "o/1": 1.0, "p/1": 1.0}
    assert result[IDLE] == {"m/1": 2.0, "n/1": 9.0, "o/1": 40.0, "p/1": 1.0}


def test_ids_resolving_to_one_display_id_give_one_series_per_gauge():
    manager = _FakeManager(
        {
            "models": {
                "alias/1": {"loaded": True, "is_cold": True, "idle_s": 40},
                "registry/1": {"loaded": True, "is_cold": False, "idle_s": 3},
            }
        }
    )
    app = FastAPI()
    install_prometheus_metrics(app, resolve_model_id=lambda m: "shown/1")
    app.state.model_manager = manager

    text = TestClient(app).get("/metrics").text

    series = [line for line in text.splitlines() if line.startswith("inference_model_")]
    assert series == [
        'inference_model_cold{model_id="shown/1"} 0.0',
        'inference_model_idle_seconds{model_id="shown/1"} 3.0',
    ]


def test_dict_stats_use_resolved_ids_and_skip_unloaded_entries():
    manager = _FakeManager(
        {
            "models": {
                "raw/1": {"loaded": True, "is_cold": True, "idle_s": 7},
                "gone/1": {"loaded": False, "is_cold": True, "idle_s": 8},
            }
        }
    )
    app = FastAPI()
    install_prometheus_metrics(app, resolve_model_id=lambda m: f"shown-{m}")
    app.state.model_manager = manager

    text = TestClient(app).get("/metrics").text

    assert _by_model(text, COLD) == {"shown-raw/1": 1.0}
    assert _by_model(text, IDLE) == {"shown-raw/1": 7.0}


def test_list_stats_use_resolved_ids_and_skip_unloaded_entries():
    manager = _FakeManager(
        {
            "models": [
                {"model_id": "raw/1", "loaded": True, "is_cold": False, "idle_s": 3},
                {"model_id": "gone/1", "loaded": False, "is_cold": True, "idle_s": 4},
                {"loaded": True, "is_cold": True, "idle_s": 5},
            ]
        }
    )
    app = FastAPI()
    install_prometheus_metrics(app, resolve_model_id=lambda m: f"shown-{m}")
    app.state.model_manager = manager

    text = TestClient(app).get("/metrics").text

    assert _by_model(text, COLD) == {"shown-raw/1": 0.0}
    assert _by_model(text, IDLE) == {"shown-raw/1": 3.0}


def test_failing_stats_clears_previous_state():
    manager = _FakeManager({"models": {"m/1": {"loaded": True, "is_cold": True}}})
    client = _client(manager)
    assert _by_model(client.get("/metrics").text, COLD) == {"m/1": 1.0}

    manager.error = RuntimeError("boom")
    response = client.get("/metrics")

    assert response.status_code == 200
    assert _samples(response.text) == {COLD: {}, IDLE: {}}


def test_missing_model_manager_gives_no_state_samples():
    response = _client().get("/metrics")

    assert response.status_code == 200
    assert _samples(response.text) == {COLD: {}, IDLE: {}}


def test_model_id_with_quote_and_backslash_round_trips():
    model_id = 'we"ird\\id/1'
    manager = _FakeManager(
        {"models": {model_id: {"loaded": True, "is_cold": True, "idle_s": 1}}}
    )

    text = _client(manager).get("/metrics").text

    assert _by_model(text, COLD) == {model_id: 1.0}
    assert _by_model(text, IDLE) == {model_id: 1.0}
