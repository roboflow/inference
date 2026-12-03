"""``/metrics`` adds up every uvicorn worker when ``PROMETHEUS_MULTIPROC_DIR`` is set.

Each scenario runs in a fresh Python process: ``prometheus_client`` decides at
import time whether it runs in multiprocess mode. Separate processes that share
one folder stand in for uvicorn workers.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Union

from prometheus_client.parser import text_string_to_metric_families

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

APP_SCRIPT = """
import json
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_server.prometheus import install_prometheus_metrics

requests_to_send, scrape = json.loads(sys.argv[1])

app = FastAPI()
install_prometheus_metrics(app)


@app.get("/items/{item_id}")
def get_item(item_id: str):
    return {"item_id": item_id}


with TestClient(app) as client:
    for path in requests_to_send:
        client.get(path)
    if scrape:
        response = client.get("/metrics")
        sys.stdout.write(response.text)
"""


def _run_app(
    requests_to_send: List[str],
    *,
    scrape: bool,
    multiprocess_dir: Union[Path, str],
) -> str:
    env = dict(os.environ)
    env["PROMETHEUS_MULTIPROC_DIR"] = str(multiprocess_dir)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    completed = subprocess.run(
        [sys.executable, "-c", APP_SCRIPT, json.dumps([requests_to_send, scrape])],
        cwd=PACKAGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr

    return completed.stdout


def _requests_by_handler(exposition: str, metric_name: str) -> Dict[str, float]:
    counts: Dict[str, float] = {}
    for family in text_string_to_metric_families(exposition):
        for sample in family.samples:
            if sample.name != metric_name:
                continue
            handler = sample.labels["handler"]
            counts[handler] = counts.get(handler, 0.0) + sample.value

    return counts


def test_metrics_add_up_every_worker(tmp_path: Path) -> None:
    multiprocess_dir = tmp_path / "prometheus"

    _run_app(["/items/a"] * 3, scrape=False, multiprocess_dir=multiprocess_dir)
    _run_app(["/items/b"] * 2, scrape=False, multiprocess_dir=multiprocess_dir)
    exposition = _run_app([], scrape=True, multiprocess_dir=multiprocess_dir)

    new_counts = _requests_by_handler(exposition, "inference_http_requests_total")
    previous_counts = _requests_by_handler(exposition, "http_requests_total")
    family_names = [
        family.name for family in text_string_to_metric_families(exposition)
    ]

    assert new_counts == {"/items/{item_id}": 5.0}
    assert previous_counts == {"/items/{item_id}": 5.0}
    assert "num_inferences_total" in family_names
    assert not [
        name
        for name in family_names
        if name.startswith("process_") or name.startswith("python_")
    ]


def test_empty_multiprocess_dir_turns_multiprocess_mode_off() -> None:
    exposition = _run_app(["/items/a"], scrape=True, multiprocess_dir="")

    counts = _requests_by_handler(exposition, "inference_http_requests_total")

    assert counts == {"/items/{item_id}": 1.0}
