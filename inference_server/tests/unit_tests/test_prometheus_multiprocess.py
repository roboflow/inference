"""``/metrics`` adds up every uvicorn worker when ``PROMETHEUS_MULTIPROC_DIR`` is set.

Each scenario runs in a fresh Python process: ``prometheus_client`` decides at
import time whether it runs in multiprocess mode. Separate processes that share
one folder stand in for uvicorn workers.
"""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, Iterator, List

import pytest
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
    multiprocess_dir: Path,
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
    # process_* is only collected on Linux; python_* everywhere.
    assert "python_info" in family_names
    assert "python_gc_objects_collected" in family_names


# Seconds a holding worker gets to start serving its request.
READY_TIMEOUT = 120

WORKER_SCRIPT = """
import json
import sys
import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_server.middlewares.concurrency_limit import (
    ConcurrencyLimitMetrics,
    ConcurrencyLimitMiddleware,
)
from inference_server.prometheus import build_registries, install_prometheus_metrics

limit = json.loads(sys.argv[1])

registries = build_registries()
app = FastAPI()
release = threading.Event()


@app.get("/hold")
def hold():
    sys.stdout.write("holding\\n")
    sys.stdout.flush()
    release.wait()
    return {}


if limit:
    app.add_middleware(
        ConcurrencyLimitMiddleware,
        max_concurrent_requests=limit,
        queue_timeout=5,
        metrics=ConcurrencyLimitMetrics(registries[1]),
    )
install_prometheus_metrics(app, registries=registries)

with TestClient(app) as client:
    if limit:
        threading.Thread(target=client.get, args=("/hold",), daemon=True).start()
        # Runs until the test kills it.
        sys.stdin.read()
    else:
        sys.stdout.write(client.get("/metrics").text)
"""


def _worker_env(multiprocess_dir: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env["PROMETHEUS_MULTIPROC_DIR"] = str(multiprocess_dir)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    return env


@pytest.fixture
def start_holding_worker() -> Iterator[Callable[[int, Path], subprocess.Popen]]:
    workers = []

    def start(limit: int, multiprocess_dir: Path) -> subprocess.Popen:
        worker = subprocess.Popen(
            [sys.executable, "-c", WORKER_SCRIPT, json.dumps(limit)],
            cwd=PACKAGE_ROOT,
            env=_worker_env(multiprocess_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        # Registered before the readiness wait, so teardown kills it if that fails.
        workers.append(worker)
        _wait_until_holding(worker)

        return worker

    yield start
    for worker in workers:
        worker.kill()
        worker.wait()


def _wait_until_holding(worker: subprocess.Popen) -> None:
    lines = []
    reader = threading.Thread(
        target=lambda: lines.append(worker.stdout.readline()), daemon=True
    )
    reader.start()
    reader.join(timeout=READY_TIMEOUT)

    assert lines == ["holding\n"], "the worker never started holding a request"


def _scrape_gauges(multiprocess_dir: Path) -> Dict[str, float]:
    completed = subprocess.run(
        [sys.executable, "-c", WORKER_SCRIPT, json.dumps(0)],
        cwd=PACKAGE_ROOT,
        env=_worker_env(multiprocess_dir),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    gauges = _concurrency_gauges(completed.stdout)

    return gauges


def _concurrency_gauges(exposition: str) -> Dict[str, float]:
    gauges = {
        sample.name: sample.value
        for family in text_string_to_metric_families(exposition)
        for sample in family.samples
        if sample.name
        in (
            "inference_concurrency_limit",
            "inference_requests_in_flight",
            "inference_requests_queued",
        )
    }

    return gauges


def test_concurrency_gauges_add_up_live_workers_only(
    tmp_path: Path, start_holding_worker
) -> None:
    multiprocess_dir = tmp_path / "prometheus"
    multiprocess_dir.mkdir()
    workers = [start_holding_worker(limit, multiprocess_dir) for limit in (2, 3)]
    both_alive = _scrape_gauges(multiprocess_dir)
    # A crashed worker never cleans up after itself.
    workers[0].kill()
    workers[0].wait()
    one_alive = _scrape_gauges(multiprocess_dir)

    assert both_alive == {
        "inference_concurrency_limit": 5.0,
        "inference_requests_in_flight": 2.0,
        "inference_requests_queued": 0.0,
    }
    assert one_alive == {
        "inference_concurrency_limit": 3.0,
        "inference_requests_in_flight": 1.0,
        "inference_requests_queued": 0.0,
    }


REUSED_PID_SCRIPT = """
import os
import shutil
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_server.middlewares.concurrency_limit import (
    ConcurrencyLimitMetrics,
    ConcurrencyLimitMiddleware,
)
from inference_server.prometheus import build_registries, install_prometheus_metrics

# This process takes the PID of a dead worker: its gauge file is already there.
multiprocess_dir = Path(os.environ["PROMETHEUS_MULTIPROC_DIR"])
shutil.copy(sys.argv[1], multiprocess_dir / f"gauge_livesum_{os.getpid()}.db")

registries = build_registries()
app = FastAPI()
app.add_middleware(
    ConcurrencyLimitMiddleware,
    max_concurrent_requests=4,
    queue_timeout=5,
    metrics=ConcurrencyLimitMetrics(registries[1]),
)
install_prometheus_metrics(app, registries=registries)

with TestClient(app) as client:
    sys.stdout.write(client.get("/metrics").text)
"""


def _start_dead_worker_files(
    multiprocess_dir: Path,
    start_holding_worker: Callable[[int, Path], subprocess.Popen],
) -> int:
    worker = start_holding_worker(2, multiprocess_dir)
    worker.kill()
    worker.wait()

    return worker.pid


def test_worker_reusing_a_dead_worker_pid_starts_from_zero(
    tmp_path: Path, start_holding_worker
) -> None:
    multiprocess_dir = tmp_path / "prometheus"
    multiprocess_dir.mkdir()
    dead_pid = _start_dead_worker_files(
        multiprocess_dir, start_holding_worker=start_holding_worker
    )
    (dead_gauge_file,) = multiprocess_dir.glob(f"gauge_livesum_{dead_pid}.db")
    completed = subprocess.run(
        [sys.executable, "-c", REUSED_PID_SCRIPT, str(dead_gauge_file)],
        cwd=PACKAGE_ROOT,
        env=_worker_env(multiprocess_dir),
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert _concurrency_gauges(completed.stdout) == {
        "inference_concurrency_limit": 4.0,
        "inference_requests_in_flight": 0.0,
        "inference_requests_queued": 0.0,
    }
