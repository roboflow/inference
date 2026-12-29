"""End-to-end checks of what ``/metrics`` exposes on the legacy server.

Each scenario runs in a fresh Python process: ``prometheus_client`` decides at
import time whether it runs in multiprocess mode, and the legacy server
registers its metrics in the process-global registry.
"""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import pytest
from prometheus_client.parser import text_string_to_metric_families

REPO_ROOT = Path(__file__).resolve().parents[5]

APP_SCRIPT = """
import json
import sys

from fastapi import APIRouter, FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient

import inference.core.managers.sam3_metrics  # registers a counter at import
from inference.core.managers.prometheus import InferenceInstrumentator


class _NoModels:
    def models(self):
        return {}


requests_to_send, scrape = json.loads(sys.argv[1])

app = FastAPI()


@app.get("/items/{item_id}")
def get_item(item_id: str):
    return {"item_id": item_id}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


# As in the server: the builder is an included router, and the landing page is
# mounted at "/" after every route, so it serves the paths no route claims.
builder_router = APIRouter()


@builder_router.get("/edit/{workflow_id}")
def edit_workflow(workflow_id: str):
    return {"workflow_id": workflow_id}


app.include_router(builder_router, prefix="/build")
InferenceInstrumentator(app, model_manager=_NoModels(), endpoint="/metrics")
app.mount("/", PlainTextResponse("landing page"), name="root")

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
    multiprocess_dir: Optional[Path] = None,
) -> str:
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "PROMETHEUS_MULTIPROC_DIR"
    }
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    if multiprocess_dir is not None:
        env["PROMETHEUS_MULTIPROC_DIR"] = str(multiprocess_dir)

    completed = subprocess.run(
        [sys.executable, "-c", APP_SCRIPT, json.dumps([requests_to_send, scrape])],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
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


def _family_names(exposition: str) -> List[str]:
    family_names = [
        family.name for family in text_string_to_metric_families(exposition)
    ]

    return family_names


def test_single_process_exposes_new_counter_with_route_templates() -> None:
    exposition = _run_app(
        ["/items/abc", "/items/def", "/healthz", "/metrics", "/not-a-route"],
        scrape=True,
    )

    counts = _requests_by_handler(exposition, "inference_http_requests_total")

    assert counts == {"/items/{item_id}": 2.0, "none": 1.0}


def test_included_router_is_counted_by_route_template() -> None:
    exposition = _run_app(["/build/edit/abc", "/build/edit/def"], scrape=True)

    counts = _requests_by_handler(exposition, "inference_http_requests_total")

    assert counts == {"/build/edit/{workflow_id}": 2.0}


def test_requests_served_by_the_landing_page_are_grouped_under_none() -> None:
    # /readiness has no route here. A probe is not counted even then.
    exposition = _run_app(["/", "/not-a-route", "/readiness"], scrape=True)

    counts = _requests_by_handler(exposition, "inference_http_requests_total")

    assert counts == {"none": 2.0}


def test_single_process_keeps_previous_names_and_process_metrics() -> None:
    exposition = _run_app(["/items/abc"], scrape=True)

    family_names = _family_names(exposition)

    assert "http_requests" in family_names
    assert "http_request_duration_seconds" in family_names
    assert "num_inferences_total" in family_names
    assert "inference_sam3_visual_segment_embedding_cache" in family_names
    # process_* is only collected on Linux; python_* everywhere.
    assert "python_info" in family_names
    assert "python_gc_objects_collected" in family_names


def test_multiprocess_mode_adds_up_every_worker(tmp_path: Path) -> None:
    # Created before the processes start, like docker/entrypoint/run_uvicorn.sh
    # does: counters created at import time need it.
    multiprocess_dir = tmp_path / "prometheus"
    multiprocess_dir.mkdir()

    # Two processes stand in for two uvicorn workers sharing one folder.
    _run_app(["/items/a"] * 3, scrape=False, multiprocess_dir=multiprocess_dir)
    _run_app(["/items/b"] * 2, scrape=False, multiprocess_dir=multiprocess_dir)
    exposition = _run_app([], scrape=True, multiprocess_dir=multiprocess_dir)

    new_counts = _requests_by_handler(exposition, "inference_http_requests_total")
    previous_counts = _requests_by_handler(exposition, "http_requests_total")
    family_names = _family_names(exposition)

    assert new_counts == {"/items/{item_id}": 5.0}
    assert previous_counts == {"/items/{item_id}": 5.0}
    assert "num_inferences_total" in family_names
    assert "inference_sam3_visual_segment_embedding_cache" in family_names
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

from inference.core.interfaces.http.middlewares.concurrency_limit import (
    ConcurrencyLimitMiddleware,
)
from inference.core.managers.prometheus import InferenceInstrumentator


class _NoModels:
    def models(self):
        return {}


limit = json.loads(sys.argv[1])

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
        ConcurrencyLimitMiddleware, max_concurrent_requests=limit, queue_timeout=5
    )
InferenceInstrumentator(app, model_manager=_NoModels(), endpoint="/metrics")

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
    env["DISABLE_VERSION_CHECK"] = "True"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    return env


@pytest.fixture
def start_holding_worker() -> Iterator[Callable[[int, Path], subprocess.Popen]]:
    workers = []

    def start(limit: int, multiprocess_dir: Path) -> subprocess.Popen:
        worker = subprocess.Popen(
            [sys.executable, "-c", WORKER_SCRIPT, json.dumps(limit)],
            cwd=REPO_ROOT,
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
        cwd=REPO_ROOT,
        env=_worker_env(multiprocess_dir),
        capture_output=True,
        text=True,
        timeout=180,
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

from inference.core.interfaces.http.middlewares.concurrency_limit import (
    ConcurrencyLimitMiddleware,
)
from inference.core.managers.prometheus import InferenceInstrumentator


class _NoModels:
    def models(self):
        return {}

# This process takes the PID of a dead worker: its gauge file is already there.
multiprocess_dir = Path(os.environ["PROMETHEUS_MULTIPROC_DIR"])
shutil.copy(sys.argv[1], multiprocess_dir / f"gauge_livesum_{os.getpid()}.db")

app = FastAPI()
app.add_middleware(
    ConcurrencyLimitMiddleware, max_concurrent_requests=4, queue_timeout=5
)
InferenceInstrumentator(app, model_manager=_NoModels(), endpoint="/metrics")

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
        cwd=REPO_ROOT,
        env=_worker_env(multiprocess_dir),
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    assert _concurrency_gauges(completed.stdout) == {
        "inference_concurrency_limit": 4.0,
        "inference_requests_in_flight": 0.0,
        "inference_requests_queued": 0.0,
    }
