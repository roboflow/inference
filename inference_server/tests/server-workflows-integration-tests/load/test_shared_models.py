"""Launch concurrent V1 and V2 requests for the same model on one server."""

import os
from concurrent.futures import ThreadPoolExecutor
from statistics import quantiles
from threading import Barrier
from time import perf_counter

import pytest
import requests
from scenarios import execute, specification


def _send(case, *, version, barrier):
    def synchronized_post(*args, **kwargs):
        nonlocal start, end
        barrier.wait(timeout=30)
        start = perf_counter()
        response = requests.post(*args, **kwargs)
        end = perf_counter()
        return response

    start = end = None
    execute(case, version=version, post=synchronized_post)
    return version, start, end


def _check_registration(model_id):
    url = os.getenv("WORKFLOWS_TEST_URL", "http://127.0.0.1:19076").rstrip("/")
    response = requests.get(url + "/model/registry", timeout=10, allow_redirects=False)
    assert response.status_code == 200
    matches = [
        model["model_id"]
        for model in response.json()["models"]
        if model_id == model["model_id"]
        or model_id in (model.get("request_aliases") or [])
    ]
    assert len(matches) == 1, (model_id, matches)


@pytest.mark.parametrize(
    "case", ["detection", "segmentation", "classification", "pose"]
)
def test_shared_model_across_engines(case):
    """Check overlapping HTTP calls and a single logical registration per model."""
    clients = int(os.getenv("WORKFLOWS_LOAD_CONCURRENCY", "6"))
    rounds = int(os.getenv("WORKFLOWS_LOAD_ROUNDS", "8"))
    assert 1 <= clients <= 16 and 1 <= rounds <= 100
    if clients == 1:
        pytest.skip("Concurrent V1/V2 requests require at least two clients")

    versions = ("1.0", "2.0")
    model_ids = {
        specification(case, version=version)["steps"][0]["model_id"]
        for version in versions
    }
    assert len(model_ids) == 1
    model_id = model_ids.pop()
    for version in versions:
        execute(case, version=version)
    _check_registration(model_id)

    durations = {version: [] for version in versions}
    with ThreadPoolExecutor(max_workers=clients) as pool:
        for wave in range(rounds):
            barrier = Barrier(clients)
            futures = [
                pool.submit(
                    _send, case, version=versions[(index + wave) % 2], barrier=barrier
                )
                for index in range(clients)
            ]
            calls = [future.result() for future in futures]
            assert any(
                left != right and max(a, c) < min(b, d)
                for left, a, b in calls
                for right, c, d in calls
            ), f"No overlapping V1/V2 HTTP calls for {model_id} in wave {wave}"
            for version, start, end in calls:
                durations[version].append(end - start)
    _check_registration(model_id)
    for version, samples in durations.items():
        p95 = (
            quantiles(samples, n=100, method="inclusive")[94]
            if len(samples) > 1
            else samples[0]
        )
        print(f"{model_id} V{version}: {len(samples)} requests, HTTP p95 {p95:.3f}s")
