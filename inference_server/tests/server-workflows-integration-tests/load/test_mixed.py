"""Bounded mixed traffic against the same HTTP server as the acceptance cases."""

import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import median, quantiles
from time import perf_counter

from scenarios import SMOKE_CASES, execute


def _timed(pair):
    version, case = pair
    started = perf_counter()
    execute(case, version=version)
    return perf_counter() - started


def test_mixed_workflows():
    """Warm the models and check every response under mixed V1 and V2 traffic."""
    concurrency = int(os.getenv("WORKFLOWS_LOAD_CONCURRENCY", "6"))
    rounds = int(os.getenv("WORKFLOWS_LOAD_ROUNDS", "8"))
    assert 1 <= concurrency <= 16 and 1 <= rounds <= 100
    pairs = list(product(SMOKE_CASES, ("1.0", "2.0")))
    requests = [(version, case) for case, version in pairs]
    for pair in requests:
        _timed(pair)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        durations = list(pool.map(_timed, requests * rounds))
    elapsed = perf_counter() - started
    p95 = quantiles(durations, n=100, method="inclusive")[94]
    print(
        f"{len(durations)} requests, {concurrency} clients, {len(durations)/elapsed:.2f} req/s, p50 {median(durations):.3f}s, p95 {p95:.3f}s"
    )
