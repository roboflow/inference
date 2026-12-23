"""Bounded mixed traffic against the same HTTP server as the acceptance cases."""

import os
from concurrent.futures import ThreadPoolExecutor
from statistics import median, quantiles
from time import perf_counter

from load import v1_workflows as v1
from load import v2_workflows as v2
from load.latency import report_pair

WORKFLOWS = (
    v1.focus,
    v2.focus,
    v1.contours,
    v2.contours,
    v1.pose,
    v2.pose,
    v1.grayscale,
    v2.grayscale,
    v1.detection,
    v2.detection,
    v1.boxes,
    v2.boxes,
    v1.labels,
    v2.labels,
    v1.segmentation,
    v2.segmentation,
    v1.masks,
    v2.masks,
    v1.classification,
    v2.classification,
    v1.dog_breeds,
    v2.dog_breeds,
    v1.empty,
    v2.empty,
    v1.batch,
    v2.batch,
    v1.slice_overlapping_images,
    v2.slice_overlapping_images,
    v1.sahi_detection_and_stitch,
    v2.sahi_detection_and_stitch,
    v1.area_in_calibrated_units,
    v2.area_in_calibrated_units,
    v1.json_selects_detector,
    v2.json_selects_detector,
)


def _timed(workflow):
    started = perf_counter()
    workflow()
    return perf_counter() - started


def test_mixed_workflows(record_property):
    """Warm the models and check every response under mixed V1 and V2 traffic."""
    concurrency = int(os.getenv("WORKFLOWS_LOAD_CONCURRENCY", "6"))
    rounds = int(os.getenv("WORKFLOWS_LOAD_ROUNDS", "8"))
    assert 1 <= concurrency <= 16 and 1 <= rounds <= 100
    for workflow in WORKFLOWS:
        workflow()
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        durations = list(pool.map(_timed, WORKFLOWS * rounds))
    elapsed = perf_counter() - started
    p95 = quantiles(durations, n=100, method="inclusive")[94]
    print(
        f"{len(durations)} requests, {concurrency} clients, {len(durations)/elapsed:.2f} req/s, p50 {median(durations):.3f}s, p95 {p95:.3f}s"
    )

    for left, right in zip(WORKFLOWS[::2], WORKFLOWS[1::2], strict=True):
        assert left.__name__ == right.__name__
        report_pair(
            left.__name__,
            durations[WORKFLOWS.index(left) :: len(WORKFLOWS)],
            durations[WORKFLOWS.index(right) :: len(WORKFLOWS)],
            record_property=record_property,
        )
