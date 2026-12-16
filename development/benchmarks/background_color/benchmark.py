"""Benchmark a 1080p background overlay with one or 50 boolean masks."""

from hashlib import sha256
from statistics import median, quantiles
from time import perf_counter_ns

import cv2
import numpy as np
import supervision as sv
from roboflow_workflows.core_steps.visualizations.common.annotators.background_color import (
    BackgroundColorAnnotator,
)


def _measure(count: int) -> None:
    rng = np.random.default_rng(7)
    scene = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    masks = np.zeros((count, 1080, 1920), dtype=np.uint8)
    for mask in masks:
        center = rng.integers((60, 100), (1860, 980)).tolist()
        cv2.ellipse(mask, center, (60, 100), 0, 0, 360, 1, -1)

    detections = sv.Detections(xyxy=np.zeros((count, 4)), mask=masks.view(bool))
    annotator = BackgroundColorAnnotator()
    for _ in range(5):
        annotator.annotate(scene=scene, detections=detections)

    samples = []
    for _ in range(25):
        start = perf_counter_ns()
        result = annotator.annotate(scene=scene, detections=detections)
        samples.append((perf_counter_ns() - start) / 1e6)

    p95 = quantiles(samples, n=100, method="inclusive")[94]
    print(f"masks={count} median={median(samples):.3f} ms p95={p95:.3f} ms")
    print(f"sha256={sha256(result).hexdigest()}")


if __name__ == "__main__":
    for count in (1, 50):
        _measure(count)
