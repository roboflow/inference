"""Time SAM video prompt conversion on synthetic detections, without model weights.

Run this file against each checkout with its workflows and inference_models
packages on PYTHONPATH. Each sample measures one frame after warmup.
"""

from statistics import median, quantiles
from time import perf_counter_ns

import torch
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video_tensor import (
    extract_box_prompts_tensor,
)

from inference_models.models.base.object_detection import Detections


def _measure(*, device: str, count: int) -> None:
    detections = Detections(
        xyxy=torch.arange(4 * count, device=device).reshape(count, 4).float(),
        class_id=torch.arange(count, device=device) % 8,
        confidence=torch.linspace(0.2, 0.9, count, device=device),
    )
    for _ in range(20):
        extract_box_prompts_tensor(detections)

    samples = []
    if device == "cuda":
        torch.cuda.synchronize()

    for _ in range(200):
        start = perf_counter_ns()
        extract_box_prompts_tensor(detections)
        if device == "cuda":
            torch.cuda.synchronize()

        samples.append((perf_counter_ns() - start) / 1e6)

    p95 = quantiles(samples, n=100, method="inclusive")[94]
    print(f"{device} boxes={count} median={median(samples):.4f} ms p95={p95:.4f} ms")


if __name__ == "__main__":
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        for count in (1, 50):
            _measure(device=device, count=count)
