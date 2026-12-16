"""Benchmark Streamvision mosaics with four equal or mixed-size frames."""

from hashlib import sha256
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np
from streamvision.stream.support.images import create_tiles


def _measure(*, mixed: bool) -> None:
    rng = np.random.default_rng(7)
    frames = [
        rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8) for _ in range(4)
    ]
    if mixed:
        frames[-1] = frames[-1][:481, :853]

    for _ in range(5):
        create_tiles(frames, single_tile_size=(1280, 720))

    samples = []
    for _ in range(50):
        start = perf_counter_ns()
        result = create_tiles(frames, single_tile_size=(1280, 720))
        samples.append((perf_counter_ns() - start) / 1e6)

    p95 = quantiles(samples, n=100, method="inclusive")[94]
    print(f"mixed={mixed} median={median(samples):.3f} ms p95={p95:.3f} ms")
    print(f"sha256={sha256(result).hexdigest()}")


if __name__ == "__main__":
    for mixed in (False, True):
        _measure(mixed=mixed)
