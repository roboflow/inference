"""Compare compact NMM memory and output hashes across the Supervision upgrade."""

import gc
import hashlib
import json
import resource
import sys
import time
import tracemalloc

import numpy as np
import supervision as sv


def _benchmark() -> None:
    crop = np.ones((1, 128, 128), dtype=bool)
    crop[:, 20:30, 20:30] = False
    encoded = sv.CompactMask.from_dense(
        crop, sv.mask_to_xyxy(crop), image_shape=(128, 128)
    )
    masks = sv.CompactMask(
        rles=[encoded._rles[0].copy() for _ in range(128)],
        crop_shapes=np.tile([128, 128], (128, 1)).astype(np.int32),
        offsets=np.tile([200, 100], (128, 1)).astype(np.int32),
        image_shape=(1080, 1920),
    )
    detections = sv.Detections(
        xyxy=np.tile([200, 100, 327, 227], (128, 1)).astype(np.float32),
        mask=masks,
        confidence=np.linspace(0.5, 0.99, 128).astype(np.float32),
        class_id=np.zeros(128, dtype=int),
        data={"source": np.arange(128)},
    )
    if sv.__version__ == "0.30.9":
        operation = lambda: detections.with_nmm(threshold=0.5)
    else:
        from roboflow_workflows.core_steps.fusion.detections_stitch.overlap import (
            with_nmm,
        )

        operation = lambda: with_nmm(detections, threshold=0.5)

    gc.collect()
    tracemalloc.start()
    start = time.perf_counter()
    output = operation()
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = hashlib.sha256()
    for array in (
        output.xyxy,
        output.confidence,
        output.class_id,
        output.mask.to_dense(),
        output.data["source"],
    ):
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    print(
        json.dumps(
            {
                "supervision": sv.__version__,
                "instances": 128,
                "seconds": elapsed,
                "traced_peak_bytes": peak,
                "process_peak_rss_bytes": (
                    rss if sys.platform == "darwin" else rss * 1024
                ),
                "output_sha256": digest.hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    _benchmark()
