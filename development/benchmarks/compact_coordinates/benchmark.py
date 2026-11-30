"""Measure root-coordinate conversion with compact inputs, without model/network I/O."""

import gc
import json
import resource
import sys
import time
import tracemalloc

import numpy as np
import supervision as sv
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
    sv_detections_to_root_coordinates,
)
from roboflow_workflows.execution_engine.constants import (
    SCALING_RELATIVE_TO_ROOT_PARENT_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)


def _benchmark() -> None:
    """Report conversion allocations and process peak RSS for a fixed crop fixture."""
    root = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="root"),
        numpy_image=np.zeros((1080, 1920, 3), dtype=np.uint8),
    )
    crop = WorkflowImageData.create_crop(
        origin_image_data=root,
        crop_identifier="crop",
        cropped_image=root.numpy_image[100:420, 100:420],
        offset_x=100,
        offset_y=100,
    )
    masks = np.zeros((300, 320, 320), dtype=bool)
    masks[:, 13:53, 21:61] = True
    masks[:, 20:30, 30:40] = False
    detections = sv.Detections(
        xyxy=sv.mask_to_xyxy(masks),
        mask=sv.CompactMask.from_dense(masks, sv.mask_to_xyxy(masks), (320, 320)),
    )
    detections = attach_parents_coordinates_to_sv_detections(
        detections=detections, image=crop
    )
    del masks
    for scale in (1.0, 1.5):
        detections.data[SCALING_RELATIVE_TO_ROOT_PARENT_KEY] = np.full(300, 1 / scale)
        gc.collect()
        tracemalloc.start()
        start = time.perf_counter()
        result = sv_detections_to_root_coordinates(detections)
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if sys.platform == "darwin" else rss * 1024
        print(
            json.dumps(
                dict(
                    scale=scale,
                    instances=300,
                    output_shape=[int(d) for d in result.mask.shape],
                    output_type=type(result.mask).__name__,
                    seconds=elapsed,
                    traced_peak_bytes=peak,
                    process_peak_rss_bytes=rss_bytes,
                )
            ),
            flush=True,
        )
        del result


if __name__ == "__main__":
    _benchmark()
