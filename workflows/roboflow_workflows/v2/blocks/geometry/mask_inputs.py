"""Instance-segmentation inputs of the region blocks: predictions or a view.

The region blocks accept both instance-segmentation kinds (decision 018). What
they read from a ``SegmentationView`` depends on whether they need mask pixels:

    need                   InstanceDetections        SegmentationView
    boxes only             image-coordinate boxes    view.detections (no masks,
                                                     nothing materialized)
    mask pixels            image-coordinate masks    reference masks:
                                                     mask_provider_of(view)
                                                     .binary(fidelity="reference")

``roboflow_core/dynamic_crop@v1`` needs masks for its fade and to preserve
native instance masks when the caller requests per-crop predictions.
``roboflow_core/detections_stitch@v1`` and ``roboflow_core/bounding_rect@v1`` need mask pixels.

Reference masks are never an approximation. They cost what the view's
representation costs: nothing for a dense-fallback view, one full-resolution
``(N, H, W)`` upscale for a grid-backed view, computed once per view and
shared. Rows, metadata and the row record are the view's own in both cases.
"""

from typing import Any

from roboflow_workflows.v2.data.masks import (
    INSTANCE_SEGMENTATION_VIEW_KIND,
    SegmentationView,
)
from roboflow_workflows.v2.data.masks.grid import (
    image_detections_of,
    image_predictions_of,
)
from roboflow_workflows.v2.data.masks.providers import mask_provider_of

from inference_models.models.base.instance_segmentation import InstanceDetections

__all__ = [
    "INSTANCE_SEGMENTATION_VIEW_KIND",
    "boxes_of_view",
    "instance_predictions_of",
]


def boxes_of_view(payload: Any) -> Any:
    """Extract image-coordinate boxes from either segmentation representation.

    Args:
        payload: A native prediction, a ``SegmentationView`` or ``None``.

    Returns:
        Box-only detections for native instances and views, without materializing
        masks. Other inputs pass through unchanged.
    """
    if isinstance(payload, InstanceDetections):
        return image_detections_of(payload)
    if not isinstance(payload, SegmentationView):
        return payload

    detections = payload.detections

    return detections


def instance_predictions_of(payload: Any) -> Any:
    """Return segmentation predictions with reference masks in image coordinates.

    Args:
        payload: A native prediction, a ``SegmentationView`` or ``None``.

    Returns:
        Native instances normalized to image pixels or dense reference masks
        for a view. Other inputs pass through unchanged.
    """
    if isinstance(payload, InstanceDetections):
        return image_predictions_of(payload)
    if not isinstance(payload, SegmentationView):
        return payload

    masks = mask_provider_of(payload).binary(fidelity="reference")
    predictions = masks.predictions

    return predictions
