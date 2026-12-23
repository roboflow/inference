"""Explicit conversion and class-aware suppression of oriented predictions."""

from typing import Any

from pydantic import Field
from roboflow_workflows.v2.blocks import workload as work
from roboflow_workflows.v2.blocks.geometry.overlap import non_max_suppression
from roboflow_workflows.v2.data.oriented import (
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    axis_aligned,
)
from roboflow_workflows.v2.data.predictions import OBJECT_DETECTION_PREDICTION_KIND
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Output, Ref


class OrientedToAxisAligned(Block):
    """Discard orientation and return the tight axis-aligned envelope of each row."""

    type = "roboflow_core/oriented_to_axis_aligned@v1"
    prunable = True
    workload = work.DETECTION_PROCESSING
    outputs = {
        "predictions": Output(OBJECT_DETECTION_PREDICTION_KIND, source="predictions")
    }

    class Params(BlockParams):
        predictions: Ref(ORIENTED_OBJECT_DETECTION_PREDICTION_KIND) = Field(
            description="Ordered quadrilaterals or rotated rectangles."
        )

    def run(self, *, predictions: Any) -> dict:
        return {"predictions": axis_aligned(predictions)}


class OrientedNMS(Block):
    """Remove same-class duplicates using quadrilateral intersection over union."""

    type = "roboflow_core/oriented_nms@v1"
    prunable = True
    workload = work.DETECTION_PROCESSING
    outputs = {
        "predictions": Output(
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND, source="predictions"
        )
    }

    class Params(BlockParams):
        predictions: Ref(ORIENTED_OBJECT_DETECTION_PREDICTION_KIND) = Field(
            description="Ordered convex quadrilaterals or rotated rectangles."
        )
        iou_threshold: float = Field(
            default=0.5,
            ge=0,
            le=1,
            description="Suppress a lower scoring row above this polygon IoU.",
        )

    def run(self, *, predictions: Any, iou_threshold: float = 0.5) -> dict:
        return {
            "predictions": non_max_suppression(
                predictions, threshold=iou_threshold, use_masks=False
            )
        }
