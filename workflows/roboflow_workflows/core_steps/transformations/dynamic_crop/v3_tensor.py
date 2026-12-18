"""Tensor-native Dynamic Crop v3 with per-track video metadata."""

from typing import Literal, Type

from pydantic import ConfigDict
from roboflow_workflows.core_steps.transformations.dynamic_crop.v2_tensor import (
    LONG_DESCRIPTION as V2_LONG_DESCRIPTION,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v2_tensor import (
    BlockManifest as V2BlockManifest,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v2_tensor import (
    DynamicCropBlockV2,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v3 import (
    TRACKED_VIDEO_DESCRIPTION,
)
from roboflow_workflows.prototypes.block import WorkflowBlockManifest

LONG_DESCRIPTION = V2_LONG_DESCRIPTION + TRACKED_VIDEO_DESCRIPTION


class BlockManifest(V2BlockManifest):
    """Keep the v2 tensor inputs and outputs, including both source outputs."""

    discover_work_operations = V2BlockManifest.discover_work_operations
    discover_dependent_resources = V2BlockManifest.discover_dependent_resources
    get_actual_restrictions = V2BlockManifest.get_actual_restrictions

    model_config = ConfigDict(
        json_schema_extra={
            **V2BlockManifest.model_config["json_schema_extra"],
            "version": "v3",
            "long_description": LONG_DESCRIPTION,
        }
    )
    type: Literal["roboflow_core/dynamic_crop@v3"]


class DynamicCropBlockV3(DynamicCropBlockV2):
    """Crop native predictions into separate video streams per source and track."""

    preserve_track_metadata = True

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        """Return the tensor-native Dynamic Crop v3 manifest."""
        return BlockManifest
