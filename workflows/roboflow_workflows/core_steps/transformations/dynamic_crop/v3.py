"""Dynamic Crop v3 preserves the source video clock for tracked detections."""

from typing import Literal, Type

from pydantic import ConfigDict
from roboflow_workflows.core_steps.transformations.dynamic_crop.v2 import (
    LONG_DESCRIPTION as V2_LONG_DESCRIPTION,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v2 import (
    BlockManifest as V2BlockManifest,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v2 import (
    DynamicCropBlockV2,
)
from roboflow_workflows.prototypes.block import WorkflowBlockManifest

TRACKED_VIDEO_DESCRIPTION = """

## Tracked video crops

Connect a tracker such as Byte Tracker before Dynamic Crop to run Action
Recognition v3 on each track separately. The crop keeps the source frame number,
timestamp, FPS and file metadata. Its video identifier combines the source video
and tracker ID, for example `camera | crop: track:0`. The detection ID still
identifies each individual crop. Still images and detections without a track
(missing ID, `None`, `NaN` or `-1`) retain the per-detection behavior of v2.

A tracker ID identifies one track. If the tracker loses a person and assigns
a new ID, that person starts a new stream. Missing detections leave gaps in the
source frame numbers. Dynamic Crop emits no crop for an absent object and sends
no end-of-track signal. If the object disappears before the final video frame,
Action Recognition can leave its last window unanalyzed and actions incomplete.
"""

LONG_DESCRIPTION = V2_LONG_DESCRIPTION + TRACKED_VIDEO_DESCRIPTION


class BlockManifest(V2BlockManifest):
    """Keep the v2 inputs and outputs, including both source outputs."""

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
    """Crop detections into separate video streams per source and track."""

    preserve_track_metadata = True

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        """Return the Dynamic Crop v3 manifest."""
        return BlockManifest
