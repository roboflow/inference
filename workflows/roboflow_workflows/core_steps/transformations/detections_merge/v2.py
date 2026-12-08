from copy import deepcopy
from typing import Dict, List, Literal, Type

import numpy as np
import supervision as sv
from pydantic import ConfigDict
from roboflow_workflows.core_steps.transformations.detections_merge.v1 import (
    OUTPUT_KEY,
    DetectionsMergeBlockV1,
)
from roboflow_workflows.core_steps.transformations.detections_merge.v1 import (
    DetectionsMergeManifest as V1Manifest,
)
from roboflow_workflows.execution_engine.constants import (
    IMAGE_DIMENSIONS_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_ID_KEY,
    SCALING_RELATIVE_TO_PARENT_KEY,
    SCALING_RELATIVE_TO_ROOT_PARENT_KEY,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlockManifest,
)

_FRAME_METADATA_KEYS = (
    IMAGE_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_ID_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    SCALING_RELATIVE_TO_PARENT_KEY,
    SCALING_RELATIVE_TO_ROOT_PARENT_KEY,
)


def _copy_shared_frame_data(detections: sv.Detections) -> Dict[str, np.ndarray]:
    """Copy frame metadata shared by every row of a non-empty prediction."""
    frame_data = {}
    for key in _FRAME_METADATA_KEYS:
        if key not in detections.data:
            continue

        try:
            values = np.asarray(detections.data[key])
            shared_frame_value = np.all(values == values[0])
        except ValueError:
            # Partially populated frame columns can have ragged rows.
            return {}

        if not shared_frame_value:
            # A combined set can contain detections from different crops.
            return {}

        if not np.any(np.equal(values[0], None)):
            frame_data[key] = deepcopy(values[:1])

    return frame_data


class DetectionsMergeManifest(V1Manifest):
    model_config = ConfigDict(
        json_schema_extra={
            **V1Manifest.model_config["json_schema_extra"],
            "version": "v2",
            "long_description": V1Manifest.model_config["json_schema_extra"][
                "long_description"
            ]
            + "\n\nThe merged prediction preserves image dimensions and parent coordinates when the input describes a shared image frame, including an empty prediction with known frame metadata.",
        }
    )
    type: Literal["roboflow_core/detections_merge@v2"]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.DETECTION_PROCESSING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class DetectionsMergeBlockV2(DetectionsMergeBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return DetectionsMergeManifest

    def run(
        self, predictions: sv.Detections, class_name: str = "merged_detection"
    ) -> BlockResult:
        result = super().run(predictions=predictions, class_name=class_name)
        if predictions is None:
            return result

        merged = result[OUTPUT_KEY]
        if len(predictions) == 0:
            merged.metadata.update(
                {
                    key: deepcopy(predictions.metadata[key])
                    for key in _FRAME_METADATA_KEYS
                    if key in predictions.metadata
                    and not np.any(np.equal(predictions.metadata[key], None))
                }
            )
            return result

        frame_data = _copy_shared_frame_data(predictions)
        if ROOT_PARENT_COORDINATES_KEY in frame_data and np.issubdtype(
            merged.xyxy.dtype, np.integer
        ):
            # Projection adds the crop origin in place, including fractional offsets.
            merged.xyxy = merged.xyxy.astype(np.float64)
        merged.data.update(frame_data)
        return result
