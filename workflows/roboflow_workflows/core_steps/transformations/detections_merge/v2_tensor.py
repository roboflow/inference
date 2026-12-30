from copy import deepcopy
from typing import List, Literal, Type

from pydantic import ConfigDict
from roboflow_workflows.core_steps.transformations.detections_merge.v1_tensor import (
    OUTPUT_KEY,
    DetectionsMergeBlockV1,
)
from roboflow_workflows.core_steps.transformations.detections_merge.v1_tensor import (
    DetectionsMergeManifest as V1Manifest,
)
from roboflow_workflows.core_steps.transformations.detections_merge.v1_tensor import (
    TensorNativeMergeInput,
    _build_merged_image_metadata,
    _extract_bbox_detections,
)
from roboflow_workflows.execution_engine.constants import (
    IMAGE_DIMENSIONS_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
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
        self, predictions: TensorNativeMergeInput, class_name: str = "merged_detection"
    ) -> BlockResult:
        result = super().run(predictions=predictions, class_name=class_name)
        merged = result[OUTPUT_KEY]
        if len(merged) > 0:
            return result

        detections = _extract_bbox_detections(predictions)
        source_metadata = detections.image_metadata if detections is not None else None
        if not source_metadata and isinstance(predictions, tuple):
            keypoints, _ = predictions
            if keypoints is not None:
                source_metadata = keypoints.image_metadata
        if not source_metadata:
            return result

        frame_metadata = _build_merged_image_metadata(
            source_metadata=source_metadata, class_id=0, class_name=class_name
        )
        for key in (
            IMAGE_DIMENSIONS_KEY,
            PARENT_COORDINATES_KEY,
            PARENT_DIMENSIONS_KEY,
            ROOT_PARENT_COORDINATES_KEY,
            ROOT_PARENT_DIMENSIONS_KEY,
        ):
            values = frame_metadata[key]
            if values is not None:
                values = list(values)
                frame_metadata[key] = None if None in values else values
        merged.image_metadata = deepcopy(frame_metadata)
        return result
