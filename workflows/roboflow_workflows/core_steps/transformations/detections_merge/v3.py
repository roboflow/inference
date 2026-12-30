from copy import deepcopy
from typing import Dict, List, Literal, Type
from uuid import uuid4

import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS,
    NATIVE_OBB,
    empty_native_like,
    is_native_obb,
    native_corners,
    native_obb_in_frame,
    native_obb_to_sv,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    corners_to_xyxy,
    min_area_obb,
)
from roboflow_workflows.core_steps.transformations.detections_merge.v1 import (
    OUTPUT_KEY,
    DetectionsMergeBlockV1,
)
from roboflow_workflows.core_steps.transformations.detections_merge.v1 import (
    DetectionsMergeManifest as V1Manifest,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
    INFERENCE_ID_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    PREDICTION_TYPE_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_ID_KEY,
    SCALING_RELATIVE_TO_PARENT_KEY,
    SCALING_RELATIVE_TO_ROOT_PARENT_KEY,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import (
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    Selector,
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
            "version": "v3",
            "long_description": V1Manifest.model_config["json_schema_extra"][
                "long_description"
            ]
            + "\n\nThe merged prediction preserves image dimensions and parent coordinates when the input describes a shared image frame, including an empty prediction with known frame metadata."
            + "\n\nOriented detections (rotated boxes) are accepted as well. They are merged into the smallest rotated rectangle that contains every input box, and the output is an oriented prediction in the same image frame. A single input box is kept as it is. The merged class has no front (`heading` is false): if the class table of the input already gives `class_name` a front, the block fails instead of mixing the two meanings. A box that a perspective warp turned into a general quadrilateral is covered by the rectangle like any other box.",
        }
    )
    type: Literal["roboflow_core/detections_merge@v3"]
    predictions: Selector(
        kind=[
            OBJECT_DETECTION_PREDICTION_KIND,
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
            INSTANCE_SEGMENTATION_PREDICTION_KIND,
            KEYPOINT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(
        description="Detection predictions containing multiple detections to merge into a single detection. Supports object detection, oriented object detection, instance segmentation, or keypoint detection predictions. All input detections will be combined into one merged detection with a union bounding box that encompasses all input detections; oriented detections are merged into the smallest rotated rectangle around them. If empty detections are provided, the block returns an empty detection result. The merged detection will contain all input detections within its bounding box boundaries.",
        examples=["$steps.object_detection_model.predictions"],
    )

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name=OUTPUT_KEY,
                kind=[
                    OBJECT_DETECTION_PREDICTION_KIND,
                    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                ],
            ),
        ]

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


class DetectionsMergeBlockV3(DetectionsMergeBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return DetectionsMergeManifest

    def run(
        self, predictions: sv.Detections, class_name: str = "merged_detection"
    ) -> BlockResult:
        if is_native_obb(predictions):
            return {
                OUTPUT_KEY: merge_oriented_detections(
                    predictions=predictions, class_name=class_name
                )
            }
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


def merge_oriented_detections(
    predictions: sv.Detections, class_name: str
) -> sv.Detections:
    """Merge oriented detections into the smallest rotated rectangle around them.

    The rectangle comes from ``min_area_obb``; one input box is kept as it is,
    also when a perspective warp left it a general quadrilateral. Confidence is
    that of the lowest-confidence input row and the class id is 0, as for
    upright boxes. The merged box has no front, so its ``heading`` is False and
    ``class_name`` enters the class table without one. The image frame, the
    prediction type and the inference id are carried over; other columns of the
    input rows are not.

    Args:
        predictions: Native oriented detections.
        class_name: Class of the merged detection.

    Returns:
        One oriented detection, or a zero-row copy of an empty input with its
        header kept.

    Raises:
        RuntimeInputError: If the class table of the input says that
            ``class_name`` has a front.
    """
    source = native_obb_to_sv(predictions)
    if len(source) == 0:
        return empty_native_like(predictions)
    class_heading = dict(source.metadata["class_heading"])
    if class_heading.get(class_name):
        raise RuntimeInputError(
            public_message=f"Detections Merge cannot name the merged detection "
            f"'{class_name}': this class has a front in the oriented predictions, "
            f"and a merged box has none. Use another `class_name`.",
            context="workflow_execution | step_execution",
        )
    class_heading[class_name] = False
    corners = native_corners(source)
    if len(source) > 1:
        corners = min_area_obb(corners)[None]
    lowest_conf_idx = int(np.argmin(source.confidence))
    merged = sv.Detections(
        xyxy=corners_to_xyxy(corners),
        confidence=source.confidence[[lowest_conf_idx]],
        class_id=np.array([0]),
        data={
            CORNERS: corners,
            "heading": np.array([False]),
            "class_name": np.array([class_name]),
            DETECTION_ID_KEY: np.array([str(uuid4())]),
            NATIVE_OBB: np.array([True]),
            PREDICTION_TYPE_KEY: source.data[PREDICTION_TYPE_KEY][[lowest_conf_idx]],
            INFERENCE_ID_KEY: source.data[INFERENCE_ID_KEY][[lowest_conf_idx]],
        },
    )
    # The header owns the image frame: its values become the frame columns.
    merged = native_obb_in_frame(
        merged, {**source.metadata, "class_heading": class_heading}
    )
    return merged
