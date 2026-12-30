from typing import List, Literal, Type

import numpy as np
import torch
from pydantic import ConfigDict
from roboflow_workflows.core_steps.common.tensor_native import (
    attach_native_detection_metadata,
    instance_mask_to_numpy,
)
from roboflow_workflows.core_steps.transformations.perspective_correction._mask_geometry import (
    _warp_instance_mask,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1_tensor import (
    NativePrediction,
    PerspectiveCorrectionBlockV1,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1_tensor import (
    PerspectiveCorrectionManifest as V1Manifest,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1_tensor import (
    _class_names_for_output,
    _correct_box_xyxy,
    _correct_keypoints_in_metadata,
    _correct_oriented_box_in_metadata,
    _native_detections_xyxy_numpy,
    _prediction_type_for_output,
    _repackage_masks,
)
from roboflow_workflows.execution_engine.constants import IMAGE_DIMENSIONS_KEY
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import DependentResource, WorkflowBlockManifest

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.types import InstancesRLEMasks


def _correct_instance_detections(
    detections: InstanceDetections,
    image: WorkflowImageData,
    perspective_transformer: np.ndarray,
    transformed_rect_width: float,
    transformed_rect_height: float,
) -> InstanceDetections:
    """Warp native instance masks, boxes and per-row coordinates."""
    number_of_detections = len(detections)
    xyxy_numpy = _native_detections_xyxy_numpy(detections)
    existing_bboxes_metadata = detections.bboxes_metadata
    device = detections.xyxy.device
    destination_width = int(round(transformed_rect_width))
    destination_height = int(round(transformed_rect_height))

    corrected_xyxy_rows: List[np.ndarray] = []
    corrected_bboxes_metadata: List[dict] = []
    dense_masks: List[np.ndarray] = []
    input_mask_is_rle = isinstance(detections.mask, InstancesRLEMasks)

    for index in range(number_of_detections):
        entry = (
            dict(existing_bboxes_metadata[index])
            if existing_bboxes_metadata is not None
            and index < len(existing_bboxes_metadata)
            else {}
        )
        corrected_mask = None
        corrected_box = None
        if detections.mask is not None:
            mask = instance_mask_to_numpy(detections, index)
            corrected_mask, corrected_box = _warp_instance_mask(
                mask,
                transform=perspective_transformer,
                resolution_wh=(destination_width, destination_height),
            )
        if corrected_box is None:
            corrected_box = _correct_box_xyxy(
                box=xyxy_numpy[index],
                perspective_transformer=perspective_transformer,
            )
        corrected_xyxy_rows.append(corrected_box)
        if corrected_mask is None:
            corrected_mask = np.zeros(
                (destination_height, destination_width), dtype=bool
            )
        dense_masks.append(corrected_mask)
        _correct_keypoints_in_metadata(
            entry=entry, perspective_transformer=perspective_transformer
        )
        _correct_oriented_box_in_metadata(
            entry=entry, perspective_transformer=perspective_transformer
        )
        corrected_bboxes_metadata.append(entry)

    if number_of_detections > 0:
        xyxy_tensor = torch.as_tensor(
            np.stack(corrected_xyxy_rows, axis=0),
            dtype=detections.xyxy.dtype,
            device=device,
        )
    else:
        xyxy_tensor = torch.zeros((0, 4), dtype=detections.xyxy.dtype, device=device)

    class_names = _class_names_for_output(detections)
    prediction_type = _prediction_type_for_output(detections)

    mask_value = _repackage_masks(
        dense_masks=dense_masks,
        input_is_rle=input_mask_is_rle,
        device=device,
        destination_height=destination_height,
        destination_width=destination_width,
    )
    corrected = InstanceDetections(
        xyxy=xyxy_tensor,
        class_id=detections.class_id,
        confidence=detections.confidence,
        mask=mask_value,
        image_metadata=None,
        bboxes_metadata=corrected_bboxes_metadata or None,
    )
    # Producer contract: attach image_metadata (with class_id -> name map) and
    # guarantee a detection_id per box (preserves keypoint / class / text keys already
    # present in bboxes_metadata).
    corrected = attach_native_detection_metadata(
        detections=corrected,
        image=image,
        class_names=class_names,
        prediction_type=prediction_type,
    )
    # The corrected boxes/masks live in the destination (warped) frame, not the
    # source image. ``attach_native_detection_metadata`` reports the source image
    # dimensions, so override IMAGE_DIMENSIONS_KEY with the destination rect size
    # [height, width] (parent/root lineage intentionally left as the source frame).
    if corrected.image_metadata is not None:
        corrected.image_metadata[IMAGE_DIMENSIONS_KEY] = [
            destination_height,
            destination_width,
        ]
    return corrected


class PerspectiveCorrectionManifest(V1Manifest):
    model_config = ConfigDict(
        json_schema_extra={
            **V1Manifest.model_config["json_schema_extra"],
            "version": "v2",
            "long_description": V1Manifest.model_config["json_schema_extra"][
                "long_description"
            ]
            + "\n\nInstance masks keep disconnected regions and holes through the perspective warp. Bounds include the transformed mask regions.",
        }
    )
    type: Literal["roboflow_core/perspective_correction@v2"]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.IMAGE_TRANSFORM, WorkOperation.DETECTION_PROCESSING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class PerspectiveCorrectionBlockV2(PerspectiveCorrectionBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return PerspectiveCorrectionManifest

    def _correct_prediction(
        self,
        prediction: NativePrediction,
        image: WorkflowImageData,
        perspective_transformer: np.ndarray,
        transformed_rect_width: float,
        transformed_rect_height: float,
    ) -> NativePrediction:
        if isinstance(prediction, InstanceDetections):
            return _correct_instance_detections(
                detections=prediction,
                image=image,
                perspective_transformer=perspective_transformer,
                transformed_rect_width=transformed_rect_width,
                transformed_rect_height=transformed_rect_height,
            )
        return super()._correct_prediction(
            prediction=prediction,
            image=image,
            perspective_transformer=perspective_transformer,
            transformed_rect_width=transformed_rect_width,
            transformed_rect_height=transformed_rect_height,
        )
