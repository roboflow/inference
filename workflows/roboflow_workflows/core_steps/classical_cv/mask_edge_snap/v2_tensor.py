from typing import List, Literal, Type
from uuid import uuid4

import numpy as np
import torch
from pydantic import ConfigDict
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap._edge_snapping import (
    _snap_masks_to_edges,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v1_tensor import (
    MaskEdgeSnapBlockV1,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v1_tensor import (
    MaskEdgeSnapManifest as V1Manifest,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    build_native_image_metadata,
    instance_mask_to_numpy,
)
from roboflow_workflows.environment import WORKFLOWS_IMAGE_TENSOR_DEVICE
from roboflow_workflows.execution_engine.constants import DETECTION_ID_KEY
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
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

from inference_models.models.base.instance_segmentation import InstanceDetections


class MaskEdgeSnapManifest(V1Manifest):
    model_config = ConfigDict(
        json_schema_extra={
            **V1Manifest.model_config["json_schema_extra"],
            "version": "v2",
            "long_description": V1Manifest.model_config["json_schema_extra"][
                "long_description"
            ]
            + "\n\nHoles in a mask are kept, and their edges are snapped like the outer ones. Version v1 fills them.",
        }
    )
    type: Literal["roboflow_core/mask_edge_snap@v2"]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.IMAGE_FILTERING, WorkOperation.DETECTION_PROCESSING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class MaskEdgeSnapBlockV2(MaskEdgeSnapBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return MaskEdgeSnapManifest

    def run(
        self,
        image: WorkflowImageData,
        segmentation: InstanceDetections,
        pixel_tolerance: int,
        sigma: float,
        min_contour_area: float,
        dilation_iterations: int,
        boundary_band_width: int,
        adaptive_window_size: int,
    ) -> BlockResult:
        has_masks = segmentation.mask is not None and len(segmentation) > 0
        masks = (
            [instance_mask_to_numpy(segmentation, i) for i in range(len(segmentation))]
            if has_masks
            else []
        )
        snapped_masks, edges = _snap_masks_to_edges(
            image.numpy_image,
            masks=masks,
            pixel_tolerance=pixel_tolerance,
            sigma=sigma,
            min_contour_area=min_contour_area,
            dilation_iterations=dilation_iterations,
            boundary_band_width=boundary_band_width,
            adaptive_window_size=adaptive_window_size,
        )
        refined_segmentation = segmentation
        if has_masks:
            refined_segmentation = InstanceDetections(
                xyxy=segmentation.xyxy,
                class_id=segmentation.class_id,
                confidence=segmentation.confidence,
                mask=torch.from_numpy(np.stack(snapped_masks)).to(
                    device=segmentation.xyxy.device
                ),
                image_metadata=segmentation.image_metadata,
                bboxes_metadata=segmentation.bboxes_metadata,
            )

        return {
            "refined_segmentation": refined_segmentation,
            "edges": _edges_to_detections(edges, image=image),
        }


def _edges_to_detections(
    edges: np.ndarray, *, image: WorkflowImageData
) -> InstanceDetections:
    ys, xs = np.where(edges)
    count = int(len(xs) > 0)
    xyxy = [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]] if count else []
    device = WORKFLOWS_IMAGE_TENSOR_DEVICE
    detections = InstanceDetections(
        xyxy=torch.tensor(xyxy, dtype=torch.float32, device=device).reshape(-1, 4),
        class_id=torch.zeros(count, dtype=torch.long, device=device),
        confidence=torch.ones(count, dtype=torch.float32, device=device),
        mask=torch.from_numpy(edges[None][:count]).to(device=device),
        image_metadata=build_native_image_metadata(
            image=image,
            class_names={0: "edges"},
            prediction_type="object-detection",
        ),
        bboxes_metadata=[{DETECTION_ID_KEY: str(uuid4())}] if count else None,
    )

    return detections
