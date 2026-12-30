from typing import List, Literal, Type
from uuid import uuid4

import numpy as np
import supervision as sv
from pydantic import ConfigDict
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap._edge_snapping import (
    _snap_masks_to_edges,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v1 import (
    MaskEdgeSnapBlockV1,
)
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v1 import (
    MaskEdgeSnapManifest as V1Manifest,
)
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
        segmentation: sv.Detections,
        pixel_tolerance: int,
        sigma: float,
        min_contour_area: float,
        dilation_iterations: int,
        boundary_band_width: int,
        adaptive_window_size: int,
    ) -> BlockResult:
        has_masks = segmentation.mask is not None and len(segmentation) > 0
        snapped_masks, edges = _snap_masks_to_edges(
            image.numpy_image,
            masks=segmentation.mask if has_masks else [],
            pixel_tolerance=pixel_tolerance,
            sigma=sigma,
            min_contour_area=min_contour_area,
            dilation_iterations=dilation_iterations,
            boundary_band_width=boundary_band_width,
            adaptive_window_size=adaptive_window_size,
        )
        refined_segmentation = segmentation
        if has_masks:
            refined_segmentation = sv.Detections(
                xyxy=segmentation.xyxy.copy(),
                mask=np.stack(snapped_masks),
                confidence=segmentation.confidence,
                class_id=segmentation.class_id,
                tracker_id=segmentation.tracker_id,
                data=segmentation.data,
            )

        return {
            "refined_segmentation": refined_segmentation,
            "edges": _edges_to_detections(edges),
        }


def _edges_to_detections(edges: np.ndarray) -> sv.Detections:
    if not edges.any():
        return sv.Detections.empty()

    ys, xs = np.where(edges)
    detections = sv.Detections(
        xyxy=np.array(
            [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float32
        ),
        mask=edges[None],
        confidence=np.ones(1, dtype=np.float32),
        class_id=np.zeros(1, dtype=int),
        data={
            "class_name": np.array(["edges"]),
            "detection_id": np.array([str(uuid4())]),
        },
    )

    return detections
