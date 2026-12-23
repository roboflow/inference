from typing import List, Literal, Optional, Type, Union

import cv2 as cv
import numpy as np
import supervision as sv
from pydantic import ConfigDict
from roboflow_workflows.core_steps.common.oriented import (
    image_with_prediction_projection,
)
from roboflow_workflows.core_steps.transformations.perspective_correction._mask_geometry import (
    _warp_instance_mask,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1 import (
    ALL_POSITIONS,
    OUTPUT_DETECTIONS_KEY,
    OUTPUT_EXTENDED_TRANSFORMED_RECT_HEIGHT_KEY,
    OUTPUT_EXTENDED_TRANSFORMED_RECT_WIDTH_KEY,
    OUTPUT_IMAGE_KEY,
    PerspectiveCorrectionBlockV1,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1 import (
    PerspectiveCorrectionManifest as V1Manifest,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1 import (
    _share_warped_frame,
    _warp_image,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1 import (
    correct_detections as correct_v1_detections,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1 import (
    generate_transformation_matrix,
    pick_largest_perspective_polygons,
)
from roboflow_workflows.execution_engine.constants import (
    KEYPOINTS_XY_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import Batch, WorkflowImageData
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
from supervision.config import ORIENTED_BOX_COORDINATES


def correct_detections(
    detections: sv.Detections,
    perspective_transformer: np.array,
    transformed_rect_width: float,
    transformed_rect_height: float,
    *,
    image: Optional[WorkflowImageData] = None,
) -> sv.Detections:
    """Transform each detection into the destination coordinate space.

    Args:
        detections (sv.Detections): Source boxes and optional instance masks.
        perspective_transformer (np.ndarray): Homography from source to destination.
        transformed_rect_width (float): Width of the destination canvas.
        transformed_rect_height (float): Height of the destination canvas.
        image: Source image for oriented predictions supplied in local pixels.

    Returns:
        sv.Detections: Transformed detections in their original row order.
    """
    if detections.mask is None:
        return correct_v1_detections(
            detections,
            perspective_transformer,
            transformed_rect_width,
            transformed_rect_height,
            image=image,
        )

    resolution_wh = (
        int(round(transformed_rect_width)),
        int(round(transformed_rect_height)),
    )
    corrected_detections: List[sv.Detections] = []
    for i in range(len(detections)):
        detection = detections[i]
        corrected_mask, corrected_box = _warp_instance_mask(
            np.asarray(detection.mask)[0],
            transform=perspective_transformer,
            resolution_wh=resolution_wh,
        )
        detection.mask = corrected_mask[np.newaxis, ...]

        if corrected_box is None:
            xmin, ymin, xmax, ymax = np.around(detection.xyxy[0]).tolist()
            polygon = np.array(
                [[[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]],
                dtype=np.float32,
            )
            # https://docs.opencv.org/4.9.0/d2/de8/group__core__array.html#gad327659ac03e5fd6894b90025e6900a7
            corrected_polygon = cv.perspectiveTransform(
                src=polygon, m=perspective_transformer
            ).reshape(-1, 2)
            corrected_box = np.around(
                sv.polygon_to_xyxy(polygon=corrected_polygon)
            ).astype(np.int32)

        detection.xyxy = corrected_box[np.newaxis, ...]
        if KEYPOINTS_XY_KEY_IN_SV_DETECTIONS in detection.data:
            corrected_key_points = cv.perspectiveTransform(
                src=np.array(
                    [detection.data[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS][0]],
                    dtype=np.float32,
                ),
                m=perspective_transformer,
            ).reshape(-1, 2)
            detection[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS] = np.array(
                [np.around(corrected_key_points).astype(np.int32)], dtype="object"
            )
        if ORIENTED_BOX_COORDINATES in detection.data:
            corrected_obb: np.ndarray = cv.perspectiveTransform(
                src=np.array(
                    [detection.data[ORIENTED_BOX_COORDINATES][0]],
                    dtype=np.float32,
                ),
                m=perspective_transformer,
            ).reshape(-1, 2)
            detection[ORIENTED_BOX_COORDINATES] = np.array(
                [np.around(corrected_obb).astype(np.float32)]
            )
        corrected_detections.append(detection)
    return sv.Detections.merge(corrected_detections)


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

    def run(
        self,
        images: Batch[WorkflowImageData],
        predictions: Optional[Batch[sv.Detections]],
        perspective_polygons: Union[
            List[np.ndarray],
            List[List[np.ndarray]],
            List[List[List[int]]],
            List[List[List[List[int]]]],
        ],
        transformed_rect_width: Union[int, List[int], np.ndarray],
        transformed_rect_height: Union[int, List[int], np.ndarray],
        extend_perspective_polygon_by_detections_anchor: Union[
            sv.Position, Literal[ALL_POSITIONS]
        ],
        warp_image: Optional[bool],
    ) -> BlockResult:
        if not predictions and not images:
            raise ValueError(
                "Either predictions or images are required to apply perspective correction."
            )
        if warp_image and not images:
            raise ValueError(
                "images are required to warp image into requested perspective."
            )
        if not predictions:
            predictions = [None] * len(images)
        batch_size = len(predictions) if predictions else len(images)
        if isinstance(transformed_rect_height, int):
            transformed_rect_height = [transformed_rect_height] * batch_size
        if isinstance(transformed_rect_width, int):
            transformed_rect_width = [transformed_rect_width] * batch_size

        if (
            not self.perspective_transformers
            or extend_perspective_polygon_by_detections_anchor
        ):
            self.perspective_transformers = []
            largest_perspective_polygons = pick_largest_perspective_polygons(
                perspective_polygons
            )

            if len(largest_perspective_polygons) == 1 and batch_size > 1:
                largest_perspective_polygons = largest_perspective_polygons * batch_size

            if len(largest_perspective_polygons) != batch_size:
                raise ValueError(
                    f"Predictions batch size ({batch_size}) does not match number of perspective polygons ({largest_perspective_polygons})"
                )
            for polygon, detections, width, height in zip(
                largest_perspective_polygons,
                predictions,
                list(transformed_rect_width),
                list(transformed_rect_height),
            ):
                if polygon is None:
                    self.perspective_transformers.append(None)
                    continue
                self.perspective_transformers.append(
                    generate_transformation_matrix(
                        src_polygon=polygon,
                        detections=detections,
                        transformed_rect_width=width,
                        transformed_rect_height=height,
                        detections_anchor=extend_perspective_polygon_by_detections_anchor,
                    )
                )

        result = []
        for detections, perspective_transformer_w_h, image, width, height in zip(
            predictions,
            self.perspective_transformers,
            images,
            transformed_rect_width,
            transformed_rect_height,
        ):
            perspective_transformer, extended_width, extended_height = (
                perspective_transformer_w_h
            )
            result_image = image
            if warp_image:
                header = detections.metadata if detections is not None else None
                result_image = _warp_image(
                    image_with_prediction_projection(image, header or {}),
                    transform=perspective_transformer,
                    width=int(round(width)) + int(round(extended_width)),
                    height=int(round(height)) + int(round(extended_height)),
                )

            if detections is None:
                result.append(
                    {
                        OUTPUT_DETECTIONS_KEY: None,
                        OUTPUT_IMAGE_KEY: result_image,
                        OUTPUT_EXTENDED_TRANSFORMED_RECT_WIDTH_KEY: width
                        + int(round(extended_width)),
                        OUTPUT_EXTENDED_TRANSFORMED_RECT_HEIGHT_KEY: height
                        + int(round(extended_height)),
                    }
                )
                continue

            corrected_detections = correct_detections(
                detections=detections,
                image=image,
                perspective_transformer=perspective_transformer,
                transformed_rect_width=width + int(round(extended_width)),
                transformed_rect_height=height + int(round(extended_height)),
            )

            if warp_image:
                _share_warped_frame(result_image, corrected_detections.metadata)

            result.append(
                {
                    OUTPUT_DETECTIONS_KEY: corrected_detections,
                    OUTPUT_IMAGE_KEY: result_image,
                    OUTPUT_EXTENDED_TRANSFORMED_RECT_WIDTH_KEY: width
                    + int(round(extended_width)),
                    OUTPUT_EXTENDED_TRANSFORMED_RECT_HEIGHT_KEY: height
                    + int(round(extended_height)),
                }
            )
        return result
