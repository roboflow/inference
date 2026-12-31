from typing import Any, List, Literal, Optional, Type, Union

import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS,
    is_native_obb,
    native_corners,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
    split_key_point_prediction,
)
from roboflow_workflows.core_steps.visualizations.common.base_colorable_tensor import (
    ColorableVisualizationBlock,
    ColorableVisualizationManifest,
)
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    OUTPUT_IMAGE_KEY,
    empty_predictions_passthrough,
    to_supervision_for_annotation,
)
from roboflow_workflows.core_steps.visualizations.common.label_text import (
    TEXT_SIZE_MODE_MANUAL,
    build_detection_labels,
    build_oriented_detection_labels,
    compute_adaptive_label_text_scale,
)
from roboflow_workflows.core_steps.visualizations.common.utils import (
    ensure_color_image,
    str_to_color,
)
from roboflow_workflows.core_steps.visualizations.label.v1_tensor import (
    LONG_DESCRIPTION as V1_LONG_DESCRIPTION,
)
from roboflow_workflows.core_steps.visualizations.label.v1_tensor import (
    SHORT_DESCRIPTION,
)
from roboflow_workflows.execution_engine.constants import TRACKER_ID_KEY
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    INTEGER_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    STRING_KIND,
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

TYPE: str = "roboflow_core/label_visualization@v3"
ORIENTED_DETECTIONS_NOTE = """
## Oriented Detections

For predictions of an oriented object detection model the label is anchored on the rotated box instead of its upright bounds, following Supervision's rule: the anchor is always a point of the box, and "top left" is the corner that is up and left on screen. The "Dimensions" text shows the center of the rotated box and the length of its two sides, and the "Area" text shows the area of the rotated box. After a perspective correction a box can be a quadrilateral that is not a rectangle: "Dimensions" then shows the two sides that meet at its first corner and "Area" the area enclosed by its four corners. All other predictions are labelled exactly as in the previous version of this block.
"""
LONG_DESCRIPTION = V1_LONG_DESCRIPTION + ORIENTED_DETECTIONS_NOTE


class LabelManifestV3(ColorableVisualizationManifest):
    type: Literal[f"{TYPE}"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Label Visualization",
            "version": "v3",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-tag",
                "blockPriority": 2,
                "popular": True,
                "supervision": True,
                "warnings": [
                    {
                        "property": "copy_image",
                        "value": False,
                        "message": "This setting will mutate its input image. If the input is used by other blocks, it may cause unexpected behavior.",
                    }
                ],
            },
        }
    )

    predictions: Selector(
        kind=[
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(  # type: ignore
        description="Model predictions to visualize.",
        examples=["$steps.object_detection_model.predictions"],
    )

    text: Union[
        Literal[
            "Class",
            "Confidence",
            "Class and Confidence",
            "Index",
            "Dimensions",
            "Area",
            "Area (mask)",
            "Area (converted)",
            "Tracker Id",
            "Time In Zone",
        ],
        Selector(kind=[STRING_KIND]),
    ] = Field(  # type: ignore
        default="Class",
        description="Content to display in text labels. Options: 'Class' (class name), 'Confidence' (confidence score), 'Class and Confidence' (both), 'Tracker Id' (tracking ID for tracked objects), 'Time In Zone' (time spent in zone), 'Dimensions' (center coordinates and width x height), 'Area' (bounding box area in pixels), 'Area (mask)' (mask area in pixels from Mask Area Measurement block), 'Area (converted)' (mask area in converted units from Mask Area Measurement block), or 'Index' (detection index). For oriented detections 'Dimensions' and 'Area' describe the rotated box, not its upright bounds.",
        examples=["LABEL", "$inputs.text"],
        json_schema_extra={
            "always_visible": True,
        },
    )

    text_position: Union[
        Literal[
            "CENTER",
            "CENTER_LEFT",
            "CENTER_RIGHT",
            "TOP_CENTER",
            "TOP_LEFT",
            "TOP_RIGHT",
            "BOTTOM_LEFT",
            "BOTTOM_CENTER",
            "BOTTOM_RIGHT",
            "CENTER_OF_MASS",
        ],
        Selector(kind=[STRING_KIND]),
    ] = Field(  # type: ignore
        default="TOP_LEFT",
        description="Anchor position for placing labels relative to each detection's bounding box. Options include: CENTER (center of box), corners (TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT), edge midpoints (TOP_CENTER, CENTER_LEFT, CENTER_RIGHT, BOTTOM_CENTER), or CENTER_OF_MASS (center of mass of the object). For oriented detections the anchor lies on the rotated box; CENTER_OF_MASS needs a mask and is not available for them.",
        examples=["CENTER", "$inputs.text_position"],
    )

    text_color: Union[str, Selector(kind=[STRING_KIND])] = Field(  # type: ignore
        description="Color of the label text. Can be a color name (e.g., 'WHITE', 'BLACK') or color code in HEX format (e.g., '#FFFFFF') or RGB format (e.g., 'rgb(255, 255, 255)').",
        default="WHITE",
        examples=["WHITE", "#FFFFFF", "rgb(255, 255, 255)", "$inputs.text_color"],
    )

    text_size_mode: Union[
        Literal["Manual", "Automatic"],
        Selector(kind=[STRING_KIND]),
    ] = Field(  # type: ignore
        default=TEXT_SIZE_MODE_MANUAL,
        title="Size mode",
        description="How label text size is chosen. 'Manual' uses Scale directly. 'Automatic' picks a readable size from image resolution and treats Scale as a multiplier around the 1080p baseline (0.7).",
        examples=["Manual", "Automatic", "$inputs.text_size_mode"],
        json_schema_extra={
            "always_visible": True,
        },
    )

    text_scale: Union[float, Selector(kind=[FLOAT_KIND])] = Field(  # type: ignore
        title="Scale",
        description="Scale factor for text size. In Manual mode this is the rendered scale. In Automatic mode this multiplies the resolution-derived baseline (0.7 at 1080p min dimension).",
        default=1.0,
        examples=[1.0, "$inputs.text_scale"],
    )

    text_thickness: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Thickness of text characters in pixels. Higher values create bolder, thicker text for better visibility.",
        default=1,
        examples=[1, "$inputs.text_thickness"],
    )

    text_padding: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Padding around the text in pixels. Controls the spacing between the text and the label background border.",
        default=10,
        examples=[10, "$inputs.text_padding"],
    )

    border_radius: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Border radius of the label background in pixels. Set to 0 for square corners. Higher values create more rounded corners for a softer appearance.",
        default=0,
        examples=[0, "$inputs.border_radius"],
    )

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.VISUALIZATION]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class LabelVisualizationBlockV3(ColorableVisualizationBlock):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return LabelManifestV3

    def getAnnotator(
        self,
        color_palette: str,
        palette_size: int,
        custom_colors: List[str],
        color_axis: str,
        text_position: str,
        text_color: str,
        text_scale: float,
        text_thickness: int,
        text_padding: int,
        border_radius: int,
    ) -> sv.annotators.base.BaseAnnotator:
        key = "_".join(
            map(
                str,
                [
                    color_palette,
                    palette_size,
                    color_axis,
                    text_position,
                    text_color,
                    text_scale,
                    text_thickness,
                    text_padding,
                    border_radius,
                ],
            )
        )

        if key not in self.annotatorCache:
            palette = self.getPalette(color_palette, palette_size, custom_colors)

            text_color = str_to_color(text_color)

            self.annotatorCache[key] = sv.LabelAnnotator(
                color=palette,
                color_lookup=getattr(sv.ColorLookup, color_axis),
                text_position=getattr(sv.Position, text_position),
                text_color=text_color,
                text_scale=text_scale,
                text_thickness=text_thickness,
                text_padding=text_padding,
                border_radius=border_radius,
            )

        return self.annotatorCache[key]

    def run(
        self,
        image: WorkflowImageData,
        predictions: Union[TensorNativePrediction, TensorNativeDetections],
        copy_image: bool,
        color_palette: Optional[str],
        palette_size: Optional[int],
        custom_colors: Optional[List[str]],
        color_axis: Optional[str],
        text: Optional[str],
        text_position: Optional[str],
        text_color: Optional[str],
        text_size_mode: Optional[str],
        text_scale: Optional[float],
        text_thickness: Optional[int],
        text_padding: Optional[int],
        border_radius: Optional[int],
    ) -> BlockResult:
        image = ensure_color_image(image)

        detections = (
            split_key_point_prediction(predictions)[1]
            if isinstance(predictions, tuple)
            else predictions
        )
        passthrough = empty_predictions_passthrough(
            image=image, detections=detections, copy_image=copy_image
        )
        if passthrough is not None:
            return passthrough
        # Detected on the native carrier: the supervision view built below has
        # no header.
        oriented_corners = (
            native_corners(detections) if is_native_obb(detections) else None
        )
        # `.mask` is read for exactly two configurations, and only for
        # instance-segmentation input (see label/v1_tensor.py for details):
        #   * text == "Area": `sv.Detections.area` reports MASK area when a
        #     mask is present and BOX area when it is None - flag-off shows
        #     mask area on IS input, so the mask must be materialised to match;
        #   * text_position == "CENTER_OF_MASS": the annotator anchors on the
        #     mask centroid; `get_anchors_coordinates` RAISES without a mask.
        # Every other label reads xyxy / confidence / per-box metadata, so the
        # device->host dense-mask copy is skipped for them.
        needs_masks = text == "Area" or text_position == "CENTER_OF_MASS"
        sv_detections = to_supervision_for_annotation(
            predictions, materialise_masks=needs_masks
        )
        # Non-empty frame: label rendering is inherently CPU work (cv2 text
        # rasterisation), so the numpy image is materialised here.
        height, width = image.numpy_image.shape[:2]
        effective_text_scale = compute_adaptive_label_text_scale(
            height,
            width,
            manual_text_scale=text_scale,
            text_size_mode=text_size_mode or TEXT_SIZE_MODE_MANUAL,
        )
        annotator = self.getAnnotator(
            color_palette,
            palette_size,
            custom_colors,
            color_axis,
            text_position,
            text_color,
            effective_text_scale,
            text_thickness,
            text_padding,
            border_radius,
        )
        if oriented_corners is not None:
            # sv anchors the label on the rotated box: it reads the corners.
            sv_detections.data[CORNERS] = oriented_corners
            if text == "Tracker Id" and sv_detections.tracker_id is None:
                # The supervision view holds tracker ids only when every row
                # has one. The label of a row is read from the row.
                labels = _tracker_id_labels(detections)
            else:
                labels = build_oriented_detection_labels(
                    sv_detections, text, oriented_corners
                )
        else:
            labels = build_detection_labels(sv_detections, text)
        scene = image.numpy_image
        if copy_image:
            scene = scene.copy()
        else:
            image.declare_numpy_image_mutated()
        annotated_image = annotator.annotate(
            scene=scene,
            detections=sv_detections,
            labels=labels,
        )
        return {
            OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated_image
            )
        }


def _tracker_id_labels(detections: TensorNativeDetections) -> List[str]:
    """Build the "Tracker Id" label of each row from its own tracker id.

    A row without a tracker id reads "No Tracker ID", as in
    ``build_detection_labels``.
    """
    labels = []
    for row in detections.bboxes_metadata or [{}] * int(detections.xyxy.shape[0]):
        tracker_id = row.get(TRACKER_ID_KEY)
        labels.append("No Tracker ID" if tracker_id is None else str(int(tracker_id)))
    return labels
