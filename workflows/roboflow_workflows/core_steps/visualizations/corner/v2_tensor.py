from typing import Any, List, Literal, Optional, Type, Union

import cv2
import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import is_native_obb, native_corners
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
)
from roboflow_workflows.core_steps.visualizations.common.base_colorable_tensor import (
    ColorableVisualizationBlock,
    ColorableVisualizationManifest,
)
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    OUTPUT_IMAGE_KEY,
    to_supervision_for_annotation,
)
from roboflow_workflows.core_steps.visualizations.common.utils import ensure_color_image
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    INTEGER_KIND,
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

TYPE: str = "roboflow_core/corner_visualization@v2"
SHORT_DESCRIPTION = "Draw the corners of detected objects in an image."
LONG_DESCRIPTION = """
Draw corner markers at the four corners of detected object bounding boxes, providing a minimal, clean visualization style that marks object locations without full bounding box outlines.

## How This Block Works

This block takes an image and detection predictions and draws corner markers at the four corners of each detected object's bounding box. The block:

1. Takes an image and predictions as input
2. Identifies bounding box coordinates for each detected object
3. Calculates the four corner positions (top-left, top-right, bottom-left, bottom-right) of each bounding box
4. Applies color styling based on the selected color palette, with colors assigned by class, index, or track ID
5. Draws corner markers (typically L-shaped lines or corner indicators) at each corner position using Supervision's BoxCornerAnnotator
6. Applies the specified thickness and corner length to control the appearance of the corner markers
7. Returns an annotated image with corner markers overlaid on the original image

The block draws minimal corner markers instead of full bounding boxes, creating a clean, unobtrusive visualization style. This approach marks object locations clearly while maintaining a minimal aesthetic that doesn't overwhelm the image with full rectangular outlines. The corner markers can be customized with different thickness and length values, and colors can be assigned based on object class, index, or tracking ID, making it easy to distinguish between different objects or object types.

## Oriented Detections

For predictions of an oriented object detection model the markers sit on the four corners of each rotated box instead of the corners of its upright bounds. Every corner gets two lines of `corner_length` pixels, one along each of the two box edges that meet there, so the markers turn with the box. After a perspective correction a box can be a quadrilateral that is not a rectangle; the markers then follow its edges. All other predictions are drawn exactly as in version 1 of this block.

## Common Use Cases

- **Minimal Object Marking**: Mark detected objects with corner indicators instead of full bounding boxes for a clean, unobtrusive visualization style that preserves image clarity while still indicating object locations
- **Aesthetic Visualization Design**: Create visually minimal annotations for presentations, dashboards, or user interfaces where full bounding boxes would be too visually intrusive but corner markers provide sufficient location indication
- **Dense Scene Visualization**: Use corner markers when working with many detected objects in dense scenes where full bounding boxes would overlap excessively and create visual clutter
- **Design-Oriented Applications**: Apply corner markers in design workflows, artistic visualizations, or creative applications where a minimal, modern aesthetic is preferred over traditional bounding box outlines
- **Subtle Object Highlighting**: Mark object locations subtly without drawing attention away from the main image content, useful for background annotations or when object location indication is needed without visual prominence
- **UI and Dashboard Integration**: Integrate corner markers into user interfaces, dashboards, or interactive applications where minimal visual indicators are preferred for better user experience and reduced visual noise

## Connecting to Other Blocks

The annotated image from this block can be connected to:

- **Other visualization blocks** (e.g., Label Visualization, Dot Visualization, Bounding Box Visualization) to combine corner markers with additional annotations for comprehensive visualization
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload) to save annotated images with corner markers for documentation, reporting, or analysis
- **Webhook blocks** to send visualized results with corner markers to external systems, APIs, or web applications for display in dashboards or monitoring tools
- **Notification blocks** (e.g., Email Notification, Slack Notification) to send annotated images with corner markers as visual evidence in alerts or reports
- **Video output blocks** to create annotated video streams or recordings with corner markers for live monitoring, tracking visualization, or post-processing analysis
"""


def _resolve_colors(
    palette: sv.ColorPalette, detections: sv.Detections, color_axis: str
) -> List[sv.Color]:
    """Pick the color supervision annotators give each detection for ``color_axis``."""
    lookup = getattr(sv.ColorLookup, color_axis)
    if lookup == sv.ColorLookup.INDEX:
        indices = range(len(detections))
    elif lookup == sv.ColorLookup.TRACK:
        if detections.tracker_id is None:
            raise ValueError(
                "Could not resolve color by track because Detections do not have "
                "tracker_id."
            )
        indices = detections.tracker_id
    else:
        indices = detections.class_id
    return [palette.by_idx(int(index)) for index in indices]


def _draw_oriented_corners(
    scene: np.ndarray,
    corners: np.ndarray,
    colors: List[sv.Color],
    thickness: int,
    corner_length: int,
) -> np.ndarray:
    """Draw two corner markers at each corner of each oriented box.

    A marker starts at the corner, truncated to a whole pixel as
    sv.BoxCornerAnnotator truncates it, and runs ``corner_length`` pixels along
    the edge towards a neighbouring corner. For a box that is upright the
    markers are the ones sv.BoxCornerAnnotator draws. Edges of a quadrilateral
    are followed as they are; an edge of zero length gets no marker.

    Args:
        scene: BGR image, modified in place.
        corners: Ordered corners of shape ``(N, 4, 2)``.
        colors: One color per box.
        thickness: Thickness of the marker lines in pixels.
        corner_length: Length of each marker line in pixels.

    Returns:
        The annotated ``scene``.
    """
    for box, color in zip(corners, colors):
        for index in range(4):
            start = box[index].astype(int)
            for neighbour in (box[index - 1], box[(index + 1) % 4]):
                edge = neighbour - box[index]
                length = float(np.hypot(edge[0], edge[1]))
                if length == 0.0:
                    continue
                end = np.rint(start + edge / length * corner_length).astype(int)
                cv2.line(
                    scene,
                    (int(start[0]), int(start[1])),
                    (int(end[0]), int(end[1])),
                    color.as_bgr(),
                    thickness=thickness,
                )
    return scene


class CornerManifest(ColorableVisualizationManifest):
    type: Literal[f"{TYPE}"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Corner Visualization",
            "version": "v2",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-expand",
                "blockPriority": 7,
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

    thickness: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Thickness of the corner marker lines in pixels. Higher values create thicker, more visible corner markers.",
        default=4,
        examples=[4, "$inputs.thickness"],
    )

    corner_length: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Length of each corner marker line segment in pixels. This controls how long the corner indicators extend from each corner point. Higher values create longer, more prominent corner markers.",
        default=15,
        examples=[15, "$inputs.corner_length"],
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


class CornerVisualizationBlockV2(ColorableVisualizationBlock):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return CornerManifest

    def getAnnotator(
        self,
        color_palette: str,
        palette_size: int,
        custom_colors: List[str],
        color_axis: str,
        thickness: int,
        corner_length: int,
    ) -> sv.annotators.base.BaseAnnotator:
        key = "_".join(
            map(
                str,
                [
                    color_palette,
                    palette_size,
                    color_axis,
                    thickness,
                    corner_length,
                ],
            )
        )

        if key not in self.annotatorCache:
            palette = self.getPalette(color_palette, palette_size, custom_colors)

            self.annotatorCache[key] = sv.BoxCornerAnnotator(
                color=palette,
                color_lookup=getattr(sv.ColorLookup, color_axis),
                thickness=thickness,
                corner_length=corner_length,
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
        thickness: Optional[int],
        corner_length: Optional[int],
    ) -> BlockResult:
        image = ensure_color_image(image)

        # Detected on the native carrier: the supervision view built below has
        # no header.
        if is_native_obb(predictions):
            corners = native_corners(predictions)
            sv_predictions = to_supervision_for_annotation(
                predictions, materialise_masks=False
            )
            palette = self.getPalette(color_palette, palette_size, custom_colors)
            scene = image.numpy_image
            if copy_image:
                scene = scene.copy()
            else:
                image.declare_numpy_image_mutated()
            annotated_image = _draw_oriented_corners(
                scene=scene,
                corners=corners,
                colors=_resolve_colors(palette, sv_predictions, color_axis),
                thickness=thickness,
                corner_length=corner_length,
            )
            return {
                OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                    origin_image_data=image, numpy_image=annotated_image
                )
            }
        # sv.BoxCornerAnnotator draws from `xyxy` only and never reads `.mask`;
        # skip the device->host dense-mask materialisation.
        predictions = to_supervision_for_annotation(
            predictions, materialise_masks=False
        )
        annotator = self.getAnnotator(
            color_palette,
            palette_size,
            custom_colors,
            color_axis,
            thickness,
            corner_length,
        )
        scene = image.numpy_image
        if copy_image:
            scene = scene.copy()
        else:
            image.declare_numpy_image_mutated()
        annotated_image = annotator.annotate(
            scene=scene,
            detections=predictions,
        )
        return {
            OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated_image
            )
        }
