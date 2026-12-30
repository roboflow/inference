from typing import List, Literal, Optional, Tuple, Type, Union

import cv2
import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.visualizations.common.base import OUTPUT_IMAGE_KEY
from roboflow_workflows.core_steps.visualizations.common.base_colorable import (
    ColorableVisualizationBlock,
    ColorableVisualizationManifest,
)
from roboflow_workflows.core_steps.visualizations.common.utils import (
    ensure_color_image,
    ensure_dense_masks,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    SEMANTIC_SEGMENTATION_PREDICTION_KIND,
    FloatZeroToOne,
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
from supervision.annotators.utils import resolve_color

# annotate_masks reproduces MaskAnnotator.annotate of exactly these releases
_VERIFIED_SUPERVISION_VERSIONS = frozenset({"0.30.6", "0.30.7", "0.30.8", "0.30.9"})
_SUPERVISION_VERSION = sv.__version__

TYPE: str = "roboflow_core/mask_visualization@v1"
SHORT_DESCRIPTION = "Apply a mask over detected objects in an image."
LONG_DESCRIPTION = """
Fill segmentation masks with semi-transparent color overlays, creating solid color fills that precisely follow the shape of detected objects from instance segmentation predictions.

## How This Block Works

This block takes an image and instance segmentation predictions (with masks) and fills the mask regions with colored overlays. The block:

1. Takes an image and instance segmentation predictions (with masks) as input
2. Extracts segmentation masks for each detected object from the predictions
3. Applies color styling to each mask based on the selected color palette, with colors assigned by class, index, or track ID
4. Fills the mask regions with solid colors using Supervision's MaskAnnotator
5. Blends the colored mask overlays with the original image using the specified opacity level
6. Returns an annotated image where mask regions are filled with semi-transparent colors, while non-masked areas remain unchanged

The block fills the exact shape of each object's segmentation mask with colored overlays, creating solid color fills that precisely follow object boundaries. Unlike polygon visualization (which draws outlines) or bounding box visualizations (which use rectangular regions), mask visualization fills the entire mask area with color, providing clear visual indication of the segmented regions. The opacity parameter controls how transparent the mask overlay is, allowing you to see the original image details through the colored mask (lower opacity) or create more opaque fills (higher opacity) that better obscure background details. This block requires instance segmentation predictions with mask data, as it specifically works with segmentation masks to create precise, shape-following color fills.

## Common Use Cases

- **Instance Segmentation Visualization**: Visualize instance segmentation results by filling mask regions with colors to clearly show segmented objects, validate segmentation quality, or highlight detected regions in analysis workflows
- **Precise Shape-Following Overlays**: Fill objects with colors that exactly match their segmented shapes, useful for applications requiring accurate region visualization such as medical imaging, quality control, or precise object identification
- **Mask-Based Object Highlighting**: Highlight segmented objects with colored overlays that follow exact object boundaries, providing clear visual distinction between different objects or object classes
- **Segmentation Model Validation**: Visualize segmentation predictions with colored mask fills to verify model performance, identify segmentation errors, or validate mask accuracy in model development and debugging workflows
- **Medical and Scientific Imaging**: Display segmented regions in medical imaging, microscopy, or scientific analysis applications where colored mask overlays help visualize tissue boundaries, cell regions, or measured areas
- **Mask Quality Inspection**: Use colored mask fills to inspect segmentation quality, verify mask boundaries, or identify areas where segmentation may need improvement in training data or model outputs

## Connecting to Other Blocks

The annotated image from this block can be connected to:

- **Other visualization blocks** (e.g., Label Visualization, Polygon Visualization, Bounding Box Visualization) to combine mask fills with additional annotations (labels, outlines) for comprehensive visualization
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload) to save images with mask overlays for documentation, reporting, or analysis
- **Webhook blocks** to send visualized results with mask fills to external systems, APIs, or web applications for display in dashboards or monitoring tools
- **Notification blocks** (e.g., Email Notification, Slack Notification) to send annotated images with mask overlays as visual evidence in alerts or reports
- **Video output blocks** to create annotated video streams or recordings with mask fills for live monitoring, segmentation visualization, or post-processing analysis
"""


class MaskManifest(ColorableVisualizationManifest):
    type: Literal[f"{TYPE}", "MaskVisualization"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Mask Visualization",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-mask",
                "blockPriority": 12,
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
            INSTANCE_SEGMENTATION_PREDICTION_KIND,
            RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            SEMANTIC_SEGMENTATION_PREDICTION_KIND,
        ]
    ) = Field(  # type: ignore
        description="Segmentation predictions containing masks for detected objects. The block uses segmentation masks to create colored fills that precisely follow object or class boundaries. Requires segmentation model outputs with mask data, which may be RLE-encoded.",
        examples=["$steps.instance_segmentation_model.predictions"],
    )

    opacity: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = Field(  # type: ignore
        description="Opacity of the mask overlay, ranging from 0.0 (fully transparent) to 1.0 (fully opaque). Controls the transparency of the colored mask fill. Lower values (e.g., 0.3-0.5) create semi-transparent overlays that allow original image details to show through, while higher values (e.g., 0.7-1.0) create more opaque fills that better obscure background details. Typical values range from 0.4 to 0.7 for balanced visualization where both the mask and underlying image are visible.",
        default=0.5,
        examples=[0.5, "$inputs.opacity"],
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


class MaskVisualizationBlockV1(ColorableVisualizationBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return MaskManifest

    def getAnnotator(
        self,
        color_palette: str,
        palette_size: int,
        custom_colors: List[str],
        color_axis: str,
        opacity: float,
    ) -> sv.annotators.base.BaseAnnotator:
        key = "_".join(
            map(
                str,
                [
                    color_palette,
                    palette_size,
                    color_axis,
                    opacity,
                ],
            )
        )

        if key not in self.annotatorCache:
            palette = self.getPalette(color_palette, palette_size, custom_colors)

            self.annotatorCache[key] = sv.MaskAnnotator(
                color=palette,
                color_lookup=getattr(sv.ColorLookup, color_axis),
                opacity=opacity,
            )

        return self.annotatorCache[key]

    def run(
        self,
        image: WorkflowImageData,
        predictions: sv.Detections,
        copy_image: bool,
        color_palette: Optional[str],
        palette_size: Optional[int],
        custom_colors: Optional[List[str]],
        color_axis: Optional[str],
        opacity: Optional[float],
    ) -> BlockResult:
        image = ensure_color_image(image)

        annotator = self.getAnnotator(
            color_palette,
            palette_size,
            custom_colors,
            color_axis,
            opacity,
        )

        predictions = ensure_dense_masks(predictions)

        scene = image.numpy_image
        if copy_image:
            scene = scene.copy()
        else:
            image.declare_numpy_image_mutated()
        annotated_image = annotate_masks(
            annotator=annotator,
            scene=scene,
            detections=predictions,
        )
        return {
            OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated_image
            )
        }


def annotate_masks(
    annotator: sv.MaskAnnotator,
    scene: np.ndarray,
    detections: sv.Detections,
) -> np.ndarray:
    masks = detections.mask
    if (
        _SUPERVISION_VERSION not in _VERIFIED_SUPERVISION_VERSIONS
        or not isinstance(scene, np.ndarray)
        or scene.ndim != 3
        or scene.shape[2] != 3
        or not isinstance(masks, np.ndarray)
        or masks.dtype != bool
        or masks.ndim != 3
        or masks.shape[1:] != scene.shape[:2]
    ):
        return annotator.annotate(scene=scene, detections=detections)
    if len(detections) > 0:
        resolve_color(
            color=annotator.color,
            detections=detections,
            detection_idx=0,
            color_lookup=annotator.color_lookup,
        )
    supports = _mask_supports(masks)
    roi = _annotation_roi(supports, detections.xyxy, scene.shape[:2])
    if roi is None:
        return scene
    areas = np.zeros(len(supports), dtype=np.int64)
    for detection_idx, box in enumerate(supports):
        if box is not None:
            bx1, by1, bx2, by2 = box
            areas[detection_idx] = np.count_nonzero(
                masks[detection_idx, by1:by2, bx1:bx2]
            )
    x1, y1, x2, y2 = roi
    scene_roi = scene[y1:y2, x1:x2]
    colored_mask = np.array(scene_roi, copy=True, dtype=np.uint8)
    for detection_idx in np.flip(np.argsort(areas)):
        color_bgr = resolve_color(
            color=annotator.color,
            detections=detections,
            detection_idx=detection_idx,
            color_lookup=annotator.color_lookup,
        ).as_bgr()
        box = supports[detection_idx]
        if box is None:
            continue
        bx1, by1, bx2, by2 = box
        canvas = colored_mask[by1 - y1 : by2 - y1, bx1 - x1 : bx2 - x1]
        mask = masks[detection_idx, by1:by2, bx1:bx2]
        for channel, value in enumerate(color_bgr):
            canvas[..., channel][mask] = value
    tmp = cv2.addWeighted(
        colored_mask, annotator.opacity, scene_roi.copy(), 1 - annotator.opacity, 0
    )
    scene_roi[:] = tmp
    return scene


def _mask_supports(
    masks: np.ndarray,
) -> List[Optional[Tuple[int, int, int, int]]]:
    supports = []
    for mask, rows in zip(masks, masks.any(axis=2)):
        ys = np.flatnonzero(rows)
        if len(ys) == 0:
            supports.append(None)
            continue
        y1, y2 = int(ys[0]), int(ys[-1]) + 1
        xs = np.flatnonzero(mask[y1:y2].any(axis=0))
        supports.append((int(xs[0]), y1, int(xs[-1]) + 1, y2))
    return supports


def _annotation_roi(
    supports: List[Optional[Tuple[int, int, int, int]]],
    xyxy: np.ndarray,
    image_shape: Tuple[int, int],
) -> Optional[Tuple[int, int, int, int]]:
    present = [box for box in supports if box is not None]
    if not present:
        return None
    union = (
        min(box[0] for box in present),
        min(box[1] for box in present),
        max(box[2] for box in present),
        max(box[3] for box in present),
    )
    if xyxy is None or len(xyxy) == 0:
        return union
    image_h, image_w = image_shape
    x1 = max(0, int(np.floor(xyxy[:, 0].min())))
    y1 = max(0, int(np.floor(xyxy[:, 1].min())))
    x2 = min(image_w, int(np.floor(xyxy[:, 2].max())) + 1)
    y2 = min(image_h, int(np.floor(xyxy[:, 3].max())) + 1)
    if (
        x1 < x2
        and y1 < y2
        and x1 <= union[0]
        and y1 <= union[1]
        and union[2] <= x2
        and union[3] <= y2
    ):
        return x1, y1, x2, y2
    return union
