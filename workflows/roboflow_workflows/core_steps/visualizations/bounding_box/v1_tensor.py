from typing import List, Literal, Optional, Type, Union

import numpy as np
import supervision as sv
import torch
from pydantic import ConfigDict, Field
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
    read_host_mirror,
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
from roboflow_workflows.core_steps.visualizations.common.box_bands import (
    _BOX_TABLE_MIN_CAPACITY,
)
from roboflow_workflows.core_steps.visualizations.common.box_bands import (
    _draw_boxes_torch as _draw_boxes_torch,
)
from roboflow_workflows.core_steps.visualizations.common.box_bands import gpu_draw_boxes
from roboflow_workflows.core_steps.visualizations.common.device_staging import (
    PinnedSlabRing,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    INTEGER_KIND,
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

logger = get_logger(__name__)


TYPE: str = "roboflow_core/bounding_box_visualization@v1"
SHORT_DESCRIPTION = "Draw a box around detected objects in an image."
LONG_DESCRIPTION = """
Draw bounding boxes around detected objects in an image, with customizable colors, thickness, and corner roundness.

## How This Block Works

This block takes an image and detection predictions (from object detection, instance segmentation, or keypoint detection models) and draws rectangular bounding boxes around each detected object. The block:

1. Takes an image and predictions as input
2. Applies color styling based on the selected color palette, with colors assigned by class, index, or track ID
3. Draws bounding boxes using Supervision's BoxAnnotator (for square corners) or RoundBoxAnnotator (for rounded corners) based on the roundness setting
4. Applies the specified box thickness to control the line width of the bounding boxes
5. Returns an annotated image with bounding boxes overlaid on the original image

The block supports various color palettes (default, Roboflow, Matplotlib palettes, or custom colors) and can color boxes based on detection class, index, or tracker ID. When roundness is set to 0, square corners are used; when roundness is greater than 0, rounded corners are applied for a softer visual appearance. You can choose whether to modify the original image or create a copy for visualization, which is useful when stacking multiple visualization blocks.

## Common Use Cases

- **Model Validation and Debugging**: Visualize detection results to verify model performance, check bounding box accuracy, identify false positives or false negatives, and debug model outputs
- **Results Presentation**: Create annotated images for reports, dashboards, or presentations showing what objects were detected in images or video frames
- **Quality Control**: Overlay bounding boxes on production line images to visualize detected defects, products, or components for quality assurance workflows
- **Monitoring and Alerting**: Generate visual outputs showing detected objects for security monitoring, surveillance systems, or compliance tracking with annotated evidence
- **Training Data Review**: Review and validate training datasets by visualizing annotations and bounding boxes to ensure labeling accuracy and consistency
- **Interactive Applications**: Create user interfaces that display real-time detection results with bounding boxes for object tracking, counting, or identification applications

## Connecting to Other Blocks

The annotated image from this block can be connected to:

- **Other visualization blocks** (e.g., Label Visualization, Polygon Visualization, Mask Visualization) to stack multiple annotations on the same image for comprehensive visualization
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload) to save annotated images for documentation, archiving, or training data preparation
- **Webhook blocks** to send visualized results to external systems, APIs, or web applications for display in dashboards or monitoring tools
- **Notification blocks** (e.g., Email Notification, Slack Notification) to send annotated images as visual evidence in alerts or reports
- **Video output blocks** to create annotated video streams or recordings with bounding boxes for live monitoring or post-processing analysis
"""


def _gpu_box_draw_eligible(
    detections, color_axis: str, image: WorkflowImageData
) -> bool:
    """True when the torch painter can replace the sv path."""
    if color_axis not in ("CLASS", "INDEX", "TRACK"):
        return False
    if not image.is_tensor_materialised():
        # Forcing tensor_image on a numpy-sourced image is a costly host-side
        # conversion — the sv path is faster there.
        return False
    xyxy = getattr(detections, "xyxy", None)
    if not isinstance(xyxy, torch.Tensor) or int(xyxy.shape[0]) == 0:
        # Nothing to paint; the sv path is a trivial no-op.
        return False
    return True


class BoundingBoxManifest(ColorableVisualizationManifest):
    type: Literal[f"{TYPE}", "BoundingBoxVisualization"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Bounding Box Visualization",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-object-group",
                "blockPriority": 0,
                "supervision": True,
                "popular": True,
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

    thickness: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Thickness of the bounding box edges in pixels. Higher values create thicker, more visible box outlines.",
        default=2,
        examples=[2, "$inputs.thickness"],
    )

    roundness: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = Field(  # type: ignore
        description="Roundness of the bounding box corners, ranging from 0.0 (square corners) to 1.0 (fully rounded corners). When set to 0.0, square-cornered boxes are used; higher values create progressively more rounded corners.",
        default=0.0,
        examples=[0.0, "$inputs.roundness"],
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


class BoundingBoxVisualizationBlockV1(ColorableVisualizationBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}
        # Pinned staging ring for the fused painter's per-frame table: the
        # steady-state path pins nothing per frame and its single upload
        # never blocks the stream (see PinnedSlabRing).
        self._table_ring = PinnedSlabRing(min_capacity=_BOX_TABLE_MIN_CAPACITY)
        # One-shot latch so a permanently broken GPU fast path is visible in
        # production logs (WARNING) without emitting one record per frame.
        # Deliberately unsynchronised: a benign race can only cost a duplicate
        # warning, which is cheaper than a lock on the annotate path.
        self._gpu_fallback_warned = False

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BoundingBoxManifest

    def getAnnotator(
        self,
        color_palette: str,
        palette_size: int,
        custom_colors: List[str],
        color_axis: str,
        thickness: int,
        roundness: float,
    ) -> sv.annotators.base.BaseAnnotator:
        key = "_".join(
            map(str, [color_palette, palette_size, color_axis, thickness, roundness])
        )

        if key not in self.annotatorCache:
            palette = self.getPalette(color_palette, palette_size, custom_colors)

            if roundness == 0:
                self.annotatorCache[key] = sv.BoxAnnotator(
                    color=palette,
                    color_lookup=getattr(sv.ColorLookup, color_axis),
                    thickness=thickness,
                )
            else:
                self.annotatorCache[key] = sv.RoundBoxAnnotator(
                    color=palette,
                    color_lookup=getattr(sv.ColorLookup, color_axis),
                    thickness=thickness,
                    roundness=roundness,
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
        roundness: Optional[float],
    ) -> BlockResult:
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
        if _gpu_box_draw_eligible(detections, color_axis, image):
            try:
                palette = self.getPalette(color_palette, palette_size, custom_colors)
                if not isinstance(palette, sv.ColorPalette):
                    raise TypeError("expected sv.ColorPalette")
                # The per-box host mirror (attach_native_detection_metadata)
                # serves class ids and box coordinates without a device read —
                # a `.cpu()` here queues behind unrelated kernels on the
                # default CUDA stream. Mirror-less predictions keep the
                # tensor-read path; both produce bit-identical arrays.
                host_mirror = read_host_mirror(
                    detections.bboxes_metadata, int(detections.xyxy.shape[0])
                )
                # Same colors sv's resolve_color would pick: CLASS ->
                # by_idx(class_id), INDEX -> by_idx(det index), TRACK ->
                # by_idx(tracker_id) with sv's gray for pending tracks (-1).
                # Missing tracker ids raise here -> the sv path raises the
                # same ValueError sv.resolve_color would.
                if color_axis == "CLASS":
                    ids = (
                        host_mirror[1]
                        if host_mirror is not None
                        else detections.class_id.detach().cpu().numpy().astype(int)
                    )
                elif color_axis == "TRACK":
                    ids = np.asarray(
                        [
                            int(per_box["tracker_id"])
                            for per_box in detections.bboxes_metadata
                        ]
                    )
                else:
                    ids = np.arange(int(detections.xyxy.shape[0]))
                pending_gray = (128, 128, 128)  # sv PENDING_TRACK_COLOR
                colors_rgb = np.asarray(
                    [
                        (
                            pending_gray
                            if color_axis == "TRACK" and idx == -1
                            else palette.by_idx(int(idx)).as_rgb()
                        )
                        for idx in ids
                    ],
                    dtype=np.uint8,
                )
                # Same int conversion as the sv annotator loop (truncation
                # toward zero, incl. negative coords). The mirror is float32
                # exactly like the tensor read, so the truncation matches.
                xyxy = (
                    host_mirror[0].astype(int)
                    if host_mirror is not None
                    else detections.xyxy.detach().cpu().numpy().astype(int)
                )
                # Tensor pipeline contract: the image is a CHW RGB device
                # tensor — zero-copy in, tensor out (downstream materialises
                # numpy lazily only if something asks for it).
                scene_t = image.tensor_image
                if int(scene_t.shape[0]) != 3:
                    raise ValueError("GPU box painter requires a 3-channel image")
                if copy_image:
                    scene_t = scene_t.clone()
                annotated_tensor = gpu_draw_boxes(
                    scene_t,
                    xyxy,
                    colors_rgb,
                    int(thickness),
                    float(roundness),
                    staging_ring=self._table_ring,
                )
                if not copy_image:
                    # The painter mutated `image.tensor_image` storage in
                    # place (the sv-path contract for copy_image=False);
                    # invalidate the derived numpy/base64 caches.
                    image.declare_tensor_image_mutated()
                return {
                    OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                        origin_image_data=image, tensor_image=annotated_tensor
                    )
                }
            except Exception as gpu_error:
                if not self._gpu_fallback_warned:
                    self._gpu_fallback_warned = True
                    logger.warning(
                        "Bounding Box Visualization: GPU box painter failed "
                        "(%s); falling back to the slower sv.BoxAnnotator path "
                        "(this materialises the frame on the host, paying a "
                        "device-to-host transfer per frame). Only the first "
                        "occurrence is logged at warning level; subsequent "
                        "fallbacks are logged at debug level.",
                        gpu_error,
                    )
                else:
                    logger.debug(
                        "GPU box painter failed (%s); falling back to "
                        "sv.BoxAnnotator path.",
                        gpu_error,
                    )
        # sv.BoxAnnotator / sv.RoundBoxAnnotator draw from `xyxy` only and never
        # read `.mask`; skip the device->host dense-mask materialisation.
        predictions = to_supervision_for_annotation(
            predictions, materialise_masks=False
        )
        annotator = self.getAnnotator(
            color_palette,
            palette_size,
            custom_colors,
            color_axis,
            thickness,
            roundness,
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
