from collections import OrderedDict
from typing import List, Literal, Optional, Tuple, Type, Union

import numpy as np
import supervision as sv
import torch
from pydantic import ConfigDict, Field
from roboflow_workflows._compat_names import get_logger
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
from roboflow_workflows.core_steps.visualizations.common.device_staging import (
    PinnedSlabRing,
)
from roboflow_workflows.core_steps.visualizations.common.label_sprites import (
    SceneDependentLabelError as _SceneDependentLabelError,
)
from roboflow_workflows.core_steps.visualizations.common.label_sprites import (
    _LabelMeasurement,
    _LabelSprite,
    _SpriteColorAtlas,
    gpu_paste_label_sprites,
)
from roboflow_workflows.core_steps.visualizations.common.label_sprites import (
    measure_label as _measure_label,
)
from roboflow_workflows.core_steps.visualizations.common.label_sprites import (
    render_label_sprite as _render_label_sprite,
)
from roboflow_workflows.core_steps.visualizations.common.label_text import (
    build_detection_labels,
)
from roboflow_workflows.core_steps.visualizations.common.utils import str_to_color
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    INTEGER_KIND,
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
from supervision.annotators.utils import resolve_text_background_xyxy

# Preserve the staging ring import used by existing V2 plugin tests.
_PinnedSlabRing = PinnedSlabRing

logger = get_logger(__name__)

TYPE: str = "roboflow_core/label_visualization@v1"
SHORT_DESCRIPTION = (
    "Draw labels on an image at specific coordinates based on provided detections."
)
LONG_DESCRIPTION = """
Draw text labels on detected objects with customizable content, position, styling, and background colors to display information like class names, confidence scores, tracking IDs, or other detection metadata.

## How This Block Works

This block takes an image and detection predictions and draws text labels on each detected object. The block:

1. Takes an image and predictions as input
2. Extracts label text for each detection based on the selected text option (class name, confidence, tracker ID, dimensions, area, time in zone, or index)
3. Determines label position based on the selected anchor point (center, corners, edges, or center of mass)
4. Applies background color styling based on the selected color palette, with colors assigned by class, index, or track ID
5. Renders text labels with customizable text color, scale, thickness, padding, and border radius using Supervision's LabelAnnotator
6. Returns an annotated image with text labels overlaid on the original image

The block supports various text content options including class names, confidence scores, combination of class and confidence, tracker IDs (for tracked objects), time in zone (for zone analysis), object dimensions (center coordinates and width/height), area, or detection index. Labels are rendered with colored backgrounds that match the object's assigned color from the palette, and text styling (color, size, thickness) can be customized for optimal visibility. The labels can be positioned at any anchor point relative to each detection, allowing flexible placement for different visualization needs.

## Common Use Cases

- **Information Display on Detections**: Add informative text labels showing class names, confidence scores, or other metadata directly on detected objects for quick identification and validation
- **Model Performance Visualization**: Display confidence scores or class predictions on detected objects to visualize model certainty, identify low-confidence detections, and validate model performance
- **Object Tracking Visualization**: Show tracker IDs on tracked objects to visualize object tracking across frames, monitor persistent object identities, or debug tracking algorithms
- **Zone Analysis and Monitoring**: Display "Time In Zone" labels on objects to visualize how long objects have been in specific zones for occupancy monitoring, dwell time analysis, or compliance tracking
- **Spatial Information Display**: Show object dimensions (center coordinates, width, height) or area measurements directly on detections for spatial analysis, measurement workflows, or quality control
- **Professional Presentation and Reporting**: Create clean, informative visualizations with labeled detections for reports, dashboards, or presentations that combine visual results with textual information

## Connecting to Other Blocks

The annotated image from this block can be connected to:

- **Other visualization blocks** (e.g., Bounding Box Visualization, Polygon Visualization, Dot Visualization) to combine text labels with geometric annotations for comprehensive visualization
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload) to save annotated images with labels for documentation, reporting, or analysis
- **Webhook blocks** to send visualized results with labels to external systems, APIs, or web applications for display in dashboards or monitoring tools
- **Notification blocks** (e.g., Email Notification, Slack Notification) to send annotated images with labels as visual evidence in alerts or reports
- **Video output blocks** to create annotated video streams or recordings with labels for live monitoring, tracking visualization, or post-processing analysis
"""

#: ``supervision.annotators.utils.PENDING_TRACK_ID`` / ``PENDING_TRACK_COLOR``:
#: with ``ColorLookup.TRACK``, ``resolve_color`` (utils.py:139) returns the
#: pending gray for BOTH the background and the text color whenever the
#: resolved id is -1 — before it ever consults the palette or the configured
#: text color.
_PENDING_TRACK_ID = -1
_PENDING_TRACK_COLOR_BGR = (128, 128, 128)

#: LRU bound on cached label sprites. The steady-state label vocabulary is
#: tiny (class names, `class 0.87`-style strings), but `Dimensions`-like texts
#: change every frame — the bound turns a pathological stream into an LRU
#: churn (a cache miss costs one small CPU patch render + one small H2D)
#: instead of an unbounded device-memory leak.
_SPRITE_CACHE_MAX_ENTRIES = 512


def _gpu_label_paste_eligible(
    detections, color_axis: str, image: WorkflowImageData
) -> bool:
    """True when the sprite compositor can replace the sv path."""
    if color_axis not in ("CLASS", "INDEX", "TRACK"):
        # Custom lookups keep the battle-tested sv path.
        return False
    if not image.is_tensor_materialised():
        # Numpy-sourced images must behave EXACTLY as before: forcing
        # tensor_image would be a costly host-side conversion and the sv path
        # is faster there.
        return False
    xyxy = getattr(detections, "xyxy", None)
    if not isinstance(xyxy, torch.Tensor) or int(xyxy.shape[0]) == 0:
        # Nothing to draw; the sv path is a trivial no-op.
        return False
    return True


def _resolve_color_ids_for_labels(
    detections: sv.Detections, color_axis: str
) -> np.ndarray:
    """The palette indices sv's ``resolve_color_idx`` (supervision 0.29.0,
    ``annotators/utils.py:40``) would use on this materialised view, raising
    its exact ``ValueError``s when ids are missing (the sv fallback would then
    raise the very same error from the annotator)."""
    n = len(detections)
    if color_axis == "INDEX":
        return np.arange(n)
    if color_axis == "CLASS":
        if detections.class_id is None:
            raise ValueError(
                "Could not resolve color by class because "
                "Detections do not have class_id. If using an annotator, "
                "try setting color_lookup to sv.ColorLookup.INDEX or "
                "sv.ColorLookup.TRACK."
            )
        return detections.class_id.astype(int)
    if detections.tracker_id is None:
        raise ValueError(
            "Could not resolve color by track because "
            "Detections do not have tracker_id. Did you call "
            "tracker.update_with_detections(...) before annotating?"
        )
    return detections.tracker_id.astype(int)


class LabelManifest(ColorableVisualizationManifest):
    type: Literal[f"{TYPE}", "LabelVisualization"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Label Visualization",
            "version": "v1",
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
        description="Content to display in text labels. Options: 'Class' (class name), 'Confidence' (confidence score), 'Class and Confidence' (both), 'Tracker Id' (tracking ID for tracked objects), 'Time In Zone' (time spent in zone), 'Dimensions' (center coordinates and width x height), 'Area' (bounding box area in pixels), 'Area (mask)' (mask area in pixels from Mask Area Measurement block), 'Area (converted)' (mask area in converted units from Mask Area Measurement block), or 'Index' (detection index).",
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
        description="Anchor position for placing labels relative to each detection's bounding box. Options include: CENTER (center of box), corners (TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT), edge midpoints (TOP_CENTER, CENTER_LEFT, CENTER_RIGHT, BOTTOM_CENTER), or CENTER_OF_MASS (center of mass of the object).",
        examples=["CENTER", "$inputs.text_position"],
    )

    text_color: Union[str, Selector(kind=[STRING_KIND])] = Field(  # type: ignore
        description="Color of the label text. Can be a color name (e.g., 'WHITE', 'BLACK') or color code in HEX format (e.g., '#FFFFFF') or RGB format (e.g., 'rgb(255, 255, 255)').",
        default="WHITE",
        examples=["WHITE", "#FFFFFF", "rgb(255, 255, 255)" "$inputs.text_color"],
    )

    text_scale: Union[float, Selector(kind=[FLOAT_KIND])] = Field(  # type: ignore
        description="Scale factor for text size. Higher values create larger text. Default is 1.0.",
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


class LabelVisualizationBlockV1(ColorableVisualizationBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}
        self._sprite_cache: "OrderedDict" = OrderedDict()
        # Pinned staging ring for the per-frame packed paste tables — the
        # steady-state path allocates/pins nothing per frame and its single
        # upload never blocks the stream (see PinnedSlabRing).
        self._table_ring = PinnedSlabRing()
        # Sprite colors of recent frames in one device buffer, read by the
        # fused paste kernel (see _SpriteColorAtlas).
        self._color_atlas = _SpriteColorAtlas()
        # One-shot latch so a permanently broken GPU fast path is visible in
        # production logs (WARNING) without emitting one record per frame.
        # Deliberately unsynchronised: a benign race can only cost a duplicate
        # warning, which is cheaper than a lock on the annotate path.
        self._gpu_fallback_warned = False

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return LabelManifest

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

    def _get_sprite(
        self,
        label,
        measurement: _LabelMeasurement,
        text_color_bgr: Tuple[int, int, int],
        background_color_bgr: Tuple[int, int, int],
        text_scale: float,
        text_thickness: int,
        text_padding: int,
        border_radius: int,
        device: torch.device,
        box_in_canvas: Tuple[int, int, int, int],
        canvas_hw: Tuple[int, int],
        frame_edge_sides: Tuple[bool, bool, bool, bool],
    ) -> _LabelSprite:
        """LRU-cached sprite lookup. The key covers everything that affects
        the patch's pixels: the label + typography + colors, plus the canvas
        geometry (interior sprites share one canonical geometry; frame-clipped
        variants are keyed by their clip window, which changes only when the
        label's overhang does). The raw label object is used as the key
        component — ``wrap_text`` special-cases falsy labels before
        stringifying, so pre-stringifying here could change sv's rendering;
        str-like labels hash consistently across ``str``/``np.str_``. In
        practice the label vocabulary is tiny (class names x rounded
        confidences), so steady-state hit rate is ~100% and no H2D happens per
        frame."""
        key = (
            label,
            text_color_bgr,
            background_color_bgr,
            float(text_scale),
            int(text_thickness),
            int(text_padding),
            int(border_radius),
            str(device),
            box_in_canvas,
            canvas_hw,
            frame_edge_sides,
        )
        sprite = self._sprite_cache.get(key)
        if sprite is not None:
            self._sprite_cache.move_to_end(key)
            return sprite
        sprite = _render_label_sprite(
            measurement=measurement,
            text_color_bgr=text_color_bgr,
            background_color_bgr=background_color_bgr,
            text_scale=float(text_scale),
            text_thickness=int(text_thickness),
            text_padding=int(text_padding),
            border_radius=int(border_radius),
            device=device,
            box_in_canvas=box_in_canvas,
            canvas_hw=canvas_hw,
            frame_edge_sides=frame_edge_sides,
        )
        self._sprite_cache[key] = sprite
        if len(self._sprite_cache) > _SPRITE_CACHE_MAX_ENTRIES:
            self._sprite_cache.popitem(last=False)
        return sprite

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
        text_scale: Optional[float],
        text_thickness: Optional[int],
        text_padding: Optional[int],
        border_radius: Optional[int],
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
        # The Label annotator reads `.mask` for exactly two configurations, and
        # only for instance-segmentation input (there is no mask to materialise
        # otherwise, so `materialise_masks=True` is a no-op for OD input):
        #   * text == "Area": `sv.Detections.area` returns MASK area when a mask
        #     is present and BOX area when it is None — flag-off shows mask area
        #     on IS input, so the mask must be materialised to match.
        #   * text_position == "CENTER_OF_MASS": `sv.LabelAnnotator` anchors on
        #     the mask centroid; `get_anchors_coordinates` RAISES without a mask.
        # Every other label reads xyxy / confidence / per-box metadata, so the
        # device->host dense-mask copy is skipped for them. Both configurations
        # also keep the sv path below (the sprite compositor never materialises
        # masks).
        needs_masks = text == "Area" or text_position == "CENTER_OF_MASS"
        if not needs_masks and _gpu_label_paste_eligible(detections, color_axis, image):
            # GPU sprite path: labels are rendered once on CPU with sv's exact
            # draw calls, cached as device sprites, and pasted with a fixed
            # number of torch ops — the full-frame device->host materialisation
            # the sv path pays (~30 ms/2K frame on Orin NX) never happens.
            try:
                palette = self.getPalette(color_palette, palette_size, custom_colors)
                if not isinstance(palette, sv.ColorPalette):
                    raise TypeError("expected sv.ColorPalette")
                scene_t = image.tensor_image
                if int(scene_t.shape[0]) != 3:
                    raise ValueError("GPU label compositor requires a 3-channel image")
                # Mask-free sv view: one tiny xyxy/class/confidence D2H plus
                # per-box metadata — labels never read masks on this path.
                sv_view = to_supervision_for_annotation(
                    predictions, materialise_masks=False
                )
                labels = build_detection_labels(sv_view, text)
                if len(labels) != len(sv_view):
                    # sv's _validate_labels contract.
                    raise ValueError(
                        f"The number of labels ({len(labels)}) does not match "
                        f"the number of detections ({len(sv_view)}). Each "
                        "detection should have exactly 1 label."
                    )
                text_color_bgr = str_to_color(text_color).as_bgr()
                ids = _resolve_color_ids_for_labels(sv_view, color_axis)
                # Same anchor math as LabelAnnotator._get_label_properties
                # (supervision 0.29.0, annotators/core.py:1301): sv's own
                # get_anchors_coordinates on the same materialised view,
                # truncated to int; the label box comes from sv's
                # resolve_text_background_xyxy with the float32 round-trip the
                # annotator applies to it.
                anchors = sv_view.get_anchors_coordinates(
                    anchor=getattr(sv.Position, text_position)
                ).astype(int)
                frame_h = int(scene_t.shape[1])
                frame_w = int(scene_t.shape[2])
                sprites: List[_LabelSprite] = []
                canvas_origins: List[Tuple[int, int]] = []
                for idx, label in enumerate(labels):
                    if color_axis == "TRACK" and int(ids[idx]) == _PENDING_TRACK_ID:
                        # sv resolve_color returns the pending-track gray for
                        # BOTH background and text color (utils.py:139).
                        background_bgr = _PENDING_TRACK_COLOR_BGR
                        line_color_bgr = _PENDING_TRACK_COLOR_BGR
                    else:
                        background_bgr = palette.by_idx(int(ids[idx])).as_bgr()
                        line_color_bgr = text_color_bgr
                    measurement = _measure_label(
                        label,
                        float(text_scale),
                        int(text_thickness),
                        int(text_padding),
                    )
                    background_xyxy = resolve_text_background_xyxy(
                        center_coordinates=(int(anchors[idx][0]), int(anchors[idx][1])),
                        text_wh=(
                            measurement.width_padded,
                            measurement.height_padded,
                        ),
                        position=getattr(sv.Position, text_position),
                    )
                    background_xyxy = np.asarray(
                        background_xyxy, dtype=np.float32
                    ).astype(int)
                    bx1, by1, bx2, by2 = (int(value) for value in background_xyxy)
                    margin = measurement.margin
                    sprite = self._get_sprite(
                        label=label,
                        measurement=measurement,
                        text_color_bgr=line_color_bgr,
                        background_color_bgr=background_bgr,
                        text_scale=text_scale,
                        text_thickness=text_thickness,
                        text_padding=text_padding,
                        border_radius=border_radius,
                        device=scene_t.device,
                        box_in_canvas=(
                            margin,
                            margin,
                            margin + measurement.width_padded,
                            margin + measurement.height_padded,
                        ),
                        canvas_hw=(
                            measurement.height_padded + 1 + 2 * margin,
                            measurement.width_padded + 1 + 2 * margin,
                        ),
                        frame_edge_sides=(False, False, False, False),
                    )
                    origin_x = bx1 - sprite.offset_x
                    origin_y = by1 - sprite.offset_y
                    if not (
                        origin_x + sprite.col_min >= 0
                        and origin_y + sprite.row_min >= 0
                        and origin_x + sprite.col_max < frame_w
                        and origin_y + sprite.row_max < frame_h
                    ):
                        # The label crosses the frame boundary: cv2 clips at
                        # the frame edge and its AA rasterisation of a clipped
                        # stroke differs from an unclipped one, so a variant
                        # is rendered in a canvas whose edges coincide with
                        # the frame edges on the crossing sides (cached per
                        # clip window).
                        window_x1 = max(bx1 - margin, 0)
                        window_y1 = max(by1 - margin, 0)
                        window_x2 = min(bx2 + 1 + margin, frame_w)
                        window_y2 = min(by2 + 1 + margin, frame_h)
                        if window_x2 <= window_x1 or window_y2 <= window_y1:
                            # Entirely outside the frame: sv draws nothing
                            # visible.
                            continue
                        sprite = self._get_sprite(
                            label=label,
                            measurement=measurement,
                            text_color_bgr=line_color_bgr,
                            background_color_bgr=background_bgr,
                            text_scale=text_scale,
                            text_thickness=text_thickness,
                            text_padding=text_padding,
                            border_radius=border_radius,
                            device=scene_t.device,
                            box_in_canvas=(
                                bx1 - window_x1,
                                by1 - window_y1,
                                bx2 - window_x1,
                                by2 - window_y1,
                            ),
                            canvas_hw=(
                                window_y2 - window_y1,
                                window_x2 - window_x1,
                            ),
                            frame_edge_sides=(
                                bx1 - margin < 0,
                                by1 - margin < 0,
                                bx2 + 1 + margin > frame_w,
                                by2 + 1 + margin > frame_h,
                            ),
                        )
                        origin_x = bx1 - sprite.offset_x
                        origin_y = by1 - sprite.offset_y
                    sprites.append(sprite)
                    canvas_origins.append((origin_x, origin_y))
                # All validation and sprite rendering succeeded — only now may
                # the scene be touched (clone, or the single in-place store
                # inside the paste).
                if copy_image:
                    scene_t = scene_t.clone()
                annotated_tensor = gpu_paste_label_sprites(
                    scene_t,
                    sprites,
                    canvas_origins,
                    table_ring=self._table_ring,
                    color_atlas=self._color_atlas,
                )
                if not copy_image:
                    # The paste mutated `image.tensor_image` storage in place
                    # (the sv-path contract for copy_image=False); invalidate
                    # the derived numpy/base64 caches.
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
                        "Label Visualization: GPU label compositor failed "
                        "(%s); falling back to the slower sv.LabelAnnotator "
                        "path (this materialises the frame on the host, paying "
                        "a device-to-host transfer per frame). Only the first "
                        "occurrence is logged at warning level; subsequent "
                        "fallbacks are logged at debug level.",
                        gpu_error,
                    )
                else:
                    logger.debug(
                        "GPU label compositor failed (%s); falling back to "
                        "sv.LabelAnnotator path.",
                        gpu_error,
                    )
        predictions = to_supervision_for_annotation(
            predictions, materialise_masks=needs_masks
        )
        annotator = self.getAnnotator(
            color_palette,
            palette_size,
            custom_colors,
            color_axis,
            text_position,
            text_color,
            text_scale,
            text_thickness,
            text_padding,
            border_radius,
        )
        labels = build_detection_labels(predictions, text)
        scene = image.numpy_image
        if copy_image:
            scene = scene.copy()
        else:
            image.declare_numpy_image_mutated()
        annotated_image = annotator.annotate(
            scene=scene,
            detections=predictions,
            labels=labels,
        )
        return {
            OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated_image
            )
        }
