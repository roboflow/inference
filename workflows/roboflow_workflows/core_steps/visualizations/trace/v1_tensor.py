from typing import Any, List, Literal, Optional, Type, Union

import supervision as sv
from pydantic import ConfigDict, Field, field_validator
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.core_steps.visualizations.common.base_colorable_tensor import (
    ColorableVisualizationBlock,
    ColorableVisualizationManifest,
)
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    OUTPUT_IMAGE_KEY,
    to_supervision_for_annotation,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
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
    STILL_IMAGE_INPUT_SOFT_RESTRICTION,
    BlockResult,
    DependentResource,
    Runtime,
    RuntimeInputMode,
    Severity,
    WorkflowBlockManifest,
    actual_restrictions_of,
)
from supervision.annotators.base import BaseAnnotator

SHORT_DESCRIPTION = "Draw traces based on detections tracking results."
LONG_DESCRIPTION = """
Draw trajectory paths for tracked objects, visualizing their movement history by connecting recent positions with colored lines to show object movement patterns, paths, and tracking behavior over time.

## How This Block Works

This block takes an image and tracked predictions (with tracker IDs) and draws trajectory paths showing the recent movement history of each tracked object. The block:

1. Takes an image and tracked predictions as input (predictions must include tracker_id data from a tracking block)
2. Extracts tracking IDs and position history for each tracked object
3. Determines the reference point for drawing traces based on the selected position anchor (center, corners, edges, or center of mass)
4. Applies color styling based on the selected color palette, with colors assigned by class, index, or track ID
5. Draws trajectory lines connecting the recent positions (up to trace_length positions) for each tracked object using Supervision's TraceAnnotator
6. Connects historical positions sequentially, creating path traces that show object movement direction and patterns
7. Returns an annotated image with trajectory paths overlaid on the original image

The block visualizes object tracking by drawing the path that each tracked object has taken over recent frames. Each tracked object gets a unique trace line (colored by track ID, class, or index) that connects its recent positions, creating a visual trail that shows movement direction, speed, and trajectory patterns. The trace_length parameter controls how many historical positions are included in each trace (longer traces show more movement history, shorter traces show recent movement only). This visualization requires predictions with tracker IDs from tracking blocks (like Byte Tracker), as it needs the tracking information to connect positions across frames. The traces help visualize object movement, identify tracking patterns, and understand object behavior over time.

## Common Use Cases

- **Object Trajectory Visualization**: Visualize movement paths and trajectories of tracked objects to understand object behavior, movement patterns, or navigation routes for applications like vehicle tracking, pedestrian flow analysis, or object movement monitoring
- **Tracking Performance Validation**: Validate tracking performance by visualizing object paths to ensure tracking consistency, identify tracking errors or ID switches, or verify that objects maintain consistent trajectories
- **Movement Pattern Analysis**: Analyze movement patterns, speeds, or direction changes by visualizing trajectory traces to understand object behavior, detect anomalies, or identify movement trends in surveillance, security, or traffic monitoring workflows
- **Path Deviation Detection**: Visualize object paths to detect deviations from expected routes, identify unusual movement patterns, or monitor object trajectories for safety, security, or compliance workflows
- **Real-Time Tracking Monitoring**: Display trajectory traces in real-time monitoring interfaces, dashboards, or live video feeds to visualize object movement and tracking behavior as it happens
- **Video Analysis and Post-Processing**: Create trajectory visualizations for video analysis, post-processing workflows, or forensic analysis where understanding object movement paths and patterns is critical

## Connecting to Other Blocks

The annotated image from this block can be connected to:

- **Tracking blocks** (e.g., Byte Tracker) to receive tracked predictions with tracker IDs that are required for trace visualization
- **Other visualization blocks** (e.g., Bounding Box Visualization, Label Visualization, Dot Visualization) to combine trajectory traces with additional annotations for comprehensive tracking visualization
- **Data storage blocks** (e.g., Local File Sink, CSV Formatter, Roboflow Dataset Upload) to save images with trajectory traces for documentation, reporting, or analysis
- **Webhook blocks** to send visualized results with trajectory traces to external systems, APIs, or web applications for display in dashboards or monitoring tools
- **Notification blocks** (e.g., Email Notification, Slack Notification) to send annotated images with trajectory traces as visual evidence in alerts or reports
- **Video output blocks** to create annotated video streams or recordings with trajectory traces for live monitoring, tracking visualization, or post-processing analysis
"""


class TraceManifest(ColorableVisualizationManifest):
    type: Literal["roboflow_core/trace_visualization@v1"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Trace Visualization",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-scribble",
                "blockPriority": 17,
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

    position: Union[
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
        default="CENTER",
        description="Anchor position for drawing trajectory traces relative to each detection's bounding box. Options include: CENTER (center of box), corners (TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT), edge midpoints (TOP_CENTER, CENTER_LEFT, CENTER_RIGHT, BOTTOM_CENTER), or CENTER_OF_MASS (center of mass of the object). The trace path is drawn connecting positions at this anchor point across recent frames.",
        examples=["CENTER", "$inputs.text_position"],
    )
    trace_length: Union[int, Selector(kind=[INTEGER_KIND])] = Field(
        default=30,
        description="Maximum number of historical tracked object positions to include in each trajectory trace. Controls how long the movement trail appears. Higher values create longer traces showing more movement history, while lower values create shorter traces showing only recent movement. Must be at least 1. Typical values range from 10 to 50 frames depending on the desired trail length and frame rate.",
        examples=[30, "$inputs.trace_length"],
    )
    thickness: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Thickness of the trajectory trace lines in pixels. Controls how thick the path lines appear. Higher values create thicker, more visible traces, while lower values create thinner, more subtle traces. Must be at least 1. Typical values range from 1 to 5 pixels.",
        default=1,
        examples=[1, "$inputs.track_thickness"],
    )

    @field_validator("trace_length", "thickness")
    @classmethod
    def ensure_max_entries_per_file_is_correct(cls, value: Any) -> Any:
        if isinstance(value, int) and value < 1:
            raise ValueError("`trace_length` and `thickness` cannot be lower than 1.")
        return value

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        """Return the legacy editor restrictions of this block.

        Returns:
            Restrictions for the workflow editor. Each shares its code with
            the same caveat in ``get_actual_restrictions()``.
        """
        restriction = RuntimeRestriction(
            code="stateful_video_state_resets_on_stateless_http",
            severity=Severity.SOFT,
            note=(
                "Trajectory history is stored inside a cached TraceAnnotator "
                "in process memory. With remote step execution on stateless "
                "or multi-replica HTTP runtimes, successive frames may be "
                "served by different worker processes, so traces reset or "
                "split across workers. Use local step execution in an "
                "InferencePipeline for stable cross-frame visualizations."
            ),
            applies_to_runtimes=[
                Runtime.HOSTED_SERVERLESS,
                Runtime.DEDICATED_DEPLOYMENT,
            ],
            applies_to_step_execution_modes=[StepExecutionMode.REMOTE],
            applies_to_input_modes=[RuntimeInputMode.VIDEO],
        )
        return [restriction, STILL_IMAGE_INPUT_SOFT_RESTRICTION]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.VISUALIZATION, WorkOperation.TEMPORAL_BUFFERING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return actual_restrictions_of(
            declared=list(STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS),
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class TraceVisualizationBlockV1(ColorableVisualizationBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return TraceManifest

    def run(
        self,
        image: WorkflowImageData,
        predictions: Union[TensorNativePrediction, TensorNativeDetections],
        copy_image: bool,
        color_palette: Optional[str],
        palette_size: Optional[int],
        custom_colors: Optional[List[str]],
        color_axis: Optional[str],
        position: str,
        trace_length: int,
        thickness: int,
    ) -> BlockResult:
        predictions = to_supervision_for_annotation(predictions)
        if predictions.tracker_id is None:
            raise ValueError(
                "Expected tracked predictions in `roboflow_core/trace_visualization@v1` block."
            )
        annotator = self.getAnnotator(
            video_id=image.video_metadata.video_identifier,
            color_palette=color_palette,
            palette_size=palette_size,
            custom_colors=custom_colors,
            color_axis=color_axis,
            position=position,
            trace_length=trace_length,
            thickness=thickness,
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

    def getAnnotator(
        self,
        video_id: str,
        color_palette: str,
        palette_size: int,
        custom_colors: List[str],
        color_axis: str,
        position: str,
        trace_length: int,
        thickness: int,
    ) -> BaseAnnotator:
        # sv.TraceAnnotator keeps the trajectory history, and trackers number
        # their tracks per video, so every video needs an annotator of its own:
        # with a shared one, equal tracker ids from two videos are drawn as one
        # trajectory.
        key = "_".join(
            map(
                str,
                [
                    video_id,
                    color_palette,
                    palette_size,
                    color_axis,
                    position,
                    trace_length,
                    thickness,
                ],
            )
        )
        if key not in self.annotatorCache:
            palette = self.getPalette(color_palette, palette_size, custom_colors)
            self.annotatorCache[key] = sv.TraceAnnotator(
                color=palette,
                position=getattr(sv.Position, position),
                trace_length=trace_length,
                thickness=thickness,
                color_lookup=getattr(sv.ColorLookup, color_axis),
            )
        return self.annotatorCache[key]
