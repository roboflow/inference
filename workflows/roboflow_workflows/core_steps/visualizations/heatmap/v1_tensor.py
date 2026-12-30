import time
from typing import Dict, List, Literal, Optional, Type, Union

import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.core_steps.visualizations.common.base_tensor import (
    OUTPUT_IMAGE_KEY,
    PredictionsVisualizationBlock,
    PredictionsVisualizationManifest,
    to_supervision_for_annotation,
)
from roboflow_workflows.core_steps.visualizations.common.utils import ensure_color_image
from roboflow_workflows.execution_engine.entities.base import (
    VideoMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    FLOAT_KIND,
    INTEGER_KIND,
    STRING_KIND,
    VIDEO_METADATA_KIND,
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

TYPE: str = "roboflow_core/heatmap_visualization@v1"
SHORT_DESCRIPTION = "Draw a heatmap based on detections in an image."
LONG_DESCRIPTION = """
Draw heatmaps on an image based on provided detections. Heat accumulates over time and is drawn as a semi-transparent overlay of blurred circles.

## How This Block Works

This block takes an image and detection predictions and draws a heatmap. The block:

1. Takes an image and predictions as input.
2. Accumulates heat based on the position of detections.
3. Draws a semi-transparent overlay of blurred circles representing the heat.

## Common Use Cases

- **Density Analysis**: Visualize the density of objects in a scene.
- **Traffic Monitoring**: Identify high-traffic areas.
- **Retail Analytics**: Analyze foot traffic in stores.
"""


class HeatmapManifest(PredictionsVisualizationManifest):
    type: Literal[f"{TYPE}", "HeatmapVisualization"]
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Heatmap Visualization",
            "version": "v1",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "visualization",
            "search_keywords": ["annotator", "heatmap"],
            "ui_manifest": {
                "section": "visualization",
                "icon": "fas fa-fire",
                "blockPriority": 4,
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

    metadata: Selector(kind=[VIDEO_METADATA_KIND]) = Field(
        description="Video metadata containing video_identifier to maintain separate state for different videos.",
        default=None,
        examples=["$inputs.video_metadata"],
    )

    position: Union[
        Literal[
            "CENTER",
            "CENTER_LEFT",
            "CENTER_RIGHT",
            "TOP_CENTER",
            "TOP_LEFT",
            "TOP_RIGHT",
            "BOTTOM_CENTER",
            "BOTTOM_LEFT",
            "BOTTOM_RIGHT",
        ],
        Selector(kind=[STRING_KIND]),
    ] = Field(  # type: ignore
        default="BOTTOM_CENTER",
        description="The position of the heatmap relative to the detection.",
        examples=["BOTTOM_CENTER", "$inputs.position"],
    )

    opacity: Union[float, Selector(kind=[FLOAT_KIND])] = Field(  # type: ignore
        description="Opacity of the overlay mask, between 0 and 1.",
        default=0.2,
        examples=[0.2, "$inputs.opacity"],
    )

    radius: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Radius of the heat circle.",
        default=40,
        examples=[40, "$inputs.radius"],
    )

    kernel_size: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Kernel size for blurring the heatmap.",
        default=25,
        examples=[25, "$inputs.kernel_size"],
    )

    top_hue: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Hue at the top of the heatmap. Defaults to 0 (red).",
        default=0,
        examples=[0, "$inputs.top_hue"],
    )

    low_hue: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Hue at the bottom of the heatmap. Defaults to 125 (blue).",
        default=125,
        examples=[125, "$inputs.low_hue"],
    )

    ignore_stationary: Union[bool, Selector(kind=[BOOLEAN_KIND])] = Field(  # type: ignore
        description="If True, only moving objects (based on tracker ID) will contribute to the heatmap.",
        default=True,
        examples=[True, "$inputs.ignore_stationary"],
    )

    motion_threshold: Union[int, Selector(kind=[INTEGER_KIND])] = Field(  # type: ignore
        description="Minimum movement in pixels required to consider an object as moving.",
        default=25,
        examples=[25, "$inputs.motion_threshold"],
    )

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
                "Heatmap accumulation and stationary-object filtering keep "
                "per-video tracking state in process memory. With remote step "
                "execution on stateless or multi-replica HTTP runtimes, "
                "successive frames may be served by different worker "
                "processes, so heat history resets or splits across workers. "
                "Use local step execution in an InferencePipeline for stable "
                "cross-frame visualizations."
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


class HeatmapVisualizationBlockV1(PredictionsVisualizationBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.annotatorCache = {}
        # Dictionary to store track history: {video_id: {tracker_id: (x, y, timestamp)}}
        self._track_history: Dict[str, Dict[int, tuple]] = {}
        self._last_cleanup_time = time.time()
        self._cleanup_interval = 10.0  # seconds

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return HeatmapManifest

    def _cleanup_history(self):
        current_time = time.time()
        if current_time - self._last_cleanup_time < self._cleanup_interval:
            return

        # Clean up stale trackers (e.g., older than 60s)
        # Using 60s as a conservative estimate for ~1800 frames at 30fps
        stale_threshold = 60.0
        empty_videos = []

        for video_id, history in self._track_history.items():
            expired_trackers = [
                tid
                for tid, data in history.items()
                if current_time - data[2] > stale_threshold
            ]
            for tid in expired_trackers:
                del history[tid]

            if not history:
                empty_videos.append(video_id)

        # Clean up empty video histories
        for video_id in empty_videos:
            del self._track_history[video_id]

        self._last_cleanup_time = current_time

    def getAnnotator(
        self,
        video_id: str,
        position: str,
        opacity: float,
        radius: int,
        kernel_size: int,
        top_hue: int,
        low_hue: int,
    ) -> sv.annotators.base.BaseAnnotator:
        key = "_".join(
            map(
                str,
                [
                    video_id,
                    position,
                    opacity,
                    radius,
                    kernel_size,
                    top_hue,
                    low_hue,
                ],
            )
        )

        if key not in self.annotatorCache:
            position_enum = getattr(sv.Position, position)
            self.annotatorCache[key] = sv.HeatMapAnnotator(
                position=position_enum,
                opacity=opacity,
                radius=radius,
                kernel_size=kernel_size,
                top_hue=top_hue,
                low_hue=low_hue,
            )

        return self.annotatorCache[key]

    def run(
        self,
        image: WorkflowImageData,
        predictions: Union[TensorNativePrediction, TensorNativeDetections],
        copy_image: bool,
        position: Optional[str],
        opacity: Optional[float],
        radius: Optional[int],
        kernel_size: Optional[int],
        top_hue: Optional[int],
        low_hue: Optional[int],
        metadata: Optional[VideoMetadata] = None,
        ignore_stationary: bool = True,
        motion_threshold: int = 25,
    ) -> BlockResult:
        image = ensure_color_image(image)

        # sv.HeatMapAnnotator accumulates heat at box anchor points
        # (get_anchors_coordinates); this block's `position` excludes
        # CENTER_OF_MASS, so no path reads `.mask`. Skip the device->host
        # dense-mask materialisation.
        predictions = to_supervision_for_annotation(
            predictions, materialise_masks=False
        )
        self._cleanup_history()
        detections_to_plot = predictions
        video_id = metadata.video_identifier if metadata else "default_video"

        if ignore_stationary and predictions.tracker_id is not None:
            if video_id not in self._track_history:
                self._track_history[video_id] = {}

            current_history = self._track_history[video_id]
            moving_indices = []
            current_time = time.time()

            # Calculate centers for current detections
            # Use the specified position anchor for tracking consistency
            anchor_position = (
                getattr(sv.Position, position)
                if position
                else sv.Position.BOTTOM_CENTER
            )
            anchors = predictions.get_anchors_coordinates(anchor=anchor_position)

            for i, (tracker_id, point) in enumerate(
                zip(predictions.tracker_id, anchors)
            ):
                tracker_id = int(tracker_id)
                x, y = point

                if tracker_id in current_history:
                    # Check for movement
                    prev_x, prev_y, _ = current_history[tracker_id]
                    dist = np.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2)

                    if dist >= motion_threshold:
                        moving_indices.append(i)
                        # Update history with new position and timestamp
                        current_history[tracker_id] = (x, y, current_time)
                else:
                    # New track, initialize history
                    current_history[tracker_id] = (x, y, current_time)

            # Filter detections
            if len(moving_indices) > 0:
                detections_to_plot = predictions[np.array(moving_indices)]
            else:
                detections_to_plot = sv.Detections.empty()

        annotator = self.getAnnotator(
            video_id,
            position,
            opacity,
            radius,
            kernel_size,
            top_hue,
            low_hue,
        )
        scene = image.numpy_image
        if copy_image:
            scene = scene.copy()
        else:
            image.declare_numpy_image_mutated()
        annotated_image = annotator.annotate(
            scene=scene,
            detections=detections_to_plot,
        )
        return {
            OUTPUT_IMAGE_KEY: WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated_image
            )
        }
