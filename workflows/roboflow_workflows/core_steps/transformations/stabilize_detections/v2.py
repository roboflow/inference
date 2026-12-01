from typing import List, Literal, Type

import numpy as np
import supervision as sv
from pydantic import ConfigDict
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1 import (
    OUTPUT_KEY,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1 import (
    BlockManifest as V1BlockManifest,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1 import (
    StabilizeTrackedDetectionsBlockV1,
    VelocityKalmanFilter,
    smooth_xyxy,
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
    actual_restrictions_of,
)


class BlockManifest(V1BlockManifest):
    """Describe center-based motion prediction for tracked detections."""

    model_config = ConfigDict(
        json_schema_extra={
            **V1BlockManifest.model_config["json_schema_extra"],
            "version": "v2",
            "long_description": (
                V1BlockManifest.model_config["json_schema_extra"]["long_description"]
                + "\n\nGap prediction measures motion between bounding-box centers. "
                "A box resizing around a fixed center does not create predicted motion."
            ),
        }
    )
    type: Literal["roboflow_core/stabilize_detections@v2"]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.DETECTION_PROCESSING, WorkOperation.TEMPORAL_BUFFERING]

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


class StabilizeTrackedDetectionsBlockV2(StabilizeTrackedDetectionsBlockV1):
    """Stabilize detections and predict missing boxes from center displacement."""

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        image: WorkflowImageData,
        detections: sv.Detections,
        smoothing_window_size: int,
        bbox_smoothing_coefficient: float,
    ) -> BlockResult:
        metadata = image.video_metadata
        if len(detections) > 0 and detections.tracker_id is None:
            raise ValueError(
                f"tracker_id not initialized, {self.__class__.__name__} requires detections to be tracked"
            )
        if detections.tracker_id is None:
            detections.tracker_id = np.array([])
        cached_detections = self._batch_of_last_known_detections.setdefault(
            metadata.video_identifier, {}
        )
        kalman_filter = self._batch_of_kalman_filters.setdefault(
            metadata.video_identifier,
            VelocityKalmanFilter(smoothing_window_size=smoothing_window_size),
        )
        measured_velocities = {}
        for i, (tracker_id, xyxy) in enumerate(
            zip(detections.tracker_id, detections.xyxy)
        ):
            if tracker_id not in cached_detections:
                continue
            x1, y1, x2, y2 = map(float, xyxy)
            this_frame_center_xy = (x1 * 0.5 + x2 * 0.5, y1 * 0.5 + y2 * 0.5)
            x1, y1, x2, y2 = map(float, cached_detections[tracker_id].xyxy[0])
            prev_frame_center_xy = (x1 * 0.5 + x2 * 0.5, y1 * 0.5 + y2 * 0.5)
            measured_velocities[tracker_id] = (
                this_frame_center_xy[0] - prev_frame_center_xy[0],
                this_frame_center_xy[1] - prev_frame_center_xy[1],
            )
        predicted_velocities = kalman_filter.update(measurements=measured_velocities)

        predicted_detections = {}
        for i, tracker_id in enumerate(detections.tracker_id):
            if tracker_id in cached_detections:
                prev_frame_detection = cached_detections[tracker_id]
                prev_frame_xyxy = prev_frame_detection.xyxy[0]
                curr_frame_detection = detections[i]
                curr_frame_xyxy = curr_frame_detection.xyxy[0]
                curr_frame_detection.xyxy[0] = smooth_xyxy(
                    prev_xyxy=prev_frame_xyxy,
                    curr_xyxy=curr_frame_xyxy,
                    alpha=bbox_smoothing_coefficient,
                )
                predicted_detections[tracker_id] = curr_frame_detection
            else:
                predicted_detections[tracker_id] = detections[i]
            cached_detections[tracker_id] = detections[i]
        for tracker_id, predicted_velocity in predicted_velocities.items():
            if tracker_id in predicted_detections:
                continue
            prev_frame_detection = cached_detections[tracker_id]
            prev_frame_xyxy = prev_frame_detection.xyxy[0]
            curr_frame_xyxy = np.array(
                [
                    prev_frame_detection.xyxy[0]
                    + np.array([predicted_velocity, predicted_velocity]).flatten()
                ]
            )
            prev_frame_detection.xyxy = smooth_xyxy(
                prev_xyxy=prev_frame_xyxy,
                curr_xyxy=curr_frame_xyxy,
                alpha=bbox_smoothing_coefficient,
            )
            predicted_detections[tracker_id] = prev_frame_detection
        for tracker_id in list(cached_detections.keys()):
            if (
                tracker_id not in kalman_filter.tracked_vectors
                and tracker_id not in predicted_detections
            ):
                del cached_detections[tracker_id]
        merged_detections = sv.Detections.merge(predicted_detections.values())
        if len(merged_detections) == 0:
            merged_detections.tracker_id = np.array([])
        return {OUTPUT_KEY: merged_detections}
