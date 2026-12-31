from typing import Dict, List, Literal, Tuple, Type, Union

import numpy as np
import supervision as sv
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import (
    align_native_obb_optional_values,
    empty_native_like,
    is_native_obb,
    native_corners,
    native_obb_in_frame,
    replace_native_corners,
)
from roboflow_workflows.core_steps.common.oriented_geometry import translate_obb
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1 import (
    OUTPUT_KEY,
    StabilizeTrackedDetectionsBlockV1,
    VelocityKalmanFilter,
    smooth_xyxy,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v2 import (
    BlockManifest as V2BlockManifest,
)
from roboflow_workflows.execution_engine.entities.base import (
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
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
    actual_restrictions_of,
)

ORIENTED_LONG_DESCRIPTION = """

## Oriented Detections

Oriented detections are stabilized on their four corners, not on their upright bounds:

- Smoothing blends every corner with the same corner of the previous frame: smoothed_corner = alpha * current + (1 - alpha) * previous. The upright bounds are then recomputed from the smoothed corners.
- Motion is measured between the centers of the boxes (the mean of the four corners).
- A missing detection is restored by moving its last known corners by the predicted motion. The box keeps its size and its angle. It is not restored on a frame whose class table says the opposite about the front of its class.
- A box that turned, or changed its proportions, between two frames is a parallelogram after smoothing. Such a box is reported as a quadrilateral with four corners.
- When the blended corners do not form a convex box (a box that made exactly half a turn, blended with alpha 0.5, is a single point), the box of the current frame is returned without smoothing.
- Oriented detections keep their own stabilization state per video, separate from the state of other detections. A frame without detections keeps the class table and the image size of the prediction.
"""


def _is_strictly_convex(corners: np.ndarray) -> bool:
    """Tell whether four ordered corners form a strictly convex quadrilateral.

    The turns of consecutive edges (their cross products) all have one sign and
    none is zero. Oriented detections cannot be serialized otherwise.
    """
    edges = np.roll(corners, -1, axis=0) - corners
    next_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    return bool(np.all(turns > 0) or np.all(turns < 0))


class BlockManifest(V2BlockManifest):
    """Describe stabilization of tracked detections, oriented ones included."""

    model_config = ConfigDict(
        json_schema_extra={
            **V2BlockManifest.model_config["json_schema_extra"],
            "version": "v3",
            "long_description": (
                V2BlockManifest.model_config["json_schema_extra"]["long_description"]
                + ORIENTED_LONG_DESCRIPTION
            ),
        }
    )
    type: Literal["roboflow_core/stabilize_detections@v3"]
    detections: Selector(
        kind=[
            OBJECT_DETECTION_PREDICTION_KIND,
            INSTANCE_SEGMENTATION_PREDICTION_KIND,
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(  # type: ignore
        description="Tracked object detection, instance segmentation or oriented object detection predictions. Must include tracker_id information from a tracking block. The block applies Kalman filtering for velocity prediction, exponential moving average for position smoothing, and gap filling for missing detections. Output detections are stabilized with reduced noise and jitter. Oriented detections are stabilized on their four corners.",
        examples=["$steps.object_detection_model.predictions"],
    )

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name=OUTPUT_KEY,
                kind=[
                    OBJECT_DETECTION_PREDICTION_KIND,
                    INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                ],
            ),
        ]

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


class StabilizeTrackedDetectionsBlockV3(StabilizeTrackedDetectionsBlockV1):
    """Stabilize detections; oriented detections are stabilized on their corners."""

    def __init__(self) -> None:
        super().__init__()
        # Oriented detections keep their own state. The ordinary path below
        # never reads it, so it behaves exactly as in v2.
        # video -> tracker id -> (one-row detections, its corners of shape (4, 2))
        self._batch_of_last_known_oriented: Dict[
            str, Dict[Union[int, str], Tuple[sv.Detections, np.ndarray]]
        ] = {}
        self._batch_of_oriented_kalman_filters: Dict[
            Union[int, str], VelocityKalmanFilter
        ] = {}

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
        if is_native_obb(detections):
            return self._run_oriented(
                image=image,
                detections=detections,
                smoothing_window_size=smoothing_window_size,
                bbox_smoothing_coefficient=bbox_smoothing_coefficient,
            )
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

    def _run_oriented(
        self,
        image: WorkflowImageData,
        detections: sv.Detections,
        smoothing_window_size: int,
        bbox_smoothing_coefficient: float,
    ) -> BlockResult:
        """Stabilize oriented detections on their four corners.

        The steps are those of the ordinary path, with corners in place of
        ``xyxy``. A box that is not a rectangle (a quadrilateral, after a
        perspective warp) is handled the same way: its four corners are blended
        and moved one by one.
        """
        metadata = image.video_metadata
        tracker_ids = [] if detections.tracker_id is None else detections.tracker_id
        # Oriented rows that state a tracker id only for some of them hold
        # `None` for the others. Checked before any state is read or written.
        if len(detections) > 0 and (
            detections.tracker_id is None
            or any(tracker_id is None for tracker_id in tracker_ids)
        ):
            raise ValueError(
                f"tracker_id not initialized, {self.__class__.__name__} requires detections to be tracked"
            )
        corners = native_corners(detections)
        cached = self._batch_of_last_known_oriented.setdefault(
            metadata.video_identifier, {}
        )
        kalman_filter = self._batch_of_oriented_kalman_filters.setdefault(
            metadata.video_identifier,
            VelocityKalmanFilter(smoothing_window_size=smoothing_window_size),
        )
        measured_velocities = {}
        for tracker_id, box in zip(tracker_ids, corners):
            if tracker_id not in cached:
                continue
            this_frame_center_xy = box.mean(axis=0)
            prev_frame_center_xy = cached[tracker_id][1].mean(axis=0)
            measured_velocities[tracker_id] = (
                float(this_frame_center_xy[0] - prev_frame_center_xy[0]),
                float(this_frame_center_xy[1] - prev_frame_center_xy[1]),
            )
        predicted_velocities = kalman_filter.update(measurements=measured_velocities)

        # tracker id -> one-row detections, and tracker id -> its output corners
        predicted_detections: Dict[Union[int, str], sv.Detections] = {}
        predicted_corners: Dict[Union[int, str], np.ndarray] = {}
        for i, tracker_id in enumerate(tracker_ids):
            if tracker_id in cached:
                predicted_corners[tracker_id] = smooth_xyxy(
                    prev_xyxy=cached[tracker_id][1],
                    curr_xyxy=corners[i],
                    alpha=bbox_smoothing_coefficient,
                )
                # Blending two valid boxes corner by corner can collapse or
                # fold the box; such corners cannot be serialized.
                if not _is_strictly_convex(predicted_corners[tracker_id]):
                    predicted_corners[tracker_id] = corners[i]
            else:
                predicted_corners[tracker_id] = corners[i]
            curr_frame_detection = detections[i]
            predicted_detections[tracker_id] = curr_frame_detection
            # The cache holds the corners as they came in, not the smoothed
            # ones. The one-row detections are never written to, so the cache
            # and the output can share them.
            cached[tracker_id] = (curr_frame_detection, corners[i])
        # The header of the current frame, extended by the classes of the
        # restored rows: a row restored from an earlier frame must find its
        # class in the class table of the output. A class has a front for all
        # of its rows or for none, so a restored row that says the opposite of
        # that table is left out of the output (`contradicting`). Its state
        # moves on as for every restored row.
        header = dict(detections.metadata)
        class_heading = dict(header.get("class_heading") or {})
        contradicting: List[Union[int, str]] = []
        for tracker_id, predicted_velocity in predicted_velocities.items():
            if tracker_id in predicted_detections:
                continue
            prev_frame_detection, prev_frame_corners = cached[tracker_id]
            velocity_x, velocity_y = np.asarray(predicted_velocity).flatten()
            curr_frame_corners = translate_obb(
                prev_frame_corners[None], velocity_x, velocity_y
            )[0]
            restored_corners = smooth_xyxy(
                prev_xyxy=prev_frame_corners,
                curr_xyxy=curr_frame_corners,
                alpha=bbox_smoothing_coefficient,
            )
            # As in the ordinary path, the restored box is the last known box of
            # the next frame.
            cached[tracker_id] = (prev_frame_detection, restored_corners)
            predicted_detections[tracker_id] = prev_frame_detection
            predicted_corners[tracker_id] = restored_corners
            heading = bool(prev_frame_detection.data["heading"][0])
            if (
                class_heading.setdefault(
                    str(prev_frame_detection.data["class_name"][0]), heading
                )
                != heading
            ):
                contradicting.append(tracker_id)
        for tracker_id in list(cached.keys()):
            if (
                tracker_id not in kalman_filter.tracked_vectors
                and tracker_id not in predicted_detections
            ):
                del cached[tracker_id]
        for tracker_id in contradicting:
            del predicted_detections[tracker_id]
            del predicted_corners[tracker_id]
        if not predicted_detections:
            empty_detections = empty_native_like(detections)
            if empty_detections.tracker_id is None:
                empty_detections.tracker_id = np.array([])
            return {OUTPUT_KEY: empty_detections}
        header["class_heading"] = class_heading
        # Every row goes into the frame of the current prediction, so rows of
        # earlier frames merge with rows of this one. A restored row can hold
        # other optional values than the rows of this frame (an area, a
        # velocity, a source detection). The columns are made equal on copies
        # of the rows; the cached rows keep what they came in with.
        merged_detections = sv.Detections.merge(
            align_native_obb_optional_values(
                [
                    native_obb_in_frame(detection, header)
                    for detection in predicted_detections.values()
                ]
            )
        )
        # Writes the corners and sets `xyxy` to their upright bounds.
        merged_detections = replace_native_corners(
            merged_detections, np.stack(list(predicted_corners.values()))
        )
        return {OUTPUT_KEY: merged_detections}
