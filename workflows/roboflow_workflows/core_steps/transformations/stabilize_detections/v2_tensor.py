from typing import Dict, List, Literal, Type, Union

import numpy as np
from pydantic import ConfigDict
from roboflow_workflows.core_steps.common.tensor_native import (
    take_detections_by_indices,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1_tensor import (
    OUTPUT_KEY,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1_tensor import (
    BlockManifest as V1BlockManifest,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1_tensor import (
    NativeDetections,
    StabilizeTrackedDetectionsBlockV1,
    VelocityKalmanFilter,
    _merge_native_detections,
    _set_row_xyxy,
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
        detections: NativeDetections,
        smoothing_window_size: int,
        bbox_smoothing_coefficient: float,
    ) -> BlockResult:
        metadata = image.video_metadata
        num_detections = int(detections.xyxy.shape[0])
        bboxes_metadata = detections.bboxes_metadata
        tracker_ids = [
            (
                (bboxes_metadata[i] or {}).get("tracker_id")
                if bboxes_metadata is not None
                else None
            )
            for i in range(num_detections)
        ]
        if num_detections > 0 and any(tracker_id is None for tracker_id in tracker_ids):
            raise ValueError(
                f"tracker_id not initialized, {self.__class__.__name__} requires detections to be tracked"
            )

        device = detections.xyxy.device
        # Per-row xyxy materialised to host once so the numpy Kalman / smoothing
        # helpers stay device-agnostic.
        xyxy_rows = detections.xyxy.detach().to("cpu").numpy().astype(float)

        cached_detections = self._batch_of_last_known_detections.setdefault(
            metadata.video_identifier, {}
        )
        cached_xyxy = self._batch_of_last_known_xyxy.setdefault(
            metadata.video_identifier, {}
        )
        kalman_filter = self._batch_of_kalman_filters.setdefault(
            metadata.video_identifier,
            VelocityKalmanFilter(smoothing_window_size=smoothing_window_size),
        )

        measured_velocities = {}
        for i, tracker_id in enumerate(tracker_ids):
            if tracker_id not in cached_detections:
                continue
            x1, y1, x2, y2 = xyxy_rows[i]
            this_frame_center_xy = (x1 * 0.5 + x2 * 0.5, y1 * 0.5 + y2 * 0.5)
            px1, py1, px2, py2 = cached_xyxy[tracker_id]
            prev_frame_center_xy = (px1 * 0.5 + px2 * 0.5, py1 * 0.5 + py2 * 0.5)
            measured_velocities[tracker_id] = (
                this_frame_center_xy[0] - prev_frame_center_xy[0],
                this_frame_center_xy[1] - prev_frame_center_xy[1],
            )
        predicted_velocities = kalman_filter.update(measurements=measured_velocities)

        # Single-row native slices keyed by tracker_id, in input order, with the
        # current-frame box smoothed against the previous-frame box when known.
        predicted_detections: Dict[Union[int, str], NativeDetections] = {}
        for i, tracker_id in enumerate(tracker_ids):
            curr_frame_detection = take_detections_by_indices(detections, [i])
            if tracker_id in cached_detections:
                prev_frame_xyxy = np.asarray(cached_xyxy[tracker_id])
                curr_frame_xyxy = xyxy_rows[i]
                smoothed = smooth_xyxy(
                    prev_xyxy=prev_frame_xyxy,
                    curr_xyxy=curr_frame_xyxy,
                    alpha=bbox_smoothing_coefficient,
                )
                _set_row_xyxy(curr_frame_detection, smoothed, device=device)
                predicted_detections[tracker_id] = curr_frame_detection
            else:
                predicted_detections[tracker_id] = curr_frame_detection
            # Cache the unsmoothed current detection for next frame's velocity /
            # gap-fill measurements.
            cached_detections[tracker_id] = take_detections_by_indices(detections, [i])
            cached_xyxy[tracker_id] = np.asarray(xyxy_rows[i], dtype=float).reshape(-1)[
                :4
            ]

        for tracker_id, predicted_velocity in predicted_velocities.items():
            if tracker_id in predicted_detections:
                continue
            prev_frame_detection = cached_detections[tracker_id]
            prev_frame_xyxy = np.asarray(cached_xyxy[tracker_id])
            curr_frame_xyxy = np.array(
                [
                    prev_frame_xyxy
                    + np.array([predicted_velocity, predicted_velocity]).flatten()
                ]
            )
            smoothed = smooth_xyxy(
                prev_xyxy=prev_frame_xyxy,
                curr_xyxy=curr_frame_xyxy,
                alpha=bbox_smoothing_coefficient,
            )
            _set_row_xyxy(prev_frame_detection, smoothed, device=device)
            predicted_detections[tracker_id] = prev_frame_detection
            # The cached slice was mutated in place to the smoothed/predicted box;
            # keep the numpy xyxy cache in lockstep so next frame reads the same
            # box without another device->host copy.
            cached_xyxy[tracker_id] = np.asarray(smoothed, dtype=float).reshape(-1)[:4]

        for tracker_id in list(cached_detections.keys()):
            if (
                tracker_id not in kalman_filter.tracked_vectors
                and tracker_id not in predicted_detections
            ):
                del cached_detections[tracker_id]
                cached_xyxy.pop(tracker_id, None)

        merged_detections = _merge_native_detections(
            list(predicted_detections.values()),
            empty_template=detections,
            device=device,
        )
        return {OUTPUT_KEY: merged_detections}
