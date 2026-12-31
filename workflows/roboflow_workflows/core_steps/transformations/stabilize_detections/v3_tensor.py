from dataclasses import replace
from typing import Dict, List, Literal, Tuple, Type, Union

import numpy as np
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import (
    _EVERY_ROW_OR_NONE_KEYS,
    empty_native_like,
    is_native_obb,
    native_corners,
    replace_native_corners,
)
from roboflow_workflows.core_steps.common.oriented_geometry import translate_obb
from roboflow_workflows.core_steps.common.tensor_native import (
    take_detections_by_indices,
)
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v1_tensor import (
    OUTPUT_KEY,
    NativeDetections,
    StabilizeTrackedDetectionsBlockV1,
    VelocityKalmanFilter,
    _merge_native_detections,
    _set_row_xyxy,
    smooth_xyxy,
)
from roboflow_workflows.core_steps.transformations.stabilize_detections.v2_tensor import (
    BlockManifest as V2BlockManifest,
)
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAMES_KEY,
    NEAREST_TARGET_DISTANCE_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import Selector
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
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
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
                    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    TENSOR_NATIVE_ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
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
            str, Dict[Union[int, str], Tuple[NativeDetections, np.ndarray]]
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
        detections: NativeDetections,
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

    def _run_oriented(
        self,
        image: WorkflowImageData,
        detections: NativeDetections,
        smoothing_window_size: int,
        bbox_smoothing_coefficient: float,
    ) -> BlockResult:
        """Stabilize oriented detections on their four corners.

        The steps are those of the ordinary path, with corners in place of
        ``xyxy``. The corners live host-side, in ``bboxes_metadata``, so the
        smoothing needs no device-to-host copy. A box that is not a rectangle
        (a quadrilateral, after a perspective warp) is handled the same way: its
        four corners are blended and moved one by one.
        """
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
        predicted_detections: Dict[Union[int, str], NativeDetections] = {}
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
            curr_frame_detection = take_detections_by_indices(detections, [i])
            predicted_detections[tracker_id] = curr_frame_detection
            # The cache holds the corners as they came in, not the smoothed
            # ones. The one-row detections are never written to, so the cache
            # and the output can share them.
            cached[tracker_id] = (curr_frame_detection, corners[i])
        # The header of the current frame, extended by the classes of the
        # restored rows: a row restored from an earlier frame must find its
        # class in the class tables of the output. A class has a front for all
        # of its rows or for none, so a restored row that says the opposite of
        # that table is left out of the output (`contradicting`). Its state
        # moves on as for every restored row.
        header = dict(detections.image_metadata or {})
        class_heading = dict(header.get("class_heading") or {})
        class_names = dict(header.get(CLASS_NAMES_KEY) or {})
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
            row = prev_frame_detection.bboxes_metadata[0]
            heading = bool(row["heading"])
            if class_heading.setdefault(str(row["class_name"]), heading) != heading:
                contradicting.append(tracker_id)
                continue
            class_names.setdefault(
                int(prev_frame_detection.class_id[0]), str(row["class_name"])
            )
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
            return {OUTPUT_KEY: empty_native_like(detections)}
        header["class_heading"] = class_heading
        header[CLASS_NAMES_KEY] = class_names
        # The merged rows take the header of the current prediction.
        merged_detections = _merge_native_detections(
            list(predicted_detections.values()),
            empty_template=replace(detections, image_metadata=header),
            device=detections.xyxy.device,
        )
        # Writes the corners, sets `xyxy` to their upright bounds and drops the
        # per-box host mirror of the old bounds.
        merged_detections = replace_native_corners(
            merged_detections, np.stack(list(predicted_corners.values()))
        )
        # A restored row can hold other optional values than the rows of this
        # frame. Every row keeps its own values, with one exception: a velocity,
        # a smoothed velocity and a nearest target distance are stated in every
        # row or in none (Workflow JSON with such a value in some rows only
        # cannot be read again), so a value that a row lacks is left out of all
        # rows, as in the NumPy block. `None` is a value only for the distance.
        # The rows edited here are the copies made by `replace_native_corners`;
        # the cached rows keep what they came in with.
        rows = merged_detections.bboxes_metadata
        for key in _EVERY_ROW_OR_NONE_KEYS:
            stated = [
                row.get(key) is not None
                or (key == NEAREST_TARGET_DISTANCE_KEY and key in row)
                for row in rows
            ]
            if any(stated) and not all(stated):
                for row in rows:
                    row.pop(key, None)
        return {OUTPUT_KEY: merged_detections}
