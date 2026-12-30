"""OC-SORT from the ``trackers`` package, with one tracker per video source.

This is the V1 ``roboflow_core/trackers_ocsort@v1`` capability. The V1
``detections`` input is ``predictions`` here. Sources without a usable
nominal frame rate default to 30 fps.

Shared source, cache, capacity and frame-rate policies live in ``base``::

    run(knobs)
      ├─ host_boxes(predictions)           boxes to host, once
      ├─ SourceTrackers.state_for(image)   first frame: tracker from knobs + rate
      ├─ tracker.update(boxes)             library call (CPU)
      ├─ kept_rows + InstanceCache.split   state advances here
      └─ tracking_result(wanted outputs)   no state change

The library tracker runs on the host CPU over a box-only ``sv.Detections``.
Masks, keypoints and row metadata stay on the input's device and are selected,
not copied to the host. ``trackers`` is imported when the block is created, so
the catalogue imports without it.

Tracker ids come from a counter that the ``trackers`` package shares between
all OC-SORT trackers in the process, as in V1. Ids are therefore unique across
sources and blocks, but a source's first id is not necessarily 0. The block
never calls the library's ``reset``, which would rewind that shared counter
for every source.
"""

from typing import Any, Dict, Optional
from pydantic import Field, StrictFloat, StrictInt
from roboflow_workflows.v2.blocks._native_state import SOURCE_STATE
from roboflow_workflows.v2.blocks import workload as work
from roboflow_workflows.v2.blocks.tracking.base import (
    DEFAULT_INSTANCES_CACHE_SIZE,
    DEFAULT_MAX_SOURCES,
    TRACKED_KINDS,
    TRACKER_OUTPUTS,
    SourceTrackers,
    TrackedPrediction,
    host_boxes,
    kept_rows,
    tracking_result,
)
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND
from roboflow_workflows.v2.data.kinds import FLOAT_KIND, INTEGER_KIND
from roboflow_workflows.v2.engine import NoExecutionContextError, get_execution_context
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Ref


DEFAULT_LOST_TRACK_BUFFER = 30

DEFAULT_MINIMUM_CONSECUTIVE_FRAMES = 3

DEFAULT_MINIMUM_IOU_THRESHOLD = 0.3

DEFAULT_HIGH_CONF_DET_THRESHOLD = 0.6

DEFAULT_DIRECTION_CONSISTENCY_WEIGHT = 0.2

DEFAULT_DELTA_T = 3

_FIRST_FRAME_NOTE = (
    "Read once per source, at its first frame; a later value, selected or "
    "edited, does not retune it until a processing reset."
)

__all__ = [
    "DEFAULT_DELTA_T",
    "DEFAULT_DIRECTION_CONSISTENCY_WEIGHT",
    "DEFAULT_HIGH_CONF_DET_THRESHOLD",
    "DEFAULT_LOST_TRACK_BUFFER",
    "DEFAULT_MINIMUM_CONSECUTIVE_FRAMES",
    "DEFAULT_MINIMUM_IOU_THRESHOLD",
    "OCSORTTrackerBlock",
]


class OCSORTTrackerBlock(Block):
    """Track detections with one ``trackers.OCSORTTracker`` per video source.

    OC-SORT adds a motion-direction term to IoU association and re-anchors a
    track on its last observation after an occlusion, which suits non-linear
    motion. It has no activation threshold: detections below
    ``high_conf_det_threshold`` are ignored, and the rest may start tracks.
    While the tracker has seen at most ``minimum_consecutive_frames`` frames,
    a track matched in the current frame is reported early (warm-up rule).
    """

    state_requirements = SOURCE_STATE
    type = "roboflow_core/trackers_ocsort@v1"
    workload = work.TEMPORAL_TRACKING
    outputs = TRACKER_OUTPUTS

    class Params(BlockParams):
        image: Ref(IMAGE_KIND) = Field(
            description=(
                "Frame whose video_metadata names the source and, unless "
                "frame_rate is set, gives its nominal fps."
            )
        )
        predictions: Ref(*TRACKED_KINDS) = Field(
            description=(
                "Detections, instance segmentations (dense, RLE or a "
                "segmentation view) or keypoints with boxes of this frame "
                "(V1 input 'detections')."
            )
        )
        instances_cache_size: StrictInt = Field(
            default=DEFAULT_INSTANCES_CACHE_SIZE,
            ge=1,
            description=(
                "Tracker ids each source remembers to tell new_instances from "
                "already_seen_instances; the oldest is dropped first, and a "
                f"dropped id counts as new again. {_FIRST_FRAME_NOTE}"
            ),
            examples=[DEFAULT_INSTANCES_CACHE_SIZE],
        )
        max_sources: StrictInt = Field(
            default=DEFAULT_MAX_SOURCES,
            ge=1,
            description=(
                "Most sources tracked at once. A frame of one more source "
                "fails with TrackerCapacityError; no tracker is evicted."
            ),
            examples=[DEFAULT_MAX_SOURCES],
        )
        frame_rate: Optional[StrictFloat] = Field(
            default=None,
            gt=0,
            allow_inf_nan=False,
            description=(
                "Nominal source fps that scales lost_track_buffer, for every "
                "source. Null uses video_metadata.fps, falling back to 30 fps "
                "when the source reports no usable rate. Dropped frames do "
                "not age tracks."
            ),
            examples=[None, 30.0],
        )
        minimum_iou_threshold: StrictFloat | Ref(FLOAT_KIND) = Field(
            default=DEFAULT_MINIMUM_IOU_THRESHOLD,
            ge=0,
            le=1,
            description=(
                "Minimum IoU that associates a detection with an existing "
                f"track. {_FIRST_FRAME_NOTE}"
            ),
            examples=[DEFAULT_MINIMUM_IOU_THRESHOLD, "$inputs.minimum_iou_threshold"],
        )
        minimum_consecutive_frames: StrictInt | Ref(INTEGER_KIND) = Field(
            default=DEFAULT_MINIMUM_CONSECUTIVE_FRAMES,
            ge=1,
            description=(
                "Consecutive matches a track needs after its first detection, "
                "which does not count, before it is reported. A missed frame "
                "restarts the count, even for a reported track: it is hidden "
                f"until it has them again. {_FIRST_FRAME_NOTE}"
            ),
            examples=[
                DEFAULT_MINIMUM_CONSECUTIVE_FRAMES,
                "$inputs.minimum_consecutive_frames",
            ],
        )
        lost_track_buffer: StrictInt | Ref(INTEGER_KIND) = Field(
            default=DEFAULT_LOST_TRACK_BUFFER,
            ge=1,
            description=(
                "Frames at 30 fps a track survives unmatched; scaled by the "
                "frame rate. Only processed frames advance the tracker. "
                f"{_FIRST_FRAME_NOTE}"
            ),
            examples=[DEFAULT_LOST_TRACK_BUFFER, "$inputs.lost_track_buffer"],
        )
        high_conf_det_threshold: StrictFloat | Ref(FLOAT_KIND) = Field(
            default=DEFAULT_HIGH_CONF_DET_THRESHOLD,
            ge=0,
            le=1,
            description=(
                "Minimum confidence of a detection OC-SORT uses at all; lower "
                f"detections are ignored and never reported. {_FIRST_FRAME_NOTE}"
            ),
            examples=[
                DEFAULT_HIGH_CONF_DET_THRESHOLD,
                "$inputs.high_conf_det_threshold",
            ],
        )
        direction_consistency_weight: StrictFloat | Ref(FLOAT_KIND) = Field(
            default=DEFAULT_DIRECTION_CONSISTENCY_WEIGHT,
            ge=0,
            le=1,
            description=(
                "Weight of agreement between a track's motion direction and "
                f"the direction to a candidate detection. {_FIRST_FRAME_NOTE}"
            ),
            examples=[
                DEFAULT_DIRECTION_CONSISTENCY_WEIGHT,
                "$inputs.direction_consistency_weight",
            ],
        )
        delta_t: StrictInt | Ref(INTEGER_KIND) = Field(
            default=DEFAULT_DELTA_T,
            ge=1,
            description=(
                "Past frames used to estimate a track's direction. "
                f"{_FIRST_FRAME_NOTE}"
            ),
            examples=[DEFAULT_DELTA_T, "$inputs.delta_t"],
        )

    def __init__(self):
        # Imported here, not at module level, so the catalogue imports
        # without the optional ``trackers`` package.
        try:
            import trackers
        except ImportError as error:
            raise ImportError(
                f"{self.type} needs the 'trackers' package, a roboflow-workflows "
                "dependency: pip install 'trackers~=2.4.0'"
            ) from error

        self._tracker_class = trackers.OCSORTTracker
        self._trackers = SourceTrackers(block_type=self.type)

    def reset_state(self) -> None:
        """Forget every source's tracker and reported-id cache."""
        self._trackers.clear()

    def run(
        self,
        *,
        image: ImageData,
        predictions: TrackedPrediction,
        minimum_iou_threshold: float,
        minimum_consecutive_frames: int,
        lost_track_buffer: int,
        high_conf_det_threshold: float,
        direction_consistency_weight: float,
        delta_t: int,
        max_sources: int,
        frame_rate: Optional[float] = None,
        instances_cache_size: int = DEFAULT_INSTANCES_CACHE_SIZE,
    ) -> Dict[str, Any]:
        """Update this source's tracker and instance cache with one frame.

        Both updates happen before outputs are selected, so state advances
        even when no output is demanded. Every output has the input's family
        and image metadata: rows the tracker kept, in tracker order, each with
        its ``tracker_id`` in ``bboxes_metadata``. Rows the library reports
        with id ``-1`` (not yet confirmed) are dropped.

        Args:
            image: Frame naming the source in ``video_metadata``.
            predictions: Detections of this frame; not modified.
            minimum_iou_threshold: Association IoU.
            minimum_consecutive_frames: Consecutive matches after the first
                detection before a track is reported; a miss restarts the
                count.
            lost_track_buffer: Unmatched frames at 30 fps before deletion.
            high_conf_det_threshold: Confidence below which detections are
                ignored.
            direction_consistency_weight: Weight of the direction term.
            delta_t: Frames used for a track's direction.
            max_sources: Most sources this block keeps a tracker for.
            frame_rate: Nominal fps for a new source's tracker; None uses
                ``video_metadata.fps``.
            instances_cache_size: Tracker ids a new source's cache keeps.

        Returns:
            Demanded outputs among ``tracked_detections``, ``new_instances``
            and ``already_seen_instances``. Direct calls return all three.

        Notes:
            The six OC-SORT values, ``frame_rate`` and ``instances_cache_size``
            are read only when a source's state is created.

        Raises:
            ValueError: When the image has no video identifier, when a
                keypoint prediction has no boxes, when ``frame_rate`` is not a
                finite positive number and is not None.
            TrackerCapacityError: When this is the first frame of a source and
                ``max_sources`` sources already have trackers.
        """
        # Copied first: a malformed prediction leaves no source state behind.
        boxes = host_boxes(predictions)

        def create_tracker(rate: float) -> Any:
            tracker = self._tracker_class(
                minimum_iou_threshold=minimum_iou_threshold,
                minimum_consecutive_frames=minimum_consecutive_frames,
                lost_track_buffer=lost_track_buffer,
                high_conf_det_threshold=high_conf_det_threshold,
                direction_consistency_weight=direction_consistency_weight,
                delta_t=delta_t,
                frame_rate=rate,
            )

            return tracker

        state = self._trackers.state_for(
            image,
            max_sources=max_sources,
            frame_rate=frame_rate,
            instances_cache_size=instances_cache_size,
            create_tracker=create_tracker,
        )

        tracked = state.tracker.update(boxes)
        rows, tracker_ids = kept_rows(tracked)
        new_positions, seen_positions = state.instances.split(tracker_ids.tolist())

        result = tracking_result(
            predictions,
            rows=rows,
            tracker_ids=tracker_ids,
            new_positions=new_positions,
            seen_positions=seen_positions,
            wanted_outputs=self._wanted_outputs(),
        )

        return result

    def _wanted_outputs(self) -> set[str]:
        # wants() requires a running call. Detect a plain run() through the
        # public context API; errors in an engine call must still propagate.
        try:
            get_execution_context()
        except NoExecutionContextError:
            return set(self.outputs)

        wanted = {name for name in self.outputs if self.wants(name)}

        return wanted
