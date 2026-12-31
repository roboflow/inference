"""Shared base classes for tracker workflow blocks.

Each concrete tracker block (ByteTrack, BoT-SORT, SORT, OC-SORT) inherits from
``TrackerBlockBase`` and implements ``_create_tracker`` and ``get_manifest``.
Sub-classes may override ``_tracker_update`` when the underlying tracker needs
extra per-frame context (e.g. a video frame for camera motion compensation).
"""

import logging
from abc import abstractmethod
from collections import deque
from typing import Any, Dict, List, Type

import numpy as np
import supervision as sv
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.oriented import (
    empty_native_like,
    is_native_obb,
)
from roboflow_workflows.execution_engine.entities.base import (
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    WorkflowBlock,
    WorkflowBlockManifest,
)

logger = get_logger(__name__)

OUTPUT_KEY: str = "tracked_detections"

#: Detection kinds accepted as tracker input and declared on tracker output.
#: Trackers only use bounding boxes for association and preserve all other
#: fields (masks, keypoints, custom data) via ``sv.Detections`` indexing.
TRACKER_PREDICTION_KINDS = [
    OBJECT_DETECTION_PREDICTION_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
]


class InstanceCache:
    """FIFO cache that tracks which object track IDs have been seen before.

    Used to categorize tracked detections as new (first appearance) or
    already seen (reappearance) across video frames.
    """

    def __init__(self, size: int):
        size = max(1, size)
        self._cache_inserts_track = deque(maxlen=size)
        self._cache = set()

    def record_instance(self, tracker_id: int) -> bool:
        """Record a tracker ID and return whether it was previously seen.

        Returns:
            True if the tracker_id was already in the cache (seen before),
            False if this is its first appearance.
        """
        in_cache = tracker_id in self._cache
        if not in_cache:
            self._cache_new_tracker_id(tracker_id=tracker_id)
        return in_cache

    def _cache_new_tracker_id(self, tracker_id: int) -> None:
        while len(self._cache) >= self._cache_inserts_track.maxlen:
            to_drop = self._cache_inserts_track.popleft()
            self._cache.remove(to_drop)
        self._cache_inserts_track.append(tracker_id)
        self._cache.add(tracker_id)


class TrackerBlockBase(WorkflowBlock):
    """Common run-loop shared by every tracker block.

    Sub-classes implement ``_create_tracker`` and ``get_manifest``.  Override
    ``_tracker_update`` only when the tracker API requires additional context
    beyond ``sv.Detections`` (e.g. BoT-SORT with camera motion compensation).
    """

    def __init__(self) -> None:
        self._trackers: Dict[str, Any] = {}
        self._per_video_cache: Dict[str, InstanceCache] = {}

    @classmethod
    @abstractmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]: ...

    @abstractmethod
    def _create_tracker(self, fps: int, **kwargs: Any) -> Any:
        """Instantiate the concrete tracker with algorithm-specific params."""
        ...

    def _tracker_update(
        self,
        tracker: Any,
        detections: sv.Detections,
        image: WorkflowImageData,
    ) -> sv.Detections:
        """Invoke the tracker for one frame.

        Must call ``tracker.update`` only with arguments that library trackers
        define for the per-frame step (typically detections, optionally a frame
        tensor).  Do **not** pass workflow/block kwargs used in ``_create_tracker``.
        """
        return tracker.update(detections)

    def _run_tracker(
        self,
        image: WorkflowImageData,
        detections: sv.Detections,
        instances_cache_size: int,
        **tracker_kwargs: Any,
    ) -> BlockResult:
        """Run one frame through the tracker.

        Note: tracker parameters (``tracker_kwargs``) are only used when the
        tracker is **first created** for a given ``video_identifier``.
        Changing parameter values on subsequent frames has no effect because
        the tracker instance is cached for the lifetime of the video stream.
        """
        metadata = image.video_metadata
        video_id = metadata.video_identifier

        if video_id not in self._trackers:
            fps = metadata.fps
            if not fps:
                fps = 30
                logger.warning(
                    f"fps not available in VideoMetadata for {self.__class__.__name__}, "
                    "defaulting to 30 fps for tracker initialisation"
                )
            self._trackers[video_id] = self._create_tracker(fps=fps, **tracker_kwargs)

        tracker = self._trackers[video_id]
        tracked_detections = self._tracker_update(tracker, detections, image)

        # Filter out immature / unmatched tracks (tracker_id == -1)
        if tracked_detections.tracker_id is not None and len(tracked_detections) > 0:
            valid_mask = tracked_detections.tracker_id != -1
            tracked_detections = tracked_detections[valid_mask]

        if video_id not in self._per_video_cache:
            self._per_video_cache[video_id] = InstanceCache(size=instances_cache_size)
        cache = self._per_video_cache[video_id]

        not_seen_mask, seen_mask = [], []
        for tracker_id in tracked_detections.tracker_id.tolist():
            already_seen = cache.record_instance(tracker_id=tracker_id)
            not_seen_mask.append(not already_seen)
            seen_mask.append(already_seen)

        return {
            OUTPUT_KEY: tracked_detections,
            "new_instances": tracked_detections[not_seen_mask],
            "already_seen_instances": tracked_detections[seen_mask],
        }


def tracker_describe_outputs() -> List[OutputDefinition]:
    """Output definitions shared by all tracker blocks.

    Trackers preserve all detection fields (masks, keypoints, custom data) —
    they only use bounding boxes for association then index back into the
    original ``sv.Detections``.  The output kinds therefore mirror the input
    kinds accepted by every tracker manifest.
    """
    return [
        OutputDefinition(name=OUTPUT_KEY, kind=TRACKER_PREDICTION_KINDS),
        OutputDefinition(name="new_instances", kind=TRACKER_PREDICTION_KINDS),
        OutputDefinition(
            name="already_seen_instances",
            kind=TRACKER_PREDICTION_KINDS,
        ),
    ]


#: Detection kinds of the tracker versions that also accept oriented detections
#: (the v2 blocks). The v1 blocks keep ``TRACKER_PREDICTION_KINDS``.
ORIENTED_TRACKER_PREDICTION_KINDS = TRACKER_PREDICTION_KINDS + [
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
]


class OrientedAwareTrackerBlockBase(TrackerBlockBase):
    """Run-loop of the tracker versions that accept oriented detections.

    An oriented box is associated by its upright bounds (``xyxy``), like every
    other detection. A tracked row is a row of the input, so its corners, its
    heading and the header pass through unchanged.

    One case differs from ``TrackerBlockBase``. The tracker library answers a
    frame without tracked boxes with ``sv.Detections.empty()``, which has no
    header, so the output would no longer be an oriented prediction. For an
    oriented input, every output that lost the header this way is an empty
    copy of the input that keeps its columns and its header. The tracker still
    sees the frame, so tracks age as before. Every other input gives exactly
    what ``TrackerBlockBase._run_tracker`` gives.
    """

    def _run_tracker(
        self,
        image: WorkflowImageData,
        detections: sv.Detections,
        instances_cache_size: int,
        **tracker_kwargs: Any,
    ) -> BlockResult:
        result = super()._run_tracker(
            image=image,
            detections=detections,
            instances_cache_size=instances_cache_size,
            **tracker_kwargs,
        )
        if not is_native_obb(detections):
            return result
        return {
            name: output if is_native_obb(output) else _empty_tracked_like(detections)
            for name, output in result.items()
        }


def _empty_tracked_like(detections: sv.Detections) -> sv.Detections:
    """Build an empty tracked output that keeps the header of ``detections``."""
    result = empty_native_like(detections)
    result.tracker_id = np.array([], dtype=int)
    return result


def oriented_tracker_describe_outputs() -> List[OutputDefinition]:
    """Output definitions of the tracker versions that accept oriented detections.

    The same three outputs as ``tracker_describe_outputs``; the kinds mirror
    ``ORIENTED_TRACKER_PREDICTION_KINDS``.
    """
    return [
        OutputDefinition(name=OUTPUT_KEY, kind=ORIENTED_TRACKER_PREDICTION_KINDS),
        OutputDefinition(name="new_instances", kind=ORIENTED_TRACKER_PREDICTION_KINDS),
        OutputDefinition(
            name="already_seen_instances",
            kind=ORIENTED_TRACKER_PREDICTION_KINDS,
        ),
    ]
