import itertools
from typing import Dict, List, Literal, Tuple, Type, Union

import numpy as np
import supervision as sv
from pydantic import ConfigDict
from roboflow_workflows.core_steps.analytics._zone_geometry import (
    LeanPolygonZone,
    empty_detections_like,
)
from roboflow_workflows.core_steps.analytics.time_in_zone.v3_tensor import (
    OUTPUT_KEY,
    ZONE_CACHE_SIZE,
    TimeInZoneBlockV3,
)
from roboflow_workflows.core_steps.analytics.time_in_zone.v3_tensor import (
    TimeInZoneManifest as V3Manifest,
)
from roboflow_workflows.core_steps.analytics.time_in_zone.v3_tensor import (
    ensure_zone_is_list_of_polygons,
)
from roboflow_workflows.core_steps.common.tensor_native import take_prediction_by_mask
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.execution_engine.constants import (
    TIME_IN_ZONE_KEY_IN_SV_DETECTIONS,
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

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections


class TimeInZoneManifest(V3Manifest):
    model_config = ConfigDict(
        json_schema_extra={
            **V3Manifest.model_config["json_schema_extra"],
            "version": "v4",
            "long_description": V3Manifest.model_config["json_schema_extra"][
                "long_description"
            ]
            + "\n\nRetaining detections outside a zone does not reset their entry times. Use reset_out_of_zone_detections when a new entry should start a new timer.",
        }
    )
    type: Literal["roboflow_core/time_in_zone@v4"]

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


class TimeInZoneBlockV4(TimeInZoneBlockV3):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return TimeInZoneManifest

    def run(
        self,
        image: WorkflowImageData,
        detections: Union[Detections, InstanceDetections],
        zone: List[List[Tuple[int, int]]],
        triggering_anchor: str,
        remove_out_of_zone_detections: bool,
        reset_out_of_zone_detections: bool,
    ) -> BlockResult:
        n = int(detections.xyxy.shape[0])
        bboxes_metadata = detections.bboxes_metadata or [{} for _ in range(n)]
        tracker_ids = [
            box_metadata.get("tracker_id") for box_metadata in bboxes_metadata
        ]
        if n > 0 and any(tracker_id is None for tracker_id in tracker_ids):
            raise ValueError(
                f"tracker_id not initialized, {self.__class__.__name__} requires detections to be tracked"
            )
        metadata = image.video_metadata
        zones = ensure_zone_is_list_of_polygons(zone)
        zone_key = f"{metadata.video_identifier}_{str(zones)}"
        if zone_key not in self._batch_of_polygon_zones:
            if len(zones) > 0 and (not isinstance(zones[0], list) or len(zones[0]) < 3):
                raise ValueError(
                    f"{self.__class__.__name__} requires zone to be a list containing more than 2 points"
                )
            if any(
                (not isinstance(e, list) and not isinstance(e, tuple)) or len(e) != 2
                for e in itertools.chain.from_iterable(zones)
            ):
                raise ValueError(
                    f"{self.__class__.__name__} requires each point of zone to be a list containing exactly 2 coordinates"
                )
            if any(
                not isinstance(e[0], (int, float)) or not isinstance(e[1], (int, float))
                for e in itertools.chain.from_iterable(zones)
            ):
                raise ValueError(
                    f"{self.__class__.__name__} requires each coordinate of zone to be a number"
                )
            self._batch_of_polygon_zones[zone_key] = [
                LeanPolygonZone(
                    polygon=np.array(zone),
                    triggering_anchors=(sv.Position(triggering_anchor),),
                )
                for zone in zones
            ]
            # keeps the cache size at ZONE_CACHE_SIZE
            if len(self._batch_of_polygon_zones) > ZONE_CACHE_SIZE:
                self._batch_of_polygon_zones.popitem(last=False)
        polygon_zones = self._batch_of_polygon_zones[zone_key]
        tracked_ids_in_zone = self._batch_of_tracked_ids_in_zone.setdefault(
            metadata.video_identifier, {}
        )
        if metadata.comes_from_video_file and metadata.fps != 0:
            ts_end = metadata.frame_number / metadata.fps
        else:
            ts_end = metadata.frame_timestamp.timestamp()

        # Transfer box geometry once and reuse it across every cached zone.
        xyxy_host = detections.xyxy.detach().to("cpu").numpy().astype(float)

        # get trigger for all zones. It is a matrix of shape (len(zones), len(detections))
        polygon_triggers = [
            polygon_zone.trigger(xyxy_host) for polygon_zone in polygon_zones
        ]
        is_in_any_zone = (
            np.any(polygon_triggers, axis=0)
            if len(polygon_triggers) > 0
            else np.array([False] * n)
        )

        surviving_mask = np.zeros(n, dtype=bool)
        surviving_times: Dict[int, float] = {}
        for i, is_in_zone, tracker_id in zip(
            range(n),
            is_in_any_zone,
            tracker_ids,
        ):
            if (
                not is_in_zone
                and tracker_id in tracked_ids_in_zone
                and reset_out_of_zone_detections
            ):
                del tracked_ids_in_zone[tracker_id]
            if not is_in_zone and remove_out_of_zone_detections:
                continue

            time_in_zone = 0.0
            if is_in_zone:
                ts_start = tracked_ids_in_zone.setdefault(tracker_id, ts_end)
                time_in_zone = ts_end - ts_start
            surviving_mask[i] = True
            surviving_times[i] = time_in_zone
        result_detections = (
            empty_detections_like(detections)
            if n and not surviving_mask.any()
            else take_prediction_by_mask(detections, surviving_mask)
        )
        result_bboxes_metadata = result_detections.bboxes_metadata or [
            {} for _ in range(int(result_detections.xyxy.shape[0]))
        ]
        for position, source_index in enumerate(np.nonzero(surviving_mask)[0].tolist()):
            result_bboxes_metadata[position][TIME_IN_ZONE_KEY_IN_SV_DETECTIONS] = (
                surviving_times[source_index]
            )
        result_detections.bboxes_metadata = result_bboxes_metadata
        return {OUTPUT_KEY: result_detections}
