"""Check per-camera tracking on a fixed grid of video streams."""

import numpy as np
import pytest
import torch
from roboflow_workflows.core_steps.common.query_language.operations.core import (
    execute_operations,
)
from roboflow_workflows.core_steps.transformations.image_slicer.v2 import (
    ImageSlicerBlockV2,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

from tests.unit_tests.core_steps.trackers.conftest import make_detections, make_metadata

if ENABLE_TENSOR_DATA_REPRESENTATION:
    from roboflow_workflows.core_steps.trackers.bytetrack.v1_tensor import (
        ByteTrackBlockV1,
    )

    from inference_models.models.base.object_detection import Detections
else:
    from roboflow_workflows.core_steps.trackers.bytetrack.v1 import ByteTrackBlockV1


def _image(frame: int, *, tensor: bool, source: str = "source") -> WorkflowImageData:
    video = make_metadata(frame, fps=15)
    video.video_identifier = source
    pixels = (
        {"tensor_image": torch.zeros((3, 64, 128), dtype=torch.uint8)}
        if tensor
        else {"numpy_image": np.zeros((64, 128, 3), dtype=np.uint8)}
    )
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id=str(frame)),
        video_metadata=video,
        **pixels,
    )
    return image


def _tiles(image: WorkflowImageData, **options) -> list[WorkflowImageData]:
    result = ImageSlicerBlockV2().run(
        image=image,
        slice_width=64,
        slice_height=64,
        overlap_ratio_width=0.0,
        overlap_ratio_height=0.0,
        **options,
    )
    return [entry["slices"] for entry in result]


def _box(detection_id: str):
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        detections = Detections(
            xyxy=torch.tensor([[10, 10, 30, 30]]),
            class_id=torch.tensor([1]),
            confidence=torch.tensor([0.9]),
        )
        detections.bboxes_metadata = [{"detection_id": detection_id}]
    else:
        detections = make_detections(np.array([[10, 10, 30, 30]]))
        detections.data["detection_id"] = np.array([detection_id])
    return detections


@pytest.mark.parametrize("tensor", [True, False])
def test_video_tiles_keep_independent_tracker_state(tensor: bool) -> None:
    tracker = ByteTrackBlockV1()
    stream_ids = {}
    parents = set()
    for frame in range(3):
        for source in ("a", "b"):
            image = _image(frame, tensor=tensor, source=source)
            tiles = _tiles(image, preserve_video_metadata=True)
            assert len(tiles) == 2
            for index, tile in enumerate(tiles):
                metadata = tile.video_metadata
                if frame == 0:
                    stream_ids[source, index] = metadata.video_identifier
                assert metadata.video_identifier == stream_ids[source, index]
                assert metadata.frame_number == frame
                assert metadata.frame_timestamp == image.video_metadata.frame_timestamp
                assert metadata.fps == 15
                assert tile.is_tensor_materialised() == tensor
                assert tile.parent_metadata.parent_id not in parents
                parents.add(tile.parent_metadata.parent_id)

                # All tiles see the same box, each with its own per-frame detection ID.
                detection_id = f"{source}-{index}-{frame}"
                result = tracker.run(
                    image=tile,
                    detections=_box(detection_id),
                    minimum_consecutive_frames=1,
                )
                if frame == 2:
                    ids = execute_operations(
                        value=result["already_seen_instances"],
                        operations=[
                            {
                                "type": "DetectionsPropertyExtract",
                                "property_name": "detection_id",
                            }
                        ],
                    )
                    assert ids == [detection_id]
            assert image.video_metadata.video_identifier == source

    assert len(set(stream_ids.values())) == 4


def test_metadata_is_opt_in_and_requires_a_video_source() -> None:
    frame = _image(0, tensor=False)
    still = WorkflowImageData(
        parent_metadata=frame.parent_metadata, numpy_image=frame.numpy_image
    )

    assert not any(t.has_video_metadata() for t in _tiles(frame))
    assert not any(
        t.has_video_metadata() for t in _tiles(still, preserve_video_metadata=True)
    )
