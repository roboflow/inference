"""Compatibility and per-track video metadata for Dynamic Crop."""

from datetime import datetime

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.transformations.dynamic_crop import (
    v1,
    v1_tensor,
    v2,
    v2_tensor,
    v3,
    v3_tensor,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)

from inference_models.models.base.object_detection import Detections


def _image(*, video=True, tensor=False):
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="frame-7"),
        numpy_image=np.full((64, 64, 3), 42, dtype=np.uint8),
        video_metadata=(
            VideoMetadata(
                video_identifier="camera",
                frame_number=7,
                frame_timestamp=datetime(2026, 1, 1),
                fps=24.0,
                comes_from_video_file=True,
                total_frames=100,
            )
            if video
            else None
        ),
    )
    if tensor:
        _ = image.tensor_image

    return image


def _crop(block, image, *, native, tracker_ids):
    count = len(tracker_ids) if tracker_ids is not None else 1
    boxes = [[4, 8, 24, 28]] * count
    ids = [f"det-{idx}" for idx in range(count)]
    if native:
        metadata = [{"detection_id": det_id} for det_id in ids]
        if tracker_ids is not None:
            for entry, track_id in zip(metadata, tracker_ids, strict=True):
                entry["tracker_id"] = track_id

        predictions = Detections(
            xyxy=torch.tensor(boxes, dtype=torch.float32),
            class_id=torch.zeros(count, dtype=torch.long),
            confidence=torch.ones(count),
            bboxes_metadata=metadata,
        )
    else:
        predictions = sv.Detections(
            xyxy=np.asarray(boxes, dtype=np.float64),
            data={"detection_id": np.asarray(ids)},
            tracker_id=np.asarray(tracker_ids) if tracker_ids is not None else None,
        )

    rows = block().run(
        images=[image],
        predictions=[predictions],
        mask_opacity=0.0,
        background_color=(0, 0, 0),
    )
    return rows[0]


@pytest.mark.parametrize(
    "block,native",
    [
        (v1.DynamicCropBlockV1, False),
        (v1_tensor.DynamicCropBlockV1, True),
        (v2.DynamicCropBlockV2, False),
        (v2_tensor.DynamicCropBlockV2, True),
    ],
)
def test_legacy_versions_keep_per_detection_metadata_even_with_tracks(block, native):
    image = _image(tensor=native)
    row = _crop(block, image, native=native, tracker_ids=[0, 12])

    assert len(row) == 2
    for idx, entry in enumerate(row):
        crop = entry["crops"]
        assert not crop.has_video_metadata()
        assert crop.video_metadata.video_identifier == f"det-{idx}"
        assert (crop.video_metadata.frame_number, crop.video_metadata.fps) == (0, 30)


@pytest.mark.parametrize(
    "block,native,tensor",
    [
        (v3.DynamicCropBlockV3, False, False),
        (v3_tensor.DynamicCropBlockV3, True, False),
        (v3_tensor.DynamicCropBlockV3, True, True),
    ],
)
def test_v3_preserves_video_clock_only_for_assigned_tracks(block, native, tensor):
    image = _image(tensor=tensor)
    row = _crop(block, image, native=native, tracker_ids=[0, 12, -1, -1, np.nan, None])

    assert len(row) == 6
    assert image.video_metadata.video_identifier == "camera"
    for idx, entry in enumerate(row):
        crop = entry["crops"]
        assert crop.is_tensor_materialised() == tensor
        assert crop.parent_metadata.parent_id == f"det-{idx}"
        assert entry["source_image"] is image
        assert entry["source_prediction"].xyxy.tolist() == [[4, 8, 24, 28]]
        assert entry["predictions"].xyxy.tolist() == [[0, 0, 20, 20]]

    for entry, track_id in zip(row[:2], (0, 12), strict=True):
        crop = entry["crops"]
        assert crop.has_video_metadata()
        assert crop.video_metadata == image.video_metadata.model_copy(
            update={"video_identifier": f"camera | crop: track:{track_id}"}
        )

    for idx, entry in enumerate(row[2:], start=2):
        crop = entry["crops"]
        assert not crop.has_video_metadata()
        assert crop.video_metadata.video_identifier == f"det-{idx}"


@pytest.mark.parametrize(
    "block,native",
    [(v3.DynamicCropBlockV3, False), (v3_tensor.DynamicCropBlockV3, True)],
)
@pytest.mark.parametrize("video,tracker_ids", [(False, [0]), (True, None)])
def test_v3_requires_both_video_and_tracker_metadata(block, native, video, tracker_ids):
    row = _crop(
        block,
        _image(video=video, tensor=native),
        native=native,
        tracker_ids=tracker_ids,
    )

    assert not row[0]["crops"].has_video_metadata()


def test_v3_preserves_ids_when_nan_promotes_the_tracker_array_to_float():
    row = _crop(v3.DynamicCropBlockV3, _image(), native=False, tracker_ids=[0, np.nan])

    assert row[0]["crops"].video_metadata.video_identifier == "camera | crop: track:0"
    assert not row[1]["crops"].has_video_metadata()
