"""Oriented geometry survives row selection, transforms and workflow boundaries."""

from dataclasses import replace
from math import pi

import numpy as np
import pytest
import torch
from roboflow_workflows.v2.blocks.combine.detections_combine.v1 import (
    combine_predictions,
)
from roboflow_workflows.v2.blocks.geometry.overlap import (
    non_max_merge,
    non_max_suppression,
)
from roboflow_workflows.v2.blocks.geometry.perspective_correction.v1 import (
    TopDownPlane,
    correct_prediction,
)
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.frames import FrameRef
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.oriented import (
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND as KIND,
)
from roboflow_workflows.v2.data.oriented import QuadrilateralDetections, axis_aligned
from roboflow_workflows.v2.data.prediction_ops import select_predictions
from roboflow_workflows.v2.data.row_identity import row_record, with_row_identity
from roboflow_workflows.v2.engine.recording import CodecRegistry
from roboflow_workflows.v2.recording_codecs import NATIVE_RECORDING_CODECS

from inference_models.models.base.object_detection import OrientedDetections
from tests.v2.support.recording.codecs import MemoryBlobs


@pytest.fixture
def boxes():
    return with_row_identity(
        OrientedDetections(
            image_metadata=FrameRef.from_image(
                ImageData.from_tensor(torch.zeros((3, 100, 100), dtype=torch.uint8))
            ).prediction_metadata(),
            obb=torch.tensor(
                [[50, 50, 80, 4, a] for a in (pi / 4, -pi / 4, pi / 4, pi / 4)]
            ),
            class_id=torch.tensor([1, 1, 1, 2]),
            confidence=torch.tensor([0.9, 0.8, 0.5, 0.4]),
            heading=torch.tensor([True, False, False, True]),
            bboxes_metadata=[{"index": i} for i in range(4)],
        )
    )


def test_crossing_boxes_are_distinct(boxes):
    torch.testing.assert_close(axis_aligned(boxes).xyxy, boxes.xyxy)
    torch.testing.assert_close(boxes.xyxy[0], boxes.xyxy[1])
    kept = non_max_suppression(boxes, threshold=0.5, use_masks=False)
    assert row_record(kept).host_ids() == [0, 1, 3]
    assert kept.heading.tolist() == [True, False, True]
    merged = non_max_merge(boxes, threshold=0.5, use_masks=False)
    torch.testing.assert_close(merged.obb, kept.obb)
    torch.testing.assert_close(merged.confidence, torch.tensor([0.7, 0.8, 0.4]))
    empty = select_predictions(boxes, indices=[])
    for operation in (non_max_suppression, non_max_merge):
        assert len(operation(empty, threshold=0.5, use_masks=False)) == 0


def test_transformed_corners_survive_combine_and_recording(boxes):
    frame = FrameRef.from_image(
        ImageData.from_tensor(torch.zeros((3, 100, 100), dtype=torch.uint8))
    )
    matrix = np.array([[1.0, 0.2, 0], [0, 1.0, 0], [0, 0, 1.0]])
    plane = TopDownPlane(matrix=matrix, width=100, height=100)
    projected = correct_prediction(boxes, plane=plane, frame=frame)
    assert isinstance(projected, QuadrilateralDetections)
    expected = boxes.xyxyxyxy.clone()
    expected[:, :, 0] += expected[:, :, 1] * 0.2
    torch.testing.assert_close(projected.xyxyxyxy, expected)
    registry = CodecRegistry(NATIVE_RECORDING_CODECS)
    for value in (boxes, projected):
        subset = select_predictions(value, indices=[3, 1])
        blobs = MemoryBlobs()
        node = registry.encoder(blobs, location="g.f").encode(subset)
        replay = registry.decoder(blobs, location="g.f").decode(node)
        for restored in (replay, KIND.to_payload(KIND.to_serialized(subset))):
            assert row_record(restored).host_ids() == [3, 1]
            assert restored.heading.tolist() == [True, False]
            assert [r["index"] for r in restored.bboxes_metadata] == [3, 1]
            torch.testing.assert_close(restored.xyxyxyxy, subset.xyxyxyxy)
    combined = combine_predictions(
        boxes, replace(projected, image_metadata=boxes.image_metadata)
    )
    assert isinstance(combined, QuadrilateralDetections)
    torch.testing.assert_close(combined.xyxyxyxy, torch.cat([boxes.xyxyxyxy, expected]))


def test_invalid_heading_and_geometry(boxes):
    with pytest.raises(ContractError):
        KIND.to_serialized(replace(boxes, heading=boxes.heading.float()))
    with pytest.raises(ContractError):
        KIND.to_serialized(replace(boxes, obb=boxes.obb[:, :4]))
    with pytest.raises(ValueError, match="heading"):
        combine_predictions(boxes, replace(boxes, heading=None))
