"""Ordered corner strokes and front markers."""

import math

import pytest
import torch
from roboflow_workflows.v2.blocks.visualization.oriented import OrientedBoxVisualization
from roboflow_workflows.v2.data.frames import FrameRef
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.oriented import QuadrilateralDetections

from inference_models.models.base.object_detection import OrientedDetections


def image():
    return ImageData.from_tensor(
        torch.zeros((3, 32, 48), dtype=torch.uint8), image_id="source"
    )


def box(heading=None, angle=0):
    return OrientedDetections(
        obb=torch.tensor([[16.0, 16.0, 16.0, 8.0, angle]]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.6]),
        heading=None if heading is None else torch.tensor([heading]),
    )


@pytest.mark.parametrize(
    "heading,enabled,front",
    [(True, True, 21), (False, True, 11), (None, True, None), (True, False, None)],
)
def test_heading_marks_only_the_front_half(heading, enabled, front):
    source = image()
    result = OrientedBoxVisualization().run(
        image=source, predictions=box(heading), thickness=1, show_heading=enabled
    )["image"]
    assert result.root == source.root and result.device == source.device
    assert not source.tensor_image.any()
    pixels = result.tensor_image
    assert pixels[:, 12, 16].tolist() == [0, 255, 0]
    assert pixels[:, 20, 16].tolist() == [0, 255, 0]
    for x in (11, 21):
        assert bool(pixels[:, 16, x].any()) == (x == front)


def test_rotated_outline_and_heading_in_crop_are_placed_in_parent():
    source = image()
    crop = source.crop((8, 2, 40, 32))
    predictions = box(True, math.pi / 2)
    predictions.image_metadata = FrameRef.from_image(crop).prediction_metadata()
    pixels = (
        OrientedBoxVisualization()
        .run(image=source, predictions=predictions, thickness=1)["image"]
        .tensor_image
    )
    assert pixels[1, 10, 24] == 255 and pixels[1, 26, 24] == 255
    assert pixels[1, 23, 24] == 255 and pixels[1, 13, 24] == 0


def test_quad_clips_at_edges_without_drawing_enclosing_rectangle():
    quad = QuadrilateralDetections(
        xyxyxyxy=torch.tensor([[[8.0, 0.0], [16.0, 8.0], [8.0, 16.0], [-8.0, 8.0]]]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.6]),
    )
    pixels = (
        OrientedBoxVisualization()
        .run(image=image(), predictions=quad, thickness=1, color="#ff0000")["image"]
        .tensor_image
    )
    assert pixels[:, 4, 12].tolist() == [255, 0, 0]
    assert pixels[0, 4, 0] == 255
    assert not pixels[:, 0, 16].any()
    assert not pixels[:, :, 17:].any()


def test_empty_detections_keep_pixels_and_copy_storage():
    source = image()
    empty = OrientedDetections(
        obb=torch.empty(0, 5),
        class_id=torch.empty(0, dtype=torch.long),
        confidence=torch.empty(0),
    )
    result = OrientedBoxVisualization().run(image=source, predictions=empty)["image"]
    assert torch.equal(result.tensor_image, source.tensor_image)
    assert result.tensor_image.data_ptr() != source.tensor_image.data_ptr()
