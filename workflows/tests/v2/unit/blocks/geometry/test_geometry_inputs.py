"""Specialized geometry contracts keep legacy lists available."""

import pytest
import torch
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.blocks.analytics.time_in_zone.v3 import TimeInZoneBlock
from roboflow_workflows.v2.blocks.models.sam3_interactive.v1 import (
    SegmentAnything3InteractiveBlock,
)
from roboflow_workflows.v2.blocks.models.sam3_video.v1 import SegmentAnything3VideoBlock
from roboflow_workflows.v2.blocks.models.segment_anything_2_video.v1 import (
    SegmentAnything2VideoBlock,
)
from roboflow_workflows.v2.blocks.visualization.annotations.polygon_zone_visualization.v1 import (
    PolygonZoneVisualizationBlock,
)
from roboflow_workflows.v2.data.geometry_kinds import LABELED_POINTS_KIND, ZONE_KIND
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.engine.compilation import compile_workflow


@pytest.mark.parametrize(
    "block",
    [
        SegmentAnything3InteractiveBlock,
        SegmentAnything2VideoBlock,
        SegmentAnything3VideoBlock,
    ],
)
def test_sam_accepts_immutable_points(block):
    points = LABELED_POINTS_KIND.to_payload([{"x": 4, "y": 6}, [3, 5, 0]])
    settings = (
        {} if block is SegmentAnything3InteractiveBlock else {"max_session_frames": 100}
    )
    if block is SegmentAnything3VideoBlock:
        settings["tracking_mode"] = "visual"
    params = block.Params(image="$inputs.image", points=points, **settings)
    assert params.points == points


def test_time_in_zone_accepts_typed_polygon_and_multi_polygon_lists():
    zone = ZONE_KIND.to_payload([[1, 1], [8, 1], [8, 8]])
    settings = {"image": "$inputs.image", "predictions": "$inputs.boxes"}
    assert TimeInZoneBlock.Params(zone=zone, **settings).zone == zone
    assert TimeInZoneBlock.Params(zone=[zone, zone], **settings).zone == [zone, zone]


def test_visualization_accepts_zone_workflow_parameter():
    plan = compile_workflow(
        {
            "version": "2.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                {"type": "WorkflowParameter", "name": "zone", "kind": ["zone"]},
            ],
            "steps": [
                {
                    "type": PolygonZoneVisualizationBlock.type,
                    "name": "draw",
                    "image": "$inputs.image",
                    "zone": "$inputs.zone",
                }
            ],
            "outputs": [
                {"type": "JsonField", "name": "output", "selector": "$steps.draw.image"}
            ],
        },
        catalogue=create_catalogue(),
    )
    image = ImageData.from_tensor(
        torch.zeros((3, 16, 16), dtype=torch.uint8), image_id="source"
    )
    result = plan.create_session().run(
        {"image": [image], "zone": [[1, 1], [8, 1], [8, 8]]}
    )
    assert result.rows()[0]["output"].tensor_image.any()
