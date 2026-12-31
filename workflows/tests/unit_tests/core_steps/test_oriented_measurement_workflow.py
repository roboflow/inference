"""One workflow through the Execution Engine: an oriented object detection model
with a fixed answer, Detections Filter, then the four measurement blocks that
accept oriented detections, with serialized outputs.

The workflow runs in the data representation the process is configured for.
"""

from typing import Any, Tuple

import numpy as np
import pytest
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.unit_tests.core_steps._oriented_measurement_inputs import (
    HEIGHT,
    TILTED,
    WIDTH,
    filter_step,
    oriented_payload,
)

# forklift: 120 x 40 px at 30 degrees, upright bounds x 138..262, y 103..197
# pallet:    60 x 30 px at -20 degrees, upright bounds x 57..123, y 36..84
# card:      50 x 20 px at 40 degrees; it stands for 5 x 2 cm, so 10 px per cm
PALLET = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, "pallet")
CARD = (300.0, 250.0, 50.0, 20.0, 40.0, 0.7, "card")

WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "all_classes"},
        {"type": "WorkflowParameter", "name": "reference_classes"},
    ],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "detect",
            "images": "$inputs.image",
            "model_id": "warehouse/1",
        },
        filter_step("objects", "$steps.detect.predictions", "$inputs.all_classes"),
        filter_step(
            "reference", "$steps.detect.predictions", "$inputs.reference_classes"
        ),
        {
            "type": "roboflow_core/size_measurement@v2",
            "name": "size",
            "reference_predictions": "$steps.reference.predictions",
            "object_predictions": "$steps.objects.predictions",
            "reference_dimensions": [5.0, 2.0],
        },
        {
            "type": "roboflow_core/mask_area_measurement@v2",
            "name": "area",
            "predictions": "$steps.objects.predictions",
            "pixels_per_unit": 10.0,
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "area_converted",
            "data": "$steps.area.predictions",
            "operations": [
                {
                    "type": "DetectionsPropertyExtract",
                    "property_name": "area_converted",
                }
            ],
        },
        {
            "type": "roboflow_core/distance_measurement@v2",
            "name": "distance",
            "predictions": "$steps.objects.predictions",
            "object_1_class_name": "forklift",
            "object_2_class_name": "pallet",
            "reference_axis": "horizontal",
            "calibration_method": "reference object",
            "reference_object_class_name": "card",
            "reference_width": 5.0,
            "reference_height": 2.0,
        },
        {
            "type": "roboflow_core/overlap_analysis@v2",
            "name": "overlap",
            "reference_predictions": "$steps.objects.predictions",
            "candidate_predictions": "$steps.reference.predictions",
            "min_overlap": 0.0,
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "dimensions",
            "selector": "$steps.size.dimensions",
        },
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.area.predictions",
        },
        {
            "type": "JsonField",
            "name": "area_converted",
            "selector": "$steps.area_converted.output",
        },
        {
            "type": "JsonField",
            "name": "distance_cm",
            "selector": "$steps.distance.distance_cm",
        },
        {
            "type": "JsonField",
            "name": "distance_pixel",
            "selector": "$steps.distance.distance_pixel",
        },
        {
            "type": "JsonField",
            "name": "overlaps",
            "selector": "$steps.overlap.overlaps",
        },
    ],
}


class FixedOrientedModel:
    """Stands in for the model manager: every image gets the same answer."""

    def __init__(
        self, *rows: Tuple[float, float, float, float, float, float, str]
    ) -> None:
        self._rows = rows

    def add_model(self, **_: Any) -> None:
        pass

    def run_oriented_object_detection(self, **_: Any) -> list:
        return [oriented_payload(*self._rows)]


def _run(
    *rows: Tuple[float, float, float, float, float, float, str],
    workflow: dict = WORKFLOW,
) -> dict:
    engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={
            "workflows_core.model_manager": FixedOrientedModel(*rows),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    try:
        results = engine.run(
            runtime_parameters={
                "image": np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
                "all_classes": ["forklift", "pallet", "card"],
                "reference_classes": ["card"],
            },
            serialize_results=True,
        )
    finally:
        engine.close()
    assert len(results) == 1
    return results[0]


def test_measurement_blocks_measure_the_rotated_boxes_of_a_model_prediction() -> None:
    result = _run(TILTED, PALLET, CARD)

    # Size: 0.1 cm per pixel along both sides of the card. The side closer to
    # horizontal is the width: 120, 60 and 50 px.
    assert len(result["dimensions"]) == 3
    for measured, (width, height) in zip(
        result["dimensions"], [(12.0, 4.0), (6.0, 3.0), (5.0, 2.0)]
    ):
        assert measured == pytest.approx(
            {"width": width, "height": height, "longer": width, "shorter": height},
            abs=1e-4,
        )
    # Area: 120 * 40, 60 * 30 and 50 * 20 px2, divided by 10^2.
    assert result["area_converted"] == pytest.approx([48.0, 18.0, 10.0], abs=1e-8)
    # The area block passes the oriented boxes on unchanged and adds both
    # areas to every JSON row.
    serialized = result["predictions"]
    assert serialized["task_type"] == "oriented-object-detection"
    assert serialized["image"] == {"height": HEIGHT, "width": WIDTH}
    expected_rows = oriented_payload(TILTED, PALLET, CARD)["predictions"]
    assert len(serialized["predictions"]) == 3
    for row, expected in zip(serialized["predictions"], expected_rows):
        assert row["obb"] == pytest.approx(expected["obb"], abs=1e-9)
        assert row["class"] == expected["class"]
        assert row["heading"] is expected["heading"]
        assert row["detection_id"] == expected["detection_id"]
    assert [row["area_px"] for row in serialized["predictions"]] == pytest.approx(
        [4800.0, 1800.0, 1000.0], abs=1e-6
    )
    assert [
        row["area_converted"] for row in serialized["predictions"]
    ] == pytest.approx([48.0, 18.0, 10.0], abs=1e-8)
    # Distance: 138 - 123 = 15 px between the bounds, at 10 px per cm.
    assert result["distance_pixel"] == 15
    assert result["distance_cm"] == pytest.approx(1.5, abs=1e-9)
    # Overlap: the card overlaps only itself. Its bounds (x 274..326) do not
    # reach the forklift (x up to 262).
    assert len(result["overlaps"]) == 1
    assert result["overlaps"][0]["reference_detection_id"] == "card-2"
    assert result["overlaps"][0]["candidate_detection_id"] == "card-2"
    assert result["overlaps"][0]["overlap_ratio"] == pytest.approx(1.0, abs=1e-9)


def test_measurement_blocks_with_a_prediction_without_the_reference_object() -> None:
    # No card: the reference filter gives an empty oriented prediction. The
    # distance step would fail without its reference object, so here it
    # calibrates with a pixel ratio.
    workflow = {
        **WORKFLOW,
        "steps": [
            (
                {**step, "calibration_method": "pixel to centimeter", "pixel_ratio": 10}
                if step["name"] == "distance"
                else step
            )
            for step in WORKFLOW["steps"]
        ],
    }

    result = _run(TILTED, PALLET, workflow=workflow)

    assert result["dimensions"] is None
    assert result["area_converted"] == pytest.approx([48.0, 18.0], abs=1e-8)
    assert len(result["predictions"]["predictions"]) == 2
    assert result["distance_pixel"] == 15
    assert result["distance_cm"] == pytest.approx(1.5, abs=1e-9)
    assert result["overlaps"] == []
