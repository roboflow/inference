"""The real oriented model feeding the query-language operations that follow the box.

One workflow runs the model once and passes its oriented detections through
Detections Filter v1 (sort by size, filter by size, shift, offset, rename) and
Property Definition v1 (size). Every expected value is derived below from the
known model output for the image and the tolerances of
``test_workflow_with_oriented_object_detection.py``: 2 px on the box, 0.01 on
confidence, 0.01 rad on the angle. Geometry that an operation must keep or move
by an exact amount is also compared with the model output of the same run.
Detections Transformation v1 does not accept the oriented kind, so it is not
used.
"""

import math
import os
from typing import List

import cv2
import numpy as np
import pytest
import requests
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference.core.env import (
    MAX_ACTIVE_MODELS,
    USE_INFERENCE_MODELS,
    WORKFLOWS_MAX_CONCURRENT_STEPS,
)
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from inference.core.managers.base import ModelManager
from inference.core.managers.decorators.fixed_size_cache import WithFixedSizeCache
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.models.utils import ROBOFLOW_MODEL_TYPES

pytestmark = pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)

# Copied from test_workflow_with_oriented_object_detection.py.
MODEL_ID = "paul-guerrie-tang1/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1"
IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]
OBB_API_KEY = os.environ.get("OBB_API_KEY")

BOX_TOLERANCE = 2.0  # px, on cx, cy, width and height
ANGLE_TOLERANCE = 0.01  # rad
# Same-run comparisons (an operation keeps a value or moves it by an exact
# amount): only float rounding of the carrier, never model noise.
EXACT = 1e-3


def _area(obb: List[float]) -> float:
    return obb[2] * obb[3]


def _area_tolerance(obb: List[float]) -> float:
    # |(w + 2)(h + 2) - w * h| = 2 * (w + h) + 4 bounds the area error when each
    # side may be off by 2 px.
    return BOX_TOLERANCE * (obb[2] + obb[3]) + BOX_TOLERANCE**2


def _upright_bounds_area(width: float, height: float, theta: float) -> float:
    # Area of the axis-aligned bounds of a rotated box: the formula `size` used before.
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    return (width * c + height * s) * (width * s + height * c)


SCISSOR_LIFT_OBB = EXPECTED[0][3]
FORKLIFT_OBB = EXPECTED[1][3]
# 240.96 * 279.12 = 67256.76 px2 (+/- 1044.16); 490.85 * 192.93 = 94699.69 px2 (+/- 1371.56).
# Midway between the largest scissor-lift area (68300.92) and the smallest forklift
# area (93328.13): 80814.52 px2.
SIZE_THRESHOLD = (
    _area(SCISSOR_LIFT_OBB)
    + _area_tolerance(SCISSOR_LIFT_OBB)
    + _area(FORKLIFT_OBB)
    - _area_tolerance(FORKLIFT_OBB)
) / 2

SHIFT_X, SHIFT_Y = 30, -20
OFFSET_X, OFFSET_Y = 20, 10
# Shrinking the heights by 150 px reverses the order by true area while the
# upright bounds keep the original order (see the sort test).
SHRINK_Y = -150
RENAME = {"forklift": "truck", "scissor-lift": "lift"}
# Strict rename: new class ids enumerate the sorted new names: lift -> 0, truck -> 1.
RENAMED_CLASS_IDS = {"lift": 0, "truck": 1}
# Classes a row was renamed away from leave the table; obb-v1 (no rows) stays.
RENAMED_CLASS_HEADING = {"obb-v1": False, "lift": False, "truck": True}


def _filter_step(name: str, operations: list) -> dict:
    return {
        "type": "roboflow_core/detections_filter@v1",
        "name": name,
        "predictions": "$steps.model.predictions",
        "operations": operations,
    }


QUERY_LANGUAGE_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "model_id", "default_value": MODEL_ID},
        {"type": "WorkflowParameter", "name": "confidence", "default_value": 0.5},
    ],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$inputs.image",
            "model_id": "$inputs.model_id",
            "confidence": "$inputs.confidence",
        },
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "sizes",
            "data": "$steps.model.predictions",
            "operations": [
                {"type": "DetectionsPropertyExtract", "property_name": "size"}
            ],
        },
        _filter_step(
            "sorted",
            [{"type": "SortDetections", "mode": "size", "ascending": False}],
        ),
        _filter_step(
            "sorted_shrunk",
            [
                {"type": "DetectionsOffset", "offset_x": 0, "offset_y": SHRINK_Y},
                {"type": "SortDetections", "mode": "size", "ascending": False},
            ],
        ),
        _filter_step(
            "large",
            [
                {
                    "type": "DetectionsFilter",
                    "filter_operation": {
                        "type": "StatementGroup",
                        "statements": [
                            {
                                "type": "BinaryStatement",
                                "left_operand": {
                                    "type": "DynamicOperand",
                                    "operations": [
                                        {
                                            "type": "ExtractDetectionProperty",
                                            "property_name": "size",
                                        }
                                    ],
                                },
                                "comparator": {"type": "(Number) >"},
                                "right_operand": {
                                    "type": "StaticOperand",
                                    "value": SIZE_THRESHOLD,
                                },
                            }
                        ],
                    },
                }
            ],
        ),
        _filter_step(
            "shifted",
            [{"type": "DetectionsShift", "shift_x": SHIFT_X, "shift_y": SHIFT_Y}],
        ),
        _filter_step(
            "offset",
            [
                {
                    "type": "DetectionsOffset",
                    "offset_x": OFFSET_X,
                    "offset_y": OFFSET_Y,
                }
            ],
        ),
        _filter_step(
            "renamed",
            [{"type": "DetectionsRename", "class_map": RENAME, "strict": True}],
        ),
    ],
    "outputs": [
        {"type": "JsonField", "name": name, "selector": selector}
        for name, selector in [
            ("predictions", "$steps.model.predictions"),
            ("sizes", "$steps.sizes.output"),
            ("sorted", "$steps.sorted.predictions"),
            ("sorted_shrunk", "$steps.sorted_shrunk.predictions"),
            ("large", "$steps.large.predictions"),
            ("shifted", "$steps.shifted.predictions"),
            ("offset", "$steps.offset.predictions"),
            ("renamed", "$steps.renamed.predictions"),
        ]
    ],
}


@pytest.fixture(scope="module")
def forklift_and_scissor_lift_image() -> np.ndarray:
    response = requests.get(IMAGE_URL, timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode test image"
    return image


@pytest.fixture(scope="module")
def query_language_result(forklift_and_scissor_lift_image: np.ndarray) -> dict:
    # The model runs once for the module. The conftest `model_manager` fixture is
    # function-scoped, so the same manager is built here the way it builds it.
    model_manager = ModelManagerModelsProvider(
        WithFixedSizeCache(
            ModelManager(model_registry=RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES)),
            max_size=MAX_ACTIVE_MODELS,
        )
    )
    execution_engine = ExecutionEngine.init(
        workflow_definition=QUERY_LANGUAGE_WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": OBB_API_KEY,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )
    try:
        result = execution_engine.run(
            runtime_parameters={"image": forklift_and_scissor_lift_image},
            serialize_results=True,
        )
    finally:
        execution_engine.close()
    assert len(result) == 1, "Single image provided - single output expected"
    return result[0]


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _classes(prediction: dict) -> List[str]:
    return [row["class"] for row in prediction["predictions"]]


def _assert_same_angle(actual: float, expected: float, tolerance: float) -> None:
    assert abs(_wrapped(actual - expected)) < tolerance, f"angle {actual} != {expected}"


def _assert_rows_match_model(output: dict, result: dict) -> None:
    # A row an operation only reorders or drops keeps the model geometry of the
    # same run.
    model_rows = {row["class"]: row for row in result["predictions"]["predictions"]}
    for row in output["predictions"]:
        model_row = model_rows[row["class"]]
        assert row["heading"] is model_row["heading"], f"{row['class']}: heading"
        assert row["obb"][:4] == pytest.approx(
            model_row["obb"][:4], abs=EXACT
        ), f"{row['class']}: geometry is not the model's own box"
        _assert_same_angle(row["obb"][4], model_row["obb"][4], EXACT)


def test_model_output_is_the_known_one(query_language_result: dict) -> None:
    # The other tests derive their numbers from EXPECTED; this pins that premise.
    predictions = query_language_result["predictions"]
    assert predictions["task_type"] == "oriented-object-detection"
    assert predictions["class_heading"] == CLASS_HEADING
    assert len(predictions["predictions"]) == len(EXPECTED)
    for row, (class_name, heading, confidence, obb) in zip(
        predictions["predictions"], EXPECTED
    ):
        assert row["class"] == class_name
        assert row["heading"] is heading
        assert row["confidence"] == pytest.approx(confidence, abs=0.01)
        assert row["obb"][:4] == pytest.approx(obb[:4], abs=BOX_TOLERANCE)
        _assert_same_angle(row["obb"][4], obb[4], ANGLE_TOLERANCE)


def test_size_is_the_area_of_the_oriented_box(query_language_result: dict) -> None:
    sizes = query_language_result["sizes"]
    rows = query_language_result["predictions"]["predictions"]

    assert len(sizes) == len(EXPECTED), f"one size per box expected, got {sizes}"
    for size, row, (class_name, _, _, obb) in zip(sizes, rows, EXPECTED):
        assert size == pytest.approx(
            _area(row["obb"]), abs=EXACT * _area(row["obb"])
        ), f"{class_name}: size {size} is not width x height of its own box"
        assert size == pytest.approx(
            _area(obb), abs=_area_tolerance(obb)
        ), f"{class_name}: size {size} is not near {_area(obb)}"
        # The upright bounds are larger: the old formula is not what was measured.
        assert size < _upright_bounds_area(*row["obb"][2:5]) - _area_tolerance(obb)


def test_sort_by_size_puts_the_larger_box_first(query_language_result: dict) -> None:
    # 94699.69 px2 (forklift) > 67256.76 px2 (scissor lift), and the gap
    # (27442.93) is larger than both area tolerances together (2415.72).
    assert _area(FORKLIFT_OBB) - _area_tolerance(FORKLIFT_OBB) > _area(
        SCISSOR_LIFT_OBB
    ) + _area_tolerance(SCISSOR_LIFT_OBB)

    assert _classes(query_language_result["sorted"]) == ["forklift", "scissor-lift"]
    _assert_rows_match_model(query_language_result["sorted"], query_language_result)

    # Heights shrunk by 150 px: true areas 240.96 * 129.12 = 31112.76 px2 (scissor
    # lift) > 490.85 * 42.93 = 21072.19 px2 (forklift); worst case within 2 px
    # 238.96 * 127.12 = 30376.60 > 492.85 * 44.93 = 22143.75. The upright bounds
    # would put the forklift first (~139650 vs ~44276 px2).
    shrunk_scissor_lift = SCISSOR_LIFT_OBB[3] + SHRINK_Y
    shrunk_forklift = FORKLIFT_OBB[3] + SHRINK_Y
    assert shrunk_forklift - BOX_TOLERANCE > 0, "forklift must not collapse"
    assert (SCISSOR_LIFT_OBB[2] - BOX_TOLERANCE) * (
        shrunk_scissor_lift - BOX_TOLERANCE
    ) > (FORKLIFT_OBB[2] + BOX_TOLERANCE) * (shrunk_forklift + BOX_TOLERANCE)
    assert _upright_bounds_area(
        SCISSOR_LIFT_OBB[2] + BOX_TOLERANCE,
        shrunk_scissor_lift + BOX_TOLERANCE,
        SCISSOR_LIFT_OBB[4] + ANGLE_TOLERANCE,
    ) < _upright_bounds_area(
        FORKLIFT_OBB[2] - BOX_TOLERANCE,
        shrunk_forklift - BOX_TOLERANCE,
        FORKLIFT_OBB[4] + ANGLE_TOLERANCE,
    )

    assert _classes(query_language_result["sorted_shrunk"]) == [
        "scissor-lift",
        "forklift",
    ], "sort by size did not use the true area of the oriented box"


def test_filter_by_size_keeps_only_the_box_above_the_threshold(
    query_language_result: dict,
) -> None:
    # The upright bounds of the scissor lift cover at least 88547 px2 (sides 2 px
    # shorter, angle 0.01 rad closer to 0), above the 80814.52 px2 threshold: a
    # size taken from the bounds would keep both boxes.
    smallest_scissor_lift_bounds = _upright_bounds_area(
        SCISSOR_LIFT_OBB[2] - BOX_TOLERANCE,
        SCISSOR_LIFT_OBB[3] - BOX_TOLERANCE,
        SCISSOR_LIFT_OBB[4] - ANGLE_TOLERANCE,
    )
    assert smallest_scissor_lift_bounds > SIZE_THRESHOLD

    large = query_language_result["large"]
    assert large["task_type"] == "oriented-object-detection"
    assert _classes(large) == ["forklift"], f"threshold {SIZE_THRESHOLD}"
    _assert_rows_match_model(large, query_language_result)


def test_shift_moves_the_centre_and_keeps_size_and_angle(
    query_language_result: dict,
) -> None:
    shifted = query_language_result["shifted"]
    rows = query_language_result["predictions"]["predictions"]

    assert shifted["task_type"] == "oriented-object-detection"
    assert shifted["class_heading"] == CLASS_HEADING
    assert len(shifted["predictions"]) == len(EXPECTED)
    for moved, row, (class_name, heading, _, obb) in zip(
        shifted["predictions"], rows, EXPECTED
    ):
        assert (moved["class"], moved["heading"]) == (class_name, heading)
        cx, cy, width, height, theta = row["obb"]
        assert moved["obb"][:4] == pytest.approx(
            [cx + SHIFT_X, cy + SHIFT_Y, width, height], abs=EXACT
        ), f"{class_name}: shift changed more than the centre"
        _assert_same_angle(moved["obb"][4], theta, EXACT)
        assert moved["obb"][:4] == pytest.approx(
            [obb[0] + SHIFT_X, obb[1] + SHIFT_Y, obb[2], obb[3]], abs=BOX_TOLERANCE
        )


def test_offset_grows_width_and_height_and_keeps_centre_and_angle(
    query_language_result: dict,
) -> None:
    grown = query_language_result["offset"]
    rows = query_language_result["predictions"]["predictions"]

    assert grown["task_type"] == "oriented-object-detection"
    assert len(grown["predictions"]) == len(EXPECTED)
    for box, row, (class_name, _, _, obb) in zip(grown["predictions"], rows, EXPECTED):
        cx, cy, width, height, theta = row["obb"]
        # offset_x is added to the width (the front axis), offset_y to the height.
        assert box["obb"][:4] == pytest.approx(
            [cx, cy, width + OFFSET_X, height + OFFSET_Y], abs=EXACT
        ), f"{class_name}: offset did not grow the box along its own axes"
        _assert_same_angle(box["obb"][4], theta, EXACT)
        assert box["obb"][2:4] == pytest.approx(
            [obb[2] + OFFSET_X, obb[3] + OFFSET_Y], abs=BOX_TOLERANCE
        )


def test_rename_keeps_heading_and_geometry_and_rebuilds_class_heading(
    query_language_result: dict,
) -> None:
    renamed = query_language_result["renamed"]
    rows = query_language_result["predictions"]["predictions"]

    assert renamed["task_type"] == "oriented-object-detection"
    assert renamed["class_heading"] == RENAMED_CLASS_HEADING
    assert len(renamed["predictions"]) == len(EXPECTED)
    for box, row, (class_name, heading, _, _) in zip(
        renamed["predictions"], rows, EXPECTED
    ):
        new_name = RENAME[class_name]
        assert box["class"] == new_name
        assert box["class_id"] == RENAMED_CLASS_IDS[new_name]
        assert box["heading"] is heading, f"{new_name} lost its heading flag"
        assert box["obb"] == pytest.approx(row["obb"], abs=EXACT)
