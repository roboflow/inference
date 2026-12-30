"""The real oriented model through the measurement versions for oriented detections.

One workflow: the model on the whole image -> Mask Area Measurement v2, Size
Measurement v2 (the scissor lift, selected by Detections Filter, is the
reference), Distance Measurement v2 (pixel ratio) and Overlap Analysis v2.
Each test runs it once (the ``model_manager`` fixture is function-scoped).

Every expected value is derived from ``EXPECTED`` (the known output of the
model for the image) with a tolerance that follows from the tolerances of the
reference test, or from the model output of the same run. None comes from a
local run.
"""

import math
import os
from typing import List, Tuple

import cv2
import numpy as np
import pytest
import requests
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference.core.env import USE_INFERENCE_MODELS
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)

# Copied from test_workflow_with_oriented_object_detection.py (not imported: one
# test module does not depend on another).
# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts; letterbox 1024). Forklifts have a front,
# scissor lifts do not; the project's empty "obb-v1" class is part of its frozen class heading policy.
MODEL_ID = "paul-guerrie-tang1/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1"
IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]
EXPECTED_BY_CLASS = {row[0]: row for row in EXPECTED}
SCISSOR_LIFT_OBB = EXPECTED_BY_CLASS["scissor-lift"][3]
FORKLIFT_OBB = EXPECTED_BY_CLASS["forklift"][3]

# The model's workspace has its own key (CI: LOAD_TEST_PRODUCTION_API_KEY, the hosted platform tests' one).
OBB_API_KEY = os.environ.get("OBB_API_KEY")

IMAGE_WIDTH, IMAGE_HEIGHT = 1920, 1200

# Tolerances of the reference test.
BOX_TOLERANCE = 2.0  # px, on cx, cy, width and height
CONFIDENCE_TOLERANCE = 0.01
ANGLE_TOLERANCE = 0.01  # rad
# Arithmetic of a block on the model output of the same run: float rounding
# only (corners -> [cx, cy, w, h, theta] in the serializer).
EXACT = 1e-6

# Mask Area Measurement v2: area_converted = area_px / pixels_per_unit ** 2.
PIXELS_PER_UNIT = 2.0
# Distance Measurement v2, "pixel to centimeter": distance_cm = distance_pixel / pixel_ratio.
PIXEL_RATIO = 10.0
# Overlap Analysis v2: the smallest threshold that is still positive.
SMALLEST_POSITIVE_OVERLAP = 0.001

# Size Measurement v2 reference: the scissor lift, given real-world dimensions
# equal to its own pixel sides in EXPECTED, so 1 unit = 1 px and every object
# measures its own pixel sides. Convention of the block: "width" is the side
# closer to horizontal, "height" the other side. The scissor lift is turned by
# 0.180 rad (10.3 deg): its 240.96 px side is the width.
REFERENCE_DIMENSIONS = [SCISSOR_LIFT_OBB[2], SCISSOR_LIFT_OBB[3]]


def _degrees_from_horizontal(theta: float) -> float:
    degrees = abs(math.degrees(theta)) % 180
    return min(degrees, 180 - degrees)


def _corners(obb: List[float]) -> np.ndarray:
    """Corners of [cx, cy, w, h, theta]; front axis (cos, sin), side (-sin, cos)."""
    cx, cy, width, height, theta = obb[:5]
    front = np.array([math.cos(theta), math.sin(theta)])
    side = np.array([-math.sin(theta), math.cos(theta)])
    centre = np.array([cx, cy])
    return np.array(
        [
            centre + sx * width / 2 * front + sy * height / 2 * side
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    )


def _upright_bounds(obb: List[float]) -> Tuple[float, float, float, float]:
    corners = _corners(obb)
    return (*corners.min(axis=0), *corners.max(axis=0))


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


# --- Mask Area Measurement v2 -------------------------------------------------
# area_px of an oriented box = width x height of the box itself.
# Tolerance: each side is within 2 px, so (w + 2)(h + 2) - w h = 2 (w + h) + 4.
def _area_tolerance(obb: List[float]) -> float:
    return BOX_TOLERANCE * (obb[2] + obb[3]) + BOX_TOLERANCE**2


# scissor lift: 240.96 x 279.12 = 67,256.76 px^2 (+- 1,044.16)
# forklift:     490.85 x 192.93 = 94,699.69 px^2 (+- 1,371.56)
EXPECTED_AREA = {name: obb[2] * obb[3] for name, _, _, obb in EXPECTED}
AREA_TOLERANCE = {name: _area_tolerance(obb) for name, _, _, obb in EXPECTED}
# The upright bounds of the tilted forklift (theta -2.464 rad, |cos| 0.779,
# |sin| 0.627) are about 503.4 x 458.0 px = 230,557 px^2: 2.4x its oriented
# area. A block that measured upright bounds would be off by about 135,900
# px^2, 99x the area tolerance (1,371.56).
_FORKLIFT_BOUNDS = _upright_bounds(FORKLIFT_OBB)
FORKLIFT_UPRIGHT_AREA = (_FORKLIFT_BOUNDS[2] - _FORKLIFT_BOUNDS[0]) * (
    _FORKLIFT_BOUNDS[3] - _FORKLIFT_BOUNDS[1]
)


# --- Size Measurement v2 ------------------------------------------------------
# measured side = object side (px) x reference dimension / reference side (px).
# The reference dimension is the EXPECTED side, so a model within tolerance
# gives at most (side + 2) x ref / (ref - 2) - side.
def _scaled_side_tolerance(side: float, reference_side: float) -> float:
    return (side + BOX_TOLERANCE) * reference_side / (
        reference_side - BOX_TOLERANCE
    ) - side


# forklift width:  490.85 px measured against the reference width 240.96 px
#                  -> 490.85 units, +- (492.85 x 240.96 / 238.96 - 490.85) = 6.12
# forklift height: 192.93 px measured against the reference height 279.12 px
#                  -> 192.93 units, +- (194.93 x 279.12 / 277.12 - 192.93) = 3.41
FORKLIFT_WIDTH_TOLERANCE = _scaled_side_tolerance(
    FORKLIFT_OBB[2], REFERENCE_DIMENSIONS[0]
)
FORKLIFT_HEIGHT_TOLERANCE = _scaled_side_tolerance(
    FORKLIFT_OBB[3], REFERENCE_DIMENSIONS[1]
)


# --- Distance Measurement v2 --------------------------------------------------
# The documented rule for oriented detections: the gap is measured between the
# upright bounds of the two rotated boxes along the selected axis. The block
# rounds the bounds to whole pixels first. Horizontal, scissor lift (left) to
# forklift (right): round(forklift x_min) - round(scissor lift x_max).
# An x bound is cx +- (w |cos| + h |sin|) / 2. Within the reference tolerances
# it moves by at most: 2 px (cx), sqrt(2) x 2 / 2 px (w and h: |cos| + |sin|
# <= sqrt(2)) and (w + h) / 2 x 0.01 px (angle: the derivative of the half
# extent is at most (w + h) / 2).
def _x_bound_tolerance(obb: List[float]) -> float:
    return (
        BOX_TOLERANCE
        + math.sqrt(2) * BOX_TOLERANCE / 2
        + (obb[2] + obb[3]) / 2 * ANGLE_TOLERANCE
    )


SCISSOR_LIFT_X_MAX = _upright_bounds(SCISSOR_LIFT_OBB)[2]  # about 335.10
FORKLIFT_X_MIN = _FORKLIFT_BOUNDS[0]  # about 901.65
EXPECTED_GAP_PX = round(FORKLIFT_X_MIN) - round(SCISSOR_LIFT_X_MAX)  # 902 - 335 = 567
# Two bounds (6.01 + 6.83 px) plus 0.5 px of rounding on each: about 13.8 px.
GAP_TOLERANCE = (
    _x_bound_tolerance(SCISSOR_LIFT_OBB) + _x_bound_tolerance(FORKLIFT_OBB) + 1.0
)


MODEL_INPUTS = [
    {"type": "WorkflowImage", "name": "image"},
    {"type": "WorkflowParameter", "name": "model_id", "default_value": MODEL_ID},
    {"type": "WorkflowParameter", "name": "confidence", "default_value": 0.5},
]


def _class_filter(name: str, class_name: str) -> dict:
    return {
        "type": "roboflow_core/detections_filter@v1",
        "name": name,
        "predictions": "$steps.model.predictions",
        "operations": [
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
                                        "property_name": "class_name",
                                    }
                                ],
                            },
                            "comparator": {"type": "in (Sequence)"},
                            "right_operand": {
                                "type": "StaticOperand",
                                "value": [class_name],
                            },
                        }
                    ],
                },
            }
        ],
    }


MEASUREMENTS_WORKFLOW = {
    "version": "1.0",
    "inputs": MODEL_INPUTS,
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$inputs.image",
            "model_id": "$inputs.model_id",
            "confidence": "$inputs.confidence",
        },
        _class_filter("scissor_lift", "scissor-lift"),
        _class_filter("forklift", "forklift"),
        {
            "type": "roboflow_core/mask_area_measurement@v2",
            "name": "area",
            "predictions": "$steps.model.predictions",
            "pixels_per_unit": PIXELS_PER_UNIT,
        },
        {
            "type": "roboflow_core/size_measurement@v2",
            "name": "size",
            "object_predictions": "$steps.model.predictions",
            "reference_predictions": "$steps.scissor_lift.predictions",
            "reference_dimensions": REFERENCE_DIMENSIONS,
        },
        {
            "type": "roboflow_core/distance_measurement@v2",
            "name": "distance",
            "predictions": "$steps.model.predictions",
            "object_1_class_name": "scissor-lift",
            "object_2_class_name": "forklift",
            "reference_axis": "horizontal",
            "calibration_method": "pixel to centimeter",
            "pixel_ratio": PIXEL_RATIO,
        },
        {
            "type": "roboflow_core/overlap_analysis@v2",
            "name": "apart",
            "reference_predictions": "$steps.scissor_lift.predictions",
            "candidate_predictions": "$steps.forklift.predictions",
            "min_overlap": SMALLEST_POSITIVE_OVERLAP,
        },
        # A filtered copy of the prediction against the prediction itself: the
        # kept box lies fully inside its own original (review finding R07).
        {
            "type": "roboflow_core/overlap_analysis@v2",
            "name": "contained",
            "reference_predictions": "$steps.forklift.predictions",
            "candidate_predictions": "$steps.model.predictions",
            "min_overlap": 1.0,
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": name, "selector": selector}
        for name, selector in (
            ("predictions", "$steps.model.predictions"),
            ("areas", "$steps.area.predictions"),
            ("dimensions", "$steps.size.dimensions"),
            ("distance_pixel", "$steps.distance.distance_pixel"),
            ("distance_cm", "$steps.distance.distance_cm"),
            ("apart", "$steps.apart.overlaps"),
            ("contained", "$steps.contained.overlaps"),
        )
    ],
}


@pytest.fixture(scope="module")
def forklift_and_scissor_lift_image() -> np.ndarray:
    response = requests.get(IMAGE_URL, timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode test image"
    return image


def _run_measurements(
    model_manager: ModelManagerModelsProvider, image: np.ndarray
) -> dict:
    execution_engine = ExecutionEngine.init(
        workflow_definition=MEASUREMENTS_WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": OBB_API_KEY,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        # Mask Area Measurement v2 writes into the shared model prediction
        # (v2.py:208-210); the Detections Filter steps race with it above 1.
        max_concurrent_steps=1,
    )
    try:
        # Serialized results: the assertions do not depend on the carrier type
        # (NumPy or tensor data representation).
        result = execution_engine.run(
            runtime_parameters={"image": image}, serialize_results=True
        )
    finally:
        execution_engine.close()
    assert len(result) == 1, "Single image provided - single output expected"
    result = result[0]
    _assert_model_output_is_known(result["predictions"])
    return result


def _assert_model_output_is_known(prediction: dict) -> None:
    """The precondition of every derived value: the model gives EXPECTED."""
    assert prediction["task_type"] == "oriented-object-detection", "model task type"
    assert prediction["image"] == {"width": IMAGE_WIDTH, "height": IMAGE_HEIGHT}
    assert prediction["class_heading"] == CLASS_HEADING, "model class heading"
    rows = prediction["predictions"]
    assert sorted(row["class"] for row in rows) == sorted(EXPECTED_BY_CLASS), (
        f"one scissor lift and one forklift expected, got {rows}"
    )
    for row in rows:
        class_name, heading, confidence, obb = EXPECTED_BY_CLASS[row["class"]]
        assert row["heading"] is heading, f"model: heading of {class_name}"
        assert row["confidence"] == pytest.approx(
            confidence, abs=CONFIDENCE_TOLERANCE
        ), f"model: confidence of {class_name}"
        assert row["obb"][:4] == pytest.approx(obb[:4], abs=BOX_TOLERANCE), (
            f"model: box of {class_name}"
        )
        assert abs(_wrapped(row["obb"][4] - obb[4])) < ANGLE_TOLERANCE, (
            f"model: angle of {class_name}"
        )


def _by_class(prediction: dict) -> dict:
    return {row["class"]: row for row in prediction["predictions"]}


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_area_and_size_of_real_oriented_boxes_follow_their_own_sides(
    model_manager: ModelManagerModelsProvider,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # when
    result = _run_measurements(model_manager, forklift_and_scissor_lift_image)

    # then: Mask Area Measurement v2 keeps an oriented prediction and writes the
    # area of each rotated box into its serialized row
    areas = result["areas"]
    assert areas["task_type"] == "oriented-object-detection", "area: task type"
    model_rows = _by_class(result["predictions"])
    area_rows = _by_class(areas)
    assert len(areas["predictions"]) == len(result["predictions"]["predictions"]), (
        "area: one row per model detection"
    )
    assert set(area_rows) == set(model_rows), "area: one row per model detection"
    for class_name, row in area_rows.items():
        assert row["obb"] == pytest.approx(model_rows[class_name]["obb"], abs=EXACT), (
            f"area: box of {class_name} changed"
        )
        assert row["area_px"] == pytest.approx(
            EXPECTED_AREA[class_name], abs=AREA_TOLERANCE[class_name]
        ), f"area: area_px of {class_name}"
        # The same run: exactly width x height of the row's own box.
        assert row["area_px"] == pytest.approx(
            row["obb"][2] * row["obb"][3], rel=EXACT
        ), f"area: area_px of {class_name} is not width x height of its box"
        assert row["area_converted"] == pytest.approx(
            row["area_px"] / PIXELS_PER_UNIT**2, rel=EXACT
        ), f"area: area_converted of {class_name}"
    # 94,700 px^2 oriented against 230,557 px^2 for the upright bounds.
    assert area_rows["forklift"]["area_px"] < FORKLIFT_UPRIGHT_AREA / 2, (
        "area: the tilted forklift was measured by its upright bounds"
    )

    # then: Size Measurement v2, one entry per model detection, in model order
    dimensions = result["dimensions"]
    model_order = [row["class"] for row in result["predictions"]["predictions"]]
    assert len(dimensions) == len(model_order), "size: one entry per detection"
    size = dict(zip(model_order, dimensions))
    # Width is the side closer to horizontal. The forklift's own width axis is
    # at -2.464 rad = -141.2 deg, 38.8 deg from horizontal; its other side is
    # 51.2 deg from horizontal. The 0.57 deg angle tolerance cannot swap them,
    # so its 490.85 px side is the width.
    assert _degrees_from_horizontal(FORKLIFT_OBB[4]) < _degrees_from_horizontal(
        FORKLIFT_OBB[4] + math.pi / 2
    ) - 2 * math.degrees(ANGLE_TOLERANCE)
    assert size["forklift"]["width"] == pytest.approx(
        FORKLIFT_OBB[2], abs=FORKLIFT_WIDTH_TOLERANCE
    ), "size: forklift width (its long side, 490.85 px)"
    assert size["forklift"]["height"] == pytest.approx(
        FORKLIFT_OBB[3], abs=FORKLIFT_HEIGHT_TOLERANCE
    ), "size: forklift height (its short side, 192.93 px)"
    assert size["forklift"]["longer"] == size["forklift"]["width"], "size: longer"
    assert size["forklift"]["shorter"] == size["forklift"]["height"], "size: shorter"
    # The reference measured against itself gives its reference dimensions.
    assert [size["scissor-lift"]["width"], size["scissor-lift"]["height"]] == (
        pytest.approx(REFERENCE_DIMENSIONS, rel=EXACT)
    ), "size: the reference does not measure its own reference dimensions"


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_distance_and_overlap_between_real_oriented_boxes(
    model_manager: ModelManagerModelsProvider,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # when
    result = _run_measurements(model_manager, forklift_and_scissor_lift_image)

    # then: Distance Measurement v2, the gap between the upright bounds
    distance_pixel = result["distance_pixel"]
    assert distance_pixel == pytest.approx(EXPECTED_GAP_PX, abs=GAP_TOLERANCE), (
        f"distance: gap {distance_pixel} px, expected {EXPECTED_GAP_PX} px"
    )
    # The same run: the rule applied to the model's own boxes (1 px for the
    # rounding of corners rebuilt from the serialized boxes).
    model_rows = _by_class(result["predictions"])
    own_gap = round(_upright_bounds(model_rows["forklift"]["obb"])[0]) - round(
        _upright_bounds(model_rows["scissor-lift"]["obb"])[2]
    )
    assert abs(distance_pixel - own_gap) <= 1, (
        f"distance: gap {distance_pixel} px, the model's boxes give {own_gap} px"
    )
    assert result["distance_cm"] == pytest.approx(
        distance_pixel / PIXEL_RATIO, rel=EXACT
    ), "distance: distance_cm is not distance_pixel / pixel_ratio"

    # then: Overlap Analysis v2. The boxes are far apart (the scissor lift ends
    # near x = 335, the forklift starts near x = 902): no pair at any positive
    # threshold.
    assert result["apart"] == [], f"overlap: unexpected pairs {result['apart']}"
    # The kept forklift against the unfiltered prediction: one pair, itself,
    # with overlap exactly 1.0 at min_overlap 1.0.
    contained = result["contained"]
    assert len(contained) == 1, f"overlap: one pair expected, got {contained}"
    (pair,) = contained
    assert pair["reference_class"] == "forklift", "overlap: reference class"
    assert pair["candidate_class"] == "forklift", "overlap: candidate class"
    assert pair["reference_detection_id"] == pair["candidate_detection_id"], (
        "overlap: the kept box is not paired with itself"
    )
    assert pair["overlap_ratio"] == 1.0, "overlap: ratio of a box with itself"
