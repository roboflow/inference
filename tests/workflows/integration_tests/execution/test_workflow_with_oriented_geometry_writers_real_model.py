"""The real oriented model through the geometry-writer versions for oriented detections.

Two workflows, one Execution Engine run each:

- the model on the whole image -> Detection Offset v2, Detections Merge v3 and,
  after Detections Filter, Detections Classes Replacement v2 (a fixed label
  from String Template, one per crop of the kept detection: no second model);
- the model on crops of fixed zones (one zone is the whole image, one holds the
  forklift with a margin) -> Detections Stitch v2 and, after Dimension
  Collapse, Detections List Roll-Up v2.

``test_workflow_with_oriented_geometry_writers.py`` checks the exact geometry
with a fake model; this module checks that the same blocks hold their rules on
real model output. Every expected value is derived from ``EXPECTED`` (the
known output of the model for the image) or from the model output of the same
run, never from a local run.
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

from inference.core.env import USE_INFERENCE_MODELS, WORKFLOWS_MAX_CONCURRENT_STEPS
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

# The model's workspace has its own key (CI: LOAD_TEST_PRODUCTION_API_KEY, the hosted platform tests' one).
OBB_API_KEY = os.environ.get("OBB_API_KEY")

IMAGE_WIDTH, IMAGE_HEIGHT = 1920, 1200

# Tolerances of the reference test for the model on the whole image.
BOX_TOLERANCE = 2.0  # px, on cx, cy, width and height
CONFIDENCE_TOLERANCE = 0.01
ANGLE_TOLERANCE = 0.01  # rad
# Arithmetic of the blocks on the model output of the same run: float rounding
# only (corners -> [cx, cy, w, h, theta] in the serializer).
EXACT = 1e-6

# The model on a crop sees the objects at another scale (each crop is
# letterboxed to 1024 px), so its boxes differ from EXPECTED. 25 px is about 5 %
# of the forklift (490.85 px long) and 10 % of the smaller side of the
# scissor lift (240.96 px): a box moved into the image by a wrong crop origin
# is off by at least 100 px (the smallest origin coordinate of the forklift
# zone below), so it cannot pass. 0.1 rad (about 6 degrees) for the angle of a
# box with a front: a front turned the wrong way is off by about pi.
CROP_CENTRE_TOLERANCE = 25.0
CROP_ANGLE_TOLERANCE = 0.1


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


def _outside_distance(obb: List[float], point: np.ndarray) -> float:
    """How far a point lies outside a rotated box (0 when inside)."""
    cx, cy, width, height, theta = obb[:5]
    offset = np.asarray(point) - np.array([cx, cy])
    along = offset @ np.array([math.cos(theta), math.sin(theta)])
    across = offset @ np.array([-math.sin(theta), math.cos(theta)])
    return max(abs(along) - width / 2, abs(across) - height / 2, 0.0)


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _min_rotated_area(points: np.ndarray) -> float:
    # The smallest rectangle has a side along a hull edge, and every hull edge
    # is a pair of the points: trying every pair direction finds it.
    minimum = math.inf
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            d = points[j] - points[i]
            length = float(np.hypot(d[0], d[1]))
            if length == 0:
                continue
            u = d / length
            n = np.array([-u[1], u[0]])
            minimum = min(minimum, np.ptp(points @ u) * np.ptp(points @ n))
    return float(minimum)


# A corner of a model box moves by at most: the centre error (2 px on x and
# on y), half of the side errors (1 px along and 1 px across) and the angle
# error times the distance from the centre (half the diagonal).
LARGEST_HALF_DIAGONAL = max(math.hypot(obb[2], obb[3]) / 2 for *_, obb in EXPECTED)
CORNER_TOLERANCE = (
    math.hypot(BOX_TOLERANCE, BOX_TOLERANCE)
    + math.hypot(BOX_TOLERANCE / 2, BOX_TOLERANCE / 2)
    + ANGLE_TOLERANCE * LARGEST_HALF_DIAGONAL
)  # about 2.83 + 1.41 + 2.64 = 6.9 px

# Detection Offset v2 in pixels adds offset // 2 to each of two opposite sides:
# an odd width offset shows the truncation (21 -> 2 * 10 = 20 px).
OFFSET_WIDTH, OFFSET_HEIGHT = 21, 10
WIDTH_GROWTH = 2 * (OFFSET_WIDTH // 2)
HEIGHT_GROWTH = 2 * (OFFSET_HEIGHT // 2)
MERGED_CLASS = "lifts"
REPLACEMENT_CLASS = "vehicle"

# Crop zones in whole-image pixels: (x_min, y_min, x_max, y_max).
WHOLE_IMAGE_ZONE = (0, 0, IMAGE_WIDTH, IMAGE_HEIGHT)
# The upright bounds of the forklift box in EXPECTED are about
# (901.5, 199.5, 1405.2, 657.2); the zone adds at least 99 px on every side
# and stays clear of the scissor lift (its box ends near x = 335).
FORKLIFT_ZONE = (800, 100, 1510, 760)
ZONES = [WHOLE_IMAGE_ZONE, FORKLIFT_ZONE]
ZONE_MARGIN = 50.0  # px of context the forklift zone keeps around the box


def _zones_prediction() -> dict:
    origin = {
        "offset_x": 0,
        "offset_y": 0,
        "width": IMAGE_WIDTH,
        "height": IMAGE_HEIGHT,
    }
    return {
        "image": {"width": IMAGE_WIDTH, "height": IMAGE_HEIGHT},
        "predictions": [
            {
                "x": (x_min + x_max) / 2,
                "y": (y_min + y_max) / 2,
                "width": x_max - x_min,
                "height": y_max - y_min,
                "confidence": 1.0,
                "class": "zone",
                "class_id": 0,
                "detection_id": f"zone-{index}",
                "parent_origin": origin,
                "root_parent_origin": origin,
            }
            for index, (x_min, y_min, x_max, y_max) in enumerate(ZONES)
        ],
    }


def _model_step(name: str, images: str) -> dict:
    return {
        "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
        "name": name,
        "images": images,
        "model_id": "$inputs.model_id",
        "confidence": "$inputs.confidence",
    }


def _outputs(**selectors: str) -> list:
    return [
        {"type": "JsonField", "name": name, "selector": selector}
        for name, selector in selectors.items()
    ]


MODEL_INPUTS = [
    {"type": "WorkflowImage", "name": "image"},
    {"type": "WorkflowParameter", "name": "model_id", "default_value": MODEL_ID},
    {"type": "WorkflowParameter", "name": "confidence", "default_value": 0.5},
]

WHOLE_IMAGE_WORKFLOW = {
    "version": "1.0",
    "inputs": MODEL_INPUTS,
    "steps": [
        _model_step("model", "$inputs.image"),
        {
            "type": "roboflow_core/detection_offset@v2",
            "name": "offset",
            "predictions": "$steps.model.predictions",
            "offset_width": OFFSET_WIDTH,
            "offset_height": OFFSET_HEIGHT,
        },
        {
            "type": "roboflow_core/detections_merge@v3",
            "name": "merge",
            "predictions": "$steps.model.predictions",
            "class_name": MERGED_CLASS,
        },
        {
            "type": "roboflow_core/detections_filter@v1",
            "name": "forklifts",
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
                                    "value": ["forklift"],
                                },
                            }
                        ],
                    },
                }
            ],
        },
        # One crop per kept detection gives the label its place one level
        # below the detections, where Classes Replacement reads it.
        {
            "type": "roboflow_core/dynamic_crop@v1",
            "name": "forklift_crops",
            "images": "$inputs.image",
            "predictions": "$steps.forklifts.predictions",
        },
        {
            "type": "roboflow_core/string_template@v1",
            "name": "label",
            "template": REPLACEMENT_CLASS,
            "data": {"crop": "$steps.forklift_crops.crops"},
        },
        {
            "type": "roboflow_core/detections_classes_replacement@v2",
            "name": "relabel",
            "object_detection_predictions": "$steps.forklifts.predictions",
            "classification_predictions": "$steps.label.output",
        },
    ],
    "outputs": _outputs(
        predictions="$steps.model.predictions",
        grown="$steps.offset.predictions",
        merged="$steps.merge.predictions",
        relabelled="$steps.relabel.predictions",
    ),
}

CROPS_WORKFLOW = {
    "version": "1.0",
    "inputs": MODEL_INPUTS
    + [
        {
            "type": "WorkflowBatchInput",
            "name": "zones",
            "kind": ["object_detection_prediction"],
        }
    ],
    "steps": [
        {
            "type": "roboflow_core/dynamic_crop@v1",
            "name": "crop",
            "images": "$inputs.image",
            "predictions": "$inputs.zones",
        },
        _model_step("model", "$steps.crop.crops"),
        {
            "type": "roboflow_core/detections_stitch@v2",
            "name": "stitch",
            "reference_image": "$inputs.image",
            "predictions": "$steps.model.predictions",
            "overlap_filtering_strategy": "nms",
            # Two copies of one box with centres up to 2 * 25 px apart along
            # the 490.85 px side still overlap by far more than this.
            "iou_threshold": 0.5,
        },
        {
            "type": "roboflow_core/dimension_collapse@v1",
            "name": "collapse",
            "data": "$steps.model.predictions",
        },
        {
            "type": "roboflow_core/detections_list_rollup@v2",
            "name": "rollup",
            "parent_detection": "$inputs.zones",
            "child_detections": "$steps.collapse.output",
        },
    ],
    "outputs": _outputs(
        crop_predictions="$steps.model.predictions",
        stitched="$steps.stitch.predictions",
        rolled_up="$steps.rollup.rolled_up_detections",
    ),
}


@pytest.fixture(scope="module")
def forklift_and_scissor_lift_image() -> np.ndarray:
    response = requests.get(IMAGE_URL, timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode test image"
    return image


def _run(
    workflow: dict, model_manager: ModelManagerModelsProvider, **runtime: object
) -> dict:
    execution_engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": OBB_API_KEY,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )
    try:
        result = execution_engine.run(
            runtime_parameters=runtime, serialize_results=True
        )
    finally:
        execution_engine.close()
    assert len(result) == 1, "Single image provided - single output expected"
    return result[0]


def _by_class(prediction: dict) -> dict:
    rows = {row["class"]: row for row in prediction["predictions"]}
    assert len(rows) == len(
        prediction["predictions"]
    ), f"one row per class expected, got {prediction['predictions']}"
    return rows


def _assert_whole_image_oriented(prediction: dict, name: str) -> None:
    assert prediction["task_type"] == "oriented-object-detection", name
    assert prediction["image"] == {"width": IMAGE_WIDTH, "height": IMAGE_HEIGHT}, name


def _assert_close_to_expected(row: dict, name: str) -> None:
    class_name, heading, confidence, obb = EXPECTED_BY_CLASS[row["class"]]
    assert row["heading"] is heading, f"{name}: heading of {class_name}"
    assert row["confidence"] == pytest.approx(
        confidence, abs=CONFIDENCE_TOLERANCE
    ), f"{name}: confidence of {class_name}"
    assert row["obb"][:4] == pytest.approx(
        obb[:4], abs=BOX_TOLERANCE
    ), f"{name}: box of {class_name}"
    assert (
        abs(_wrapped(row["obb"][4] - obb[4])) < ANGLE_TOLERANCE
    ), f"{name}: angle of {class_name}"


def _assert_near_expected_from_crop(row: dict, name: str) -> None:
    class_name, heading, _, obb = EXPECTED_BY_CLASS[row["class"]]
    assert row["heading"] is heading, f"{name}: heading of {class_name}"
    centre_error = math.hypot(row["obb"][0] - obb[0], row["obb"][1] - obb[1])
    assert centre_error <= CROP_CENTRE_TOLERANCE, (
        f"{name}: centre of {class_name} is {centre_error:.1f} px from the "
        f"whole-image model output; not in whole-image coordinates?"
    )
    if heading:
        assert (
            abs(_wrapped(row["obb"][4] - obb[4])) < CROP_ANGLE_TOLERANCE
        ), f"{name}: front of {class_name} turned"


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_offset_merge_and_classes_replacement_on_whole_image_model_output(
    model_manager: ModelManagerModelsProvider,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # when
    result = _run(
        WHOLE_IMAGE_WORKFLOW, model_manager, image=forklift_and_scissor_lift_image
    )

    # then: the model gives the known output (as the reference test checks)
    for name in ("predictions", "grown", "merged", "relabelled"):
        _assert_whole_image_oriented(result[name], name)
    model_rows = _by_class(result["predictions"])
    assert set(model_rows) == set(EXPECTED_BY_CLASS), "model classes"
    for row in model_rows.values():
        _assert_close_to_expected(row, "model")

    # Detection Offset v2: each side grows along the box's own axes; centre,
    # angle, class and heading are kept; no clipping changes the box
    grown_rows = _by_class(result["grown"])
    assert set(grown_rows) == set(model_rows), "offset keeps every detection"
    for class_name, grown in grown_rows.items():
        source = model_rows[class_name]["obb"]
        assert grown["obb"] == pytest.approx(
            [
                source[0],
                source[1],
                source[2] + WIDTH_GROWTH,
                source[3] + HEIGHT_GROWTH,
                source[4],
            ],
            abs=EXACT,
        ), f"offset of {class_name}"
        assert grown["heading"] is model_rows[class_name]["heading"], class_name
        expected_obb = EXPECTED_BY_CLASS[class_name][3]
        assert grown["obb"][2:4] == pytest.approx(
            [expected_obb[2] + WIDTH_GROWTH, expected_obb[3] + HEIGHT_GROWTH],
            abs=BOX_TOLERANCE,
        ), f"offset size of {class_name} against EXPECTED"

    # Detections Merge v3: one box without a front, named by the block, around
    # both model boxes
    (merged,) = result["merged"]["predictions"]
    assert (merged["class"], merged["class_id"], merged["heading"]) == (
        MERGED_CLASS,
        0,
        False,
    )
    assert result["merged"]["class_heading"] == {
        **CLASS_HEADING,
        MERGED_CLASS: False,
    }
    # the confidence of the merged box is the lowest of its members
    assert merged["confidence"] == pytest.approx(
        min(row["confidence"] for row in model_rows.values()), abs=EXACT
    )
    assert merged["confidence"] == pytest.approx(
        min(confidence for _, _, confidence, _ in EXPECTED), abs=CONFIDENCE_TOLERANCE
    )
    model_corners = np.concatenate(
        [_corners(row["obb"]) for row in model_rows.values()]
    )
    expected_corners = np.concatenate([_corners(obb) for *_, obb in EXPECTED])
    for corner in model_corners:
        assert (
            _outside_distance(merged["obb"], corner) <= 1e-3
        ), f"model box corner {corner} outside the merged box {merged['obb']}"
    for corner in expected_corners:
        assert (
            _outside_distance(merged["obb"], corner) <= CORNER_TOLERANCE
        ), f"EXPECTED corner {corner} outside the merged box {merged['obb']}"
    # the two boxes do not overlap, so the merged box holds both areas; it is
    # the smallest rotated box around the 8 same-run model corners (the 1e-3
    # relative margin is rounding only)
    merged_area = merged["obb"][2] * merged["obb"][3]
    assert merged_area >= sum(
        row["obb"][2] * row["obb"][3] for row in model_rows.values()
    )
    minimum_area = _min_rotated_area(model_corners)
    assert merged_area <= minimum_area * (1 + 1e-3), (
        f"merged box area {merged_area} exceeds the smallest rotated box "
        f"area {minimum_area}"
    )

    # Detections Classes Replacement v2: the fixed label replaces the class of
    # the forklift; box and front stay; the class table follows
    (relabelled,) = result["relabelled"]["predictions"]
    forklift = model_rows["forklift"]
    assert (relabelled["class"], relabelled["class_id"]) == (REPLACEMENT_CLASS, 0)
    assert relabelled["confidence"] == pytest.approx(
        1.0
    ), "a text label has confidence 1"
    assert relabelled["heading"] is True, "the forklift keeps its front"
    assert relabelled["obb"] == pytest.approx(forklift["obb"], abs=EXACT)
    assert result["relabelled"]["class_heading"] == {
        "obb-v1": False,
        "scissor-lift": False,
        REPLACEMENT_CLASS: True,
    }


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_stitch_and_roll_up_of_model_output_on_crops(
    model_manager: ModelManagerModelsProvider,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # given: the forklift zone holds the forklift with a margin and none of
    # the scissor lift; the whole-image zone holds both
    x_min, y_min, x_max, y_max = _upright_bounds(EXPECTED_BY_CLASS["forklift"][3])
    assert (
        min(
            x_min - FORKLIFT_ZONE[0],
            y_min - FORKLIFT_ZONE[1],
            FORKLIFT_ZONE[2] - x_max,
            FORKLIFT_ZONE[3] - y_max,
        )
        >= ZONE_MARGIN
    ), "forklift zone too tight"
    x_min, y_min, x_max, y_max = _upright_bounds(EXPECTED_BY_CLASS["scissor-lift"][3])
    assert x_max < FORKLIFT_ZONE[0], "scissor lift reaches the forklift zone"
    assert x_min > 0 and y_min > 0 and y_max < IMAGE_HEIGHT, "scissor lift cut"

    # when
    result = _run(
        CROPS_WORKFLOW,
        model_manager,
        image=forklift_and_scissor_lift_image,
        zones=[_zones_prediction()],
    )

    # then: the model ran once per zone; the serialized output of a crop is
    # given in whole-image coordinates
    crop_predictions = result["crop_predictions"]
    assert len(crop_predictions) == len(ZONES), "one model output per zone"
    for index, prediction in enumerate(crop_predictions):
        _assert_whole_image_oriented(prediction, f"model output of zone {index}")
    whole_image_rows = _by_class(crop_predictions[0])
    # the model can return the forklift more than once on the crop: the most
    # confident copy is the row of the zone, every copy takes part downstream
    forklift_zone_copies = sorted(
        crop_predictions[1]["predictions"], key=lambda row: row["confidence"]
    )
    forklift_zone_rows = {row["class"]: row for row in forklift_zone_copies}
    assert set(whole_image_rows) == set(EXPECTED_BY_CLASS), "whole-image zone"
    # the crop of the whole image is the image itself: the reference tolerances
    for row in whole_image_rows.values():
        _assert_close_to_expected(row, "whole-image zone")
    assert set(forklift_zone_rows) == {"forklift"}, "forklift zone"
    forklift_copies = [whole_image_rows["forklift"]["obb"]] + [
        row["obb"] for row in forklift_zone_copies
    ]
    _assert_near_expected_from_crop(forklift_zone_rows["forklift"], "forklift zone")

    # Detections Stitch v2: whole-image coordinates; NMS on the rotated boxes
    # keeps one of the forklift copies
    _assert_whole_image_oriented(result["stitched"], "stitched")
    assert result["stitched"]["class_heading"] == CLASS_HEADING
    stitched_rows = _by_class(result["stitched"])
    assert set(stitched_rows) == set(
        EXPECTED_BY_CLASS
    ), "one scissor lift and one forklift after NMS"
    _assert_close_to_expected(stitched_rows["scissor-lift"], "stitched")
    _assert_near_expected_from_crop(stitched_rows["forklift"], "stitched")
    assert stitched_rows["forklift"]["confidence"] == pytest.approx(
        max(
            whole_image_rows["forklift"]["confidence"],
            forklift_zone_rows["forklift"]["confidence"],
        ),
        abs=EXACT,
    ), "NMS keeps the more confident copy"
    # the kept copy is a model box of the same run, unchanged: its geometry and
    # front come from the copy with the higher confidence (either copy if the
    # two confidences are equal)
    copies = [whole_image_rows["forklift"], forklift_zone_rows["forklift"]]
    top_confidence = max(copy["confidence"] for copy in copies)
    winners = [copy for copy in copies if copy["confidence"] >= top_confidence - EXACT]
    assert any(
        stitched_rows["forklift"]["obb"] == pytest.approx(winner["obb"], abs=EXACT)
        and stitched_rows["forklift"]["heading"] is winner["heading"]
        for winner in winners
    ), (
        f"stitched forklift {stitched_rows['forklift']['obb']} is not the "
        f"more confident copy {[winner['obb'] for winner in winners]}"
    )

    # Detections List Roll-Up v2: the scissor lift is found once and keeps its
    # box; the forklift copies overlap and become one box around all of them,
    # with the front of the first copy (the whole-image zone comes first)
    _assert_whole_image_oriented(result["rolled_up"], "rolled_up")
    assert result["rolled_up"]["class_heading"] == CLASS_HEADING
    rolled_up_rows = _by_class(result["rolled_up"])
    assert set(rolled_up_rows) == set(EXPECTED_BY_CLASS), "rolled up classes"
    assert rolled_up_rows["scissor-lift"]["obb"] == pytest.approx(
        whole_image_rows["scissor-lift"]["obb"], abs=EXACT
    )
    rolled_up_forklift = rolled_up_rows["forklift"]
    _assert_near_expected_from_crop(rolled_up_forklift, "rolled_up")
    for copy_obb in forklift_copies:
        for corner in _corners(copy_obb):
            assert (
                _outside_distance(rolled_up_forklift["obb"], corner) <= 1e-3
            ), f"forklift copy corner {corner} outside the rolled-up box"
    # Roll-Up v2 gives the smallest rotated box around the corners of the
    # copies (the 1e-3 relative margin is rounding only)
    copy_corners = np.concatenate([_corners(obb) for obb in forklift_copies])
    minimum = _min_rotated_area(copy_corners)
    rolled_up_area = rolled_up_forklift["obb"][2] * rolled_up_forklift["obb"][3]
    assert rolled_up_area <= minimum * (1 + 1e-3), (
        f"rolled-up forklift area {rolled_up_area} exceeds the smallest rotated "
        f"box area {minimum}"
    )
    assert rolled_up_forklift["confidence"] == pytest.approx(
        max(
            whole_image_rows["forklift"]["confidence"],
            forklift_zone_rows["forklift"]["confidence"],
        ),
        abs=EXACT,
    ), "default confidence strategy is max"
