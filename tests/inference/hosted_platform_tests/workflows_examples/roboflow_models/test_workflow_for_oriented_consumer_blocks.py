import base64
import math
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    ROBOFLOW_API_KEY,
    apply_auth_mode,
)

IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts; letterbox 1024); staging serves a copy of the
# production model. Forklifts have a front, scissor lifts do not; the project's empty "obb-v1" class is part of its
# frozen class heading policy.
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]
EXPECTED_BY_CLASS = {entry[0]: entry for entry in EXPECTED}

BOX_TOLERANCE = 2.0  # px, on cx, cy, width and height
CONFIDENCE_TOLERANCE = 0.01
ANGLE_TOLERANCE = 0.01  # rad
# A value the block copies or computes from the model row of the same response: only float rounding may differ.
SAME_RESPONSE_TOLERANCE = 1e-3

# Detection Offset v2 in pixels adds offset // 2 to each of two opposite sides of the box, along its own axes:
# an odd width offset shows the truncation (21 -> 2 * 10 = 20 px).
OFFSET_WIDTH, OFFSET_HEIGHT = 21, 10
WIDTH_GROWTH = 2 * (OFFSET_WIDTH // 2)
HEIGHT_GROWTH = 2 * (OFFSET_HEIGHT // 2)

# Pixel checks of the visualization: every image output comes back JPEG-encoded, so compare local windows only.
# A drawn outline (2 px by default) covers a good part of a 7 x 7 window at the midpoint of each rotated edge; the
# midpoints of the upright bounding rectangle's edges lie at least 16 px off the rotated outline of both boxes.
EDGE_WINDOW_RADIUS = 3  # px: the window is 7 x 7 pixels
DRAWN_EDGE_MIN_DIFFERENCE = (
    20.0  # mean of the largest channel difference over the window, in levels
)
# An undrawn upright edge midpoint must stay below half of the weakest drawn rotated edge midpoint of the same box:
# a relative check, because the output JPEG quality of the platform is configurable.
# Label Visualization v3 (default TOP_LEFT) puts the label background above and right of the TOP_LEFT anchor of the
# rotated box. Look at a small region there, and at the same region at the upright TOP_LEFT anchor
# (cx - half_width, cy - half_height). The anchors are about 50 px (scissor-lift) and 121 px (forklift) apart on the
# same row, with the upright one to the left, so the two regions do not overlap.
LABEL_REGION_INSET = 4  # px from the anchor, right and up
LABEL_REGION_WIDTH, LABEL_REGION_HEIGHT = (
    20,
    12,
)  # px; the label background is at least 2 x 10 px padding high
LABEL_PIXEL_DIFFERENCE = 40  # levels, largest channel difference
LABEL_MIN_FRACTION = 0.5  # of the region's pixels changed at the rotated anchor
UNDRAWN_LABEL_MAX_FRACTION = (
    0.05  # of the region's pixels changed at the upright anchor
)

MODEL_INPUTS = [
    {"type": "WorkflowImage", "name": "image"},
    {"type": "WorkflowParameter", "name": "model_id"},
]
MODEL_STEP = {
    "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
    "name": "model",
    "images": "$inputs.image",
    "model_id": "$inputs.model_id",
    "confidence": 0.5,
}
MODEL_OUTPUT = {
    "type": "JsonField",
    "name": "predictions",
    "selector": "$steps.model.predictions",
}


def _class_filter(name: str, class_names: List[str]) -> dict:
    return {
        "type": "roboflow_core/detections_filter@v1",
        "name": name,
        "predictions": "$steps.model.predictions",
        "operations": [
            {
                "type": "DetectionsFilter",
                "filter_operation": {
                    "type": "StatementGroup",
                    "operator": "and",
                    "statements": [
                        {
                            "type": "BinaryStatement",
                            "negate": False,
                            "left_operand": {
                                "type": "DynamicOperand",
                                "operand_name": "_",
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
                                "value": class_names,
                            },
                        }
                    ],
                },
            }
        ],
    }


VISUALIZATION_WORKFLOW = {
    "version": "1.0",
    "inputs": MODEL_INPUTS,
    "steps": [
        MODEL_STEP,
        {
            "type": "roboflow_core/bounding_box_visualization@v2",
            "name": "boxes",
            "image": "$inputs.image",
            "predictions": "$steps.model.predictions",
        },
        {
            "type": "roboflow_core/label_visualization@v3",
            "name": "labels",
            "image": "$steps.boxes.image",
            "predictions": "$steps.model.predictions",
        },
    ],
    "outputs": [
        MODEL_OUTPUT,
        {
            "type": "JsonField",
            "name": "visualization",
            "selector": "$steps.labels.image",
        },
        {"type": "JsonField", "name": "original", "selector": "$inputs.image"},
        {"type": "JsonField", "name": "boxes_image", "selector": "$steps.boxes.image"},
    ],
}

CONSENSUS_WORKFLOW = {
    "version": "1.0",
    "inputs": MODEL_INPUTS,
    "steps": [
        MODEL_STEP,
        _class_filter("everything", sorted(CLASS_HEADING)),
        _class_filter("forklifts", ["forklift"]),
        {
            "type": "roboflow_core/detection_offset@v2",
            "name": "enlarged",
            "predictions": "$steps.forklifts.predictions",
            "offset_width": 300,
            "offset_height": 10,
            "units": "Pixels",
        },
        # The enlarged forklift overlaps the model forklift with polygon IoU 0.590 but upright IoU 0.474 (its bounds):
        # only the polygon IoU passes 0.53. "min" keeps the smaller box of the two votes, the model box.
        {
            "type": "roboflow_core/detections_consensus@v2",
            "name": "consensus",
            "predictions_batches": [
                "$steps.everything.predictions",
                "$steps.enlarged.predictions",
            ],
            "required_votes": 2,
            "iou_threshold": 0.53,
            "detections_merge_coordinates_aggregation": "min",
        },
    ],
    "outputs": [
        MODEL_OUTPUT,
        {
            "type": "JsonField",
            "name": "consensus",
            "selector": "$steps.consensus.predictions",
        },
    ],
}

MEASUREMENT_WORKFLOW = {
    "version": "1.0",
    "inputs": MODEL_INPUTS,
    "steps": [
        MODEL_STEP,
        {
            "type": "roboflow_core/mask_area_measurement@v2",
            "name": "area",
            "predictions": "$steps.model.predictions",
        },
        {
            "type": "roboflow_core/detection_offset@v2",
            "name": "offset",
            "predictions": "$steps.model.predictions",
            "offset_width": OFFSET_WIDTH,
            "offset_height": OFFSET_HEIGHT,
            "units": "Pixels",
        },
    ],
    "outputs": [
        MODEL_OUTPUT,
        {
            "type": "JsonField",
            "name": "areas",
            "selector": "$steps.area.predictions",
        },
        {
            "type": "JsonField",
            "name": "grown",
            "selector": "$steps.offset.predictions",
        },
    ],
}


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _run(
    url: str, model_id: str, auth_mode: str, specification: dict
) -> Dict[str, dict]:
    client = InferenceHTTPClient(api_url=url, api_key=ROBOFLOW_API_KEY)
    client = apply_auth_mode(client, auth_mode)
    result = client.run_workflow(
        specification=specification,
        images={"image": IMAGE_URL},
        parameters={"model_id": model_id},
    )
    assert len(result) == 1, "1 image submitted, expected one output"
    assert set(result[0].keys()) == {
        output["name"] for output in specification["outputs"]
    }, "Expected all outputs to be registered"
    return result[0]


def _assert_oriented_frame(prediction: dict, step: str) -> None:
    assert prediction["task_type"] == "oriented-object-detection", step
    assert prediction["image"] == {"width": 1920, "height": 1200}, step
    assert prediction["class_heading"] == CLASS_HEADING, step


def _assert_expected_box(row: dict, step: str) -> None:
    class_name, heading, confidence, obb = EXPECTED_BY_CLASS[row["class"]]
    assert row["heading"] is heading, f"{step}: heading of {class_name}"
    assert row["confidence"] == pytest.approx(
        confidence, abs=CONFIDENCE_TOLERANCE
    ), f"{step}: confidence of {class_name}"
    assert row["obb"][:4] == pytest.approx(
        obb[:4], abs=BOX_TOLERANCE
    ), f"{step}: box of {class_name}"
    assert (
        abs(_wrapped(row["obb"][4] - obb[4])) < ANGLE_TOLERANCE
    ), f"{step}: angle of {class_name}"


def _model_rows(result: Dict[str, dict]) -> Dict[str, dict]:
    """Check the model output as the oriented object detection test does; return its rows by class.

    Row order is not checked: the model sorts rows by confidence, and the tolerance intervals of the two
    confidences overlap.
    """
    rows = _rows_by_class(result["predictions"], "model")
    assert set(rows) == set(EXPECTED_BY_CLASS), "model: classes"
    for row in rows.values():
        _assert_expected_box(row, "model")
    return rows


def _rows_by_class(prediction: dict, step: str) -> Dict[str, dict]:
    _assert_oriented_frame(prediction, step)
    rows = {row["class"]: row for row in prediction["predictions"]}
    assert len(rows) == len(prediction["predictions"]), f"{step}: a class twice"
    return rows


def _assert_model_box(row: dict, model_row: dict, step: str) -> None:
    """The block passed the model box of the same response on unchanged."""
    assert row["heading"] is model_row["heading"], f"{step}: heading"
    assert row["obb"] == pytest.approx(
        model_row["obb"], abs=SAME_RESPONSE_TOLERANCE
    ), f"{step}: {row['obb']} is not the model box {model_row['obb']}"
    _assert_expected_box(row, step)


def _decode(image: str) -> np.ndarray:
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(image), dtype=np.uint8), cv2.IMREAD_COLOR
    )


def _difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Per pixel: the largest absolute difference over the colour channels."""
    return np.abs(first.astype(np.int16) - second.astype(np.int16)).max(axis=-1)


def _window_difference(difference: np.ndarray, point: Tuple[float, float]) -> float:
    x, y = int(round(point[0])), int(round(point[1]))
    r = EDGE_WINDOW_RADIUS
    window = difference[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1]
    return float(window.mean())


def _rotated_edge_midpoints(obb: List[float]) -> List[Tuple[float, float]]:
    """Midpoints of the 4 edges of the rotated box [cx, cy, width, height, clockwise radians]."""
    cx, cy, width, height, theta = obb
    cos, sin = math.cos(theta), math.sin(theta)
    return [
        (cx + width / 2 * cos, cy + width / 2 * sin),
        (cx - width / 2 * cos, cy - width / 2 * sin),
        (cx - height / 2 * sin, cy + height / 2 * cos),
        (cx + height / 2 * sin, cy - height / 2 * cos),
    ]


def _upright_half_sizes(obb: List[float]) -> Tuple[float, float]:
    _, _, width, height, theta = obb
    cos, sin = abs(math.cos(theta)), abs(math.sin(theta))
    return (width * cos + height * sin) / 2, (width * sin + height * cos) / 2


def _rotated_top_left_anchor(obb: List[float]) -> Tuple[float, float]:
    """Supervision's TOP_LEFT anchor of a rotated box: the corner that is up and left on screen.

    Of the two half-side vectors, the one more aligned with the x axis plays the width (pointed to +x), the other
    the height (pointed to +y); the anchor is center - width - height.
    """
    cx, cy, width, height, theta = obb
    cos, sin = math.cos(theta), math.sin(theta)
    side_a = (width / 2 * cos, width / 2 * sin)
    side_b = (-height / 2 * sin, height / 2 * cos)
    along_x, along_y = (
        (side_a, side_b) if abs(side_a[0]) >= abs(side_b[0]) else (side_b, side_a)
    )
    if along_x[0] < 0:
        along_x = (-along_x[0], -along_x[1])
    if along_y[1] < 0:
        along_y = (-along_y[0], -along_y[1])
    return cx - along_x[0] - along_y[0], cy - along_x[1] - along_y[1]


def _label_fraction(difference: np.ndarray, anchor: Tuple[float, float]) -> float:
    """Fraction of changed pixels in the region above and right of a TOP_LEFT anchor."""
    x, y = int(round(anchor[0])), int(round(anchor[1]))
    left = x + LABEL_REGION_INSET
    bottom = y - LABEL_REGION_INSET
    region = difference[
        max(bottom - LABEL_REGION_HEIGHT, 0) : bottom,
        max(left, 0) : left + LABEL_REGION_WIDTH,
    ]
    return float((region > LABEL_PIXEL_DIFFERENCE).mean())


def _upright_edge_midpoints(obb: List[float]) -> List[Tuple[float, float]]:
    """Midpoints of the 4 edges of the upright bounding rectangle of the rotated box."""
    cx, cy = obb[:2]
    half_width, half_height = _upright_half_sizes(obb)
    return [
        (cx + half_width, cy),
        (cx - half_width, cy),
        (cx, cy + half_height),
        (cx, cy - half_height),
    ]


@pytest.mark.flaky(retries=4, delay=1)
def test_oriented_box_and_label_visualizations(
    object_detection_service_url: str,
    rfdetr_obb_model_id: str,
    auth_mode: str,
) -> None:
    # when
    result = _run(
        object_detection_service_url,
        rfdetr_obb_model_id,
        auth_mode,
        VISUALIZATION_WORKFLOW,
    )

    # then
    model_rows = _model_rows(result)
    # The SDK client decodes a workflow image output to a base64 string.
    visualization = result["visualization"]
    assert isinstance(visualization, str), "Expected the rendered image as base64"
    assert visualization, "Expected the rendered image"
    original, boxes_image, final = (
        _decode(result[name]) for name in ("original", "boxes_image", "visualization")
    )
    assert original.shape == boxes_image.shape == final.shape == (1200, 1920, 3)
    boxes_drawn = _difference(boxes_image, original)
    labels_drawn = _difference(final, boxes_image)
    for class_name, row in model_rows.items():
        obb = row["obb"]
        # Bounding Box Visualization v2 draws the rotated outline ...
        drawn = [
            _window_difference(boxes_drawn, p) for p in _rotated_edge_midpoints(obb)
        ]
        for point, value in zip(_rotated_edge_midpoints(obb), drawn):
            assert (
                value > DRAWN_EDGE_MIN_DIFFERENCE
            ), f"no outline of {class_name} at {point}"
        # ... not the upright bounding rectangle
        for point in _upright_edge_midpoints(obb):
            assert (
                _window_difference(boxes_drawn, point) < min(drawn) / 2
            ), f"upright outline of {class_name} at {point}"
        # Label Visualization v3 anchors the label on the rotated box ...
        rotated_anchor = _rotated_top_left_anchor(obb)
        assert (
            _label_fraction(labels_drawn, rotated_anchor) >= LABEL_MIN_FRACTION
        ), f"no label of {class_name} at the rotated anchor {rotated_anchor}"
        # ... not on the upright bounding rectangle
        cx, cy = obb[:2]
        half_width, half_height = _upright_half_sizes(obb)
        upright_anchor = (cx - half_width, cy - half_height)
        assert (
            _label_fraction(labels_drawn, upright_anchor) <= UNDRAWN_LABEL_MAX_FRACTION
        ), f"label of {class_name} at the upright anchor {upright_anchor}"


@pytest.mark.flaky(retries=4, delay=1)
def test_oriented_detections_consensus_v2(
    object_detection_service_url: str,
    rfdetr_obb_model_id: str,
    auth_mode: str,
) -> None:
    # when
    result = _run(
        object_detection_service_url,
        rfdetr_obb_model_id,
        auth_mode,
        CONSENSUS_WORKFLOW,
    )

    # then: only the forklift is in both sources (as itself and enlarged); consensus returns its model box
    model_rows = _model_rows(result)
    consensus_rows = _rows_by_class(result["consensus"], "consensus")
    assert set(consensus_rows) == {"forklift"}
    forklift = consensus_rows["forklift"]
    _assert_model_box(forklift, model_rows["forklift"], "consensus")
    assert forklift["detection_id"] == model_rows["forklift"]["detection_id"]
    # both votes carry the model forklift's confidence, so the aggregated confidence is its confidence
    assert forklift["confidence"] == pytest.approx(
        model_rows["forklift"]["confidence"], abs=SAME_RESPONSE_TOLERANCE
    )


@pytest.mark.flaky(retries=4, delay=1)
def test_oriented_area_measurement_and_detection_offset(
    object_detection_service_url: str,
    rfdetr_obb_model_id: str,
    auth_mode: str,
) -> None:
    # when
    result = _run(
        object_detection_service_url,
        rfdetr_obb_model_id,
        auth_mode,
        MEASUREMENT_WORKFLOW,
    )

    # then
    model_rows = _model_rows(result)

    # Mask Area Measurement v2: the area of the rotated box, width x height
    area_rows = _rows_by_class(result["areas"], "areas")
    assert set(area_rows) == set(model_rows), "area of every model box"
    for class_name, row in area_rows.items():
        _assert_model_box(row, model_rows[class_name], f"area {class_name}")
        width, height = model_rows[class_name]["obb"][2:4]
        assert row["area_px"] == pytest.approx(
            width * height, rel=SAME_RESPONSE_TOLERANCE
        ), f"area_px of {class_name}"
        expected_width, expected_height = EXPECTED_BY_CLASS[class_name][3][2:4]
        # each side may be off by BOX_TOLERANCE: (w + dw) * (h + dh) - w * h
        area_tolerance = (
            BOX_TOLERANCE * (expected_width + expected_height) + BOX_TOLERANCE**2
        )
        assert row["area_px"] == pytest.approx(
            expected_width * expected_height, abs=area_tolerance
        ), f"area_px of {class_name} against EXPECTED"
        # pixels_per_unit defaults to 1.0
        assert row["area_converted"] == pytest.approx(
            row["area_px"], rel=SAME_RESPONSE_TOLERANCE
        ), f"area_converted of {class_name}"

    # Detection Offset v2: each box grows along its own axes around its centre, at its angle;
    # each grown box is a new detection whose parent_id is the detection_id of its source box
    grown_rows = _rows_by_class(result["grown"], "grown")
    assert set(grown_rows) == set(model_rows), "offset keeps every detection"
    for class_name, grown in grown_rows.items():
        source = model_rows[class_name]
        assert grown["heading"] is source["heading"], f"heading of {class_name}"
        assert grown["confidence"] == pytest.approx(
            source["confidence"], abs=SAME_RESPONSE_TOLERANCE
        ), f"confidence of {class_name}"
        cx, cy, width, height, theta = source["obb"]
        assert grown["obb"][:4] == pytest.approx(
            [cx, cy, width + WIDTH_GROWTH, height + HEIGHT_GROWTH],
            abs=SAME_RESPONSE_TOLERANCE,
        ), f"offset of {class_name}"
        assert (
            abs(_wrapped(grown["obb"][4] - theta)) < SAME_RESPONSE_TOLERANCE
        ), f"angle of {class_name}"
        expected_obb = EXPECTED_BY_CLASS[class_name][3]
        assert grown["obb"][2:4] == pytest.approx(
            [expected_obb[2] + WIDTH_GROWTH, expected_obb[3] + HEIGHT_GROWTH],
            abs=BOX_TOLERANCE,
        ), f"offset size of {class_name} against EXPECTED"
        assert grown["parent_id"] == source["detection_id"], class_name
        assert grown["detection_id"] != source["detection_id"], class_name
