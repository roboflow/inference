import math
from typing import Dict, List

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
            "type": "roboflow_core/detections_consensus@v2",
            "name": "consensus",
            "predictions_batches": [
                "$steps.everything.predictions",
                "$steps.forklifts.predictions",
            ],
            "required_votes": 2,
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
    """Check the model output as the oriented object detection test does; return its rows by class."""
    native = result["predictions"]
    _assert_oriented_frame(native, "model")
    assert [row["class"] for row in native["predictions"]] == [
        class_name for class_name, *_ in EXPECTED
    ]
    for row in native["predictions"]:
        _assert_expected_box(row, "model")
    return {row["class"]: row for row in native["predictions"]}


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
    _model_rows(result)
    # The SDK client decodes a workflow image output to a base64 string.
    visualization = result["visualization"]
    assert isinstance(visualization, str), "Expected the rendered image as base64"
    assert visualization, "Expected the rendered image"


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

    # then: only the forklift is in both filtered sources; consensus returns its model detection
    model_rows = _model_rows(result)
    consensus_rows = _rows_by_class(result["consensus"], "consensus")
    assert set(consensus_rows) == {"forklift"}
    forklift = consensus_rows["forklift"]
    _assert_model_box(forklift, model_rows["forklift"], "consensus")
    assert forklift["detection_id"] == model_rows["forklift"]["detection_id"]
    # both votes are the same detection, so the aggregated confidence is its confidence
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
