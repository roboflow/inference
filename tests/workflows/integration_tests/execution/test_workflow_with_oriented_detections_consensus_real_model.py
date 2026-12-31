import math
import os
from typing import Dict, List, Union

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

# The model, the image and the known output are the ones of
# test_workflow_with_oriented_object_detection.py (copied, not imported).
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
IMAGE_WIDTH, IMAGE_HEIGHT = 1920, 1200

# Tolerances of the reference test: 2 px on the box, 0.01 on a confidence,
# 0.01 rad on the angle.
BOX_TOLERANCE = 2.0
CONFIDENCE_TOLERANCE = 0.01
ANGLE_TOLERANCE = 0.01
# A consensus detection is a matched detection, unchanged: it must equal the
# model's own detection up to float32 storage, not only EXPECTED.
SAME_VALUE_TOLERANCE = 1e-4

# The model's workspace has its own key (CI: LOAD_TEST_PRODUCTION_API_KEY, the hosted platform tests' one).
OBB_API_KEY = os.environ.get("OBB_API_KEY")


def _upright_x_bounds(obb: List[float]) -> List[float]:
    # x extent of a rotated box: half of (w * |cos(theta)| + h * |sin(theta)|)
    # on each side of the centre.
    cx, _, width, height, theta = obb
    half = (width * abs(math.cos(theta)) + height * abs(math.sin(theta))) / 2
    return [cx - half, cx + half]


# The "left half" source keeps a detection whose upright box ends left of the
# image middle (x_max < 1920 / 2 = 960). From EXPECTED:
#   scissor-lift x_max = 191.58 + (240.96 * cos 0.180 + 279.12 * sin 0.180) / 2 = 335.1
#   forklift     x_max = 1153.33 + (490.85 * |cos 2.464| + 192.93 * |sin 2.464|) / 2 = 1405.0
# Under the tolerances x_max moves by at most 2 + (2 + 2) / 2 + (w + h) / 2 * 0.01
# (< 7 px for both boxes), far from 960, so the split does not depend on them.
# A confidence threshold between the two confidences would not be safe: they
# differ by 0.9918 - 0.9845 = 0.0073, less than the 2 * 0.01 they may move.
LEFT_HALF_X_MAX = IMAGE_WIDTH / 2
_X_MAX_MARGIN = (
    BOX_TOLERANCE
    + (BOX_TOLERANCE + BOX_TOLERANCE) / 2
    + max(obb[2] + obb[3] for *_, obb in EXPECTED) / 2 * ANGLE_TOLERANCE
)
_X_MAX = {name: _upright_x_bounds(obb)[1] for name, _, _, obb in EXPECTED}
assert _X_MAX["scissor-lift"] + _X_MAX_MARGIN < LEFT_HALF_X_MAX, _X_MAX
assert _X_MAX["forklift"] - _X_MAX_MARGIN > LEFT_HALF_X_MAX, _X_MAX

_CONFIDENCE = {name: confidence for name, _, confidence, _ in EXPECTED}


def _filter(
    name: str, property_name: str, comparator: str, value: Union[float, List[str]]
) -> dict:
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
                                        "property_name": property_name,
                                    }
                                ],
                            },
                            "comparator": {"type": comparator},
                            "right_operand": {"type": "StaticOperand", "value": value},
                        }
                    ],
                },
            }
        ],
    }


EVERYTHING = "$steps.everything.predictions"  # scissor-lift + forklift
FORKLIFTS = "$steps.forklifts.predictions"  # forklift
LEFT_HALF = "$steps.left_half.predictions"  # scissor-lift

# One consensus step per case, all on one model call.
CONSENSUS_STEPS: Dict[str, dict] = {
    # In both sources: the forklift only.
    "all_votes": {"predictions_batches": [EVERYTHING, FORKLIFTS], "required_votes": 2},
    "all_votes_max_box": {
        "predictions_batches": [EVERYTHING, FORKLIFTS],
        "required_votes": 2,
        "detections_merge_coordinates_aggregation": "max",
    },
    "all_votes_min_box": {
        "predictions_batches": [EVERYTHING, FORKLIFTS],
        "required_votes": 2,
        "detections_merge_coordinates_aggregation": "min",
    },
    # In at least one source: both. The scissor lift is in source 1 only.
    "one_vote": {"predictions_batches": [FORKLIFTS, EVERYTHING], "required_votes": 1},
    # Three sources, only the scissor lift considered.
    "only_scissor_lift": {
        "predictions_batches": [EVERYTHING, FORKLIFTS, LEFT_HALF],
        "required_votes": 1,
        "classes_to_consider": ["scissor-lift"],
    },
    # Presence confidence over both detections, class agnostic.
    **{
        f"presence_{mode}": {
            "predictions_batches": [EVERYTHING, FORKLIFTS],
            "required_votes": 1,
            "class_aware": False,
            "presence_confidence_aggregation": mode,
        }
        for mode in ("average", "max", "min")
    },
    # No detection is in both sources.
    "empty": {"predictions_batches": [FORKLIFTS, LEFT_HALF], "required_votes": 2},
}

CONSENSUS_WORKFLOW = {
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
        _filter("everything", "class_name", "in (Sequence)", sorted(CLASS_HEADING)),
        _filter("forklifts", "class_name", "in (Sequence)", ["forklift"]),
        _filter("left_half", "x_max", "(Number) <", LEFT_HALF_X_MAX),
    ]
    + [
        {"type": "roboflow_core/detections_consensus@v2", "name": name, **settings}
        for name, settings in CONSENSUS_STEPS.items()
    ],
    "outputs": [
        {"type": "JsonField", "name": "model", "selector": "$steps.model.predictions"}
    ]
    + [
        {
            "type": "JsonField",
            "name": f"{name}_{output}",
            "selector": f"$steps.{name}.{output}",
        }
        for name in CONSENSUS_STEPS
        for output in ("predictions", "object_present", "presence_confidence")
    ],
}


@pytest.fixture(scope="module")
def forklift_and_scissor_lift_image() -> np.ndarray:
    response = requests.get(IMAGE_URL, timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode test image"
    return image


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _by_class(prediction: dict, step: str) -> Dict[str, dict]:
    rows = {row["class"]: row for row in prediction["predictions"]}
    assert len(rows) == len(prediction["predictions"]), f"{step}: a class twice"
    return rows


def _assert_oriented_frame(prediction: dict, step: str) -> None:
    assert (
        prediction["task_type"] == "oriented-object-detection"
    ), f"{step}: not an oriented prediction: {prediction.get('task_type')}"
    assert prediction["image"] == {
        "width": IMAGE_WIDTH,
        "height": IMAGE_HEIGHT,
    }, f"{step}: image frame lost"
    assert (
        prediction["class_heading"] == CLASS_HEADING
    ), f"{step}: class_heading changed: {prediction['class_heading']}"


def _assert_is_model_detection(row: dict, model_row: dict, step: str) -> None:
    name = row["class"]
    assert row["heading"] is CLASS_HEADING[name], f"{step}: heading of {name}"
    assert row["obb"] == pytest.approx(
        model_row["obb"], abs=SAME_VALUE_TOLERANCE
    ), f"{step}: {name} box {row['obb']} is not the model box {model_row['obb']}"
    [(_, _, _, expected_obb)] = [entry for entry in EXPECTED if entry[0] == name]
    assert row["obb"][:4] == pytest.approx(
        expected_obb[:4], abs=BOX_TOLERANCE
    ), f"{step}: {name} box {row['obb']}"
    assert (
        abs(_wrapped(row["obb"][4] - expected_obb[4])) < ANGLE_TOLERANCE
    ), f"{step}: {name} angle {row['obb'][4]}"


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_detections_consensus_v2_on_filtered_oriented_model_predictions(
    model_manager: ModelManagerModelsProvider,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # given
    execution_engine = ExecutionEngine.init(
        workflow_definition=CONSENSUS_WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": OBB_API_KEY,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    try:
        result = execution_engine.run(
            runtime_parameters={"image": forklift_and_scissor_lift_image},
            serialize_results=True,
        )
    finally:
        execution_engine.close()

    # then: the model gives the known two detections
    assert len(result) == 1, "Single image provided - single output expected"
    [output] = result
    model_rows = _by_class(output["model"], "model")
    assert sorted(model_rows) == sorted(
        name for name, *_ in EXPECTED
    ), f"model output changed: {sorted(model_rows)}"
    model_confidence = {name: row["confidence"] for name, row in model_rows.items()}
    for name, confidence in _CONFIDENCE.items():
        assert model_confidence[name] == pytest.approx(
            confidence, abs=CONFIDENCE_TOLERANCE
        ), f"model confidence of {name}"

    # then: every consensus result is an oriented prediction in the image frame
    for step in CONSENSUS_STEPS:
        _assert_oriented_frame(output[f"{step}_predictions"], step)

    # then: required_votes = number of sources keeps the forklift only, as the
    # model box. Identical boxes: the max / min / average box is that box.
    for step in ("all_votes", "all_votes_max_box", "all_votes_min_box"):
        rows = _by_class(output[f"{step}_predictions"], step)
        assert list(rows) == ["forklift"], f"{step}: {list(rows)}"
        _assert_is_model_detection(rows["forklift"], model_rows["forklift"], step)
        # Both votes are the same detection: any aggregation gives its confidence.
        assert rows["forklift"]["confidence"] == pytest.approx(
            model_confidence["forklift"], abs=SAME_VALUE_TOLERANCE
        ), f"{step}: confidence"
        assert output[f"{step}_object_present"] is True, step
        assert output[f"{step}_presence_confidence"] == {
            "forklift": pytest.approx(model_confidence["forklift"])
        }, step

    # then: required_votes = 1 keeps both, each as the model box
    rows = _by_class(output["one_vote_predictions"], "one_vote")
    assert sorted(rows) == ["forklift", "scissor-lift"], f"one_vote: {list(rows)}"
    for name, row in rows.items():
        _assert_is_model_detection(row, model_rows[name], "one_vote")
        assert row["confidence"] == pytest.approx(
            model_confidence[name], abs=SAME_VALUE_TOLERANCE
        ), f"one_vote: confidence of {name}"
    assert output["one_vote_object_present"] is True
    assert output["one_vote_presence_confidence"] == {
        name: pytest.approx(confidence) for name, confidence in model_confidence.items()
    }

    # then: classes_to_consider keeps the scissor lift only
    rows = _by_class(output["only_scissor_lift_predictions"], "only_scissor_lift")
    assert list(rows) == ["scissor-lift"], f"only_scissor_lift: {list(rows)}"
    _assert_is_model_detection(
        rows["scissor-lift"], model_rows["scissor-lift"], "only_scissor_lift"
    )

    # then: presence confidence aggregates the two model confidences. From
    # EXPECTED: average (0.9918 + 0.9845) / 2 = 0.98815, max 0.9918, min 0.9845;
    # each moves by at most 0.01 when the inputs do.
    aggregations = {
        "average": (sum(model_confidence.values()) / 2, sum(_CONFIDENCE.values()) / 2),
        "max": (max(model_confidence.values()), max(_CONFIDENCE.values())),
        "min": (min(model_confidence.values()), min(_CONFIDENCE.values())),
    }
    for mode, (from_model, from_expected) in aggregations.items():
        step = f"presence_{mode}"
        assert output[f"{step}_object_present"] is True, step
        presence = output[f"{step}_presence_confidence"]
        assert list(presence) == ["any_object"], f"{step}: {presence}"
        assert presence["any_object"] == pytest.approx(
            from_model, abs=SAME_VALUE_TOLERANCE
        ), f"{step}: {presence}"
        assert presence["any_object"] == pytest.approx(
            from_expected, abs=CONFIDENCE_TOLERANCE
        ), f"{step}: {presence}"
        rows = _by_class(output[f"{step}_predictions"], step)
        assert sorted(rows) == ["forklift", "scissor-lift"], f"{step}: {list(rows)}"
        for name, row in rows.items():
            _assert_is_model_detection(row, model_rows[name], step)

    # then: no detection in both sources gives an empty oriented prediction
    assert output["empty_predictions"]["predictions"] == [], "empty: rows left"
    assert output["empty_object_present"] is False
    assert output["empty_presence_confidence"] == {}
