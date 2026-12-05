import math

import numpy as np
import pytest
from roboflow_workflows.errors import ReferenceTypeError, StepExecutionError
from roboflow_workflows.execution_engine.core import ExecutionEngine


def native(*rows, heading=True, width=128, parent="frame"):
    return {
        "task_type": "oriented-object-detection",
        "image": {"height": 128, "width": width},
        "class_heading": {"object": heading},
        "predictions": [
            {
                "obb": [64.25, 64.5, 50.5, 4.25, angle],
                "confidence": confidence,
                "class": "object",
                "class_id": 1,
                "heading": heading,
                "detection_id": identity,
                "parent_id": parent,
                "root_parent_id": parent,
            }
            for angle, confidence, identity in rows
        ],
    }


def run_consensus(left, right, output_step=None):
    block = {
        "name": "votes",
        "type": "roboflow_core/oriented_detections_consensus@v1",
        "predictions_batches": ["$inputs.left", "$inputs.right"],
        "required_votes": 2,
        "iou_threshold": 0.5,
    }
    steps = [block]
    if output_step:
        steps.append(output_step)
    specification = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": name,
                "kind": ["oriented_object_detection_prediction"],
            }
            for name in ("left", "right")
        ]
        + [{"type": "WorkflowImage", "name": "image"}],
        "steps": steps,
        "outputs": [
            {
                "type": "JsonField",
                "name": "prediction",
                "selector": "$steps.votes.predictions",
                "coordinates_system": "own",
            },
            {
                "type": "JsonField",
                "name": "present",
                "selector": "$steps.votes.object_present",
            },
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=specification)
    try:
        return engine.run(
            runtime_parameters={
                "left": [left],
                "right": [right],
                "image": np.zeros((128, 128, 3), dtype=np.uint8),
            },
            serialize_results=True,
        )[0]
    finally:
        engine.close()


def test_equal_envelopes_with_crossing_oriented_boxes_do_not_vote():
    result = run_consensus(
        native((math.pi / 4, 0.8, "first")),
        native((-math.pi / 4, 0.9, "second")),
    )
    assert result["prediction"]["predictions"] == []
    assert result["prediction"]["class_heading"] == {"object": True}
    assert result["prediction"]["image"] == {"height": 128, "width": 128}
    assert result["present"] is False


def test_opposing_fronts_vote_without_refitting_or_relabeling_the_winner():
    angle = -3 * math.pi / 4
    result = run_consensus(
        native((math.pi / 4, 0.6, "first")),
        native((angle, 1.0, "second")),
    )
    assert result["present"] is True
    [prediction] = result["prediction"]["predictions"]
    assert prediction == {
        "class": "object",
        "class_id": 1,
        "confidence": pytest.approx(0.8),
        "detection_id": "second",
        "heading": True,
        "obb": pytest.approx([64.25, 64.5, 50.5, 4.25, angle]),
        "parent_id": "frame",
    }


def test_conflicting_frozen_heading_raises_even_when_a_source_is_empty():
    with pytest.raises(
        StepExecutionError, match="Conflicting native class heading semantics"
    ):
        run_consensus(native((0, 0.8, "first")), native(heading=False))


def test_native_output_cannot_connect_to_ordinary_box_visualizer():
    with pytest.raises(
        ReferenceTypeError, match="oriented_object_detection_prediction"
    ):
        run_consensus(
            native((0, 0.8, "first")),
            native((0, 0.8, "second")),
            output_step={
                "type": "roboflow_core/bounding_box_visualization@v1",
                "name": "legacy",
                "image": "$inputs.image",
                "predictions": "$steps.votes.predictions",
            },
        )


def test_source_positions_are_distinct_even_if_ids_repeat_across_models():
    result = run_consensus(
        native((0, 0.6, "same-query")),
        native((0, 1.0, "same-query")),
    )
    [prediction] = result["prediction"]["predictions"]
    assert prediction["detection_id"] == "same-query"
    assert prediction["confidence"] == pytest.approx(0.8)


def test_inputs_in_different_frames_cannot_vote():
    with pytest.raises(StepExecutionError, match="share the same image frame"):
        run_consensus(
            native((0, 0.8, "first")),
            native((0, 0.8, "second"), parent="another-frame"),
        )
