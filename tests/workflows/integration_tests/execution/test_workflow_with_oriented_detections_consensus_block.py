from copy import deepcopy

import pytest
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.core import ExecutionEngine


def _prediction(identity, confidence):
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": 100, "height": 80},
        "class_heading": {"plane": True},
        "predictions": [
            {
                "class": "plane",
                "class_id": 0,
                "confidence": confidence,
                "obb": [50, 40, 30, 10, 0.5],
                "heading": True,
                "detection_id": identity,
            }
        ],
    }


def test_consensus_feeds_combine_and_rejects_a_different_projection():
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {
                    "type": "WorkflowBatchInput",
                    "name": name,
                    "kind": ["oriented_object_detection_prediction"],
                }
                for name in ("left", "right", "extra")
            ]
            + [{"type": "WorkflowParameter", "name": "minimum", "kind": ["integer"]}],
            "steps": [
                {
                    "type": "roboflow_core/oriented_detections_consensus@v1",
                    "name": "votes",
                    "predictions_batches": ["$inputs.left", "$inputs.right"],
                    "required_votes": "$inputs.minimum",
                },
                {
                    "type": "roboflow_core/detections_combine@v1",
                    "name": "combined",
                    "prediction_one": "$steps.votes.predictions",
                    "prediction_two": "$inputs.extra",
                },
            ],
            "outputs": [
                {
                    "type": "JsonField",
                    "name": "result",
                    "selector": "$steps.combined.predictions",
                    "coordinates_system": "own",
                }
            ],
        }
    )
    inputs = {
        name: [_prediction(name, score)]
        for name, score in (("left", 0.7), ("right", 0.9), ("extra", 0.5))
    }
    inputs["minimum"] = 2
    try:
        [output] = engine.run(
            runtime_parameters=deepcopy(inputs), serialize_results=True
        )
        winner, extra = output["result"]["predictions"]
        assert winner["detection_id"] == "right"
        assert winner["heading"] is True
        assert winner["obb"] == pytest.approx([50, 40, 30, 10, 0.5])
        assert extra["detection_id"] == "extra"

        # A single vote should only pass when the caller lowers the minimum.
        single = deepcopy(inputs)
        single["right"][0]["predictions"] = []
        for minimum, expected in [(2, ["extra"]), (1, ["left", "extra"])]:
            [output] = engine.run(
                runtime_parameters={**deepcopy(single), "minimum": minimum},
                serialize_results=True,
            )
            rows = output["result"]["predictions"]
            assert [row["detection_id"] for row in rows] == expected

        inputs["extra"][0]["perspective_transform"] = [1, 0, 4, 0, 1, 0, 0, 0, 1]
        with pytest.raises(RuntimeInputError, match="same image coordinate system"):
            engine.run(runtime_parameters=inputs, serialize_results=True)
    finally:
        engine.close()


@pytest.mark.parametrize(
    "count,expected", [(2, False), (2.0, False), ("2", False), ("1", True)]
)
def test_consensus_uses_validated_workflow_parameters(count, expected):
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {
                    "type": "WorkflowBatchInput",
                    "name": name,
                    "kind": ["oriented_object_detection_prediction"],
                }
                for name in ("a", "b")
            ]
            + [
                {"type": "WorkflowParameter", "name": name, "kind": [kind]}
                for name, kind in (
                    ("count", "integer"),
                    ("votes", "integer"),
                    ("match_class", "boolean"),
                    ("overlap", "float_zero_to_one"),
                    ("confidence", "float_zero_to_one"),
                )
            ],
            "steps": [
                {
                    "type": "roboflow_core/oriented_detections_consensus@v1",
                    "name": "vote",
                    "predictions_batches": ["$inputs.a", "$inputs.b"],
                    "required_votes": "$inputs.votes",
                    "required_objects": "$inputs.count",
                    "class_aware": "$inputs.match_class",
                    "confidence": "$inputs.confidence",
                    "iou_threshold": "$inputs.overlap",
                }
            ],
            "outputs": [
                {
                    "type": "JsonField",
                    "name": "present",
                    "selector": "$steps.vote.object_present",
                }
            ],
        }
    )
    other = _prediction("b", 0.8)
    other["class_heading"] = {"aircraft": True}
    other["predictions"][0]["class"] = "aircraft"
    try:
        [result] = engine.run(
            runtime_parameters={
                "a": [_prediction("a", 0.7)],
                "b": [other],
                "count": count,
                "votes": "2",
                "match_class": "false",
                "confidence": "0.6",
                "overlap": "0.5",
            },
            serialize_results=True,
        )
        assert result["present"] is expected
    finally:
        engine.close()
