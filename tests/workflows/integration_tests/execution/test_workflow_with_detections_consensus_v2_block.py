from copy import deepcopy

import pytest

from inference.core.workflows.errors import RuntimeInputError
from inference.core.workflows.execution_engine.core import ExecutionEngine

ORIENTED_CONSENSUS_WORKFLOW = {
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
            "type": "roboflow_core/detections_consensus@v2",
            "name": "consensus",
            "predictions_batches": ["$inputs.left", "$inputs.right"],
            "required_votes": "$inputs.minimum",
        },
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "combined",
            "prediction_one": "$steps.consensus.predictions",
            "prediction_two": "$inputs.extra",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.combined.predictions",
            "coordinates_system": "own",
        },
        {
            "type": "JsonField",
            "name": "object_present",
            "selector": "$steps.consensus.object_present",
        },
    ],
}


def _prediction(identity: str, confidence: float) -> dict:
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
                # Predictions for one image: without it each input is its own
                # parent and the block refuses them, as v1 does.
                "parent_id": "image",
            }
        ],
    }


def _inputs() -> dict:
    inputs = {
        name: [_prediction(name, confidence)]
        for name, confidence in (("left", 0.7), ("right", 0.9), ("extra", 0.5))
    }
    inputs["minimum"] = 2
    return inputs


def _run(inputs: dict) -> dict:
    engine = ExecutionEngine.init(workflow_definition=ORIENTED_CONSENSUS_WORKFLOW)
    try:
        [output] = engine.run(runtime_parameters=inputs, serialize_results=True)
        return output
    finally:
        engine.close()


def test_oriented_consensus_v2_feeds_detections_combine() -> None:
    # when
    output = _run(_inputs())

    # then
    assert output["object_present"] is True
    assert output["result"]["task_type"] == "oriented-object-detection"
    assert output["result"]["class_heading"] == {"plane": True}
    winner, extra = output["result"]["predictions"]
    # the more confident of the two matching boxes, unchanged
    assert winner["detection_id"] == "right"
    assert winner["heading"] is True
    assert winner["obb"] == pytest.approx([50, 40, 30, 10, 0.5])
    assert winner["confidence"] == pytest.approx(0.8)
    assert extra["detection_id"] == "extra"
    assert extra["confidence"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "minimum, expected_ids, expected_presence",
    [(2, ["extra"], False), (1, ["left", "extra"], True)],
)
def test_oriented_consensus_v2_with_a_single_vote(
    minimum: int, expected_ids: list, expected_presence: bool
) -> None:
    # given
    inputs = _inputs()
    inputs["right"][0]["predictions"] = []
    inputs["minimum"] = minimum

    # when
    output = _run(inputs)

    # then
    rows = output["result"]["predictions"]
    assert [row["detection_id"] for row in rows] == expected_ids
    assert output["object_present"] is expected_presence


def test_oriented_consensus_v2_output_keeps_its_image_frame() -> None:
    # given: the third prediction, combined with the consensus result, was made
    # on the image moved by 4 px
    inputs = _inputs()
    inputs["extra"][0]["perspective_transform"] = [1, 0, 4, 0, 1, 0, 0, 0, 1]

    # when / then: Detections Combine compares it with the frame of the result
    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        _run(inputs)


def test_oriented_consensus_v2_rejects_sources_in_different_image_frames() -> None:
    # given
    inputs = _inputs()
    inputs["right"][0]["perspective_transform"] = [1, 0, 4, 0, 1, 0, 0, 0, 1]

    # when / then
    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        _run(deepcopy(inputs))
