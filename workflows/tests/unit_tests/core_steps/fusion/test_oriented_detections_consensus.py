import json
import math

import numpy as np
import pytest
from roboflow_workflows.core_steps.common.oriented import (
    native_obb_from_inference,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.transformations.perspective_correction.v1 import (
    correct_detections,
)
from roboflow_workflows.errors import (
    ReferenceTypeError,
    RuntimeInputError,
    WorkflowDefinitionError,
)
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


def run_consensus(
    left,
    right,
    *additional,
    coordinates="own",
    output_step=None,
    prediction_sources=None,
    kind="oriented_object_detection_prediction",
    **settings,
):
    sources = {"left": left, "right": right}
    sources.update({f"extra_{index}": value for index, value in enumerate(additional)})
    block = {
        "name": "votes",
        "type": "roboflow_core/oriented_detections_consensus@v1",
        "predictions_batches": prediction_sources
        or [f"$inputs.{name}" for name in sources],
        "required_votes": 2,
        "iou_threshold": 0.5,
        **settings,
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
                "kind": [kind],
            }
            for name in sources
        ]
        + [{"type": "WorkflowImage", "name": "image"}],
        "steps": steps,
        "outputs": [
            {
                "type": "JsonField",
                "name": "prediction",
                "selector": "$steps.votes.predictions",
                "coordinates_system": coordinates,
            },
            {
                "type": "JsonField",
                "name": "present",
                "selector": "$steps.votes.object_present",
            },
            {
                "type": "JsonField",
                "name": "scores",
                "selector": "$steps.votes.presence_confidence",
            },
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=specification)
    try:
        return engine.run(
            runtime_parameters={
                **{name: [value] for name, value in sources.items()},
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
        "class_id": 0,
        "confidence": pytest.approx(0.8),
        "detection_id": "second",
        "heading": True,
        "obb": pytest.approx([64.25, 64.5, 50.5, 4.25, angle]),
        "parent_id": "frame",
    }


def test_conflicting_frozen_heading_raises_even_when_a_source_is_empty():
    with pytest.raises(
        RuntimeInputError, match="Conflicting native class heading semantics"
    ):
        run_consensus(native((0, 0.8, "first")), native(heading=False))


@pytest.mark.parametrize(
    "kind",
    [
        "object_detection_prediction",
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
    ],
)
def test_ordinary_inputs_cannot_connect_to_oriented_consensus(kind):
    with pytest.raises(
        ReferenceTypeError, match="oriented_object_detection_prediction"
    ):
        run_consensus(native(), native(), kind=kind)


def test_wildcard_json_needs_a_typed_input_before_voting():
    with pytest.raises(
        RuntimeInputError,
        match="Declare JSON inputs as oriented_object_detection_prediction",
    ):
        run_consensus(native(), native(), kind="*")


@pytest.mark.parametrize(
    ("aggregation", "winner", "confidence"),
    [("average", "third", 0.65), ("min", "third", 0.35), ("max", "first", 0.9)],
)
def test_class_agnostic_voting_keeps_the_best_box_of_the_winning_class(
    aggregation, winner, confidence
):
    first = native((0, 0.9, "first"))
    first["class_heading"] = {"other": True}
    first["predictions"][0]["class"] = "other"
    second = native((0, 0.35, "second"), heading=False)
    third = native((math.pi, 0.7, "third"), heading=False)

    result = run_consensus(
        first,
        second,
        third,
        class_aware=False,
        detections_merge_confidence_aggregation=aggregation,
        required_objects=2,
    )
    [row] = result["prediction"]["predictions"]
    expected = (first if winner == "first" else third)["predictions"][0]
    assert row["class"] == expected["class"]
    assert row["detection_id"] == winner
    assert row["heading"] is expected["heading"]
    assert row["obb"] == pytest.approx(expected["obb"])
    assert row["confidence"] == pytest.approx(confidence)
    assert result["present"] is False


@pytest.mark.parametrize(
    ("overlap", "confidence", "expected"),
    [
        (0.3, 0.0, {"object": pytest.approx(0.8)}),
        (0.4, 0.0, {}),
        (0.3, 0.85, {}),
    ],
)
def test_vote_thresholds_control_presence_and_scores(overlap, confidence, expected):
    left = native((0, 0.7, "first"))
    right = native((0, 0.9, "second"))
    # Half a box width apart gives IoU 1/3, between the two thresholds.
    right["predictions"][0]["obb"][0] += 25.25
    result = run_consensus(left, right, iou_threshold=overlap, confidence=confidence)
    assert result["scores"] == expected
    assert len(result["prediction"]["predictions"]) == len(expected)


@pytest.mark.parametrize(
    "settings",
    [{}, {"class_aware": False, "classes_to_consider": ["other"]}],
)
def test_ineligible_class_cannot_supply_a_second_vote(settings):
    left = native((0, 0.7, "first"))
    left["class_heading"] = {"other": True}
    left["predictions"][0]["class"] = "other"
    result = run_consensus(left, native((0, 0.9, "second")), **settings)
    assert result["prediction"]["predictions"] == []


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


def test_repeating_a_prediction_source_cannot_count_as_two_votes():
    with pytest.raises(WorkflowDefinitionError) as error:
        run_consensus(
            native((0, 0.8, "first")),
            native((0, 0.8, "second")),
            prediction_sources=["$inputs.left", "$inputs.left"],
        )
    assert "distinct prediction sources" in str(error.value.inner_error)


@pytest.mark.parametrize(
    "parents,expected",
    [((), None), (("right",), "frame"), (("left", "right"), "frame")],
)
def test_serialized_inputs_use_available_frame_metadata(parents, expected):
    left = native((0, 0.8, "first"))
    right = native((0, 0.9, "second"))
    for name, response in (("left", left), ("right", right)):
        [row] = response["predictions"]
        del row["root_parent_id"]
        if name not in parents:
            del row["parent_id"]

    result = run_consensus(left, right)

    assert result["present"] is True
    [prediction] = result["prediction"]["predictions"]
    assert prediction.get("parent_id") == expected


def test_near_collinear_edges_use_actual_overlap():
    angle = math.radians(10)
    left = native((angle, 0.8, "first"), width=400)
    right = native((angle, 0.9, "second"), width=400)
    left["predictions"][0]["obb"] = [200, 64, 100, 40, angle]
    right["predictions"][0]["obb"] = [
        200 + 50 * math.cos(angle),
        64 + 50 * math.sin(angle),
        100,
        40,
        angle,
    ]

    result = run_consensus(left, right)

    # Shifting by half a box length along its long axis gives IoU 1/3.
    assert result["present"] is False


def test_winners_from_different_sources_can_have_extra_input_columns():
    left = native((0, 0.95, "left-forklift"), (0, 0.7, "left-pallet"))
    right = native((0, 0.7, "right-forklift"), (0, 0.95, "right-pallet"))
    for response, class_ids in ((left, (0, 1)), (right, (1, 0))):
        response["class_heading"] = {"forklift": True, "pallet": True}
        for row, class_name, class_id, x in zip(
            response["predictions"], ("forklift", "pallet"), class_ids, (30, 96)
        ):
            row["class"] = class_name
            row["class_id"] = class_id
            row["obb"][0] = x
    left = native_obb_from_inference(left)
    left.data["source_metadata"] = np.array(["left", "left"])

    result = run_consensus(left, right)

    assert [
        (row["class"], row["class_id"], row["detection_id"])
        for row in result["prediction"]["predictions"]
    ] == [
        ("forklift", 0, "left-forklift"),
        ("pallet", 1, "right-pallet"),
    ]


def test_inputs_in_different_frames_cannot_vote():
    with pytest.raises(RuntimeInputError, match="share the same image frame"):
        run_consensus(
            native((0, 0.8, "first")),
            native((0, 0.8, "second"), parent="right.[0]"),
        )


@pytest.mark.parametrize("wire_format", [False, True])
def test_different_perspective_frames_of_the_same_size_cannot_vote(wire_format):
    left = native((0, 0.8, "first"))
    right = native((0, 0.8, "second"))
    right["predictions"][0]["obb"][0] += 40
    transform = np.eye(3)
    transform[0, 2] = -40

    first = correct_detections(native_obb_from_inference(left), np.eye(3), 128, 128)
    second = correct_detections(native_obb_from_inference(right), transform, 128, 128)
    if wire_format:
        first = json.loads(json.dumps(serialise_native_obb(first)))
        second = json.loads(json.dumps(serialise_native_obb(second)))

    # Two different source objects now occupy the same rectified coordinates.
    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        run_consensus(first, second)


@pytest.mark.parametrize("known_first", [False, True])
def test_consensus_keeps_the_known_original_size_in_either_order(known_first):
    transform = [0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1]
    known = native((0, 0.8, "first"))
    known["perspective_transform"] = transform
    known["original_image"] = {"width": 256, "height": 256}
    unknown = native((0, 0.9, "second"))
    unknown["perspective_transform"] = transform

    result = (
        run_consensus(known, unknown) if known_first else run_consensus(unknown, known)
    )

    assert result["prediction"]["original_image"] == known["original_image"]
    assert result["prediction"]["perspective_transform"] == transform
    assert result["prediction"]["predictions"][0]["detection_id"] == "second"


def test_consensus_rejects_conflicting_original_sizes_after_an_unknown_size():
    inputs = [native((0, 0.8, name)) for name in ("a", "b", "c")]
    for source in inputs:
        source["perspective_transform"] = [0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1]
    inputs[1]["original_image"] = {"width": 256, "height": 256}
    inputs[2]["original_image"] = {"width": 300, "height": 256}

    with pytest.raises(RuntimeInputError, match="same original image dimensions"):
        run_consensus(*inputs)


@pytest.mark.parametrize("known_index", [0, 1, 2])
def test_legacy_crop_does_not_override_a_known_source_size(known_index):
    legacy = native((0, 0.7, "legacy"))
    replay = native((0, 0.8, "replay"))
    replay["perspective_transform"] = np.eye(3).ravel().tolist()
    known = native((0, 0.9, "known"))
    known["perspective_transform"] = replay["perspective_transform"]
    known["original_image"] = {"width": 256, "height": 256}
    sources = [legacy, replay]
    sources.insert(known_index, known)

    result = run_consensus(*sources)

    assert result["prediction"]["original_image"] == known["original_image"]


def test_parent_coordinate_exports_of_warped_and_cropped_predictions_can_vote():
    specification = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "source",
                "kind": ["oriented_object_detection_prediction"],
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/perspective_correction@v2",
                "name": "warp",
                "images": "$inputs.image",
                "predictions": "$inputs.source",
                "perspective_polygons": [[[10, 10], [117, 10], [117, 117], [10, 117]]],
                "transformed_rect_width": 128,
                "transformed_rect_height": 128,
                "warp_image": True,
            },
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "crop",
                "images": "$steps.warp.warped_image",
                "predictions": "$steps.warp.corrected_coordinates",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "warped",
                "selector": "$steps.warp.corrected_coordinates",
            },
            {
                "type": "JsonField",
                "name": "cropped",
                "selector": "$steps.crop.predictions",
            },
        ],
    }
    source = native((0, 0.9, "object"))
    [row] = source["predictions"]
    origin = {"offset_x": 0, "offset_y": 0, "width": 128, "height": 128}
    row.update(parent_origin=origin, root_parent_origin=origin)
    engine = ExecutionEngine.init(workflow_definition=specification)
    try:
        [exported] = engine.run(
            runtime_parameters={
                "image": {
                    "value": np.zeros((128, 128, 3), dtype=np.uint8),
                    "parent_id": "frame",
                },
                "source": [source],
            },
            serialize_results=True,
        )
    finally:
        engine.close()

    wire = json.loads(json.dumps(exported))
    [cropped] = wire["cropped"]
    result = run_consensus(wire["warped"], cropped)

    assert result["present"] is True


def test_empty_one_pixel_perspective_output_can_round_trip():
    corrected = correct_detections(
        native_obb_from_inference(native()), np.diag([0.0, 1.0, 1.0]), 1, 128
    )
    wire = json.loads(json.dumps(serialise_native_obb(corrected)))
    result = run_consensus(wire, wire)

    assert result["prediction"] == wire
    assert result["present"] is False


@pytest.mark.parametrize("crop_first", [True, False])
def test_consensus_exports_parent_coordinates_with_implicit_root_id(crop_first):
    crop = native((0, 0.7, "crop-box"), parent="crop")
    row = crop["predictions"][0]
    del row["root_parent_id"]
    origin = {"offset_x": 16, "offset_y": 32, "width": 256, "height": 256}
    row.update(parent_origin=origin, root_parent_origin=origin)
    replay = native((0, 0.9, "winner"), parent="crop")
    replay["perspective_transform"] = [1, 0, -16, 0, 1, -32, 0, 0, 1]
    replay["original_image"] = {"width": 256, "height": 256}
    other = native_obb_from_inference(replay)

    inputs = (crop, other) if crop_first else (other, crop)
    result = run_consensus(*inputs, coordinates="parent")["prediction"]

    assert result["image"] == replay["original_image"]
    [winner] = result["predictions"]
    assert winner["obb"][:2] == pytest.approx([80.25, 96.5])
    assert "parent_id" not in winner


def test_missing_and_null_image_ids_survive_json_replay():
    left = native((0, 0.7, "first"), parent=None)
    right = native((0, 0.9, "second"))
    for key in ("parent_id", "root_parent_id"):
        del right["predictions"][0][key]
    known = native((0, 0.8, "third"))
    for first in (left, right):
        assert run_consensus(first, known)["present"]

    saved = run_consensus(left, right)["prediction"]
    assert "parent_id" not in saved["predictions"][0]
    replay = run_consensus(json.loads(json.dumps(saved)), known)
    assert replay["prediction"]["predictions"][0]["parent_id"] == "frame"


def test_only_colliding_winner_ids_are_replaced():
    left = native((0, 0.95, "same"), (0, 0.7, "b"), (0, 0.91, "unique"))
    right = native((0, 0.7, "c"), (0, 0.95, "same"), (0, 0.7, "d"))
    for source in (left, right):
        for x, row in zip((20, 64, 108), source["predictions"]):
            row["obb"] = [x, 32, 18, 8, 0]

    rows = run_consensus(left, right)["prediction"]["predictions"]

    assert len({row["detection_id"] for row in rows}) == 3
    assert rows[2]["detection_id"] == "unique"


@pytest.mark.parametrize("shift,threshold", [(0, 1.0), (10, 0.5)])
def test_overlap_must_strictly_exceed_threshold_after_rotation(shift, threshold):
    angle = math.radians(4)
    left = native((angle, 0.7, "a"))
    right = native((angle, 0.8, "b"))
    if shift:
        left["predictions"][0]["obb"] = [50, 50, 30, 12, angle]
        right["predictions"][0]["obb"] = [
            50 + shift * math.cos(angle),
            50 + shift * math.sin(angle),
            30,
            12,
            angle,
        ]

    assert not run_consensus(left, right, iou_threshold=threshold)["present"]
    assert run_consensus(left, right, iou_threshold=threshold - 1e-6)["present"]


def test_python_list_class_names_support_class_aware_voting():
    sources = [native_obb_from_inference(native((0, 0.8, tag))) for tag in ("a", "b")]
    for source in sources:
        source.data["class_name"] = ["object"]

    assert run_consensus(*sources)["present"]


@pytest.mark.parametrize("crop_first", [True, False])
def test_identity_correction_keeps_crop_and_original_coordinates(crop_first):
    crop = native((0, 0.9, "crop-box"), parent="crop")
    origin = {"offset_x": 16, "offset_y": 32, "width": 256, "height": 256}
    crop["predictions"][0].update(parent_origin=origin, root_parent_origin=origin)
    raw = native_obb_from_inference(crop)
    raw.metadata.update(
        root_parent_dimensions=[256, 256], root_parent_coordinates=[16, 32]
    )
    corrected = correct_detections(raw, np.eye(3), 128, 128)
    # A prior Consensus can carry both the crop offset and its explicit mapping.
    raw.metadata.update(
        perspective_transform=corrected.metadata["perspective_transform"],
        original_image=corrected.metadata["original_image"],
    )
    inputs = (crop, corrected) if crop_first else (corrected, crop)

    own = run_consensus(*inputs)["prediction"]
    parent = run_consensus(*inputs, coordinates="parent")["prediction"]

    assert own["image"] == crop["image"]
    assert own["predictions"][0]["obb"][:2] == pytest.approx([64.25, 64.5])
    assert parent["image"] == own["original_image"] == {"width": 256, "height": 256}
    assert parent["predictions"][0]["obb"][:2] == pytest.approx([80.25, 96.5])
    saved = json.loads(json.dumps(serialise_native_obb(corrected)))
    assert run_consensus(crop, saved)["prediction"] == own
    assert run_consensus(raw, corrected)["prediction"] == own


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("confidence", np.nan, "confidence"),
        ("confidence", 1.1, "confidence"),
        ("confidence", -0.1, "confidence"),
        ("confidence", np.inf, "confidence"),
        ("detection_id", "", "detection identity"),
        ("class_name", "other", "frozen class"),
    ],
)
def test_invalid_in_memory_votes_fail_before_matching(field, value, message):
    source = native_obb_from_inference(native((0, 0.9, "first")))
    if field == "confidence":
        source.confidence[0] = value
    else:
        source.data[field][0] = value

    with pytest.raises(RuntimeInputError, match=message):
        run_consensus(source, native((0, 0.9, "second")), confidence=1.0)


def test_class_filter_allows_an_empty_source():
    result = run_consensus(
        native(), native((0, 0.9, "second")), classes_to_consider=["object"]
    )
    assert result["prediction"]["predictions"] == []
    assert result["present"] is False
