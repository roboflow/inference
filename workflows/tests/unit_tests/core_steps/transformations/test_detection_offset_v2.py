"""Detection Offset v2: upright input as v1, oriented boxes grown along their axes."""

import json
from typing import Any, List

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.oriented import (
    SOURCE_DETECTION_ID_KEY,
    deserialize_native_obb,
    native_corners,
    native_obb_to_sv,
    serialise_native_obb,
)
from roboflow_workflows.errors import RuntimeInputError

from tests.unit_tests.core_steps._oriented_geometry_writers import (
    COS_30,
    HEIGHT,
    ORIENTED_KIND,
    PALLET,
    SIN_30,
    TILTED,
    TILTED_CORNERS,
    WIDTH,
    assert_identical,
    block_module,
    both_manifests,
    box,
    carrier,
    checked,
    crop_of,
    fixed_uuids,
    input_kinds,
    numbers,
    oriented,
    output_kinds,
    quadrilateral,
    reference_image,
    response,
    run_workflow,
    serialized_boxes,
    serialized_rows,
    stored,
    upright,
)
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

V1 = block_module("transformations.detection_offset.v1")
V2 = block_module("transformations.detection_offset.v2")
COMBINE_V1 = block_module("transformations.detections_combine.v1")


def _run(
    predictions: Any,
    offset_width: int = 20,
    offset_height: int = 10,
    units: str = "Pixels",
) -> Any:
    (result,) = V2.DetectionOffsetBlockV2().run(
        predictions=[predictions],
        offset_width=offset_width,
        offset_height=offset_height,
        units=units,
    )
    return checked(result["predictions"])


def _boxes() -> Any:
    # One box inside the image, one with fractional coordinates touching the
    # right and bottom borders, one in the top-left corner (clamped by v1).
    return upright(
        [[10, 20, 110, 220], [150.5, 60.25, 399, 299], [0, 0, 30, 40]],
        class_id=[0, 1, 0],
        class_names=["car", "bus", "car"],
    )


def _masked_boxes() -> Any:
    mask = np.zeros((2, HEIGHT, WIDTH), dtype=bool)
    mask[0, 30:60, 20:90] = True
    mask[1, 100:250, 200:380] = True
    return upright(
        [[20, 30, 90, 60], [200, 100, 380, 250]],
        mask=mask,
        prediction_type="instance-segmentation",
    )


UPRIGHT_INPUTS = {
    "boxes": _boxes,
    "boxes with masks": _masked_boxes,
    "no boxes": lambda: upright([]),
}


# T2: upright input gives the output of v1.


@pytest.mark.parametrize("fixture", sorted(UPRIGHT_INPUTS))
@pytest.mark.parametrize(
    "offset_width,offset_height,units",
    [(20, 10, "Pixels"), (21, 7, "Pixels"), (10, 50, "Percent (%)")],
)
def test_upright_input_gives_the_output_of_v1(
    fixture: str, offset_width: int, offset_height: int, units: str
) -> None:
    # given
    arguments = {
        "offset_width": offset_width,
        "offset_height": offset_height,
        "units": units,
    }

    # when
    with fixed_uuids():
        expected = V1.DetectionOffsetBlockV1().run(
            predictions=[carrier(UPRIGHT_INPUTS[fixture]())], **arguments
        )
    with fixed_uuids():
        result = V2.DetectionOffsetBlockV2().run(
            predictions=[carrier(UPRIGHT_INPUTS[fixture]())], **arguments
        )

    # then
    assert_identical(result, expected)


def test_upright_boxes_are_still_clamped_to_the_image() -> None:
    # when
    result = _run(carrier(_boxes()), offset_width=40, offset_height=40)

    # then: the third box starts at the image origin and stays there
    assert numbers(result.xyxy)[2] == [0.0, 0.0, 50.0, 60.0]
    assert numbers(result.xyxy)[1] == [130.5, 40.25, float(WIDTH), float(HEIGHT)]


# T3: oriented input.


def test_tilted_box_grows_along_its_own_axes() -> None:
    # given: 120 x 40 px at 30 degrees around (200, 150)
    source = oriented(TILTED)

    # when: 20 px wider and 10 px higher
    result = _run(source, offset_width=20, offset_height=10)

    # then: 140 x 50 px, same centre and angle. Half of the front axis is
    # 70 * (cos 30, sin 30), half of the side axis is 25 * (-sin 30, cos 30).
    front = np.array([70 * COS_30, 70 * SIN_30])
    side = np.array([-25 * SIN_30, 25 * COS_30])
    centre = np.array([200.0, 150.0])
    expected = [
        centre - front - side,
        centre + front - side,
        centre + front + side,
        centre - front + side,
    ]
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [expected], atol=1e-9)
    np.testing.assert_allclose(
        numbers(result.xyxy), [[126.8782, 93.3494, 273.1218, 206.6506]], atol=1e-4
    )
    np.testing.assert_allclose(
        serialized_boxes(result), [[200.0, 150.0, 140.0, 50.0, 30.0]], atol=1e-9
    )
    (row,) = serialized_rows(result)
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["confidence"] == pytest.approx(0.9)


def test_tilted_box_gets_a_new_id_and_keeps_the_old_one_as_parent() -> None:
    # when
    result = _run(oriented(TILTED))

    # then: the same bookkeeping as for upright boxes
    (detection_id,) = stored(result, "detection_id")
    assert str(detection_id) != "forklift-0" and len(str(detection_id)) == 36
    assert [str(value) for value in stored(result, "parent_id")] == ["forklift-0"]


def test_the_input_prediction_is_not_modified() -> None:
    # given
    source = oriented(TILTED)

    # when
    _run(source)

    # then
    np.testing.assert_allclose(native_corners(source), [TILTED_CORNERS], atol=1e-4)
    assert [str(value) for value in stored(source, "detection_id")] == ["forklift-0"]
    assert_native_invariants(source)


def test_odd_pixel_offsets_are_halved_per_side_as_for_upright_boxes() -> None:
    # when: 21 // 2 = 10 px per side of the width, 11 // 2 = 5 px of the height
    result = _run(oriented(TILTED), offset_width=21, offset_height=11)

    # then
    np.testing.assert_allclose(
        serialized_boxes(result), [[200.0, 150.0, 140.0, 50.0, 30.0]], atol=1e-9
    )


def test_percentage_is_taken_from_the_sides_of_the_box_not_from_its_bounds() -> None:
    # when: int(120 * 10 / 200) = 6 px per side of the width (the bounds are
    # 123.9 px wide and would give the same 6), int(40 * 50 / 200) = 10 px per
    # side of the height (the bounds are 94.6 px high and would give 23)
    result = _run(
        oriented(TILTED), offset_width=10, offset_height=50, units="Percent (%)"
    )

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(
        serialized_boxes(result), [[200.0, 150.0, 132.0, 60.0, 30.0]], atol=1e-9
    )


def test_oriented_box_is_not_clamped_to_the_image() -> None:
    # given: an upright-looking oriented box in the top-left corner
    source = oriented(box(15.0, 20.0, 30.0, 40.0, 0.0))

    # when
    result = _run(source, offset_width=40, offset_height=40)

    # then: v1 clamps the same box to [0, 0, 50, 60] (see the test above)
    assert_native_invariants(result)
    np.testing.assert_allclose(
        numbers(result.xyxy), [[-20.0, -20.0, 50.0, 60.0]], atol=1e-9
    )


def test_oriented_box_without_tilt_grows_like_its_upright_twin() -> None:
    # given: the same rectangle as an oriented and as an ordinary detection
    source = oriented(box(60.0, 120.0, 100.0, 200.0, 0.0))
    twin = carrier(upright([[10, 20, 110, 220]]))

    # when
    result = _run(source, offset_width=21, offset_height=7)
    (expected,) = V1.DetectionOffsetBlockV1().run(
        predictions=[twin], offset_width=21, offset_height=7, units="Pixels"
    )

    # then
    np.testing.assert_allclose(
        numbers(result.xyxy), numbers(expected["predictions"].xyxy), atol=1e-9
    )


def test_quadrilateral_is_scaled_about_the_mean_of_its_corners() -> None:
    # given: a trapezoid left by a perspective warp. Its front axis is the mean
    # of the top and bottom edges, (100, 0); its side axis the mean of the left
    # and right edges, (0, 50); its centre is (150, 130).
    source = oriented(
        quadrilateral([[100, 100], [200, 110], [200, 150], [100, 160]]),
    )

    # when: 20 px along the front (x 1.2) and 10 px along the side (x 1.2)
    result = _run(source, offset_width=20, offset_height=10)

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(
        native_corners(result),
        [[[90, 94], [210, 106], [210, 154], [90, 166]]],
        atol=1e-9,
    )
    assert serialized_rows(result)[0]["geometry_type"] == "quadrilateral"


def test_empty_oriented_prediction_stays_an_oriented_prediction() -> None:
    # given
    source = oriented()

    # when
    result = _run(source)

    # then
    assert len(result) == 0
    assert_native_invariants(result)


# T4: inside a workflow.


def test_block_runs_in_a_workflow_with_oriented_input() -> None:
    # given
    definition = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "predictions",
                "kind": [ORIENTED_KIND],
            }
        ],
        "steps": [
            {
                "type": "roboflow_core/detection_offset@v2",
                "name": "offset",
                "predictions": "$inputs.predictions",
                "offset_width": 20,
                "offset_height": 10,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.offset.predictions",
            }
        ],
    }

    # when
    (first, second) = run_workflow(
        definition, {"predictions": [response([TILTED]), response([])]}
    )

    # then
    assert first["result"]["task_type"] == "oriented-object-detection"
    assert first["result"]["image"] == {"width": WIDTH, "height": HEIGHT}
    (row,) = first["result"]["predictions"]
    assert row["obb"] == pytest.approx([200.0, 150.0, 140.0, 50.0, np.radians(30)])
    assert (row["class"], row["heading"]) == ("forklift", True)
    assert second["result"]["predictions"] == []
    assert second["result"]["task_type"] == "oriented-object-detection"


def test_workflow_json_names_the_source_detection_of_each_grown_box() -> None:
    # given: two detections of an image named "image"
    rows = [dict(TILTED, parent_id="image"), dict(PALLET, parent_id="image")]
    definition = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "predictions",
                "kind": [ORIENTED_KIND],
            }
        ],
        "steps": [
            {
                "type": "roboflow_core/detection_offset@v2",
                "name": "offset",
                "predictions": "$inputs.predictions",
                "offset_width": 20,
                "offset_height": 10,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": coordinates_system,
                "selector": "$steps.offset.predictions",
                "coordinates_system": coordinates_system,
            }
            for coordinates_system in ("own", "parent")
        ],
    }

    # when
    (result,) = run_workflow(definition, {"predictions": [response(rows)]})

    # then: in both coordinate systems the parent of each grown box is the
    # detection it grew from, as v1 states for upright boxes
    for coordinates_system in ("own", "parent"):
        grown = result[coordinates_system]["predictions"]
        assert [row["parent_id"] for row in grown] == [
            "forklift-0",
            "pallet-1",
        ], coordinates_system
        assert all(
            row["detection_id"] not in ("forklift-0", "pallet-1") for row in grown
        ), coordinates_system


# Finding R18: the grown boxes go through Workflow JSON and stay boxes of their
# image. A grown box names the detection it grew from as its `parent_id`, so
# the JSON states the parent of the image frame in `frame_parent_id`. Before,
# an input read from that JSON took the first source detection for its image.

ONE_AND_TWO_DETECTIONS = pytest.mark.parametrize(
    "rows", [[TILTED], [TILTED, PALLET]], ids=["one detection", "two detections"]
)


def _frame_and_sources(detections: Any) -> tuple:
    """Read the parent of the image frame and the source detection of every row."""
    as_numpy = native_obb_to_sv(detections)
    sources = as_numpy.data.get(SOURCE_DETECTION_ID_KEY, [None] * len(as_numpy))
    return (
        as_numpy.metadata["parent_id"],
        [None if value is None else str(value) for value in sources],
    )


def _through_json(payload: dict) -> dict:
    return json.loads(json.dumps(payload))


def _parent_ids(payload: dict) -> list:
    return [row.get("parent_id") for row in payload["predictions"]]


@ONE_AND_TWO_DETECTIONS
def test_grown_boxes_keep_their_image_and_their_sources_through_workflow_json(
    rows: List[dict],
) -> None:
    # given
    source_ids = [row["detection_id"] for row in rows]
    result = _run(oriented(*rows))

    # when: the output is written as Workflow JSON, read back and written again
    saved = _through_json(serialise_native_obb(result))
    replayed = deserialize_native_obb("predictions", saved)
    saved_again = _through_json(serialise_native_obb(replayed))

    # then: the image and the source of every row are the same at each stage
    assert _frame_and_sources(result) == ("image", source_ids)
    assert _frame_and_sources(replayed) == ("image", source_ids)
    for payload in (saved, saved_again):
        assert payload["frame_parent_id"] == "image"
        assert _parent_ids(payload) == source_ids
    assert [row["detection_id"] for row in saved_again["predictions"]] == [
        str(value) for value in stored(result, "detection_id")
    ]
    np.testing.assert_allclose(
        serialized_boxes(replayed), serialized_boxes(result), atol=1e-9
    )
    assert_native_invariants(replayed)


@ONE_AND_TWO_DETECTIONS
@pytest.mark.parametrize("grown_first", [True, False])
def test_detections_combine_v1_joins_grown_boxes_and_their_workflow_json_alike(
    rows: List[dict], grown_first: bool
) -> None:
    # given: the grown boxes as the block returns them and as read from their
    # Workflow JSON, and another prediction of the same image
    source_ids = [row["detection_id"] for row in rows]
    untouched = oriented(
        *[dict(row, detection_id=f"other-{index}") for index, row in enumerate(rows)]
    )
    result = _run(oriented(*rows))
    replayed = deserialize_native_obb(
        "predictions", _through_json(serialise_native_obb(result))
    )
    image = [None] * len(rows)
    expected = source_ids + image if grown_first else image + source_ids

    for grown in (result, replayed):
        # when
        inputs = (grown, untouched) if grown_first else (untouched, grown)
        combined = checked(
            COMBINE_V1.DetectionsCombineBlockV1().run(*inputs)["predictions"]
        )

        # then: one image; the untouched rows state no source detection and
        # are written with the image as their parent
        assert _frame_and_sources(combined) == ("image", expected)
        payload = serialise_native_obb(combined)
        assert payload["frame_parent_id"] == "image"
        assert _parent_ids(payload) == [value or "image" for value in expected]
        # and the mixed rows come back from their own Workflow JSON the same
        mixed = deserialize_native_obb("predictions", _through_json(payload))
        assert _frame_and_sources(mixed) == ("image", expected)


def _offset_and_combine_definition(prediction_one: str) -> dict:
    """Build Offset v2 on input ``a`` next to Combine v1 of two predictions.

    ``prediction_one`` of Combine is the Offset output or input ``a`` itself;
    ``prediction_two`` is input ``b``.
    """
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowBatchInput", "name": name, "kind": [ORIENTED_KIND]}
            for name in ("a", "b")
        ],
        "steps": [
            {
                "type": "roboflow_core/detection_offset@v2",
                "name": "offset",
                "predictions": "$inputs.a",
                "offset_width": 20,
                "offset_height": 10,
            },
            {
                "type": "roboflow_core/detections_combine@v1",
                "name": "combine",
                "prediction_one": prediction_one,
                "prediction_two": "$inputs.b",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": name,
                "selector": f"$steps.{name}.predictions",
            }
            for name in ("offset", "combine")
        ],
    }


@ONE_AND_TWO_DETECTIONS
def test_workflow_gives_the_same_for_grown_boxes_and_their_workflow_json(
    rows: List[dict],
) -> None:
    # given: two predictions of the image named "image"
    source_ids = [row["detection_id"] for row in rows]
    prediction = response([dict(row, parent_id="image") for row in rows])

    # when: Combine v1 takes the Offset output directly, and in a second run
    # the JSON of that output as a Workflow input
    (direct,) = run_workflow(
        _offset_and_combine_definition("$steps.offset.predictions"),
        {"a": [prediction], "b": [prediction]},
    )
    saved = _through_json(direct["offset"])
    (replay,) = run_workflow(
        _offset_and_combine_definition("$inputs.a"),
        {"a": [saved], "b": [prediction]},
    )

    # then: the JSON names the image and the source of every grown box
    assert saved["frame_parent_id"] == "image"
    assert _parent_ids(saved) == source_ids
    # and both runs give the same rows: the untouched rows belong to the image
    for name, combined in (
        ("direct", direct["combine"]),
        ("replay", replay["combine"]),
    ):
        assert combined["frame_parent_id"] == "image", name
        assert _parent_ids(combined) == source_ids + ["image"] * len(rows), name
    assert [row["detection_id"] for row in replay["combine"]["predictions"]] == [
        row["detection_id"] for row in direct["combine"]["predictions"]
    ]
    for replayed_row, direct_row in zip(
        replay["combine"]["predictions"], direct["combine"]["predictions"]
    ):
        assert replayed_row["obb"] == pytest.approx(direct_row["obb"], abs=1e-9)


def test_workflow_json_without_frame_parent_id_is_read_as_before() -> None:
    # given: JSON of two grown boxes without the key, as written before it existed
    result = _run(oriented(TILTED, PALLET))
    saved = _through_json(serialise_native_obb(result))
    del saved["frame_parent_id"]

    # when
    replayed = deserialize_native_obb("predictions", saved)

    # then: read as before: every row keeps its parent, and the image frame is
    # the parent of the first row
    assert _frame_and_sources(replayed) == ("forklift-0", ["forklift-0", "pallet-1"])
    assert _parent_ids(serialise_native_obb(replayed)) == ["forklift-0", "pallet-1"]
    assert_native_invariants(replayed)


# Finding R23: Detections Combine v1 gets a prediction without rows first and
# the grown boxes second. A Workflow input without rows names no image, so the
# combined header named none. In tensor mode the next reader then took the
# source detection of the first grown box for the image, and the Workflow JSON
# had no `frame_parent_id`. Node A fixed Detections Combine v1 (tensor);
# Detection Offset v2 needed no change. These tests use its real output.

CONSENSUS_V1 = block_module("fusion.detections_consensus.v1")
# Predictions without rows: a Workflow input names no image, a model output
# names the image it ran on.
WITHOUT_ROWS = {
    "input without rows": lambda: deserialize_native_obb("predictions", response([])),
    "model output without rows": lambda: oriented(),
}
EMPTY_PREDICTIONS = pytest.mark.parametrize("empty", sorted(WITHOUT_ROWS))
EMPTY_FIRST_AND_LAST = pytest.mark.parametrize(
    "empty_first", [True, False], ids=["empty first", "empty last"]
)


@ONE_AND_TWO_DETECTIONS
@EMPTY_PREDICTIONS
@EMPTY_FIRST_AND_LAST
def test_detections_combine_v1_keeps_the_image_of_grown_boxes_next_to_a_prediction_without_rows(
    rows: List[dict], empty: str, empty_first: bool
) -> None:
    # given
    source_ids = [row["detection_id"] for row in rows]
    result = _run(oriented(*rows))
    without_rows = WITHOUT_ROWS[empty]()

    # when
    inputs = (without_rows, result) if empty_first else (result, without_rows)
    combined = checked(
        COMBINE_V1.DetectionsCombineBlockV1().run(*inputs)["predictions"]
    )

    # then: the grown boxes stay boxes of their image, each with its source
    assert _frame_and_sources(combined) == ("image", source_ids)
    np.testing.assert_allclose(
        serialized_boxes(combined), serialized_boxes(result), atol=1e-9
    )
    # and the Workflow JSON states both, and gives them back
    payload = _through_json(serialise_native_obb(combined))
    assert payload["frame_parent_id"] == "image"
    assert _parent_ids(payload) == source_ids
    replayed = deserialize_native_obb("predictions", payload)
    assert_native_invariants(replayed)
    assert _frame_and_sources(replayed) == ("image", source_ids)
    saved_again = _through_json(serialise_native_obb(replayed))
    assert saved_again["frame_parent_id"] == "image"
    assert _parent_ids(saved_again) == source_ids
    np.testing.assert_allclose(
        serialized_boxes(replayed), serialized_boxes(result), atol=1e-9
    )
    # and Detections Consensus v1 reads one image from the combined boxes and
    # from the detections they grew from, directly and after the replay
    for grown in (combined, replayed):
        assert (
            CONSENSUS_V1.get_parent_id_of_detections_from_sources(
                [grown, oriented(*rows)]
            )
            == "image"
        )


@EMPTY_PREDICTIONS
@EMPTY_FIRST_AND_LAST
def test_detections_combine_v1_joins_two_predictions_without_rows(
    empty: str, empty_first: bool
) -> None:
    # given: Detection Offset v2 got no box to grow
    result = _run(oriented())
    without_rows = WITHOUT_ROWS[empty]()

    # when
    inputs = (without_rows, result) if empty_first else (result, without_rows)
    combined = checked(
        COMBINE_V1.DetectionsCombineBlockV1().run(*inputs)["predictions"]
    )

    # then: an oriented prediction without rows, also after Workflow JSON
    payload = _through_json(serialise_native_obb(combined))
    assert payload["task_type"] == "oriented-object-detection"
    assert payload["predictions"] == []
    assert payload["image"] == {"height": HEIGHT, "width": WIDTH}
    replayed = deserialize_native_obb("predictions", payload)
    assert_native_invariants(replayed)
    assert _through_json(serialise_native_obb(replayed)) == payload


@EMPTY_FIRST_AND_LAST
def test_detections_combine_v1_still_refuses_grown_boxes_next_to_another_image(
    empty_first: bool,
) -> None:
    # given: a prediction without rows that names another image: a 200 x 200 px
    # crop at (100, 50)
    result = _run(oriented(TILTED, PALLET))
    on_crop = oriented(image=crop_of(reference_image(), 100, 50, 200, 200))

    # when / then
    inputs = (on_crop, result) if empty_first else (result, on_crop)
    with pytest.raises(RuntimeInputError):
        COMBINE_V1.DetectionsCombineBlockV1().run(*inputs)


def _with_parent_coordinates(payload: dict) -> dict:
    """State parent coordinates in every row of Workflow JSON.

    Workflow JSON of oriented detections holds no parent coordinates, and
    Detections Consensus v1 builds its output rows from them. Each row keeps
    the ``parent_id`` it was saved with.
    """
    whole_image = {"offset_x": 0, "offset_y": 0, "width": WIDTH, "height": HEIGHT}
    lineage = {
        "parent_origin": whole_image,
        "root_parent_id": "image",
        "root_parent_origin": whole_image,
    }
    return {
        **payload,
        "predictions": [{**lineage, **row} for row in payload["predictions"]],
    }


def _two_inputs(steps: list, outputs: dict) -> dict:
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowBatchInput", "name": name, "kind": [ORIENTED_KIND]}
            for name in ("a", "b")
        ],
        "steps": steps,
        "outputs": [
            {"type": "JsonField", "name": name, "selector": selector}
            for name, selector in outputs.items()
        ],
    }


KEEP_ALL = [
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
                                "property_name": "confidence",
                            }
                        ],
                    },
                    "comparator": {"type": "(Number) >="},
                    "right_operand": {"type": "StaticOperand", "value": 0.0},
                }
            ],
        },
    }
]


@ONE_AND_TWO_DETECTIONS
@EMPTY_FIRST_AND_LAST
def test_workflow_keeps_the_image_of_grown_boxes_combined_with_an_input_without_rows(
    rows: List[dict], empty_first: bool
) -> None:
    # given: input `a` holds the detections of the image named "image", input
    # `b` holds no detection. Detection Offset v2 grows `a`, and Detections
    # Combine v1 joins the grown boxes and `b`.
    source_ids = [row["detection_id"] for row in rows]
    prediction = _with_parent_coordinates(
        response([dict(row, parent_id="image") for row in rows])
    )
    pair = ["$inputs.b", "$steps.offset.predictions"]
    one, two = pair if empty_first else pair[::-1]
    grow_and_combine = _two_inputs(
        [
            {
                "type": "roboflow_core/detection_offset@v2",
                "name": "offset",
                "predictions": "$inputs.a",
                "offset_width": 20,
                "offset_height": 10,
            },
            {
                "type": "roboflow_core/detections_combine@v1",
                "name": "combine",
                "prediction_one": one,
                "prediction_two": two,
            },
        ],
        {"combined": "$steps.combine.predictions"},
    )
    # Detections Consensus v1 takes oriented detections from a step: a
    # Detections Filter that keeps every row stands in front of each input.
    vote = _two_inputs(
        [
            *(
                {
                    "type": "roboflow_core/detections_filter@v1",
                    "name": f"keep_{name}",
                    "predictions": f"$inputs.{name}",
                    "operations": KEEP_ALL,
                }
                for name in ("a", "b")
            ),
            {
                "type": "roboflow_core/detections_consensus@v1",
                "name": "vote",
                "predictions_batches": [
                    "$steps.keep_a.predictions",
                    "$steps.keep_b.predictions",
                ],
                "required_votes": 2,
            },
        ],
        {
            "object_present": "$steps.vote.object_present",
            "confirmed": "$steps.vote.predictions",
        },
    )

    # when
    (direct,) = run_workflow(grow_and_combine, {"a": [prediction], "b": [response([])]})
    saved = _through_json(direct["combined"])
    (replay,) = run_workflow(
        vote, {"a": [_with_parent_coordinates(saved)], "b": [prediction]}
    )

    # then: the JSON names the image and the source of every grown box
    assert saved["frame_parent_id"] == "image"
    assert _parent_ids(saved) == source_ids
    # and read back, the grown boxes are confirmed by the detections they
    # grew from: both are of one image. Before, tensor mode refused them for
    # the input without rows first: "different parent identifiers".
    assert replay["object_present"] is True
    assert len(replay["confirmed"]["predictions"]) == len(rows)


# T5: manifest.


def test_manifest_parses_the_new_type_only() -> None:
    # given
    raw = {
        "type": "roboflow_core/detection_offset@v2",
        "name": "offset",
        "predictions": "$steps.model.predictions",
        "offset_width": 10,
        "offset_height": 10,
    }

    # when
    manifest = V2.BlockManifest.model_validate(raw)

    # then
    assert manifest.type == "roboflow_core/detection_offset@v2"
    assert manifest.units == "Pixels"
    for other in ("roboflow_core/detection_offset@v1", "DetectionOffset"):
        with pytest.raises(ValidationError):
            V2.BlockManifest.model_validate({**raw, "type": other})


def test_manifest_declares_oriented_detections_on_input_and_output() -> None:
    # given
    expected = [
        "object_detection_prediction",
        ORIENTED_KIND,
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
    ]

    # then: the kinds of v1 in their order, plus the oriented kind
    assert input_kinds(V2.BlockManifest, "predictions") == expected
    assert output_kinds(V2.BlockManifest, "predictions") == expected
    assert [o.name for o in V2.BlockManifest.describe_outputs()] == ["predictions"]
    assert [kind for kind in expected if kind != ORIENTED_KIND] == input_kinds(
        V1.BlockManifest, "predictions"
    )
    assert V2.BlockManifest.model_json_schema()["version"] == "v2"


def test_manifest_is_the_same_in_both_representations() -> None:
    # given
    numpy_manifest, tensor_manifest = both_manifests(
        "transformations.detection_offset.v2"
    )

    # then
    assert list(numpy_manifest.model_fields) == list(tensor_manifest.model_fields)
    assert input_kinds(numpy_manifest, "predictions") == input_kinds(
        tensor_manifest, "predictions"
    )
    assert output_kinds(numpy_manifest, "predictions") == output_kinds(
        tensor_manifest, "predictions"
    )
