"""Detections Stitch v2: upright input as v1, oriented boxes with oriented overlap."""

import json
from dataclasses import replace
from typing import Any, List, Optional, Union

import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.oriented import (
    deserialize_native_obb,
    native_corners,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.oriented_geometry import oriented_iou
from roboflow_workflows.errors import RuntimeInputError

from tests.unit_tests.core_steps._oriented_geometry_writers import (
    CLASS_HEADING,
    HEIGHT,
    ORIENTED_KIND,
    TILTED_CORNERS,
    WIDTH,
    FixtureModelManager,
    assert_identical,
    block_module,
    both_manifests,
    box,
    carrier,
    checked,
    crop_of,
    downscaled_reference_image,
    fixed_uuids,
    grown,
    header_of,
    input_kinds,
    oriented,
    output_kinds,
    quadrilateral,
    reference_image,
    run_workflow,
    serialized_boxes,
    serialized_rows,
    source_mapping,
    stored,
    upright,
)
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

V1 = block_module("fusion.detections_stitch.v1")
V2 = block_module("fusion.detections_stitch.v2")

REFERENCE = reference_image()
# Two 200 x 200 px crops of the 400 x 300 px image, 50 px apart.
LEFT = crop_of(REFERENCE, 100, 50, 200, 200)
RIGHT = crop_of(REFERENCE, 150, 50, 200, 200)

# The box of the plan, as the model sees it in the left crop: (200, 150) of the
# image is (100, 100) of a crop that starts at (100, 50).
IN_LEFT = box(100.0, 100.0, 120.0, 40.0, 30.0, detection_id="a")
# The same box found again in the right crop, 2 px off: (202, 150) of the image.
AGAIN_IN_RIGHT = box(52.0, 100.0, 120.0, 40.0, 30.0, confidence=0.8, detection_id="b")
# A box of the same size around the same point, turned the other way.
CROSSING_IN_RIGHT = box(
    50.0, 100.0, 120.0, 40.0, -30.0, confidence=0.8, detection_id="b"
)


def _run(
    predictions: list,
    strategy: str = "nms",
    iou_threshold: float = 0.3,
    block: Optional[Any] = None,
) -> Any:
    result = (V2.DetectionsStitchBlockV2() if block is None else block).run(
        reference_image=REFERENCE,
        predictions=predictions,
        overlap_filtering_strategy=strategy,
        iou_threshold=iou_threshold,
    )["predictions"]
    # Every oriented output of v2 must keep the carrier rules.
    return checked(result) if block is None else result


def _crop_boxes(
    image: Any,
    boxes: List[List[float]],
    confidence: List[float],
    with_masks: bool = False,
) -> Any:
    mask = None
    if with_masks:
        mask = np.zeros((len(boxes), 200, 200), dtype=bool)
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            mask[index, int(y1) : int(y2), int(x1) : int(x2)] = True
    return carrier(
        upright(
            boxes,
            confidence=confidence,
            image=image,
            mask=mask,
            prediction_type=(
                "instance-segmentation" if with_masks else "object-detection"
            ),
        )
    )


def _upright_crops(with_masks: bool = False) -> list:
    # (60, 40)-(140, 120) of the left crop and (12, 41)-(92, 121) of the right
    # crop are nearly the same box of the image; the other two stand alone.
    return [
        _crop_boxes(
            LEFT, [[60, 40, 140, 120], [10, 150, 40, 190]], [0.9, 0.5], with_masks
        ),
        _crop_boxes(
            RIGHT, [[12, 41, 92, 121], [150, 10, 190, 60]], [0.8, 0.7], with_masks
        ),
    ]


def _crops_with_a_corners_column() -> list:
    # Detections that are not native oriented detections but carry the
    # `xyxyxyxy` column of supervision: v1 shifts that column with the boxes.
    crops = []
    for image, boxes in ((LEFT, [[60, 40, 140, 120]]), (RIGHT, [[12, 41, 92, 121]])):
        detections = upright(boxes, image=image)
        x1, y1, x2, y2 = boxes[0]
        detections.data["xyxyxyxy"] = np.array(
            [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64
        )
        crops.append(carrier(detections))
    return crops


UPRIGHT_INPUTS = {
    "two crops": lambda: _upright_crops(),
    "two crops with a corners column": _crops_with_a_corners_column,
    "two crops with masks": lambda: _upright_crops(with_masks=True),
    "one empty crop": lambda: [
        _upright_crops()[0],
        _crop_boxes(RIGHT, [], []),
    ],
    "empty crops": lambda: [_crop_boxes(LEFT, [], []), _crop_boxes(RIGHT, [], [])],
    "no crops": lambda: [],
}


# T2: upright input gives the output of v1.


@pytest.mark.parametrize("fixture", sorted(UPRIGHT_INPUTS))
@pytest.mark.parametrize("strategy", ["none", "nms", "nmm"])
def test_upright_input_gives_the_output_of_v1(fixture: str, strategy: str) -> None:
    # when
    with fixed_uuids():
        expected = _run(
            UPRIGHT_INPUTS[fixture](), strategy, block=V1.DetectionsStitchBlockV1()
        )
    with fixed_uuids():
        result = _run(UPRIGHT_INPUTS[fixture](), strategy)

    # then
    assert_identical(result, expected)


def test_upright_parity_cases_exercise_the_overlap_filters() -> None:
    # then: the fixture holds one duplicate, which both filters reduce
    assert len(_run(_upright_crops(), "none")) == 4
    assert len(_run(_upright_crops(), "nms")) == 3
    assert len(_run(_upright_crops(), "nmm")) == 3


def test_corners_column_of_ordinary_detections_is_shifted_as_in_v1() -> None:
    # when
    result = _run(_crops_with_a_corners_column(), "none")

    # then: the parity case above moves real data
    corners = np.asarray([np.asarray(value) for value in stored(result, "xyxyxyxy")])
    np.testing.assert_allclose(corners[:, 0], [[160.0, 90.0], [162.0, 91.0]])


def test_invalid_strategy_is_rejected_as_in_v1() -> None:
    # when
    with pytest.raises(ValueError, match="Invalid overlap filtering strategy"):
        _run(_upright_crops(), "other")
    with pytest.raises(ValueError, match="Invalid overlap filtering strategy"):
        _run([oriented(IN_LEFT, image=LEFT)], "other")


# T3: oriented input.


def test_tilted_box_moves_into_the_reference_image() -> None:
    # given: 120 x 40 px at 30 degrees around (100, 100) of the left crop
    source = oriented(IN_LEFT, image=LEFT)

    # when
    result = _run([source], "none")

    # then: around (200, 150) of the image, the corners of the plan's box
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [TILTED_CORNERS], atol=1e-4)
    np.testing.assert_allclose(
        serialized_boxes(result), [[200.0, 150.0, 120.0, 40.0, 30.0]], atol=1e-9
    )
    (row,) = serialized_rows(result)
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert (row["detection_id"], row["parent_id"]) == ("a", "image")
    assert row["confidence"] == pytest.approx(0.9)


def test_output_describes_the_reference_image_not_the_crop() -> None:
    # given
    source = oriented(IN_LEFT, image=LEFT)
    assert header_of(source)["image_dimensions"] == [200, 200]
    assert header_of(source)["parent_coordinates"] == [100, 50]

    # when
    result = _run([source], "none")

    # then
    header = header_of(result)
    assert header["image_dimensions"] == [HEIGHT, WIDTH]
    assert (header["parent_id"], header["root_parent_id"]) == ("image", "image")
    assert header["parent_coordinates"] == [0, 0]
    assert header["root_parent_coordinates"] == [0, 0]
    assert header["parent_dimensions"] == [HEIGHT, WIDTH]
    assert header["root_parent_dimensions"] == [HEIGHT, WIDTH]
    assert header["class_heading"] == CLASS_HEADING
    assert [str(value) for value in stored(result, "prediction_type")] == [
        "oriented-object-detection"
    ]


def test_output_carries_the_source_mapping_of_the_reference_image() -> None:
    # given: the reference image is a half-size copy of an 800 x 600 px source
    reference = downscaled_reference_image()
    left = crop_of(reference, 100, 50, 200, 200)
    right = crop_of(reference, 150, 50, 200, 200)
    in_crop = source_mapping(oriented(IN_LEFT, image=left))
    assert in_crop["perspective_transform"] == pytest.approx(
        [0.5, 0.0, -100.0, 0.0, 0.5, -50.0, 0.0, 0.0, 1.0]
    )

    # when
    result = checked(
        V2.DetectionsStitchBlockV2().run(
            reference_image=reference,
            predictions=[
                oriented(IN_LEFT, image=left),
                oriented(AGAIN_IN_RIGHT, image=right),
            ],
            overlap_filtering_strategy="nms",
            iou_threshold=0.5,
        )["predictions"]
    )

    # then: the mapping of a prediction made on the reference image itself
    assert source_mapping(result) == source_mapping(oriented(image=reference))
    assert source_mapping(result) == {
        "image": {"height": HEIGHT, "width": WIDTH},
        "original_image": {"height": 2 * HEIGHT, "width": 2 * WIDTH},
        "perspective_transform": [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
    }
    np.testing.assert_allclose(
        serialized_boxes(result), [[200.0, 150.0, 120.0, 40.0, 30.0]], atol=1e-9
    )


def test_two_crossing_boxes_survive_nms_because_overlap_is_oriented() -> None:
    # given: two 120 x 40 px boxes crossing at 60 degrees. They share a rhombus
    # of 40 * 40 / sin 60 = 1847.5 px2, so their overlap is
    # 1847.5 / (2 * 4800 - 1847.5) = 0.238, while their upright bounds are equal.
    predictions = lambda: [
        oriented(IN_LEFT, image=LEFT),
        oriented(CROSSING_IN_RIGHT, image=RIGHT),
    ]
    moved = _run(predictions(), "none")
    corners = native_corners(moved)
    assert oriented_iou(corners[:1], corners[1:])[0, 0] == pytest.approx(
        1600 / np.sin(np.radians(60)) / (9600 - 1600 / np.sin(np.radians(60)))
    )
    bounds = np.array([[138.0385, 102.6795, 261.9615, 197.3205]] * 2)
    assert sv.box_iou_batch(bounds[:1], bounds[1:])[0, 0] == pytest.approx(1.0)

    # when
    kept = _run(predictions(), "nms", iou_threshold=0.3)
    reduced = _run(predictions(), "nms", iou_threshold=0.2)

    # then: 0.238 is below 0.3 and above 0.2
    assert_native_invariants(kept)
    assert [row["detection_id"] for row in serialized_rows(kept)] == ["a", "b"]
    assert_native_invariants(reduced)
    assert [row["detection_id"] for row in serialized_rows(reduced)] == ["a"]


@pytest.mark.parametrize("more_confident_first", [True, False])
def test_box_found_twice_is_reduced_to_its_most_confident_copy(
    more_confident_first: bool,
) -> None:
    # given: the same box in two crops, 2 px apart in the image
    predictions = [
        oriented(IN_LEFT, image=LEFT),
        oriented(AGAIN_IN_RIGHT, image=RIGHT),
    ]
    if not more_confident_first:
        predictions.reverse()

    # when
    result = _run(predictions, "nms", iou_threshold=0.5)

    # then
    assert_native_invariants(result)
    (row,) = serialized_rows(result)
    assert (row["detection_id"], row["confidence"]) == ("a", pytest.approx(0.9))
    np.testing.assert_allclose(
        serialized_boxes(result), [[200.0, 150.0, 120.0, 40.0, 30.0]], atol=1e-9
    )


def test_nms_compares_boxes_of_one_class_only() -> None:
    # given: the copy in the right crop is of another class
    other = {**AGAIN_IN_RIGHT, "class": "pallet", "class_id": 1, "heading": False}
    predictions = [oriented(IN_LEFT, image=LEFT), oriented(other, image=RIGHT)]

    # when
    result = _run(predictions, "nms", iou_threshold=0.5)

    # then
    assert_native_invariants(result)
    assert [row["class"] for row in serialized_rows(result)] == ["forklift", "pallet"]


def test_without_filtering_every_row_is_kept_in_crop_order() -> None:
    # when
    result = _run(
        [oriented(IN_LEFT, image=LEFT), oriented(AGAIN_IN_RIGHT, image=RIGHT)], "none"
    )

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(
        serialized_boxes(result),
        [[200.0, 150.0, 120.0, 40.0, 30.0], [202.0, 150.0, 120.0, 40.0, 30.0]],
        atol=1e-9,
    )
    assert [row["detection_id"] for row in serialized_rows(result)] == ["a", "b"]


@pytest.mark.parametrize("strategy,expected", [("none", ["a", "b"]), ("nms", ["a"])])
def test_kept_rows_still_name_their_source_detection(
    strategy: str, expected: list
) -> None:
    # given: grown boxes; each names the detection it grew from
    predictions = [
        grown(oriented(IN_LEFT, image=LEFT)),
        grown(oriented(AGAIN_IN_RIGHT, image=RIGHT)),
    ]

    # when
    result = _run(predictions, strategy, iou_threshold=0.5)

    # then: NMS drops a row and merges none; a kept row keeps its source
    assert [row["parent_id"] for row in serialized_rows(result)] == expected


@pytest.mark.parametrize("raw_first", [True, False])
def test_crop_with_grown_rows_stitches_with_a_crop_without_them(
    raw_first: bool,
) -> None:
    # given: the left crop holds a model row only; the right crop holds a
    # model row and its grown copy, joined as Detections Combine v1 does
    combine = block_module("transformations.detections_combine.v1")
    raw_right = oriented(AGAIN_IN_RIGHT, image=RIGHT)
    with_grown = combine.DetectionsCombineBlockV1().run(
        prediction_one=raw_right, prediction_two=grown(raw_right)
    )["predictions"]
    predictions = [oriented(IN_LEFT, image=LEFT), with_grown]
    if not raw_first:
        predictions.reverse()

    # when
    result = _run(predictions, "none")

    # then: no row is lost; the grown row names its source, the model rows the frame
    parents = [row["parent_id"] for row in serialized_rows(result)]
    assert parents == (
        ["image", "image", "b"] if raw_first else ["image", "b", "image"]
    )


# Finding R14 for this block: crops whose rows differ in the values a block
# added (a tracker id, an area, a velocity). Oriented detections read from
# Workflow JSON keep these values, so one crop can state a value that another
# crop lacks. Before, `sv.Detections.merge` refused such crops.

# A value that a row may lack: the rows of the other crop are written without it.
A_ROW_MAY_LACK = [("area_px", 200.0), ("time_in_zone", 1.5)]
# A value stated in every row or in none: it is left out when a crop lacks it.
# A tracker id is such a value: the tracking blocks only check whether a
# prediction has tracker ids, so tracked and untracked crops give an untracked
# output.
EVERY_ROW_OR_NONE = [
    ("tracker_id", 3),
    ("velocity", [1.0, 2.0]),
    ("nearest_target_distance", 4.0),
]


def _crops_where_one_states(
    key: str, value: Union[int, float, List[float]], stated_by: str
) -> list:
    stated = {key: value}
    return [
        oriented(dict(IN_LEFT, **(stated if stated_by == "left" else {})), image=LEFT),
        oriented(
            dict(AGAIN_IN_RIGHT, **(stated if stated_by == "right" else {})),
            image=RIGHT,
        ),
    ]


def _values(result: Any, key: str) -> list:
    return [row.get(key, "no key") for row in serialized_rows(result)]


@pytest.mark.parametrize("stated_by", ["left", "right"])
@pytest.mark.parametrize("key,value", A_ROW_MAY_LACK)
def test_crops_stitch_when_one_states_a_value_that_a_row_may_lack(
    key: str, value: Union[int, float, List[float]], stated_by: str
) -> None:
    # when
    result = _run(_crops_where_one_states(key, value, stated_by), "none")

    # then: both rows are kept; the value stays with the row that has it
    assert [row["detection_id"] for row in serialized_rows(result)] == ["a", "b"]
    assert _values(result, key) == (
        [value, "no key"] if stated_by == "left" else ["no key", value]
    )
    np.testing.assert_allclose(
        serialized_boxes(result),
        [[200.0, 150.0, 120.0, 40.0, 30.0], [202.0, 150.0, 120.0, 40.0, 30.0]],
        atol=1e-9,
    )


@pytest.mark.parametrize("stated_by", ["left", "right"])
@pytest.mark.parametrize("key,value", EVERY_ROW_OR_NONE)
def test_crops_stitch_when_one_states_a_value_of_every_row_or_none(
    key: str, value: Union[int, float, List[float]], stated_by: str
) -> None:
    # when
    result = _run(_crops_where_one_states(key, value, stated_by), "none")

    # then: both rows are kept. No value is made up for the other row, so
    # the output states the value in no row.
    assert [row["detection_id"] for row in serialized_rows(result)] == ["a", "b"]
    assert _values(result, key) == ["no key", "no key"]


@pytest.mark.parametrize("key,value", A_ROW_MAY_LACK + EVERY_ROW_OR_NONE)
def test_crops_that_state_the_same_optional_value_keep_it(
    key: str, value: Union[int, float, List[float]]
) -> None:
    # given
    predictions = [
        oriented(dict(IN_LEFT, **{key: value}), image=LEFT),
        oriented(dict(AGAIN_IN_RIGHT, **{key: value}), image=RIGHT),
    ]

    # when
    result = _run(predictions, "none")

    # then
    assert _values(result, key) == [value, value]


@pytest.mark.parametrize("kept", ["left", "right"])
def test_nms_keeps_the_tracker_id_of_the_row_it_keeps(kept: str) -> None:
    # given: the same box in both crops; both crops state tracker ids
    predictions = [
        oriented(
            dict(IN_LEFT, tracker_id=3, confidence=0.9 if kept == "left" else 0.7),
            image=LEFT,
        ),
        oriented(dict(AGAIN_IN_RIGHT, tracker_id=7), image=RIGHT),
    ]

    # when: the more confident row is kept
    result = _run(predictions, "nms", iou_threshold=0.5)

    # then
    assert [row["detection_id"] for row in serialized_rows(result)] == [
        "a" if kept == "left" else "b"
    ]
    assert _values(result, "tracker_id") == [3 if kept == "left" else 7]


@pytest.mark.parametrize("stated_by", ["left", "right"])
def test_nms_keeps_no_tracker_id_when_only_one_crop_is_tracked(stated_by: str) -> None:
    # given: the same box in both crops; only one crop states tracker ids
    predictions = _crops_where_one_states("tracker_id", 3, stated_by)

    # when: the more confident row of the left crop is kept
    result = _run(predictions, "nms", iou_threshold=0.5)

    # then: the output is untracked, also when the kept row came in with an id
    assert [row["detection_id"] for row in serialized_rows(result)] == ["a"]
    assert _values(result, "tracker_id") == ["no key"]


@pytest.mark.parametrize("strategy", ["none", "nms"])
@pytest.mark.parametrize("stated_by", ["left", "right"])
def test_tracked_and_untracked_crops_give_the_output_of_untracked_crops(
    stated_by: str, strategy: str
) -> None:
    # given
    untracked = [oriented(IN_LEFT, image=LEFT), oriented(AGAIN_IN_RIGHT, image=RIGHT)]
    mixed = _crops_where_one_states("tracker_id", 3, stated_by)

    # when
    result = _run(mixed, strategy, iou_threshold=0.5)
    expected = _run(untracked, strategy, iou_threshold=0.5)

    # then: no row has a tracker id, and nothing else differs
    assert len(result) == (2 if strategy == "none" else 1)
    assert set(_values(result, "tracker_id")) == {"no key"}
    assert serialise_native_obb(result) == serialise_native_obb(expected)


def test_tracked_crops_keep_the_tracker_id_of_every_row() -> None:
    # given: every row of both crops states a tracker id
    predictions = [
        oriented(dict(IN_LEFT, tracker_id=3), image=LEFT),
        oriented(
            dict(AGAIN_IN_RIGHT, tracker_id=7),
            dict(CROSSING_IN_RIGHT, tracker_id=8, detection_id="c"),
            image=RIGHT,
        ),
    ]

    # when
    result = _run(predictions, "none")

    # then
    assert [row["detection_id"] for row in serialized_rows(result)] == ["a", "b", "c"]
    assert _values(result, "tracker_id") == [3, 7, 8]


@pytest.mark.parametrize("empty_first", [True, False])
def test_empty_crop_next_to_a_crop_with_optional_values(empty_first: bool) -> None:
    # given
    predictions = [
        oriented(image=LEFT),
        oriented(dict(AGAIN_IN_RIGHT, tracker_id=3, area_px=200.0), image=RIGHT),
    ]
    if not empty_first:
        predictions.reverse()

    # when
    result = _run(predictions, "none")

    # then
    (row,) = serialized_rows(result)
    assert (row["detection_id"], row["tracker_id"], row["area_px"]) == ("b", 3, 200.0)


def test_stitched_crops_with_different_optional_values_survive_workflow_json() -> None:
    # given: the left crop states a tracker id, the right crop an area
    predictions = [
        oriented(dict(IN_LEFT, tracker_id=3), image=LEFT),
        oriented(dict(AGAIN_IN_RIGHT, area_px=200.0), image=RIGHT),
    ]
    result = _run(predictions, "none")

    # when: the output is written as Workflow JSON and read back
    saved = json.loads(json.dumps(serialise_native_obb(result)))
    replayed = deserialize_native_obb("predictions", saved)

    # then: the area stays with its row; the output is untracked, because
    # the right crop has no tracker ids
    assert_native_invariants(replayed)
    for detections in (result, replayed):
        assert _values(detections, "tracker_id") == ["no key", "no key"]
        assert _values(detections, "area_px") == ["no key", 200.0]


def test_stitched_tracked_crops_survive_workflow_json() -> None:
    # given: both crops state tracker ids
    predictions = [
        oriented(dict(IN_LEFT, tracker_id=3), image=LEFT),
        oriented(dict(AGAIN_IN_RIGHT, tracker_id=7), image=RIGHT),
    ]
    result = _run(predictions, "none")

    # when: the output is written as Workflow JSON and read back
    saved = json.loads(json.dumps(serialise_native_obb(result)))
    replayed = deserialize_native_obb("predictions", saved)

    # then
    assert_native_invariants(replayed)
    for detections in (result, replayed):
        assert _values(detections, "tracker_id") == [3, 7]


@pytest.mark.parametrize("empty", [False, True])
def test_merge_mode_rejects_oriented_detections(empty: bool) -> None:
    # given
    rows = [] if empty else [IN_LEFT]

    # when
    with pytest.raises(RuntimeInputError, match="'nmm'"):
        _run([oriented(*rows, image=LEFT)], "nmm")


@pytest.mark.parametrize("strategy", ["none", "nms"])
def test_empty_crops_give_an_empty_prediction_of_the_reference_image(
    strategy: str,
) -> None:
    # when
    result = _run([oriented(image=LEFT), oriented(image=RIGHT)], strategy)

    # then
    assert len(result) == 0
    assert_native_invariants(result)
    assert header_of(result)["image_dimensions"] == [HEIGHT, WIDTH]
    assert header_of(result)["parent_coordinates"] == [0, 0]
    assert header_of(result)["class_heading"] == CLASS_HEADING


@pytest.mark.parametrize("empty_first", [True, False])
def test_empty_crop_next_to_a_crop_with_a_box(empty_first: bool) -> None:
    # given
    predictions = [oriented(image=RIGHT), oriented(IN_LEFT, image=LEFT)]
    if not empty_first:
        predictions.reverse()

    # when
    result = _run(predictions, "nms")

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [TILTED_CORNERS], atol=1e-4)
    assert header_of(result)["image_dimensions"] == [HEIGHT, WIDTH]


def test_bare_empty_prediction_of_a_crop_is_skipped() -> None:
    # given: an older block answered the empty right crop with a prediction
    # that has no rows and no header
    predictions = [carrier(sv.Detections.empty()), oriented(IN_LEFT, image=LEFT)]

    # when
    result = _run(predictions, "nms")

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [TILTED_CORNERS], atol=1e-4)


def test_oriented_and_ordinary_detections_cannot_be_stitched_together() -> None:
    # given
    predictions = [oriented(IN_LEFT, image=LEFT), _upright_crops()[1]]

    # when
    with pytest.raises(RuntimeInputError, match="another kind"):
        _run(predictions, "nms")


def _without_type_and_inference_id(prediction: Any) -> Any:
    """Drop the two columns, as in a carrier built by hand without them."""
    keys = ("prediction_type", "inference_id")
    if isinstance(prediction, sv.Detections):
        for key in keys:
            del prediction.data[key]
        return prediction
    return replace(
        prediction,
        image_metadata={
            key: value
            for key, value in prediction.image_metadata.items()
            if key not in keys
        },
        bboxes_metadata=[
            {key: value for key, value in entry.items() if key not in keys}
            for entry in prediction.bboxes_metadata
        ],
    )


@pytest.mark.parametrize("missing_first", [True, False])
def test_prediction_without_type_and_inference_id_stitches_with_one_that_has_them(
    missing_first: bool,
) -> None:
    # given
    complete = oriented(IN_LEFT, image=LEFT)
    bare = _without_type_and_inference_id(oriented(AGAIN_IN_RIGHT, image=RIGHT))
    predictions = [bare, complete] if missing_first else [complete, bare]

    # when
    result = _run(predictions, "none")

    # then: every row states both; the bare row got a new inference id
    assert_native_invariants(result)
    assert len(result) == 2
    assert [str(value) for value in stored(result, "prediction_type")] == [
        "oriented-object-detection"
    ] * 2
    inference_ids = [str(value) for value in stored(result, "inference_id")]
    assert all(inference_ids) and len(set(inference_ids)) == 2
    assert str(stored(complete, "inference_id")[0]) in inference_ids


def test_class_tables_of_the_crops_are_combined() -> None:
    # given: two models that know different classes
    predictions = [
        oriented(IN_LEFT, image=LEFT, class_heading={"forklift": True}),
        oriented(image=RIGHT, class_heading={"reach truck": True, "crate": False}),
    ]

    # when
    result = _run(predictions, "nms")

    # then
    assert_native_invariants(result)
    assert header_of(result)["class_heading"] == {
        "forklift": True,
        "reach truck": True,
        "crate": False,
    }


def test_crops_that_disagree_on_a_front_are_rejected() -> None:
    # given
    other = {**AGAIN_IN_RIGHT, "heading": False}
    predictions = [
        oriented(IN_LEFT, image=LEFT, class_heading={"forklift": True}),
        oriented(other, image=RIGHT, class_heading={"forklift": False}),
    ]

    # when
    with pytest.raises(RuntimeInputError, match="'forklift'"):
        _run(predictions, "none")


def test_quadrilateral_is_moved_as_it_is() -> None:
    # given: a trapezoid left by a perspective warp, in the left crop
    corners = np.array([[10.0, 20.0], [110.0, 30.0], [110.0, 70.0], [10.0, 80.0]])
    source = oriented(quadrilateral(corners.tolist()), image=LEFT)

    # when
    result = _run([source], "nms")

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [corners + [100.0, 50.0]])
    assert serialized_rows(result)[0]["geometry_type"] == "quadrilateral"


def test_scaled_oriented_prediction_is_rejected_as_in_v1() -> None:
    # given
    source = oriented(IN_LEFT, image=LEFT)
    header_of(source)["scaling_relative_to_parent"] = 0.5

    # when
    with pytest.raises(ValueError, match="Scaled bounding boxes"):
        _run([source], "none")


def test_input_predictions_are_not_modified() -> None:
    # given
    source = oriented(IN_LEFT, image=LEFT)
    before = native_corners(source)

    # when
    _run([source, oriented(AGAIN_IN_RIGHT, image=RIGHT)], "nms")

    # then
    np.testing.assert_array_equal(native_corners(source), before)
    assert header_of(source)["image_dimensions"] == [200, 200]
    assert header_of(source)["parent_coordinates"] == [100, 50]
    assert_native_invariants(source)


# T4: inside a workflow.


PARENT_ORIGIN = {"offset_x": 0, "offset_y": 0, "width": WIDTH, "height": HEIGHT}
CROP_ZONES = {
    "image": {"width": WIDTH, "height": HEIGHT},
    "predictions": [
        {
            "x": 200.0 + shift,
            "y": 150.0,
            "width": 200.0,
            "height": 200.0,
            "confidence": 0.9,
            "class": "zone",
            "class_id": 0,
            "detection_id": f"zone-{index}",
            "parent_origin": PARENT_ORIGIN,
            "root_parent_origin": PARENT_ORIGIN,
        }
        for index, shift in enumerate((0.0, 50.0))
    ],
}


def _workflow(strategy: str) -> dict:
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "zones",
                "kind": ["object_detection_prediction"],
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "crop",
                "images": "$inputs.image",
                "predictions": "$inputs.zones",
            },
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "model",
                "images": "$steps.crop.crops",
                "model_id": "forklifts/1",
            },
            {
                "type": "roboflow_core/detections_stitch@v2",
                "name": "stitch",
                "reference_image": "$inputs.image",
                "predictions": "$steps.model.predictions",
                "overlap_filtering_strategy": strategy,
                "iou_threshold": 0.5,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.stitch.predictions",
            }
        ],
    }


@pytest.mark.parametrize(
    "strategy,expected_ids", [("none", ["a", "b"]), ("nms", ["a"])]
)
def test_block_runs_in_a_workflow_behind_an_oriented_model_on_crops(
    strategy: str, expected_ids: list
) -> None:
    # given: the image is cropped at (100, 50) and (150, 50); the model finds
    # the same forklift in both crops
    model_manager = FixtureModelManager(
        lambda width, height, index: [IN_LEFT] if index == 0 else [AGAIN_IN_RIGHT]
    )

    # when
    (result,) = run_workflow(
        _workflow(strategy),
        {
            "image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)],
            "zones": [CROP_ZONES],
        },
        model_manager,
    )

    # then
    result = result["result"]
    assert result["task_type"] == "oriented-object-detection"
    assert result["image"] == {"width": WIDTH, "height": HEIGHT}
    assert result["class_heading"] == CLASS_HEADING
    assert [row["detection_id"] for row in result["predictions"]] == expected_ids
    assert result["predictions"][0]["obb"] == pytest.approx(
        [200.0, 150.0, 120.0, 40.0, np.radians(30)]
    )
    assert result["predictions"][0]["heading"] is True


# Finding R14 through the Execution Engine: the predictions of the crops are a
# Workflow input (JSON written by an earlier run), where the rows of one crop
# hold a value that the rows of the other crop lack.


def _crop_json(index: int, **values: Any) -> dict:
    """Build Workflow JSON of one 200 x 200 px crop at (100 + 50 * index, 50).

    Its two boxes are at (50, 50) and (120, 50) of the crop. Every row states
    the crop and the image it was cut from, and ``values`` on top.
    """
    offset_x = 100 + 50 * index
    crop = {"offset_x": offset_x, "offset_y": 50, "width": WIDTH, "height": HEIGHT}
    rows = [
        {
            **box(x, 50.0, 20.0, 10.0, 30.0, detection_id=f"crop{index}-{row}"),
            "parent_id": f"crop-{index}",
            "parent_origin": crop,
            "root_parent_id": "image",
            "root_parent_origin": crop,
            **values,
        }
        for row, x in enumerate((50.0, 120.0))
    ]
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": 200, "height": 200},
        "class_heading": dict(CLASS_HEADING),
        "predictions": rows,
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


def _stitch_json_crops(crops: list, behind_a_filter: bool) -> dict:
    """Stitch crop predictions given as a Workflow input with Detections Stitch v2."""
    steps = []
    source = "$inputs.crops"
    if behind_a_filter:
        steps.append(
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "keep_all",
                "predictions": "$inputs.crops",
                "operations": KEEP_ALL,
            }
        )
        source = "$steps.keep_all.predictions"
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "crops",
                "kind": [ORIENTED_KIND],
                "dimensionality": 2,
            },
        ],
        "steps": [
            *steps,
            {
                "type": "roboflow_core/detections_stitch@v2",
                "name": "stitch",
                "reference_image": "$inputs.image",
                "predictions": source,
                "overlap_filtering_strategy": "none",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.stitch.predictions",
            }
        ],
    }
    (result,) = run_workflow(
        definition,
        {"image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)], "crops": [crops]},
    )
    return result["result"]


@pytest.mark.parametrize("behind_a_filter", [True, False])
@pytest.mark.parametrize("stated_by", [0, 1])
@pytest.mark.parametrize("key,value", A_ROW_MAY_LACK + EVERY_ROW_OR_NONE)
def test_workflow_stitches_json_crops_where_one_states_an_optional_value(
    key: str,
    value: Union[int, float, List[float]],
    stated_by: int,
    behind_a_filter: bool,
) -> None:
    # given
    crops = [
        _crop_json(index, **({key: value} if index == stated_by else {}))
        for index in (0, 1)
    ]

    # when
    result = _stitch_json_crops(crops, behind_a_filter)

    # then: four boxes in the image; the boxes of the second crop are 50 px
    # further right
    rows = result["predictions"]
    assert [row["detection_id"] for row in rows] == [
        "crop0-0",
        "crop0-1",
        "crop1-0",
        "crop1-1",
    ]
    assert [row["obb"][0] for row in rows] == pytest.approx(
        [150.0, 220.0, 200.0, 270.0]
    )
    # and a value stays with its rows, or is left out when it must be stated
    # in every row
    kept = [value if index // 2 == stated_by else "no key" for index in range(4)]
    assert [row.get(key, "no key") for row in rows] == (
        kept if (key, value) in A_ROW_MAY_LACK else ["no key"] * 4
    )
    # and the output is a valid Workflow input again
    assert_native_invariants(deserialize_native_obb("crops", result))


def _replay_as_workflow_input(prediction: dict) -> dict:
    """Give stitched JSON to a second workflow as its input and return its output."""
    definition = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "predictions",
                "kind": [ORIENTED_KIND],
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "keep_all",
                "predictions": "$inputs.predictions",
                "operations": KEEP_ALL,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.keep_all.predictions",
            }
        ],
    }
    (result,) = run_workflow(definition, {"predictions": [prediction]})
    return result["result"]


@pytest.mark.parametrize("behind_a_filter", [True, False])
@pytest.mark.parametrize("tracked", [(0,), (1,), (0, 1)])
def test_workflow_output_of_tracked_and_untracked_crops_is_a_workflow_input_again(
    tracked: tuple, behind_a_filter: bool
) -> None:
    # given: crop `index` states the tracker ids 10 * index + 1 and 10 * index + 2
    crops = [_crop_json(index) for index in (0, 1)]
    for index in tracked:
        for row, detection in enumerate(crops[index]["predictions"]):
            detection["tracker_id"] = 10 * index + row + 1

    # when: the stitched JSON is the input of a second workflow
    result = _stitch_json_crops(crops, behind_a_filter)
    replayed = _replay_as_workflow_input(json.loads(json.dumps(result)))

    # then: the tracker ids are kept only when both crops state them
    expected = [1, 2, 11, 12] if tracked == (0, 1) else ["no key"] * 4
    for output in (result, replayed):
        assert [row["detection_id"] for row in output["predictions"]] == [
            "crop0-0",
            "crop0-1",
            "crop1-0",
            "crop1-1",
        ]
        assert [
            row.get("tracker_id", "no key") for row in output["predictions"]
        ] == expected
    # and the second workflow changed no row (the box up to rounding)
    for row, row_again in zip(result["predictions"], replayed["predictions"]):
        assert row_again.pop("obb") == pytest.approx(row.pop("obb"))
        assert row_again == row


# T5: manifest.


def test_manifest_parses_the_new_type_only() -> None:
    # given
    raw = {
        "type": "roboflow_core/detections_stitch@v2",
        "name": "stitch",
        "reference_image": "$inputs.image",
        "predictions": "$steps.model.predictions",
    }

    # when
    manifest = V2.BlockManifest.model_validate(raw)

    # then
    assert manifest.type == "roboflow_core/detections_stitch@v2"
    assert manifest.overlap_filtering_strategy == "nms"
    assert manifest.iou_threshold == 0.3
    with pytest.raises(ValidationError):
        V2.BlockManifest.model_validate(
            {**raw, "type": "roboflow_core/detections_stitch@v1"}
        )


def test_manifest_declares_oriented_detections_on_input_and_output() -> None:
    # given
    expected = [
        "object_detection_prediction",
        ORIENTED_KIND,
        "instance_segmentation_prediction",
    ]

    # then: the kinds of v1 in their order, plus the oriented kind
    assert input_kinds(V2.BlockManifest, "predictions") == expected
    assert output_kinds(V2.BlockManifest, "predictions") == expected
    assert [o.name for o in V2.BlockManifest.describe_outputs()] == ["predictions"]
    assert input_kinds(V1.BlockManifest, "predictions") == [
        kind for kind in expected if kind != ORIENTED_KIND
    ]
    assert V2.BlockManifest.model_json_schema()["version"] == "v2"
    assert V2.BlockManifest.get_input_dimensionality_offsets() == {"predictions": 1}
    assert V2.BlockManifest.get_dimensionality_reference_property() == (
        "reference_image"
    )


def test_manifest_is_the_same_in_both_representations() -> None:
    # given
    numpy_manifest, tensor_manifest = both_manifests("fusion.detections_stitch.v2")

    # then
    assert list(numpy_manifest.model_fields) == list(tensor_manifest.model_fields)
    for read in (input_kinds, output_kinds):
        assert read(numpy_manifest, "predictions") == read(
            tensor_manifest, "predictions"
        )
