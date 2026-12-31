"""Detections Merge v3: upright input as v2, oriented boxes into one rotated box."""

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.oriented import (
    native_corners,
)
from roboflow_workflows.errors import RuntimeInputError

from tests.unit_tests.core_steps._oriented_geometry_writers import (
    CLASS_HEADING,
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
    fixed_uuids,
    grown,
    header_of,
    input_kinds,
    numbers,
    oriented,
    output_kinds,
    quadrilateral,
    response,
    run_workflow,
    serialized_boxes,
    serialized_rows,
    stored,
    upright,
)
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

V2 = block_module("transformations.detections_merge.v2")
V3 = block_module("transformations.detections_merge.v3")

# The tilted box moved by 100 px along its own front axis.
FURTHER = box(
    200.0 + 100 * COS_30,
    150.0 + 100 * SIN_30,
    120.0,
    40.0,
    30.0,
    confidence=0.6,
    detection_id="forklift-1",
)
# The tilted box turned the other way around the same centre.
CROSSING = box(200.0, 150.0, 120.0, 40.0, -30.0, confidence=0.7, detection_id="x")


def _run(predictions: Any, **arguments: Any) -> Any:
    result = V3.DetectionsMergeBlockV3().run(predictions=predictions, **arguments)
    return checked(result["predictions"])


UPRIGHT_INPUTS = {
    "three boxes": lambda: carrier(
        upright([[10, 20, 110, 220], [150.5, 60.25, 399, 299], [0, 0, 30, 40]])
    ),
    "one box": lambda: carrier(upright([[10, 20, 110, 220]])),
    "no boxes": lambda: carrier(upright([])),
    "no prediction": lambda: None,
}


# T2: upright input gives the output of v2.


@pytest.mark.parametrize("fixture", sorted(UPRIGHT_INPUTS))
@pytest.mark.parametrize("arguments", [{}, {"class_name": "group"}])
def test_upright_input_gives_the_output_of_v2(fixture: str, arguments: dict) -> None:
    # when
    with fixed_uuids():
        expected = V2.DetectionsMergeBlockV2().run(
            predictions=UPRIGHT_INPUTS[fixture](), **arguments
        )
    with fixed_uuids():
        result = V3.DetectionsMergeBlockV3().run(
            predictions=UPRIGHT_INPUTS[fixture](), **arguments
        )

    # then
    assert_identical(result, expected)


# T3: oriented input.


def test_two_boxes_in_a_row_merge_into_the_rotated_box_around_both() -> None:
    # given: two 120 x 40 px boxes at 30 degrees, 100 px apart along their front
    source = oriented(TILTED, FURTHER)

    # when
    result = _run(source)

    # then: 220 x 40 px at 30 degrees, centred halfway between the two centres
    assert_native_invariants(result)
    np.testing.assert_allclose(
        serialized_boxes(result),
        [[200.0 + 50 * COS_30, 150.0 + 50 * SIN_30, 220.0, 40.0, 30.0]],
        atol=1e-6,
    )
    (row,) = serialized_rows(result)
    assert (row["class"], row["class_id"], row["heading"]) == (
        "merged_detection",
        0,
        False,
    )
    assert row["confidence"] == pytest.approx(0.6)
    assert row["detection_id"] not in {"forklift-0", "forklift-1"}
    assert len(row["detection_id"]) == 36


def test_merged_box_differs_from_the_upright_union_of_the_bounds() -> None:
    # given
    source = oriented(TILTED, FURTHER)

    # when
    result = _run(source)
    upright_union = V2.DetectionsMergeBlockV2().run(
        predictions=carrier(upright(numbers(source.xyxy)))
    )["predictions"]

    # then: the union of the bounds spans 210.5 x 144.6 px
    np.testing.assert_allclose(
        numbers(upright_union.xyxy),
        [[138.0385, 102.6795, 348.5641, 247.3205]],
        atol=1e-3,
    )
    # the bounds of the rotated box around both are those same numbers, because
    # every corner of the result is a corner of a member
    np.testing.assert_allclose(
        numbers(result.xyxy), numbers(upright_union.xyxy), atol=1e-3
    )
    # but the box itself covers 220 * 40 = 8800 px2, not 210.5 * 144.6 = 30451
    width, height = serialized_boxes(result)[0, 2:4]
    assert width * height == pytest.approx(8800.0)


def test_two_crossing_boxes_merge_into_the_smallest_rectangle_around_both() -> None:
    # given: the same box at +30 and at -30 degrees around one centre
    source = oriented(TILTED, CROSSING)

    # when
    result = _run(source)

    # then: both reach 60 cos 30 + 20 sin 30 = 61.96 px sideways and
    # 60 sin 30 + 20 cos 30 = 47.32 px up and down. That upright rectangle
    # (11728 px2) is smaller than the one along either box (120 x 123.9 px).
    assert_native_invariants(result)
    np.testing.assert_allclose(
        serialized_boxes(result),
        [
            [
                200.0,
                150.0,
                2 * (60 * COS_30 + 20 * SIN_30),
                2 * (60 * SIN_30 + 20 * COS_30),
                0.0,
            ]
        ],
        atol=1e-6,
    )
    assert serialized_rows(result)[0]["confidence"] == pytest.approx(0.7)


def test_merged_prediction_keeps_the_frame_and_states_its_type() -> None:
    # given
    source = oriented(TILTED, FURTHER)

    # when
    result = _run(source, class_name="group")

    # then
    header = header_of(result)
    assert header["image_dimensions"] == [HEIGHT, WIDTH]
    assert header["parent_id"] == "image"
    assert header["root_parent_coordinates"] == [0, 0]
    # the classes of the model stay known; the new class has no front
    assert header["class_heading"] == {**CLASS_HEADING, "group": False}
    assert [str(value) for value in stored(result, "prediction_type")] == [
        "oriented-object-detection"
    ]
    # the inference id of the row whose confidence was kept
    assert stored(result, "inference_id") == stored(source, "inference_id")[1:]
    assert [str(value) for value in stored(result, "class_name")] == ["group"]


def test_single_box_is_kept_and_loses_its_front() -> None:
    # when
    result = _run(oriented(TILTED))

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [TILTED_CORNERS], atol=1e-4)
    (row,) = serialized_rows(result)
    assert (row["class"], row["heading"]) == ("merged_detection", False)
    assert row["confidence"] == pytest.approx(0.9)


@pytest.mark.parametrize("rows", [[TILTED, FURTHER], [TILTED]], ids=["two", "one"])
def test_merged_box_does_not_name_the_source_detection_of_a_member(
    rows: list,
) -> None:
    # given: grown boxes; each names the detection it grew from
    predictions = grown(oriented(*rows))

    # when
    result = _run(predictions)

    # then: the merged box is a new detection of the image
    (row,) = serialized_rows(result)
    assert row["parent_id"] == "image"


def test_single_quadrilateral_is_kept_as_it_is() -> None:
    # given: a trapezoid left by a perspective warp
    corners = [[100.0, 100.0], [200.0, 110.0], [200.0, 150.0], [100.0, 160.0]]

    # when
    result = _run(oriented(quadrilateral(corners)))

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [corners])
    assert serialized_rows(result)[0]["geometry_type"] == "quadrilateral"


def test_quadrilateral_and_box_merge_into_a_rectangle_around_both() -> None:
    # given: a trapezoid next to an upright 40 x 60 px box at (240, 130)
    corners = [[100.0, 100.0], [200.0, 110.0], [200.0, 150.0], [100.0, 160.0]]
    source = oriented(
        quadrilateral(corners), box(240.0, 130.0, 40.0, 60.0, 0.0, detection_id="b")
    )

    # when
    result = _run(source)

    # then: the smallest rectangle around all eight corners is upright,
    # 160 x 60 px around (180, 130)
    assert_native_invariants(result)
    np.testing.assert_allclose(
        serialized_boxes(result), [[180.0, 130.0, 160.0, 60.0, 0.0]], atol=1e-6
    )


def test_input_prediction_is_not_modified() -> None:
    # given
    source = oriented(TILTED, PALLET)

    # when
    _run(source)

    # then
    assert_native_invariants(source)
    assert len(source) == 2
    assert header_of(source)["class_heading"] == CLASS_HEADING


def test_empty_oriented_prediction_gives_an_empty_oriented_prediction() -> None:
    # when
    result = _run(oriented())

    # then: no merged row, so the class table is the one of the input
    assert len(result) == 0
    assert_native_invariants(result)
    assert header_of(result)["class_heading"] == CLASS_HEADING
    assert header_of(result)["image_dimensions"] == [HEIGHT, WIDTH]


def test_class_with_a_front_cannot_name_the_merged_box() -> None:
    # given: the model says that a forklift has a front; a merged box has none
    source = oriented(TILTED, FURTHER)

    # when
    with pytest.raises(RuntimeInputError, match="'forklift'"):
        _run(source, class_name="forklift")


def test_class_without_a_front_can_name_the_merged_box() -> None:
    # when
    result = _run(oriented(TILTED, FURTHER), class_name="pallet")

    # then
    assert_native_invariants(result)
    assert header_of(result)["class_heading"] == CLASS_HEADING
    assert serialized_rows(result)[0]["class"] == "pallet"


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
                "type": "roboflow_core/detections_merge@v3",
                "name": "merge",
                "predictions": "$inputs.predictions",
                "class_name": "group",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.merge.predictions",
            }
        ],
    }

    # when
    (first, second) = run_workflow(
        definition, {"predictions": [response([TILTED, FURTHER]), response([])]}
    )

    # then
    assert first["result"]["task_type"] == "oriented-object-detection"
    assert first["result"]["image"] == {"width": WIDTH, "height": HEIGHT}
    assert first["result"]["class_heading"] == {**CLASS_HEADING, "group": False}
    (row,) = first["result"]["predictions"]
    assert row["obb"] == pytest.approx(
        [200.0 + 50 * COS_30, 150.0 + 50 * SIN_30, 220.0, 40.0, np.radians(30)]
    )
    assert (row["class"], row["heading"]) == ("group", False)
    assert second["result"]["predictions"] == []
    assert second["result"]["task_type"] == "oriented-object-detection"


# T5: manifest.


def test_manifest_parses_the_new_type_only() -> None:
    # given
    raw = {
        "type": "roboflow_core/detections_merge@v3",
        "name": "merge",
        "predictions": "$steps.model.predictions",
    }

    # when
    manifest = V3.DetectionsMergeManifest.model_validate(raw)

    # then
    assert manifest.type == "roboflow_core/detections_merge@v3"
    assert manifest.class_name == "merged_detection"
    for other in (
        "roboflow_core/detections_merge@v1",
        "roboflow_core/detections_merge@v2",
    ):
        with pytest.raises(ValidationError):
            V3.DetectionsMergeManifest.model_validate({**raw, "type": other})


def test_manifest_declares_oriented_detections_on_input_and_output() -> None:
    # then: the kinds of v2 in their order, plus the oriented kind
    assert input_kinds(V3.DetectionsMergeManifest, "predictions") == [
        "object_detection_prediction",
        ORIENTED_KIND,
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
    ]
    assert input_kinds(V2.DetectionsMergeManifest, "predictions") == [
        "object_detection_prediction",
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
    ]
    assert output_kinds(V3.DetectionsMergeManifest, "predictions") == [
        "object_detection_prediction",
        ORIENTED_KIND,
    ]
    assert output_kinds(V2.DetectionsMergeManifest, "predictions") == [
        "object_detection_prediction"
    ]
    assert V3.DetectionsMergeManifest.model_json_schema()["version"] == "v3"
    assert V3.DetectionsMergeBlockV3.get_manifest() is V3.DetectionsMergeManifest


def test_manifest_is_the_same_in_both_representations() -> None:
    # given
    numpy_manifest, tensor_manifest = both_manifests(
        "transformations.detections_merge.v3", "DetectionsMergeManifest"
    )

    # then
    assert list(numpy_manifest.model_fields) == list(tensor_manifest.model_fields)
    for read in (input_kinds, output_kinds):
        assert read(numpy_manifest, "predictions") == read(
            tensor_manifest, "predictions"
        )
