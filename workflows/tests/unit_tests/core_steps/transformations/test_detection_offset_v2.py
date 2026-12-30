"""Detection Offset v2: upright input as v1, oriented boxes grown along their axes."""

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.oriented import (
    native_corners,
)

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
    fixed_uuids,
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

V1 = block_module("transformations.detection_offset.v1")
V2 = block_module("transformations.detection_offset.v2")


def _run(predictions, offset_width=20, offset_height=10, units="Pixels"):
    (result,) = V2.DetectionOffsetBlockV2().run(
        predictions=[predictions],
        offset_width=offset_width,
        offset_height=offset_height,
        units=units,
    )
    return checked(result["predictions"])


def _boxes():
    # One box inside the image, one with fractional coordinates touching the
    # right and bottom borders, one in the top-left corner (clamped by v1).
    return upright(
        [[10, 20, 110, 220], [150.5, 60.25, 399, 299], [0, 0, 30, 40]],
        class_id=[0, 1, 0],
        class_names=["car", "bus", "car"],
    )


def _masked_boxes():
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
