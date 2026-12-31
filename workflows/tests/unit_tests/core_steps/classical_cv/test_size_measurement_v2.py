"""Size Measurement v2: v1 behaviour for ordinary detections, own sides for oriented ones.

Every test of the block itself runs for the NumPy block and for its tensor
sibling. The workflow tests follow ``ENABLE_TENSOR_DATA_REPRESENTATION``.
"""

from types import ModuleType
from typing import Dict, List, Optional, Tuple, Union, get_args

import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps import loader
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections
from tests.unit_tests.core_steps._oriented_measurement_inputs import (
    TILTED,
    TRAPEZOID,
    block_module,
    box_masks,
    filter_step,
    kind_names,
    oriented,
    oriented_payload,
    oriented_quadrilateral,
    run_oriented_workflow,
    upright,
)

BOTH_REPRESENTATIONS = pytest.mark.parametrize("tensor", [False, True])
DETECTION_KINDS = [
    "instance_segmentation_prediction",
    "object_detection_prediction",
    "oriented_object_detection_prediction",
]
# A reference object of 60 x 30 px that stands for 6 x 3 units: 0.1 unit per pixel.
REFERENCE = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, "pallet")
REFERENCE_DIMENSIONS = [6.0, 3.0]
REFERENCE_BOX = [[10, 10, 70, 40]]
OBJECT_BOXES = [[100, 100, 220, 140], [30, 150, 90, 270], [300, 20, 300, 80]]


def _v1(tensor: bool) -> ModuleType:
    return block_module("classical_cv.size_measurement.v1", tensor=tensor)


def _v2(tensor: bool) -> ModuleType:
    return block_module("classical_cv.size_measurement.v2", tensor=tensor)


def _run_v2(
    tensor: bool,
    reference: Union[list, sv.Detections, Detections, InstanceDetections],
    objects: Union[sv.Detections, Detections, InstanceDetections],
    dimensions: Union[str, Tuple[float, float], List[float]] = REFERENCE_DIMENSIONS,
) -> Optional[List[Optional[Dict[str, float]]]]:
    block = _v2(tensor).SizeMeasurementBlockV2()
    return block.run(reference, objects, dimensions)["dimensions"]


def _masks_with_one_empty() -> np.ndarray:
    masks = box_masks(OBJECT_BOXES[:2])
    masks[1] = False
    return masks


# name -> builder of (reference_predictions, object_predictions, reference_dimensions)
UPRIGHT_INPUTS = {
    "boxes": lambda tensor: (
        upright(REFERENCE_BOX, tensor=tensor),
        upright(OBJECT_BOXES, tensor=tensor),
        REFERENCE_DIMENSIONS,
    ),
    "most confident reference of several": lambda tensor: (
        upright(
            [[0, 0, 10, 10], [10, 10, 70, 40]], tensor=tensor, confidences=[0.2, 0.9]
        ),
        upright(OBJECT_BOXES, tensor=tensor),
        "6.0, 3.0",
    ),
    "object masks": lambda tensor: (
        upright(REFERENCE_BOX, tensor=tensor),
        upright(OBJECT_BOXES[:2], tensor=tensor, masks=box_masks(OBJECT_BOXES[:2])),
        (6.0, 3.0),
    ),
    "object masks, one empty": lambda tensor: (
        upright(REFERENCE_BOX, tensor=tensor),
        upright(OBJECT_BOXES[:2], tensor=tensor, masks=_masks_with_one_empty()),
        REFERENCE_DIMENSIONS,
    ),
    "reference mask": lambda tensor: (
        upright(REFERENCE_BOX, tensor=tensor, masks=box_masks(REFERENCE_BOX)),
        upright(OBJECT_BOXES, tensor=tensor),
        REFERENCE_DIMENSIONS,
    ),
    "reference polygon": lambda tensor: (
        [[10.5, 10.25], [70.5, 10.25], [70.5, 40.75], [10.5, 40.75]],
        upright(OBJECT_BOXES, tensor=tensor),
        REFERENCE_DIMENSIONS,
    ),
    "reference polygon without area": lambda tensor: (
        [[10, 10], [70, 10]],
        upright(OBJECT_BOXES, tensor=tensor),
        REFERENCE_DIMENSIONS,
    ),
    "no reference detections": lambda tensor: (
        upright([], tensor=tensor),
        upright(OBJECT_BOXES, tensor=tensor),
        REFERENCE_DIMENSIONS,
    ),
    "no object detections": lambda tensor: (
        upright(REFERENCE_BOX, tensor=tensor),
        upright([], tensor=tensor),
        REFERENCE_DIMENSIONS,
    ),
    "reference box without area": lambda tensor: (
        upright([[10, 10, 10, 40]], tensor=tensor),
        upright(OBJECT_BOXES, tensor=tensor),
        REFERENCE_DIMENSIONS,
    ),
}


# ---------------------------------------------------------------------------
# T5: manifest
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_manifest_parses_the_v2_type_only(tensor: bool) -> None:
    manifest = _v2(tensor).SizeMeasurementManifest
    definition = {
        "type": "roboflow_core/size_measurement@v2",
        "name": "size",
        "object_predictions": "$steps.objects.predictions",
        "reference_predictions": "$steps.reference.predictions",
        "reference_dimensions": [6.0, 3.0],
    }

    parsed = manifest.model_validate(definition)

    assert parsed.type == "roboflow_core/size_measurement@v2"
    assert get_args(manifest.model_fields["type"].annotation) == (
        "roboflow_core/size_measurement@v2",
    )
    with pytest.raises(ValidationError):
        manifest.model_validate(
            {**definition, "type": "roboflow_core/size_measurement@v1"}
        )


@BOTH_REPRESENTATIONS
def test_manifest_adds_the_oriented_kind_to_both_inputs(tensor: bool) -> None:
    v1_manifest = _v1(tensor).SizeMeasurementManifest
    v2_manifest = _v2(tensor).SizeMeasurementManifest
    schema = v2_manifest.model_json_schema()

    assert kind_names(schema, "object_predictions") == DETECTION_KINDS
    assert kind_names(schema, "reference_predictions") == DETECTION_KINDS + [
        "list_of_values"
    ]
    outputs = v2_manifest.describe_outputs()
    assert [
        (output.name, [kind.name for kind in output.kind]) for output in outputs
    ] == [("dimensions", ["list_of_values"])]
    assert outputs == v1_manifest.describe_outputs()
    assert (
        v2_manifest.get_execution_engine_compatibility()
        == v1_manifest.get_execution_engine_compatibility()
    )
    assert set(v2_manifest.model_fields) == set(v1_manifest.model_fields)


def test_manifests_of_both_representations_have_the_same_surface() -> None:
    numpy_manifest = _v2(False).SizeMeasurementManifest
    tensor_manifest = _v2(True).SizeMeasurementManifest

    assert set(numpy_manifest.model_fields) == set(tensor_manifest.model_fields)
    for field in ("object_predictions", "reference_predictions"):
        assert kind_names(numpy_manifest.model_json_schema(), field) == kind_names(
            tensor_manifest.model_json_schema(), field
        )
    assert numpy_manifest.describe_outputs() == tensor_manifest.describe_outputs()


def test_loader_registers_v1_and_v2() -> None:
    tensor = ENABLE_TENSOR_DATA_REPRESENTATION
    blocks = loader.load_blocks()

    assert _v1(tensor).SizeMeasurementBlockV1 in blocks
    assert _v2(tensor).SizeMeasurementBlockV2 in blocks


# ---------------------------------------------------------------------------
# T2: ordinary detections give the output of v1
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("case", sorted(UPRIGHT_INPUTS))
def test_v2_matches_v1_for_upright_input(case: str, tensor: bool) -> None:
    v1_result = _v1(tensor).SizeMeasurementBlockV1().run(*UPRIGHT_INPUTS[case](tensor))
    v2_result = _v2(tensor).SizeMeasurementBlockV2().run(*UPRIGHT_INPUTS[case](tensor))

    assert v2_result == v1_result
    assert list(v2_result) == ["dimensions"]


@BOTH_REPRESENTATIONS
def test_upright_boxes_are_still_measured_by_their_box(tensor: bool) -> None:
    reference, objects, dimensions = UPRIGHT_INPUTS["boxes"](tensor)

    result = _run_v2(tensor, reference, objects, dimensions)

    assert result == [
        {"width": 12.0, "height": 4.0, "longer": 12.0, "shorter": 4.0},
        {"width": 6.0, "height": 12.0, "longer": 12.0, "shorter": 6.0},
        None,
    ]


@BOTH_REPRESENTATIONS
def test_v2_rejects_malformed_reference_dimensions_as_v1_does(tensor: bool) -> None:
    for block in (
        _v1(tensor).SizeMeasurementBlockV1(),
        _v2(tensor).SizeMeasurementBlockV2(),
    ):
        with pytest.raises(ValueError, match="format 'width,height'"):
            block.run(
                upright(REFERENCE_BOX, tensor=tensor),
                upright(OBJECT_BOXES, tensor=tensor),
                "6.0,3.0,1.0",
            )


# ---------------------------------------------------------------------------
# T3: oriented detections
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_tilted_box_is_measured_along_its_own_sides(tensor: bool) -> None:
    # given: an object of 120 x 40 px at 30 degrees and a reference of 60 x 30 px
    # at -20 degrees that stands for 6 x 3 units (0.1 unit per pixel)
    reference = oriented(REFERENCE, tensor=tensor)
    objects = oriented(TILTED, tensor=tensor)

    # when
    result = _run_v2(tensor, reference, objects)
    v1_result = (
        _v1(tensor)
        .SizeMeasurementBlockV1()
        .run(
            oriented(REFERENCE, tensor=tensor),
            oriented(TILTED, tensor=tensor),
            REFERENCE_DIMENSIONS,
        )["dimensions"]
    )

    # then: the 120 px side is the one closer to horizontal, so it is the width
    assert len(result) == 1
    assert result[0] == pytest.approx(
        {"width": 12.0, "height": 4.0, "longer": 12.0, "shorter": 4.0}, abs=1e-4
    )
    # v1 measures the upright bounds of both boxes instead:
    # 123.923 / 66.642 * 6 and 94.641 / 48.712 * 3
    assert v1_result[0]["width"] == pytest.approx(11.157, abs=1e-3)
    assert v1_result[0]["height"] == pytest.approx(5.829, abs=1e-3)


@BOTH_REPRESENTATIONS
def test_width_is_the_side_closer_to_horizontal(tensor: bool) -> None:
    # given: the same 120 x 40 px box at 60 degrees: its 40 px side is at 150
    # degrees, 30 degrees away from horizontal, the 120 px side is 60 away
    steep = (200.0, 150.0, 120.0, 40.0, 60.0, 0.9, "forklift")

    result = _run_v2(
        tensor, oriented(REFERENCE, tensor=tensor), oriented(steep, tensor=tensor)
    )

    assert result[0] == pytest.approx(
        {"width": 4.0, "height": 12.0, "longer": 12.0, "shorter": 4.0}, abs=1e-4
    )


@BOTH_REPRESENTATIONS
def test_most_confident_oriented_reference_is_used(tensor: bool) -> None:
    weak = (300.0, 220.0, 10.0, 10.0, 0.0, 0.3, "pallet")

    result = _run_v2(
        tensor,
        oriented(weak, REFERENCE, tensor=tensor),
        oriented(TILTED, tensor=tensor),
    )

    assert result[0]["width"] == pytest.approx(12.0, abs=1e-4)
    assert result[0]["height"] == pytest.approx(4.0, abs=1e-4)


# The object the calibration tests measure: 120 x 40 px at 10 degrees. With
# 0.1 unit per pixel along both sides it is 12 x 4 units.
MEASURED = (200.0, 150.0, 120.0, 40.0, 10.0, 0.9, "forklift")
TWELVE_BY_FOUR = {"width": 12.0, "height": 4.0, "longer": 12.0, "shorter": 4.0}
REFERENCE_ANGLES = [0.0, 10.0, 30.0, 44.0, 45.0, 46.0, 60.0, 80.0, 90.0, 135.0, -70.0]
BOTH_ORDERS = pytest.mark.parametrize(
    "dimensions", [[6.0, 3.0], [3.0, 6.0], "6.0, 3.0", "3.0,6.0", (3.0, 6.0)]
)


def _turned_reference(
    degrees: float,
    *,
    tensor: bool,
    centre: Tuple[float, float] = (100.0, 100.0),
    sides: Tuple[float, float] = (60.0, 30.0),
) -> Union[sv.Detections, Detections]:
    """Build an oriented reference of ``sides`` px turned by ``degrees``."""
    return oriented((*centre, *sides, degrees, 0.8, "card"), tensor=tensor)


@BOTH_REPRESENTATIONS
@BOTH_ORDERS
@pytest.mark.parametrize("degrees", REFERENCE_ANGLES)
def test_calibration_does_not_depend_on_how_the_oriented_reference_is_turned(
    degrees: float,
    dimensions: Union[str, Tuple[float, float], List[float]],
    tensor: bool,
) -> None:
    # given: a reference of 60 x 30 px that stands for 6 x 3 units. Past 45
    # degrees its 30 px side is the one closer to horizontal.
    reference = _turned_reference(degrees, tensor=tensor)

    # when
    result = _run_v2(tensor, reference, oriented(MEASURED, tensor=tensor), dimensions)

    # then: 6 units belong to the 60 px side and 3 units to the 30 px side
    assert result == [pytest.approx(TWELVE_BY_FOUR, abs=1e-6)]


@BOTH_REPRESENTATIONS
@BOTH_ORDERS
@pytest.mark.parametrize(
    "centre",
    [
        (100.0, 100.0),
        (101.3, 77.7),
        (250.1, 33.3),
        (317.77, 211.13),
        (60.5, 240.25),
        (333.3, 99.9),
        (12.34, 56.78),
    ],
)
def test_calibration_by_a_reference_at_45_degrees_does_not_depend_on_its_position(
    centre: Tuple[float, float],
    dimensions: Union[str, Tuple[float, float], List[float]],
    tensor: bool,
) -> None:
    # given: at 45 degrees neither side is closer to horizontal; rounding of
    # the corners decides which side is called the width at each position
    reference = _turned_reference(45.0, tensor=tensor, centre=centre)

    # when
    result = _run_v2(tensor, reference, oriented(MEASURED, tensor=tensor), dimensions)

    # then
    assert result == [pytest.approx(TWELVE_BY_FOUR, abs=1e-6)]


@BOTH_REPRESENTATIONS
@BOTH_ORDERS
@pytest.mark.parametrize("degrees", [0.0, 30.0, 90.0])
def test_oriented_reference_written_with_its_shorter_side_first(
    degrees: float,
    dimensions: Union[str, Tuple[float, float], List[float]],
    tensor: bool,
) -> None:
    # given: the same card, reported as 30 x 60 px
    reference = _turned_reference(degrees, tensor=tensor, sides=(30.0, 60.0))

    # when
    result = _run_v2(tensor, reference, oriented(MEASURED, tensor=tensor), dimensions)

    # then
    assert result == [pytest.approx(TWELVE_BY_FOUR, abs=1e-6)]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", [0.0, 20.0, 45.0, 70.0, 90.0])
@pytest.mark.parametrize(
    "dimensions, expected",
    [
        # 6 / 40 = 0.15 unit per pixel for the width, 3 / 40 = 0.075 for the height
        ([6.0, 3.0], {"width": 18.0, "height": 3.0, "longer": 18.0, "shorter": 3.0}),
        ([3.0, 6.0], {"width": 9.0, "height": 6.0, "longer": 9.0, "shorter": 6.0}),
        ([5.0, 5.0], {"width": 15.0, "height": 5.0, "longer": 15.0, "shorter": 5.0}),
    ],
)
def test_square_oriented_reference_takes_the_dimensions_in_the_order_given(
    dimensions: List[float], expected: Dict[str, float], degrees: float, tensor: bool
) -> None:
    # given: a reference of 40 x 40 px has no longer side
    reference = _turned_reference(degrees, tensor=tensor, sides=(40.0, 40.0))

    # when
    result = _run_v2(tensor, reference, oriented(MEASURED, tensor=tensor), dimensions)

    # then: the first number calibrates the width, as for any other reference
    assert result == [pytest.approx(expected, abs=1e-6)]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("dimensions", [[5.0, 5.0], "5.0,5.0"])
@pytest.mark.parametrize(
    "degrees, expected_width, expected_height",
    [
        # the 60 px side is closer to horizontal: 5 / 60 and 5 / 30 unit per pixel
        (0.0, 10.0, 40 / 6),
        (30.0, 10.0, 40 / 6),
        # the 30 px side is closer to horizontal: 5 / 30 and 5 / 60 unit per pixel
        (60.0, 20.0, 40 / 12),
        (90.0, 20.0, 40 / 12),
    ],
)
def test_equal_reference_dimensions_calibrate_each_side_by_its_own_length(
    degrees: float,
    expected_width: float,
    expected_height: float,
    dimensions: Union[str, List[float]],
    tensor: bool,
) -> None:
    # given: a reference of 60 x 30 px declared as 5 x 5 units, and an object
    # of 120 x 40 px
    reference = _turned_reference(degrees, tensor=tensor)
    objects = upright([[100, 100, 220, 140]], tensor=tensor)

    # when
    result = _run_v2(tensor, reference, objects, dimensions)

    # then: there is no larger number to pair; each side keeps its own scale
    assert result[0]["width"] == pytest.approx(expected_width)
    assert result[0]["height"] == pytest.approx(expected_height)


@BOTH_REPRESENTATIONS
@BOTH_ORDERS
def test_width_of_the_object_takes_the_scale_of_the_reference_side_closer_to_horizontal(
    dimensions: Union[str, Tuple[float, float], List[float]], tensor: bool
) -> None:
    # given: a reference of 60 x 20 px declared as 6 x 3 units: 0.1 unit per
    # pixel along its long side and 0.15 along its short side
    objects = upright([[100, 100, 220, 140]], tensor=tensor)
    lying = _turned_reference(20.0, tensor=tensor, sides=(60.0, 20.0))
    standing = _turned_reference(70.0, tensor=tensor, sides=(60.0, 20.0))

    # when
    by_lying = _run_v2(tensor, lying, objects, dimensions)
    by_standing = _run_v2(tensor, standing, objects, dimensions)

    # then: the object is 120 px wide and 40 px high
    assert by_lying == [
        pytest.approx({"width": 12.0, "height": 6.0, "longer": 12.0, "shorter": 6.0})
    ]
    assert by_standing == [
        pytest.approx({"width": 18.0, "height": 4.0, "longer": 18.0, "shorter": 4.0})
    ]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("reference_degrees", [-20.0, 30.0, 60.0, 90.0])
def test_names_of_the_measured_sides_do_not_depend_on_the_reference(
    reference_degrees: float, tensor: bool
) -> None:
    # given: 120 x 40 px at 60 degrees; its 40 px side is closer to horizontal
    steep = (200.0, 150.0, 120.0, 40.0, 60.0, 0.9, "forklift")
    reference = _turned_reference(reference_degrees, tensor=tensor)

    # when
    result = _run_v2(tensor, reference, oriented(steep, tensor=tensor))

    # then
    assert result == [
        pytest.approx(
            {"width": 4.0, "height": 12.0, "longer": 12.0, "shorter": 4.0}, abs=1e-6
        )
    ]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize(
    "width_pixels, height_pixels, width_actual, height_actual, expected",
    [
        (60.0, 30.0, 6.0, 3.0, (6.0, 3.0)),
        (60.0, 30.0, 3.0, 6.0, (6.0, 3.0)),
        (30.0, 60.0, 6.0, 3.0, (3.0, 6.0)),
        (30.0, 60.0, 3.0, 6.0, (3.0, 6.0)),
        (60.0, 30.0, 5.0, 5.0, (5.0, 5.0)),
        # equal sides keep the order given
        (40.0, 40.0, 3.0, 6.0, (3.0, 6.0)),
        (40.0, 40.0, 6.0, 3.0, (6.0, 3.0)),
        # so do sides that differ by rounding only: one part in a thousand million
        (40.0, 40.00000004, 6.0, 3.0, (6.0, 3.0)),
        (40.00000004, 40.0, 3.0, 6.0, (3.0, 6.0)),
        # one part in a hundred thousand is a longer side
        (40.0, 40.0004, 6.0, 3.0, (3.0, 6.0)),
    ],
)
def test_pair_reference_dimensions_by_length(
    width_pixels: float,
    height_pixels: float,
    width_actual: float,
    height_actual: float,
    expected: Tuple[float, float],
    tensor: bool,
) -> None:
    result = _v2(tensor).pair_reference_dimensions_by_length(
        width_pixels=width_pixels,
        height_pixels=height_pixels,
        width_actual=width_actual,
        height_actual=height_actual,
    )

    assert result == expected


# name -> builder of a reference that is not an oriented detection
OTHER_REFERENCES = {
    "box, wide": lambda tensor: upright([[10, 10, 70, 40]], tensor=tensor),
    "box, tall": lambda tensor: upright([[10, 10, 40, 70]], tensor=tensor),
    "box, square": lambda tensor: upright([[10, 10, 50, 50]], tensor=tensor),
    "mask, wide": lambda tensor: upright(
        [[10, 10, 70, 40]], tensor=tensor, masks=box_masks([[10, 10, 70, 40]])
    ),
    "mask, tall": lambda tensor: upright(
        [[10, 10, 40, 70]], tensor=tensor, masks=box_masks([[10, 10, 40, 70]])
    ),
    "polygon, wide": lambda tensor: [[10, 10], [70, 10], [70, 40], [10, 40]],
    "polygon, tall": lambda tensor: [[10, 10], [40, 10], [40, 70], [10, 70]],
    "polygon, turned by 60 degrees": lambda tensor: [
        [100.0, 100.0],
        [130.0, 151.96],
        [104.02, 166.96],
        [74.02, 115.0],
    ],
}


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("case", sorted(OTHER_REFERENCES))
def test_other_references_keep_the_rule_of_v1(case: str, tensor: bool) -> None:
    # given: v1 gives the first number to the side closer to horizontal
    results = {}
    for dimensions in [(6.0, 3.0), (3.0, 6.0)]:
        for name, block in [
            ("v1", _v1(tensor).SizeMeasurementBlockV1()),
            ("v2", _v2(tensor).SizeMeasurementBlockV2()),
        ]:
            results[name, dimensions] = block.run(
                OTHER_REFERENCES[case](tensor),
                upright(OBJECT_BOXES, tensor=tensor),
                dimensions,
            )["dimensions"]

    # then: v2 gives what v1 gives, and the order of the numbers still matters
    assert results["v2", (6.0, 3.0)] == results["v1", (6.0, 3.0)]
    assert results["v2", (3.0, 6.0)] == results["v1", (3.0, 6.0)]
    assert results["v2", (6.0, 3.0)][0] is not None
    assert results["v2", (6.0, 3.0)][0] != pytest.approx(results["v2", (3.0, 6.0)][0])


@BOTH_REPRESENTATIONS
def test_empty_oriented_predictions(tensor: bool) -> None:
    empty_objects = _run_v2(
        tensor, oriented(REFERENCE, tensor=tensor), oriented(tensor=tensor)
    )
    empty_reference = _run_v2(
        tensor, oriented(tensor=tensor), oriented(TILTED, tensor=tensor)
    )

    assert empty_objects == []
    assert empty_reference is None


@BOTH_REPRESENTATIONS
def test_warped_quadrilateral_is_measured_by_its_smallest_rectangle(
    tensor: bool,
) -> None:
    # given: a trapezoid with parallel sides of 100 and 60 px, 40 px apart; the
    # smallest rotated rectangle around it is upright, 100 x 40 px
    objects = oriented_quadrilateral(TRAPEZOID, tensor=tensor)

    result = _run_v2(tensor, oriented(REFERENCE, tensor=tensor), objects)

    assert result[0] == pytest.approx(
        {"width": 10.0, "height": 4.0, "longer": 10.0, "shorter": 4.0}, abs=1e-4
    )


@BOTH_REPRESENTATIONS
def test_oriented_box_without_area_gives_no_dimensions(tensor: bool) -> None:
    line = [[100.0, 100.0], [200.0, 150.0], [200.0, 150.0], [100.0, 100.0]]

    objects = _run_v2(
        tensor,
        oriented(REFERENCE, tensor=tensor),
        oriented_quadrilateral(line, tensor=tensor),
    )
    reference = _run_v2(
        tensor,
        oriented_quadrilateral(line, tensor=tensor),
        oriented(TILTED, tensor=tensor),
    )

    assert objects == [None]
    assert reference is None


@BOTH_REPRESENTATIONS
def test_oriented_and_ordinary_inputs_can_be_mixed(tensor: bool) -> None:
    upright_reference = _run_v2(
        tensor, upright(REFERENCE_BOX, tensor=tensor), oriented(TILTED, tensor=tensor)
    )
    polygon_reference = _run_v2(
        tensor,
        [[10, 10], [70, 10], [70, 40], [10, 40]],
        oriented(TILTED, tensor=tensor),
    )
    upright_objects = _run_v2(
        tensor,
        oriented(REFERENCE, tensor=tensor),
        upright([[100, 100, 220, 140]], tensor=tensor),
    )

    expected = {"width": 12.0, "height": 4.0, "longer": 12.0, "shorter": 4.0}
    assert upright_reference[0] == pytest.approx(expected, abs=1e-4)
    assert polygon_reference[0] == pytest.approx(expected, abs=1e-4)
    assert upright_objects[0] == pytest.approx(expected, abs=1e-4)


@BOTH_REPRESENTATIONS
def test_measurement_does_not_depend_on_where_the_box_is(tensor: bool) -> None:
    # 1e5 px is the largest supported coordinate.
    far = (99_000.25, 98_000.75, 120.0, 40.0, 30.0, 0.9, "forklift")

    result = _run_v2(
        tensor, oriented(REFERENCE, tensor=tensor), oriented(far, tensor=tensor)
    )

    assert result[0]["width"] == pytest.approx(12.0, abs=1e-4)
    assert result[0]["height"] == pytest.approx(4.0, abs=1e-4)


# A box of 10,000 x 0.0011 px in an image of 8192 x 8192 px. 0.001 px is the
# shortest supported side. As float32 its short side is lost at 44.29 degrees.
THIN_ANGLES = [0.0, 30.0, 44.28, 44.29, 44.30, 60.0]


def _thin(degrees: float) -> tuple:
    return (4096.0, 4096.0, 10_000.0, 0.0011, degrees, 0.9, "forklift")


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", THIN_ANGLES)
def test_long_thin_box_is_measured_along_both_sides(
    degrees: float, tensor: bool
) -> None:
    # The image size of the helper (400 x 300 px) is not used by the block.
    result = _run_v2(
        tensor,
        oriented(REFERENCE, tensor=tensor),
        oriented(_thin(degrees), tensor=tensor),
    )

    # 0.1 unit per pixel; the long side is the width up to 45 degrees
    long_side, short_side = pytest.approx(1000.0, rel=1e-6), pytest.approx(
        0.00011, rel=1e-6
    )
    width, height = (
        (long_side, short_side) if degrees < 45.0 else (short_side, long_side)
    )
    assert result == [
        {"width": width, "height": height, "longer": long_side, "shorter": short_side}
    ]


@BOTH_REPRESENTATIONS
def test_long_thin_reference_calibrates_both_sides(tensor: bool) -> None:
    result = _run_v2(
        tensor,
        oriented(_thin(44.29), tensor=tensor),
        oriented(TILTED, tensor=tensor),
        [10_000.0, 0.0011],
    )

    assert result[0] == pytest.approx(
        {"width": 120.0, "height": 40.0, "longer": 120.0, "shorter": 40.0}, rel=1e-6
    )


# Thinner than a rectangle of the same long side by 0.006 px, near x = 4000.
NEARLY_FLAT_QUADRILATERAL = [
    [4000.0, 4000.0],
    [4100.0, 4000.0],
    [4100.0, 4000.002],
    [4000.003, 4000.008],
]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("shift", [0.0, -3900.0])
def test_nearly_flat_quadrilateral_is_measured_the_same_at_any_position(
    shift: float, tensor: bool
) -> None:
    # A reference of 50 x 20 px that stands for 50 x 20 units: 1 unit per pixel.
    reference = oriented((125.0, 110.0, 50.0, 20.0, 0.0, 0.8, "pallet"), tensor=tensor)
    corners = [[x + shift, y + shift] for x, y in NEARLY_FLAT_QUADRILATERAL]

    result = _run_v2(
        tensor,
        reference,
        oriented_quadrilateral(corners, tensor=tensor),
        [50.0, 20.0],
    )

    # It is not a rectangle: its size is that of the smallest rectangle around it.
    assert result[0]["width"] == pytest.approx(100.0, rel=1e-6)
    assert result[0]["height"] == pytest.approx(0.008, rel=1e-6)


# 10,000 x 0.0011 px near 44.29 degrees. The corner sums differ by 1e-5 px, so
# it is not a rectangle, and as float32 its short side is lost.
THIN_QUADRILATERAL = [
    [516.927287733381, 604.547792062911],
    [7675.073480386018, 7587.451420541008],
    [7675.072712266619, 7587.452207937089],
    [516.926526772128, 604.5485864418956],
]


def _thin_box_with_moved_corner() -> list:
    # The 10,000 x 0.0011 px box at 30 degrees, last corner moved by 5e-6 px.
    radians = np.radians(30.0)
    along = np.array([np.cos(radians), np.sin(radians)]) * 5_000.0
    across = np.array([-np.sin(radians), np.cos(radians)]) * 0.00055
    corners = 4096.0 + np.array(
        [-along - across, along - across, along + across, -along + across]
    )
    corners[3, 0] += 5e-6
    return corners.tolist()


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("corners", [THIN_QUADRILATERAL, _thin_box_with_moved_corner()])
def test_long_thin_quadrilateral_is_measured_along_both_sides(
    corners: list, tensor: bool
) -> None:
    # A reference of 50 x 20 px that stands for 50 x 20 units: 1 unit per pixel.
    reference = oriented((125.0, 110.0, 50.0, 20.0, 0.0, 0.8, "pallet"), tensor=tensor)

    result = _run_v2(
        tensor,
        reference,
        oriented_quadrilateral(corners, tensor=tensor),
        [50.0, 20.0],
    )

    assert result[0] == pytest.approx(
        {"width": 10_000.0, "height": 0.0011, "longer": 10_000.0, "shorter": 0.0011},
        rel=1e-6,
    )


# ---------------------------------------------------------------------------
# T4: inside a workflow, through the Execution Engine
# ---------------------------------------------------------------------------

WORKFLOW_STEPS = [
    filter_step("reference_filter", "$inputs.reference"),
    filter_step("object_filter", "$inputs.objects"),
    {
        "type": "roboflow_core/size_measurement@v2",
        "name": "size",
        "reference_predictions": "$steps.reference_filter.predictions",
        "object_predictions": "$steps.object_filter.predictions",
        "reference_dimensions": REFERENCE_DIMENSIONS,
    },
]
WORKFLOW_OUTPUTS = {"dimensions": "$steps.size.dimensions"}


def test_workflow_measures_oriented_predictions() -> None:
    result = run_oriented_workflow(
        WORKFLOW_STEPS,
        WORKFLOW_OUTPUTS,
        reference=oriented_payload(REFERENCE),
        objects=oriented_payload(TILTED),
    )

    assert len(result["dimensions"]) == 1
    assert result["dimensions"][0] == pytest.approx(
        {"width": 12.0, "height": 4.0, "longer": 12.0, "shorter": 4.0}, abs=1e-4
    )


@pytest.mark.parametrize("degrees", [20.0, 45.0, 70.0, 90.0])
def test_workflow_calibrates_by_a_turned_oriented_reference(degrees: float) -> None:
    result = run_oriented_workflow(
        WORKFLOW_STEPS,
        WORKFLOW_OUTPUTS,
        reference=oriented_payload((100.0, 100.0, 60.0, 30.0, degrees, 0.8, "card")),
        objects=oriented_payload(MEASURED),
    )

    assert result["dimensions"] == [pytest.approx(TWELVE_BY_FOUR, abs=1e-6)]


def test_workflow_with_empty_oriented_predictions() -> None:
    no_objects = run_oriented_workflow(
        WORKFLOW_STEPS,
        WORKFLOW_OUTPUTS,
        reference=oriented_payload(REFERENCE),
        objects=oriented_payload(),
    )
    # The filter drops the only reference detection.
    no_reference = run_oriented_workflow(
        WORKFLOW_STEPS,
        WORKFLOW_OUTPUTS,
        classes=["forklift"],
        reference=oriented_payload(REFERENCE),
        objects=oriented_payload(TILTED),
    )

    assert no_objects["dimensions"] == []
    assert no_reference["dimensions"] is None


@pytest.mark.parametrize("degrees", [44.28, 44.29, 44.30])
def test_workflow_measures_a_long_thin_oriented_box(degrees: float) -> None:
    reference = oriented_payload(REFERENCE)
    objects = oriented_payload(_thin(degrees))
    reference["image"] = objects["image"] = {"width": 8192, "height": 8192}

    result = run_oriented_workflow(
        WORKFLOW_STEPS, WORKFLOW_OUTPUTS, reference=reference, objects=objects
    )

    assert len(result["dimensions"]) == 1
    assert result["dimensions"][0] == pytest.approx(
        {"width": 1000.0, "height": 0.00011, "longer": 1000.0, "shorter": 0.00011},
        rel=1e-6,
    )


def test_workflow_measures_a_long_thin_quadrilateral() -> None:
    reference = oriented_payload(REFERENCE)
    objects = oriented_payload(TILTED)
    row = objects["predictions"][0]
    del row["obb"]
    row["geometry_type"] = "quadrilateral"
    row["corners"] = THIN_QUADRILATERAL
    reference["image"] = objects["image"] = {"width": 8192, "height": 8192}

    result = run_oriented_workflow(
        WORKFLOW_STEPS, WORKFLOW_OUTPUTS, reference=reference, objects=objects
    )

    assert len(result["dimensions"]) == 1
    assert result["dimensions"][0] == pytest.approx(
        {"width": 1000.0, "height": 0.00011, "longer": 1000.0, "shorter": 0.00011},
        rel=1e-6,
    )
