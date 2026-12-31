"""Distance Measurement v2: v1 behaviour for ordinary detections; an oriented
reference object is measured along its own sides.

Every test of the block itself runs for the NumPy block and for its tensor
sibling. The workflow tests follow ``ENABLE_TENSOR_DATA_REPRESENTATION``.
"""

import math
from types import ModuleType
from typing import Optional, Tuple, Type, Union, get_args

import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps import loader
from roboflow_workflows.core_steps.common.oriented import (
    native_corners,
    replace_native_corners,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.prototypes.block import BlockResult, WorkflowBlock

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections

from tests.unit_tests.core_steps._oriented_measurement_inputs import (
    SHARED_CLASS_ID_ROWS,
    TILTED,
    TRAPEZOID,
    block_module,
    box_masks,
    filter_step,
    kind_names,
    oriented,
    oriented_from_radians,
    oriented_payload,
    run_oriented_workflow,
    upright,
)

BOTH_REPRESENTATIONS = pytest.mark.parametrize("tensor", [False, True])
DETECTION_KINDS = [
    "object_detection_prediction",
    "instance_segmentation_prediction",
    "oriented_object_detection_prediction",
]
# Upright bounds, rounded to whole pixels as the block rounds them:
#   forklift (TILTED)  x 138..262, y 103..197
#   pallet             x  57..123, y  36..84
# Gap between the two: 138 - 123 = 15 px horizontally, 103 - 84 = 19 px vertically.
PALLET = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, "pallet")
# The reference object: 50 x 20 px at 40 degrees, standing for 5 x 2 cm, so
# 10 px per cm. Its upright bounds are 51.158 x 47.460 px.
CARD = (300.0, 250.0, 50.0, 20.0, 40.0, 0.7, "card")
CARD_SETTINGS = dict(
    object_1_class_name="forklift",
    object_2_class_name="pallet",
    reference_object_class_name="card",
    reference_width=5.0,
    reference_height=2.0,
    pixel_ratio=10.0,
)


def _v1(tensor: bool) -> ModuleType:
    return block_module("classical_cv.distance_measurement.v1", tensor=tensor)


def _v2(tensor: bool) -> ModuleType:
    return block_module("classical_cv.distance_measurement.v2", tensor=tensor)


def _run_v2(
    tensor: bool,
    predictions: Union[sv.Detections, Detections, InstanceDetections],
    **overrides: Union[str, float],
) -> dict:
    arguments = dict(
        CARD_SETTINGS,
        reference_axis="horizontal",
        calibration_method="reference object",
    )
    arguments.update(overrides)
    result = _v2(tensor).DistanceMeasurementBlockV2().run(predictions, **arguments)
    return {key: float(value) for key, value in result.items()}


UPRIGHT_NAMES = ["car", "person", "reference-object"]
UPRIGHT_BOXES = {
    "side by side": [[100, 100, 150, 180], [250, 90, 300, 200], [10, 10, 60, 35]],
    "stacked": [[100, 20, 150, 80], [90, 150, 160, 260], [300, 10, 350, 35]],
    "overlapping": [[100, 100, 200, 200], [150, 150, 250, 250], [10, 10, 60, 35]],
    "sub-pixel": [
        [100.4, 100.6, 150.5, 180.2],
        [250.5, 90.49, 300.51, 200.0],
        [10.2, 10.7, 60.6, 35.4],
    ],
}
UPRIGHT_SETTINGS = dict(
    object_1_class_name="car",
    object_2_class_name="person",
    reference_object_class_name="reference-object",
    reference_width=5.0,
    reference_height=2.5,
    pixel_ratio=100.0,
)


def _upright(
    case: str, tensor: bool, with_masks: bool
) -> Union[sv.Detections, Detections, InstanceDetections]:
    boxes = UPRIGHT_BOXES[case]
    return upright(
        boxes,
        tensor=tensor,
        class_names=UPRIGHT_NAMES,
        masks=box_masks(boxes) if with_masks else None,
    )


def _outcome(
    block: WorkflowBlock,
    predictions: Union[sv.Detections, Detections, InstanceDetections],
    **arguments: Optional[Union[str, float]],
) -> Union[BlockResult, Tuple[Type[ValueError], str]]:
    """Return the result of ``run``, or the error it raises."""
    try:
        return block.run(predictions, **arguments)
    except ValueError as error:
        return type(error), str(error)


# ---------------------------------------------------------------------------
# T5: manifest
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_manifest_parses_the_v2_type_only(tensor: bool) -> None:
    manifest = _v2(tensor).BlockManifest
    definition = {
        "type": "roboflow_core/distance_measurement@v2",
        "name": "distance",
        "predictions": "$steps.model.predictions",
        "object_1_class_name": "car",
        "object_2_class_name": "person",
        "reference_axis": "horizontal",
        "calibration_method": "reference object",
    }

    parsed = manifest.model_validate(definition)

    assert parsed.type == "roboflow_core/distance_measurement@v2"
    assert parsed.reference_object_class_name == "reference-object"
    assert get_args(manifest.model_fields["type"].annotation) == (
        "roboflow_core/distance_measurement@v2",
    )
    with pytest.raises(ValidationError):
        manifest.model_validate(
            {**definition, "type": "roboflow_core/distance_measurement@v1"}
        )


@BOTH_REPRESENTATIONS
def test_manifest_adds_the_oriented_kind_to_the_input(tensor: bool) -> None:
    v1_manifest = _v1(tensor).BlockManifest
    v2_manifest = _v2(tensor).BlockManifest

    assert kind_names(v2_manifest.model_json_schema(), "predictions") == DETECTION_KINDS
    outputs = v2_manifest.describe_outputs()
    assert [
        (output.name, [kind.name for kind in output.kind]) for output in outputs
    ] == [
        ("distance_cm", ["integer"]),
        ("distance_pixel", ["integer"]),
    ]
    assert outputs == v1_manifest.describe_outputs()
    assert (
        v2_manifest.get_execution_engine_compatibility()
        == v1_manifest.get_execution_engine_compatibility()
    )
    assert set(v2_manifest.model_fields) == set(v1_manifest.model_fields)


def test_manifests_of_both_representations_have_the_same_surface() -> None:
    numpy_manifest = _v2(False).BlockManifest
    tensor_manifest = _v2(True).BlockManifest

    assert set(numpy_manifest.model_fields) == set(tensor_manifest.model_fields)
    assert kind_names(numpy_manifest.model_json_schema(), "predictions") == kind_names(
        tensor_manifest.model_json_schema(), "predictions"
    )
    assert numpy_manifest.describe_outputs() == tensor_manifest.describe_outputs()


def test_loader_registers_v1_and_v2() -> None:
    tensor = ENABLE_TENSOR_DATA_REPRESENTATION
    blocks = loader.load_blocks()

    assert _v1(tensor).DistanceMeasurementBlockV1 in blocks
    assert _v2(tensor).DistanceMeasurementBlockV2 in blocks


# ---------------------------------------------------------------------------
# T2: ordinary detections give the output of v1
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("with_masks", [False, True])
@pytest.mark.parametrize(
    "calibration_method", ["reference object", "pixel to centimeter"]
)
@pytest.mark.parametrize("reference_axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("case", sorted(UPRIGHT_BOXES))
def test_v2_matches_v1_for_upright_input(
    case: str,
    reference_axis: str,
    calibration_method: str,
    with_masks: bool,
    tensor: bool,
) -> None:
    arguments = dict(
        UPRIGHT_SETTINGS,
        reference_axis=reference_axis,
        calibration_method=calibration_method,
    )

    v1_result = (
        _v1(tensor)
        .DistanceMeasurementBlockV1()
        .run(_upright(case, tensor, with_masks), **arguments)
    )
    v2_result = (
        _v2(tensor)
        .DistanceMeasurementBlockV2()
        .run(_upright(case, tensor, with_masks), **arguments)
    )

    assert v2_result == v1_result
    assert list(v2_result) == list(v1_result) == ["distance_cm", "distance_pixel"]
    assert [type(value) for value in v2_result.values()] == [
        type(value) for value in v1_result.values()
    ]


@BOTH_REPRESENTATIONS
def test_upright_reference_object_is_still_measured_by_its_box(tensor: bool) -> None:
    # given: a gap of 250 - 150 = 100 px; the reference box of 50 x 25 px stands
    # for 5 x 2.5 cm, so 10 px per cm
    result = (
        _v2(tensor)
        .DistanceMeasurementBlockV2()
        .run(
            _upright("side by side", tensor, False),
            reference_axis="horizontal",
            calibration_method="reference object",
            **UPRIGHT_SETTINGS,
        )
    )

    assert result == {"distance_cm": 10.0, "distance_pixel": 100}


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize(
    "overrides",
    [
        {"object_1_class_name": "truck"},
        {"reference_object_class_name": "ruler"},
        {"calibration_method": "pixel to centimeter", "pixel_ratio": -1.0},
        {"calibration_method": "pixel to centimeter", "pixel_ratio": None},
        {"calibration_method": "by eye"},
    ],
)
def test_v2_fails_as_v1_does_for_upright_input(overrides: dict, tensor: bool) -> None:
    arguments = dict(
        UPRIGHT_SETTINGS,
        reference_axis="horizontal",
        calibration_method="reference object",
    )
    arguments.update(overrides)

    v1_outcome = _outcome(
        _v1(tensor).DistanceMeasurementBlockV1(),
        _upright("side by side", tensor, False),
        **arguments,
    )
    v2_outcome = _outcome(
        _v2(tensor).DistanceMeasurementBlockV2(),
        _upright("side by side", tensor, False),
        **arguments,
    )

    assert v2_outcome == v1_outcome
    assert v2_outcome[0] is ValueError


# ---------------------------------------------------------------------------
# T3: oriented detections
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_oriented_reference_object_is_measured_along_its_own_sides(
    tensor: bool,
) -> None:
    # given: forklift 120 x 40 px at 30 degrees, pallet 60 x 30 px at -20 degrees
    # and a card of 50 x 20 px at 40 degrees that stands for 5 x 2 cm
    predictions = oriented(TILTED, PALLET, CARD, tensor=tensor)

    # when
    result = _run_v2(tensor, predictions)
    v1_result = (
        _v1(tensor)
        .DistanceMeasurementBlockV1()
        .run(
            oriented(TILTED, PALLET, CARD, tensor=tensor),
            reference_axis="horizontal",
            calibration_method="reference object",
            **CARD_SETTINGS,
        )
    )

    # then: (50 / 5 + 20 / 2) / 2 = 10 px per cm, and 15 px / 10 = 1.5 cm
    assert result["distance_pixel"] == 15
    assert result["distance_cm"] == pytest.approx(1.5, abs=1e-9)
    # v1 calibrates on the card's upright bounds with rounded coordinates
    # (x 274..326, y 226..274, so 52 x 48 px): 15 / ((52 / 5 + 48 / 2) / 2) = 0.872 cm
    assert float(v1_result["distance_pixel"]) == 15
    assert float(v1_result["distance_cm"]) == pytest.approx(0.872, abs=1e-3)


@BOTH_REPRESENTATIONS
def test_the_gap_is_measured_between_upright_bounds_along_the_axis(
    tensor: bool,
) -> None:
    predictions = oriented(TILTED, PALLET, CARD, tensor=tensor)

    vertical = _run_v2(tensor, predictions, reference_axis="vertical")
    by_ratio = _run_v2(
        tensor,
        oriented(TILTED, PALLET, CARD, tensor=tensor),
        calibration_method="pixel to centimeter",
        pixel_ratio=5.0,
    )

    # 103 - 84 = 19 px between the bounds; 19 / 10 = 1.9 cm
    assert vertical["distance_pixel"] == 19
    assert vertical["distance_cm"] == pytest.approx(1.9, abs=1e-9)
    # 15 px / 5 px per cm = 3 cm; no reference object is involved
    assert by_ratio == {"distance_cm": 3.0, "distance_pixel": 15.0}


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", [0.0, 40.0, 90.0, 135.0, -70.0])
def test_calibration_does_not_depend_on_how_the_reference_is_turned(
    degrees: float, tensor: bool
) -> None:
    card = (300.0, 250.0, 50.0, 20.0, degrees, 0.7, "card")

    result = _run_v2(tensor, oriented(TILTED, PALLET, card, tensor=tensor))

    assert result["distance_cm"] == pytest.approx(1.5, abs=1e-9)


@BOTH_REPRESENTATIONS
def test_first_detection_of_the_reference_class_is_used(tensor: bool) -> None:
    # The second card would give (100 / 5 + 40 / 2) / 2 = 20 px per cm.
    larger_card = (320.0, 60.0, 100.0, 40.0, 10.0, 0.95, "card")

    result = _run_v2(tensor, oriented(TILTED, PALLET, CARD, larger_card, tensor=tensor))

    assert result["distance_cm"] == pytest.approx(1.5, abs=1e-9)


@BOTH_REPRESENTATIONS
def test_oriented_class_names_that_share_a_class_id_are_told_apart(
    tensor: bool,
) -> None:
    # given: "A" (x 15..25) and "B" (x 45..55) share class id 0; "C" is the
    # reference object, 10 x 10 px for 1 x 1 cm
    predictions = oriented_from_radians(*SHARED_CLASS_ID_ROWS, tensor=tensor)

    result = _run_v2(
        tensor,
        predictions,
        object_1_class_name="A",
        object_2_class_name="B",
        reference_object_class_name="C",
        reference_width=1.0,
        reference_height=1.0,
    )

    # then: 45 - 25 = 20 px, at 10 px per cm
    assert result["distance_pixel"] == 20
    assert result["distance_cm"] == pytest.approx(2.0, abs=1e-9)


@BOTH_REPRESENTATIONS
def test_oriented_boxes_whose_bounds_overlap_are_at_distance_zero(tensor: bool) -> None:
    near_pallet = (150.0, 150.0, 60.0, 30.0, -20.0, 0.8, "pallet")

    result = _run_v2(tensor, oriented(TILTED, near_pallet, CARD, tensor=tensor))

    assert result == {"distance_cm": 0.0, "distance_pixel": 0.0}


@BOTH_REPRESENTATIONS
def test_unturned_oriented_boxes_give_the_result_of_v1(tensor: bool) -> None:
    # Whole-pixel boxes at 0 degrees: own sides and upright bounds are the same.
    rows = (
        (125.0, 140.0, 50.0, 80.0, 0.0, 0.9, "forklift"),
        (275.0, 145.0, 50.0, 110.0, 0.0, 0.8, "pallet"),
        (35.0, 22.0, 50.0, 24.0, 0.0, 0.7, "card"),
    )
    arguments = dict(
        CARD_SETTINGS,
        reference_axis="horizontal",
        calibration_method="reference object",
        reference_height=2.4,
    )

    v1_result = (
        _v1(tensor)
        .DistanceMeasurementBlockV1()
        .run(oriented(*rows, tensor=tensor), **arguments)
    )
    v2_result = (
        _v2(tensor)
        .DistanceMeasurementBlockV2()
        .run(oriented(*rows, tensor=tensor), **arguments)
    )

    assert (
        float(v2_result["distance_pixel"]) == float(v1_result["distance_pixel"]) == 100
    )
    assert float(v2_result["distance_cm"]) == pytest.approx(
        float(v1_result["distance_cm"]), abs=1e-9
    )
    assert float(v2_result["distance_cm"]) == pytest.approx(10.0, abs=1e-9)


@BOTH_REPRESENTATIONS
def test_warped_reference_is_measured_by_the_sides_at_its_first_corner(
    tensor: bool,
) -> None:
    # given: the card is a trapezoid; the sides at its first corner are 100 px
    # (corner 0 to 1) and sqrt(20^2 + 40^2) = 44.721 px (corner 0 to 3)
    predictions = oriented(TILTED, PALLET, CARD, tensor=tensor)
    corners = native_corners(predictions)
    corners[2] = np.asarray(TRAPEZOID) + [150.0, 100.0]
    predictions = replace_native_corners(predictions, corners)

    # when: 100 px stand for 10 cm and 44.721 px for 4.4721 cm: 10 px per cm
    result = _run_v2(
        tensor,
        predictions,
        reference_width=10.0,
        reference_height=math.hypot(20.0, 40.0) / 10.0,
    )

    assert result["distance_pixel"] == 15
    assert result["distance_cm"] == pytest.approx(1.5, abs=1e-9)


@BOTH_REPRESENTATIONS
def test_empty_oriented_prediction_fails_as_an_empty_prediction_does_in_v1(
    tensor: bool,
) -> None:
    arguments = dict(
        CARD_SETTINGS,
        reference_axis="horizontal",
        calibration_method="reference object",
    )

    v1_outcome = _outcome(
        _v1(tensor).DistanceMeasurementBlockV1(),
        oriented(tensor=tensor),
        **arguments,
    )
    v2_outcome = _outcome(
        _v2(tensor).DistanceMeasurementBlockV2(),
        oriented(tensor=tensor),
        **arguments,
    )

    assert v2_outcome == v1_outcome
    assert v2_outcome == (
        ValueError,
        "Reference class 'forklift' or 'pallet' not found in predictions.",
    )


@BOTH_REPRESENTATIONS
def test_missing_oriented_reference_object_fails_as_in_v1(tensor: bool) -> None:
    with pytest.raises(
        ValueError, match="Reference class 'card' not found in predictions."
    ):
        _run_v2(tensor, oriented(TILTED, PALLET, tensor=tensor))


# ---------------------------------------------------------------------------
# T4: inside a workflow, through the Execution Engine
# ---------------------------------------------------------------------------


def _workflow_steps(calibration_method: str) -> list:
    return [
        filter_step("filter", "$inputs.predictions"),
        {
            "type": "roboflow_core/distance_measurement@v2",
            "name": "distance",
            "predictions": "$steps.filter.predictions",
            "reference_axis": "horizontal",
            "calibration_method": calibration_method,
            **CARD_SETTINGS,
        },
    ]


WORKFLOW_OUTPUTS = {
    "distance_cm": "$steps.distance.distance_cm",
    "distance_pixel": "$steps.distance.distance_pixel",
}


def test_workflow_measures_the_distance_between_oriented_predictions() -> None:
    result = run_oriented_workflow(
        _workflow_steps("reference object"),
        WORKFLOW_OUTPUTS,
        predictions=oriented_payload(TILTED, PALLET, CARD),
    )

    assert result["distance_pixel"] == 15
    assert result["distance_cm"] == pytest.approx(1.5, abs=1e-9)


def test_workflow_with_a_pixel_ratio_and_oriented_predictions() -> None:
    result = run_oriented_workflow(
        _workflow_steps("pixel to centimeter"),
        WORKFLOW_OUTPUTS,
        predictions=oriented_payload(TILTED, PALLET),
    )

    assert result == {"distance_cm": 1.5, "distance_pixel": 15}
