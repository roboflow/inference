"""Mask Area Measurement v2: v1 behaviour for ordinary detections, true area for oriented ones.

Every test of the block itself runs for the NumPy block and for its tensor
sibling. The workflow tests follow ``ENABLE_TENSOR_DATA_REPRESENTATION``.
"""

from types import ModuleType
from typing import List, Optional, Union, get_args

import numpy as np
import pytest
import supervision as sv
import torch
from pydantic import ValidationError
from roboflow_workflows.core_steps import loader
from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants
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
    row_values,
    run_oriented_workflow,
    upright,
)

BOTH_REPRESENTATIONS = pytest.mark.parametrize("tensor", [False, True])
BOXES = [[10, 20, 60, 50], [100, 40, 180, 140], [5, 5, 5, 30]]
DETECTION_KINDS = [
    "object_detection_prediction",
    "instance_segmentation_prediction",
    "oriented_object_detection_prediction",
]


def _v1(tensor: bool) -> ModuleType:
    return block_module("classical_cv.mask_area_measurement.v1", tensor=tensor)


def _v2(tensor: bool) -> ModuleType:
    return block_module("classical_cv.mask_area_measurement.v2", tensor=tensor)


def _masks_with_one_empty() -> np.ndarray:
    masks = box_masks(BOXES)
    masks[1] = False
    return masks


UPRIGHT_INPUTS = {
    "boxes": lambda tensor: upright(BOXES, tensor=tensor),
    "masks": lambda tensor: upright(BOXES, tensor=tensor, masks=box_masks(BOXES)),
    "masks, one empty": lambda tensor: upright(
        BOXES, tensor=tensor, masks=_masks_with_one_empty()
    ),
    "no detections": lambda tensor: upright([], tensor=tensor),
}


def _assert_equal_detections(
    first: Union[sv.Detections, Detections, InstanceDetections],
    second: Union[sv.Detections, Detections, InstanceDetections],
) -> None:
    if isinstance(first, sv.Detections):
        assert first == second
        return
    assert type(first) is type(second)
    assert torch.equal(first.xyxy, second.xyxy)
    assert torch.equal(first.class_id, second.class_id)
    assert torch.equal(first.confidence, second.confidence)
    assert first.image_metadata == second.image_metadata
    assert first.bboxes_metadata == second.bboxes_metadata


# ---------------------------------------------------------------------------
# T5: manifest
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_manifest_parses_the_v2_type_only(tensor: bool) -> None:
    manifest = _v2(tensor).MaskAreaMeasurementManifest

    parsed = manifest.model_validate(
        {
            "type": "roboflow_core/mask_area_measurement@v2",
            "name": "area",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == "roboflow_core/mask_area_measurement@v2"
    assert parsed.pixels_per_unit == 1.0
    assert get_args(manifest.model_fields["type"].annotation) == (
        "roboflow_core/mask_area_measurement@v2",
    )
    with pytest.raises(ValidationError):
        manifest.model_validate(
            {
                "type": "roboflow_core/mask_area_measurement@v1",
                "name": "area",
                "predictions": "$steps.model.predictions",
            }
        )


@BOTH_REPRESENTATIONS
def test_manifest_adds_the_oriented_kind_to_input_and_output(tensor: bool) -> None:
    v1_manifest = _v1(tensor).MaskAreaMeasurementManifest
    v2_manifest = _v2(tensor).MaskAreaMeasurementManifest

    accepted = kind_names(v2_manifest.model_json_schema(), "predictions")
    outputs = v2_manifest.describe_outputs()

    assert sorted(accepted) == sorted(DETECTION_KINDS)
    assert [output.name for output in outputs] == ["predictions"]
    # The oriented kind comes last: for ordinary detections the serializers are
    # tried in the order of v1.
    assert [kind.name for kind in outputs[0].kind] == DETECTION_KINDS
    v1_kinds = [kind.name for kind in v1_manifest.describe_outputs()[0].kind]
    assert v1_kinds == DETECTION_KINDS[:2]
    assert (
        v2_manifest.get_execution_engine_compatibility()
        == v1_manifest.get_execution_engine_compatibility()
    )
    assert set(v2_manifest.model_fields) == set(v1_manifest.model_fields)


def test_manifests_of_both_representations_have_the_same_surface() -> None:
    numpy_manifest = _v2(False).MaskAreaMeasurementManifest
    tensor_manifest = _v2(True).MaskAreaMeasurementManifest

    assert set(numpy_manifest.model_fields) == set(tensor_manifest.model_fields)
    assert kind_names(numpy_manifest.model_json_schema(), "predictions") == kind_names(
        tensor_manifest.model_json_schema(), "predictions"
    )
    assert [kind.name for kind in numpy_manifest.describe_outputs()[0].kind] == [
        kind.name for kind in tensor_manifest.describe_outputs()[0].kind
    ]


def test_loader_registers_v1_and_v2() -> None:
    tensor = ENABLE_TENSOR_DATA_REPRESENTATION
    blocks = loader.load_blocks()

    assert _v1(tensor).MaskAreaMeasurementBlockV1 in blocks
    assert _v2(tensor).MaskAreaMeasurementBlockV2 in blocks


# ---------------------------------------------------------------------------
# T2: ordinary detections give the output of v1
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("pixels_per_unit", [1.0, 130.0, 0.0, -2.0])
@pytest.mark.parametrize("case", sorted(UPRIGHT_INPUTS))
def test_v2_matches_v1_for_upright_input(
    case: str, pixels_per_unit: float, tensor: bool
) -> None:
    v1_input = UPRIGHT_INPUTS[case](tensor)
    v2_input = UPRIGHT_INPUTS[case](tensor)

    v1_result = _v1(tensor).MaskAreaMeasurementBlockV1().run(v1_input, pixels_per_unit)
    v2_result = _v2(tensor).MaskAreaMeasurementBlockV2().run(v2_input, pixels_per_unit)

    assert list(v2_result) == list(v1_result) == ["predictions"]
    # v1 writes the areas into the detections it was given; v2 returns a new
    # carrier, with the same values.
    assert v1_result["predictions"] is v1_input
    assert v2_result["predictions"] is not v2_input
    _assert_equal_detections(v2_result["predictions"], v1_result["predictions"])
    for key in ("area_px", "area_converted"):
        if len(v1_input) or not tensor:
            assert row_values(v2_result["predictions"], key) == row_values(
                v1_result["predictions"], key
            )


@BOTH_REPRESENTATIONS
def test_upright_box_area_is_still_width_times_height(tensor: bool) -> None:
    result = (
        _v2(tensor).MaskAreaMeasurementBlockV2().run(upright(BOXES, tensor=tensor), 10)
    )

    assert row_values(result["predictions"], "area_px") == [1500.0, 8000.0, 0.0]
    assert row_values(result["predictions"], "area_converted") == [15.0, 80.0, 0.0]


INPUTS_OF_EVERY_TYPE = {
    **UPRIGHT_INPUTS,
    "oriented": lambda tensor: oriented(TILTED, tensor=tensor),
    "oriented, no detections": lambda tensor: oriented(tensor=tensor),
}


def _row_keys(
    detections: Union[sv.Detections, Detections, InstanceDetections],
) -> Optional[List[List[str]]]:
    """List the per-detection keys: of `data`, or of every row dict."""
    if isinstance(detections, sv.Detections):
        return [list(detections.data)]
    if detections.bboxes_metadata is None:
        return None
    return [list(row) for row in detections.bboxes_metadata]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("case", sorted(INPUTS_OF_EVERY_TYPE))
def test_v2_leaves_its_input_unchanged(case: str, tensor: bool) -> None:
    # given: steps wired to the same selector receive this very object
    predictions = INPUTS_OF_EVERY_TYPE[case](tensor)
    keys_before = _row_keys(predictions)
    rows = predictions.bboxes_metadata if tensor else [predictions.data]
    values_before = [dict(row) for row in rows]

    # when
    output = (
        _v2(tensor).MaskAreaMeasurementBlockV2().run(predictions, 10.0)["predictions"]
    )

    # then: the input holds the dicts, keys and values it held
    assert output is not predictions
    assert "area_px" not in str(keys_before)
    assert _row_keys(predictions) == keys_before
    rows_after = predictions.bboxes_metadata if tensor else [predictions.data]
    if tensor:
        assert rows_after is rows
    assert len(rows_after) == len(rows)
    for row_after, row, values in zip(rows_after, rows, values_before):
        assert row_after is row
        assert all(row[key] is value for key, value in values.items())
    # and the output holds its own dicts, with the two areas added
    output_rows = output.bboxes_metadata if tensor else [output.data]
    assert len(output_rows) == len(rows)
    for output_row, row in zip(output_rows, rows):
        assert output_row is not row
        assert set(output_row) == set(row) | {"area_px", "area_converted"}


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("case", sorted(INPUTS_OF_EVERY_TYPE))
def test_v2_output_shares_arrays_and_header_with_its_input(
    case: str, tensor: bool
) -> None:
    # given
    predictions = INPUTS_OF_EVERY_TYPE[case](tensor)

    # when
    output = _v2(tensor).MaskAreaMeasurementBlockV2().run(predictions)["predictions"]

    # then: a shallow copy; boxes, masks and the per-image header are not copied
    assert type(output) is type(predictions)
    assert output.xyxy is predictions.xyxy
    assert output.confidence is predictions.confidence
    assert output.class_id is predictions.class_id
    assert getattr(output, "mask", None) is getattr(predictions, "mask", None)
    if tensor:
        assert output.image_metadata is predictions.image_metadata
    else:
        assert output.tracker_id is predictions.tracker_id
        assert output.metadata is predictions.metadata
        for key, column in predictions.data.items():
            assert output.data[key] is column


def test_tensor_v2_leaves_an_input_without_row_metadata_unchanged() -> None:
    # given
    predictions = Detections(
        xyxy=torch.tensor([[10.0, 20.0, 60.0, 50.0]]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.9]),
    )

    # when
    output = (
        _v2(True).MaskAreaMeasurementBlockV2().run(predictions, 10.0)["predictions"]
    )

    # then
    assert predictions.bboxes_metadata is None
    assert output.bboxes_metadata == [{"area_px": 1500.0, "area_converted": 15.0}]


# ---------------------------------------------------------------------------
# T3: oriented detections
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_tilted_box_gets_its_own_area_not_the_area_of_its_bounds(tensor: bool) -> None:
    # given: 120 x 40 px at 30 degrees; its bounds cover 123.923 x 94.641 px
    predictions = oriented(TILTED, tensor=tensor)
    before = serialise_native_obb(predictions)

    # when
    v2_output = (
        _v2(tensor).MaskAreaMeasurementBlockV2().run(predictions, 10.0)["predictions"]
    )
    v1_output = (
        _v1(tensor)
        .MaskAreaMeasurementBlockV1()
        .run(oriented(TILTED, tensor=tensor), 10.0)["predictions"]
    )

    # then: 120 * 40 = 4800 px2, and 4800 / 10^2 = 48 units2
    assert row_values(v2_output, "area_px") == pytest.approx([4800.0], abs=1e-6)
    assert row_values(v2_output, "area_converted") == pytest.approx([48.0], abs=1e-8)
    assert row_values(v1_output, "area_px") == pytest.approx([11728.203], abs=1e-2)
    assert_native_invariants(v2_output)
    # The JSON is the input's JSON plus the two areas of the row.
    after = serialise_native_obb(v2_output)
    row = after["predictions"][0]
    assert row.pop("area_px") == pytest.approx(4800.0, abs=1e-6)
    assert row.pop("area_converted") == pytest.approx(48.0, abs=1e-8)
    assert after == before


@BOTH_REPRESENTATIONS
def test_area_does_not_depend_on_the_angle(tensor: bool) -> None:
    rows = [
        (200.0, 150.0, 120.0, 40.0, angle, 0.9, "forklift")
        for angle in range(0, 180, 15)
    ]

    output = (
        _v2(tensor)
        .MaskAreaMeasurementBlockV2()
        .run(oriented(*rows, tensor=tensor))["predictions"]
    )

    assert row_values(output, "area_px") == pytest.approx([4800.0] * 12, abs=1e-6)
    assert row_values(output, "area_converted") == pytest.approx(
        [4800.0] * 12, abs=1e-6
    )
    assert_native_invariants(output)


@BOTH_REPRESENTATIONS
def test_warped_quadrilateral_gets_the_area_of_the_quadrilateral(tensor: bool) -> None:
    # given: a trapezoid with parallel sides of 100 and 60 px, 40 px apart
    predictions = oriented_quadrilateral(TRAPEZOID, tensor=tensor)

    # when
    output = _v2(tensor).MaskAreaMeasurementBlockV2().run(predictions)["predictions"]

    # then: (100 + 60) / 2 * 40 = 3200 px2; its bounds cover 4000 px2
    assert row_values(output, "area_px") == pytest.approx([3200.0], abs=1e-6)
    assert_native_invariants(output)
    assert serialise_native_obb(output)["predictions"][0]["corners"] == TRAPEZOID


@BOTH_REPRESENTATIONS
def test_empty_oriented_prediction_stays_an_empty_oriented_prediction(
    tensor: bool,
) -> None:
    predictions = oriented(tensor=tensor)
    before = serialise_native_obb(predictions)

    output = _v2(tensor).MaskAreaMeasurementBlockV2().run(predictions)["predictions"]

    assert len(output) == 0
    assert_native_invariants(output)
    assert serialise_native_obb(output) == before
    if not tensor:
        assert output.data["area_px"].shape == (0,)
        assert output.data["area_converted"].shape == (0,)


# ---------------------------------------------------------------------------
# T4: inside a workflow, through the Execution Engine
# ---------------------------------------------------------------------------

WORKFLOW_STEPS = [
    filter_step("filter", "$inputs.predictions"),
    {
        "type": "roboflow_core/mask_area_measurement@v2",
        "name": "area",
        "predictions": "$steps.filter.predictions",
        "pixels_per_unit": 10.0,
    },
    {
        "type": "roboflow_core/property_definition@v1",
        "name": "area_px",
        "data": "$steps.area.predictions",
        "operations": [
            {"type": "DetectionsPropertyExtract", "property_name": "area_px"}
        ],
    },
]
WORKFLOW_OUTPUTS = {
    "predictions": "$steps.area.predictions",
    "area_px": "$steps.area_px.output",
}


def test_workflow_measures_an_oriented_prediction() -> None:
    payload = oriented_payload(TILTED)

    result = run_oriented_workflow(
        WORKFLOW_STEPS, WORKFLOW_OUTPUTS, predictions=payload
    )

    assert result["area_px"] == pytest.approx([4800.0], abs=1e-6)
    serialized = result["predictions"]
    assert serialized["task_type"] == "oriented-object-detection"
    assert serialized["class_heading"] == payload["class_heading"]
    assert len(serialized["predictions"]) == 1
    row = serialized["predictions"][0]
    assert row["obb"] == pytest.approx(payload["predictions"][0]["obb"], abs=1e-9)
    assert row["detection_id"] == "forklift-0"
    # The JSON row holds both areas: 120 * 40 = 4800 px2, and 4800 / 10^2 = 48.
    assert type(row["area_px"]) is float
    assert type(row["area_converted"]) is float
    assert row["area_px"] == pytest.approx(4800.0, abs=1e-6)
    assert row["area_converted"] == pytest.approx(48.0, abs=1e-8)


def test_workflow_output_is_a_valid_oriented_carrier_with_the_areas() -> None:
    result = run_oriented_workflow(
        WORKFLOW_STEPS,
        WORKFLOW_OUTPUTS,
        serialize_results=False,
        predictions=oriented_payload(TILTED),
    )

    assert_native_invariants(result["predictions"])
    assert row_values(result["predictions"], "area_px") == pytest.approx([4800.0])
    assert row_values(result["predictions"], "area_converted") == pytest.approx([48.0])


def test_two_area_steps_on_one_prediction_each_report_their_own_unit() -> None:
    # given: both steps read the same prediction; 120 * 40 = 4800 px2
    steps = [
        {
            "type": "roboflow_core/mask_area_measurement@v2",
            "name": name,
            "predictions": "$inputs.predictions",
            "pixels_per_unit": pixels_per_unit,
        }
        for name, pixels_per_unit in [("coarse", 10.0), ("fine", 20.0)]
    ]

    # when
    result = run_oriented_workflow(
        steps,
        {
            "coarse": "$steps.coarse.predictions",
            "fine": "$steps.fine.predictions",
        },
        serialize_results=False,
        predictions=oriented_payload(TILTED),
    )

    # then: 4800 / 10^2 = 48 and 4800 / 20^2 = 12
    assert result["coarse"] is not result["fine"]
    assert row_values(result["coarse"], "area_converted") == pytest.approx([48.0])
    assert row_values(result["fine"], "area_converted") == pytest.approx([12.0])
    assert row_values(result["coarse"], "area_px") == pytest.approx([4800.0])
    assert row_values(result["fine"], "area_px") == pytest.approx([4800.0])
    assert_native_invariants(result["coarse"])
    assert_native_invariants(result["fine"])


def test_area_step_does_not_add_its_values_to_a_step_that_reads_the_same_input() -> (
    None
):
    # given: a filter and an area step read the same prediction
    steps = [
        filter_step("filter", "$inputs.predictions"),
        {
            "type": "roboflow_core/mask_area_measurement@v2",
            "name": "area",
            "predictions": "$inputs.predictions",
            "pixels_per_unit": 10.0,
        },
    ]

    # when
    result = run_oriented_workflow(
        steps,
        {"filter": "$steps.filter.predictions", "area": "$steps.area.predictions"},
        predictions=oriented_payload(TILTED),
    )

    # then
    assert result["area"]["predictions"][0]["area_px"] == pytest.approx(4800.0)
    assert len(result["filter"]["predictions"]) == 1
    assert "area_px" not in result["filter"]["predictions"][0]
    assert "area_converted" not in result["filter"]["predictions"][0]


def test_workflow_keeps_an_empty_oriented_prediction() -> None:
    result = run_oriented_workflow(
        WORKFLOW_STEPS, WORKFLOW_OUTPUTS, predictions=oriented_payload()
    )

    assert result["area_px"] == []
    assert result["predictions"]["task_type"] == "oriented-object-detection"
    assert result["predictions"]["predictions"] == []
    assert result["predictions"]["image"] == {"height": 300, "width": 400}
