"""Overlap Analysis v2: v1 behaviour for ordinary detections; an oriented box
is compared by the rotated box itself.

Every test of the block itself runs for the NumPy block and for its tensor
sibling. The workflow tests follow ``ENABLE_TENSOR_DATA_REPRESENTATION``.
"""

import math
from types import ModuleType
from typing import Tuple, Union, get_args

import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps import loader
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections

from tests.unit_tests.core_steps._oriented_measurement_inputs import (
    HEIGHT,
    SHARED_CLASS_ID_ROWS,
    TILTED,
    TILTED_BOUNDS,
    TRAPEZOID,
    WIDTH,
    block_module,
    box_masks,
    filter_step,
    kind_names,
    oriented,
    oriented_from_radians,
    oriented_payload,
    oriented_quadrilateral,
    run_oriented_workflow,
    upright,
)

BOTH_REPRESENTATIONS = pytest.mark.parametrize("tensor", [False, True])
DETECTION_KINDS = [
    "object_detection_prediction",
    "instance_segmentation_prediction",
    "oriented_object_detection_prediction",
]
# The left half of TILTED (120 x 40 px at 30 degrees, centre (200, 150)): a box
# of 60 x 40 px at 30 degrees whose centre lies 30 px back along the long side.
LEFT_HALF = (
    200.0 - 30.0 * math.cos(math.radians(30.0)),
    150.0 - 30.0 * math.sin(math.radians(30.0)),
    60.0,
    40.0,
    30.0,
    0.8,
    "pallet",
)
# Upright, 30 x 30 px, centre (240, 110): inside the bounds of TILTED
# (x 138..262, y 103..197) but outside the tilted box itself.
IN_BOUNDS_ONLY = (240.0, 110.0, 30.0, 30.0, 0.0, 0.6, "card")


def _v1(tensor: bool) -> ModuleType:
    return block_module("fusion.overlap_analysis.v1", tensor=tensor)


def _v2(tensor: bool) -> ModuleType:
    return block_module("fusion.overlap_analysis.v2", tensor=tensor)


def _run_v2(
    tensor: bool,
    reference: Union[sv.Detections, Detections, InstanceDetections],
    candidates: Union[sv.Detections, Detections, InstanceDetections],
    min_overlap: float = 0.0,
) -> list:
    block = _v2(tensor).OverlapAnalysisBlockV2()
    return block.run(reference, candidates, min_overlap)["overlaps"]


def _ratios(overlaps: list) -> list:
    return [record["overlap_ratio"] for record in overlaps]


def _random_boxes(seed: int, count: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    top_left = generator.uniform(0.0, [WIDTH - 120.0, HEIGHT - 120.0], size=(count, 2))
    sizes = generator.uniform(8.0, 110.0, size=(count, 2))
    boxes = np.concatenate((top_left, top_left + sizes), axis=1)
    if count:
        boxes[0, 2] = boxes[0, 0]  # one box without area
    return np.round(boxes, 2)


def _upright_inputs(case: str, tensor: bool) -> Tuple[
    Union[sv.Detections, Detections, InstanceDetections],
    Union[sv.Detections, Detections, InstanceDetections],
]:
    kind, seed = case.split("/")
    seed = int(seed)
    reference_boxes = _random_boxes(seed, 6)
    candidate_boxes = _random_boxes(seed + 100, 7)
    if kind == "boxes":
        return upright(reference_boxes, tensor=tensor), upright(
            candidate_boxes, tensor=tensor
        )
    if kind == "masks":
        return (
            upright(reference_boxes, tensor=tensor, masks=box_masks(reference_boxes)),
            upright(candidate_boxes, tensor=tensor, masks=box_masks(candidate_boxes)),
        )
    if kind == "masks against boxes":
        masks = box_masks(reference_boxes)
        masks[1] = False  # an empty mask falls back to its box
        return (
            upright(reference_boxes, tensor=tensor, masks=masks),
            upright(candidate_boxes, tensor=tensor),
        )
    if kind == "no reference":
        return upright([], tensor=tensor), upright(candidate_boxes, tensor=tensor)
    if kind == "no candidates":
        return upright(reference_boxes, tensor=tensor), upright([], tensor=tensor)
    raise AssertionError(case)


UPRIGHT_CASES = (
    [f"boxes/{seed}" for seed in range(6)]
    + [f"masks/{seed}" for seed in range(3)]
    + [f"masks against boxes/{seed}" for seed in range(3)]
    + ["no reference/0", "no candidates/0"]
)


# ---------------------------------------------------------------------------
# T5: manifest
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_manifest_parses_the_v2_type_only(tensor: bool) -> None:
    v1_manifest = _v1(tensor).BlockManifest
    v2_manifest = _v2(tensor).BlockManifest
    definition = {
        "type": "roboflow_core/overlap_analysis@v2",
        "name": "overlap",
        "reference_predictions": "$steps.a.predictions",
        "candidate_predictions": "$steps.b.predictions",
    }

    parsed = v2_manifest.model_validate(definition)

    assert parsed.type == "roboflow_core/overlap_analysis@v2"
    assert parsed.min_overlap == 0.1
    assert get_args(v2_manifest.model_fields["type"].annotation) == (
        "roboflow_core/overlap_analysis@v2",
    )
    # The short alias stays with v1, so existing definitions keep their version.
    for other_type in ("roboflow_core/overlap_analysis@v1", "OverlapAnalysis"):
        with pytest.raises(ValidationError):
            v2_manifest.model_validate({**definition, "type": other_type})
        assert v1_manifest.model_validate({**definition, "type": other_type})


@BOTH_REPRESENTATIONS
def test_manifest_adds_the_oriented_kind_to_both_inputs(tensor: bool) -> None:
    v1_manifest = _v1(tensor).BlockManifest
    v2_manifest = _v2(tensor).BlockManifest
    schema = v2_manifest.model_json_schema()

    assert kind_names(schema, "reference_predictions") == DETECTION_KINDS
    assert kind_names(schema, "candidate_predictions") == DETECTION_KINDS
    outputs = v2_manifest.describe_outputs()
    assert [
        (output.name, [kind.name for kind in output.kind]) for output in outputs
    ] == [("overlaps", ["detections_overlaps"])]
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
    for field in ("reference_predictions", "candidate_predictions"):
        assert kind_names(numpy_manifest.model_json_schema(), field) == kind_names(
            tensor_manifest.model_json_schema(), field
        )
    assert numpy_manifest.describe_outputs() == tensor_manifest.describe_outputs()


def test_loader_registers_v1_and_v2() -> None:
    tensor = ENABLE_TENSOR_DATA_REPRESENTATION
    blocks = loader.load_blocks()

    assert _v1(tensor).OverlapAnalysisBlockV1 in blocks
    assert _v2(tensor).OverlapAnalysisBlockV2 in blocks


# ---------------------------------------------------------------------------
# T2: ordinary detections give the output of v1
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("min_overlap", [0.0, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("case", UPRIGHT_CASES)
def test_v2_matches_v1_for_upright_input(
    case: str, min_overlap: float, tensor: bool
) -> None:
    v1_result = (
        _v1(tensor)
        .OverlapAnalysisBlockV1()
        .run(*_upright_inputs(case, tensor), min_overlap)
    )
    v2_result = (
        _v2(tensor)
        .OverlapAnalysisBlockV2()
        .run(*_upright_inputs(case, tensor), min_overlap)
    )

    assert v2_result == v1_result
    assert list(v2_result) == ["overlaps"]
    for v1_record, v2_record in zip(v1_result["overlaps"], v2_result["overlaps"]):
        assert list(v2_record) == list(v1_record)
        assert [type(value) for value in v2_record.values()] == [
            type(value) for value in v1_record.values()
        ]


@BOTH_REPRESENTATIONS
def test_upright_parity_cases_report_overlaps(tensor: bool) -> None:
    # Guards the parity test above against comparing two empty results.
    for case in ("boxes/0", "masks/0", "masks against boxes/0"):
        assert len(_run_v2(tensor, *_upright_inputs(case, tensor))) >= 5


@BOTH_REPRESENTATIONS
def test_upright_boxes_are_still_compared_by_their_box(tensor: bool) -> None:
    # The candidate covers the right half of the reference.
    overlaps = _run_v2(
        tensor,
        upright([[0, 0, 100, 100]], tensor=tensor, class_names=["shelf"]),
        upright([[50, 0, 200, 100]], tensor=tensor, class_names=["box"]),
    )

    assert overlaps == [
        {
            "reference_class": "shelf",
            "reference_confidence": 0.5,
            "candidate_class": "box",
            "candidate_confidence": 0.5,
            "overlap_ratio": 0.5,
            "reference_detection_id": "upright-0",
            "candidate_detection_id": "upright-0",
        }
    ]


# ---------------------------------------------------------------------------
# T3: oriented detections
# ---------------------------------------------------------------------------


@BOTH_REPRESENTATIONS
def test_tilted_boxes_are_compared_by_the_rotated_box(tensor: bool) -> None:
    # given: the reference is 120 x 40 px at 30 degrees; the candidate is its
    # left half, 60 x 40 px at the same angle
    reference = oriented(TILTED, tensor=tensor)
    candidates = oriented(LEFT_HALF, tensor=tensor)

    # when
    overlaps = _run_v2(tensor, reference, candidates)

    # then: 2400 px2 of the 4800 px2 are shared
    assert len(overlaps) == 1
    record = overlaps[0]
    assert record["overlap_ratio"] == pytest.approx(0.5, abs=1e-9)
    assert {key: value for key, value in record.items() if key != "overlap_ratio"} == {
        "reference_class": "forklift",
        "reference_confidence": 0.9,
        "candidate_class": "pallet",
        "candidate_confidence": 0.8,
        "reference_detection_id": "forklift-0",
        "candidate_detection_id": "pallet-0",
    }


@BOTH_REPRESENTATIONS
def test_the_ratio_is_relative_to_the_reference_box(tensor: bool) -> None:
    # The half lies entirely inside the whole box.
    overlaps = _run_v2(
        tensor, oriented(LEFT_HALF, tensor=tensor), oriented(TILTED, tensor=tensor)
    )

    assert _ratios(overlaps) == pytest.approx([1.0], abs=1e-9)


@BOTH_REPRESENTATIONS
def test_candidate_inside_the_bounds_but_outside_the_box_is_not_reported(
    tensor: bool,
) -> None:
    arguments = (
        oriented(TILTED, tensor=tensor),
        oriented(IN_BOUNDS_ONLY, tensor=tensor),
        0.0,
    )

    v2_overlaps = _v2(tensor).OverlapAnalysisBlockV2().run(*arguments)["overlaps"]
    v1_overlaps = _v1(tensor).OverlapAnalysisBlockV1().run(*arguments)["overlaps"]

    assert v2_overlaps == []
    # v1 compares the upright bounds (123.923 x 94.641 px): 30 x 22.321 px of the
    # candidate lie inside them, and 669.6 / 11728.2 = 0.0571.
    assert _ratios(v1_overlaps) == pytest.approx([0.0571], abs=1e-4)


@BOTH_REPRESENTATIONS
def test_only_pairs_above_the_threshold_are_reported(tensor: bool) -> None:
    candidates = oriented(LEFT_HALF, IN_BOUNDS_ONLY, TILTED, tensor=tensor)

    at_half = _run_v2(tensor, oriented(TILTED, tensor=tensor), candidates, 0.4)
    above_half = _run_v2(tensor, oriented(TILTED, tensor=tensor), candidates, 0.6)

    assert [record["candidate_detection_id"] for record in at_half] == [
        "pallet-0",
        "forklift-2",
    ]
    assert _ratios(at_half) == pytest.approx([0.5, 1.0], abs=1e-9)
    assert [record["candidate_detection_id"] for record in above_half] == ["forklift-2"]


@BOTH_REPRESENTATIONS
def test_boxes_equal_up_to_float_rounding_overlap_fully(tensor: bool) -> None:
    # Without a grid GEOS 3.11.4 finds no shared area for this pair.
    reference = oriented_from_radians(
        ([50.0, 50.0, 120.0, 40.0, 0.6403], "forklift", 0), tensor=tensor
    )
    candidates = oriented_from_radians(
        ([50.00000000000001, 50.00000000000001, 120.0, 40.0, 0.6403], "forklift", 0),
        tensor=tensor,
    )

    overlaps = _run_v2(tensor, reference, candidates, 0.1)

    assert _ratios(overlaps) == pytest.approx([1.0], abs=1e-6)


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("radians", [math.pi / 36, math.pi / 180])
def test_oriented_box_against_itself_overlaps_by_exactly_one(
    radians: float, tensor: bool
) -> None:
    # Without the check for equal corners the first angle gives
    # 0.9999999999999998 and the second 1.0000000000000002.
    box = oriented_from_radians(
        ([200.0, 150.0, 120.0, 40.0, radians], "forklift", 0), tensor=tensor
    )

    overlaps = _run_v2(tensor, box, box, 1.0)

    assert _ratios(overlaps) == [1.0]


@BOTH_REPRESENTATIONS
def test_ratio_of_a_covered_oriented_box_does_not_exceed_one(tensor: bool) -> None:
    # The candidate is the whole image. At 14 degrees the shared area comes out
    # larger than the area of the box by float rounding.
    reference = oriented_from_radians(
        ([200.0, 150.0, 120.0, 40.0, math.radians(14.0)], "forklift", 0),
        tensor=tensor,
    )
    candidates = upright([[0, 0, WIDTH, HEIGHT]], tensor=tensor)

    (ratio,) = _ratios(_run_v2(tensor, reference, candidates, 0.1))

    assert ratio <= 1.0
    assert ratio == pytest.approx(1.0, abs=1e-6)


# A square of 250 x 250 px with the centre of TILTED. A box of 120 x 40 px with
# that centre lies at least 61 px inside it at every angle.
AROUND_TILTED = (200.0, 150.0, 250.0, 250.0, 0.0, 0.8, "pallet")
AROUND_TILTED_BOUNDS = [75.0, 25.0, 325.0, 275.0]
CONTAINED_ANGLES = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 45.0, 90.0]


def _turned(degrees: float) -> tuple:
    return (200.0, 150.0, 120.0, 40.0, degrees, 0.9, "forklift")


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", CONTAINED_ANGLES)
def test_oriented_box_inside_an_oriented_candidate_overlaps_by_exactly_one(
    degrees: float, tensor: bool
) -> None:
    # Without the containment check the shared area at 10, 20 and 25 degrees is
    # smaller than the area of the box by float rounding (0.99999999998...).
    reference = oriented(_turned(degrees), tensor=tensor)
    candidates = oriented(AROUND_TILTED, tensor=tensor)

    overlaps = _run_v2(tensor, reference, candidates, 1.0)

    assert _ratios(overlaps) == [1.0]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", CONTAINED_ANGLES)
def test_oriented_box_inside_an_upright_candidate_overlaps_by_exactly_one(
    degrees: float, tensor: bool
) -> None:
    reference = oriented(_turned(degrees), tensor=tensor)
    candidates = upright([AROUND_TILTED_BOUNDS], tensor=tensor)

    overlaps = _run_v2(tensor, reference, candidates, 1.0)

    assert _ratios(overlaps) == [1.0]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", [10.0, 20.0, 25.0, 40.0])
def test_upright_box_inside_an_oriented_candidate_overlaps_by_exactly_one(
    degrees: float, tensor: bool
) -> None:
    reference = upright([[170.0, 120.0, 230.0, 180.0]], tensor=tensor)
    candidates = oriented(
        (200.0, 150.0, 250.0, 250.0, degrees, 0.8, "pallet"), tensor=tensor
    )

    overlaps = _run_v2(tensor, reference, candidates, 1.0)

    assert _ratios(overlaps) == [1.0]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", [10.0, 20.0, 25.0, 170.0])
@pytest.mark.parametrize("size", [(200.0, 40.0), (120.0, 80.0)])
def test_oriented_box_sharing_edges_with_its_candidate_overlaps_by_exactly_one(
    size: tuple, degrees: float, tensor: bool
) -> None:
    # Same centre and angle; the candidate is longer or wider, so two edges of
    # the box lie on edges of the candidate.
    reference = oriented(_turned(degrees), tensor=tensor)
    candidates = oriented((200.0, 150.0, *size, degrees, 0.8, "pallet"), tensor=tensor)

    overlaps = _run_v2(tensor, reference, candidates, 1.0)

    assert _ratios(overlaps) == [1.0]


@BOTH_REPRESENTATIONS
@pytest.mark.parametrize("degrees", [10.0, 20.0, 25.0])
def test_oriented_box_one_pixel_outside_the_candidate_does_not_overlap_fully(
    degrees: float, tensor: bool
) -> None:
    reference = oriented(_turned(degrees), tensor=tensor)
    turn = math.radians(degrees)
    rightmost = 200.0 + 60.0 * math.cos(turn) + 20.0 * math.sin(turn)
    # The candidate ends 1 px before the rightmost corner of the box.
    candidates = upright([[75.0, 25.0, rightmost - 1.0, 275.0]], tensor=tensor)

    (ratio,) = _ratios(_run_v2(tensor, reference, candidates, 0.0))

    assert 0.999 < ratio < 1.0 - 1e-6
    assert _run_v2(tensor, reference, candidates, 1.0) == []


@BOTH_REPRESENTATIONS
def test_oriented_detections_keep_their_own_class_name(tensor: bool) -> None:
    # "A" and "B" share class id 0; the boxes do not touch each other.
    predictions = oriented_from_radians(*SHARED_CLASS_ID_ROWS, tensor=tensor)

    overlaps = _run_v2(tensor, predictions, predictions, 0.1)

    assert [
        (
            record["reference_detection_id"],
            record["reference_class"],
            record["candidate_class"],
        )
        for record in overlaps
    ] == [("A-0", "A", "A"), ("B-1", "B", "B"), ("C-2", "C", "C")]


@BOTH_REPRESENTATIONS
def test_oriented_reference_against_upright_candidates(tensor: bool) -> None:
    # given: a line through the centre of a rectangle halves it, so everything
    # right of x = 200 covers half of TILTED; the whole image covers all of it;
    # the last box touches the bounds of TILTED only
    candidates = upright(
        [[200, 0, WIDTH, HEIGHT], [0, 0, WIDTH, HEIGHT], [130, 180, 150, 200]],
        tensor=tensor,
    )

    overlaps = _run_v2(tensor, oriented(TILTED, tensor=tensor), candidates)

    assert [record["candidate_detection_id"] for record in overlaps] == [
        "upright-0",
        "upright-1",
    ]
    assert _ratios(overlaps) == pytest.approx([0.5, 1.0], abs=1e-9)


@BOTH_REPRESENTATIONS
def test_upright_reference_against_oriented_candidate(tensor: bool) -> None:
    # The reference is the upright bounds of TILTED: 123.923 x 94.641 px.
    overlaps = _run_v2(
        tensor,
        upright([TILTED_BOUNDS], tensor=tensor),
        oriented(TILTED, tensor=tensor),
    )

    # 4800 / (123.923 * 94.641) = 0.40927
    assert _ratios(overlaps) == pytest.approx([0.40927], abs=1e-4)


@BOTH_REPRESENTATIONS
def test_oriented_reference_against_a_mask(tensor: bool) -> None:
    # The mask fills everything right of x = 200: half of TILTED.
    box = [[200, 0, WIDTH, HEIGHT]]
    candidates = upright(box, tensor=tensor, masks=box_masks(box, margin=0))

    overlaps = _run_v2(tensor, oriented(TILTED, tensor=tensor), candidates)

    # The mask polygon runs through pixel centres, hence the tolerance.
    assert _ratios(overlaps) == pytest.approx([0.5], abs=0.01)


@BOTH_REPRESENTATIONS
def test_warped_quadrilateral_is_compared_by_the_quadrilateral(tensor: bool) -> None:
    # given: a trapezoid, symmetric about x = 150, with an area of 3200 px2
    reference = oriented_quadrilateral(TRAPEZOID, tensor=tensor)
    # x 100..150 is its left half; x 100..110 holds a corner triangle of
    # 10 * 20 / 2 = 100 px2
    candidates = upright([[100, 100, 150, 140], [100, 100, 110, 140]], tensor=tensor)

    overlaps = _run_v2(tensor, reference, candidates)

    assert _ratios(overlaps) == pytest.approx([0.5, 100.0 / 3200.0], abs=1e-9)


@BOTH_REPRESENTATIONS
def test_empty_oriented_predictions_give_no_overlaps(tensor: bool) -> None:
    empty, tilted = oriented(tensor=tensor), oriented(TILTED, tensor=tensor)

    assert _run_v2(tensor, tilted, empty) == []
    assert _run_v2(tensor, empty, tilted) == []
    assert _run_v2(tensor, empty, empty) == []
    assert _run_v2(tensor, empty, upright([[0, 0, 10, 10]], tensor=tensor)) == []


@BOTH_REPRESENTATIONS
def test_oriented_box_without_area_is_not_reported(tensor: bool) -> None:
    line = [[100.0, 100.0], [200.0, 150.0], [200.0, 150.0], [100.0, 100.0]]
    everything = upright([[0, 0, WIDTH, HEIGHT]], tensor=tensor)

    as_reference = _run_v2(
        tensor, oriented_quadrilateral(line, tensor=tensor), everything
    )
    as_candidate = _run_v2(
        tensor, everything, oriented_quadrilateral(line, tensor=tensor)
    )

    assert as_reference == []
    assert as_candidate == []


# ---------------------------------------------------------------------------
# T4: inside a workflow, through the Execution Engine
# ---------------------------------------------------------------------------

WORKFLOW_STEPS = [
    filter_step("reference_filter", "$inputs.reference"),
    filter_step("candidate_filter", "$inputs.candidates"),
    {
        "type": "roboflow_core/overlap_analysis@v2",
        "name": "overlap",
        "reference_predictions": "$steps.reference_filter.predictions",
        "candidate_predictions": "$steps.candidate_filter.predictions",
        "min_overlap": 0.0,
    },
]
WORKFLOW_OUTPUTS = {"overlaps": "$steps.overlap.overlaps"}


def test_workflow_reports_overlap_of_oriented_predictions() -> None:
    result = run_oriented_workflow(
        WORKFLOW_STEPS,
        WORKFLOW_OUTPUTS,
        reference=oriented_payload(TILTED),
        candidates=oriented_payload(IN_BOUNDS_ONLY, LEFT_HALF),
    )

    assert len(result["overlaps"]) == 1
    record = result["overlaps"][0]
    assert record["overlap_ratio"] == pytest.approx(0.5, abs=1e-9)
    assert {key: value for key, value in record.items() if key != "overlap_ratio"} == {
        "reference_class": "forklift",
        "reference_confidence": 0.9,
        "candidate_class": "pallet",
        "candidate_confidence": 0.8,
        "reference_detection_id": "forklift-0",
        "candidate_detection_id": "pallet-1",
    }


def test_workflow_with_empty_oriented_predictions() -> None:
    result = run_oriented_workflow(
        WORKFLOW_STEPS,
        WORKFLOW_OUTPUTS,
        reference=oriented_payload(TILTED),
        candidates=oriented_payload(),
    )

    assert result["overlaps"] == []


@pytest.mark.parametrize("degrees", CONTAINED_ANGLES)
def test_workflow_reports_a_contained_oriented_box_at_the_full_threshold(
    degrees: float,
) -> None:
    steps = WORKFLOW_STEPS[:2] + [
        {**WORKFLOW_STEPS[2], "name": name, "type": block_type, "min_overlap": 1.0}
        for name, block_type in [
            ("overlap", "roboflow_core/overlap_analysis@v2"),
            ("overlap_v1", "roboflow_core/overlap_analysis@v1"),
        ]
    ]

    result = run_oriented_workflow(
        steps,
        {**WORKFLOW_OUTPUTS, "overlaps_v1": "$steps.overlap_v1.overlaps"},
        reference=oriented_payload(_turned(degrees)),
        candidates=oriented_payload(AROUND_TILTED),
    )

    # v1 compares the upright bounds; both versions report the full containment.
    assert result["overlaps"] == result["overlaps_v1"]
    assert result["overlaps"] == [
        {
            "reference_class": "forklift",
            "reference_confidence": 0.9,
            "candidate_class": "pallet",
            "candidate_confidence": 0.8,
            "overlap_ratio": 1.0,
            "reference_detection_id": "forklift-0",
            "candidate_detection_id": "pallet-0",
        }
    ]
