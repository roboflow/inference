"""Query-language operations on oriented detections, on both carriers.

`DetectionsShift`, `DetectionsOffset`, `DetectionsRename` and the `size`
property (extraction, sorting, filtering) follow the oriented box. Every test
that takes ``tensor`` runs for the NumPy carrier (``sv.Detections``) and for the
tensor carrier (``inference_models`` ``Detections``): the flag the operations
dispatch on is set per test. The workflow test at the bottom runs in the
representation the process is configured for.

Expected values are computed by hand for one 120x40 box at 30 degrees:

* corners (front edge first): (158.0385, 102.6795), (261.9615, 162.6795),
  (241.9615, 197.3205), (138.0385, 137.3205);
* upright bounds: [138.0385, 102.6795, 261.9615, 197.3205], an area of
  123.9230 * 94.6410 = 11728.2 px2, where the box itself covers 4800 px2.
"""

import math
from typing import Any, Dict, List, Optional, Type, Union

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import (
    is_native_obb,
    native_corners,
    native_obb_from_inference,
    native_obb_to_tensor,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.query_language.entities.operations import (
    DetectionsOffset,
    DetectionsRename,
    DetectionsShift,
    OperationDefinition,
)
from roboflow_workflows.core_steps.common.query_language.operations.core import (
    execute_operations,
)
from roboflow_workflows.core_steps.common.query_language.operations.detection import (
    base as detection_base,
)
from roboflow_workflows.core_steps.common.query_language.operations.detections import (
    base as detections_base,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference_models.models.base.object_detection import Detections
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

HEIGHT, WIDTH = 300, 400
# (centre x, centre y, width, height, degrees, class id, heading, class name)
FORKLIFT = (200.0, 150.0, 120.0, 40.0, 30.0, 0, True, "forklift")
# Upright bounds of 5600 px2: smaller than the bounds of FORKLIFT (11728.2 px2),
# larger than its true area (4800 px2).
PALLET = (90.0, 60.0, 80.0, 70.0, 0.0, 1, False, "pallet")
FORKLIFT_CORNERS = [
    [158.0385, 102.6795],
    [261.9615, 162.6795],
    [241.9615, 197.3205],
    [138.0385, 137.3205],
]
FORKLIFT_BOUNDS = [138.0385, 102.6795, 261.9615, 197.3205]
CLASS_HEADING = {"forklift": True, "pallet": False}

SHIFT = {"type": "DetectionsShift", "shift_x": 30, "shift_y": 20}
OFFSET = {"type": "DetectionsOffset", "offset_x": 20, "offset_y": 10}
SIZE = {"type": "DetectionsPropertyExtract", "property_name": "size"}


def sort_by_size(ascending: bool) -> dict:
    return {"type": "SortDetections", "mode": "size", "ascending": ascending}


def size_above(threshold: float) -> dict:
    return {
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
                                "property_name": "size",
                            }
                        ],
                    },
                    "comparator": {"type": "(Number) >"},
                    "right_operand": {"type": "StaticOperand", "value": threshold},
                }
            ],
        },
    }


def payload(*rows: tuple) -> dict:
    """The response of an oriented model for the given rows."""
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": WIDTH, "height": HEIGHT},
        "class_heading": dict(CLASS_HEADING),
        "predictions": [
            {
                "obb": [cx, cy, width, height, math.radians(degrees)],
                "confidence": 0.9 - 0.1 * index,
                "class_id": class_id,
                "heading": heading,
                "detection_id": f"detection-{index}",
                "class": name,
            }
            for index, (
                cx,
                cy,
                width,
                height,
                degrees,
                class_id,
                heading,
                name,
            ) in enumerate(rows)
        ],
    }


def oriented(tensor: bool, *rows: tuple) -> Union[sv.Detections, Detections]:
    detections = native_obb_from_inference(payload(*rows))
    return native_obb_to_tensor(detections) if tensor else detections


def upright(
    tensor: bool, with_corners_column: bool = False
) -> Union[sv.Detections, Detections]:
    """Two ordinary boxes; optionally with a corners column but no oriented flag."""
    xyxy = np.array([[10.0, 20.0, 30.0, 60.0], [100.0, 50.0, 400.0, 150.0]])
    class_id = np.array([3, 5])
    confidence = np.array([0.9, 0.8])
    corners = np.array([FORKLIFT_CORNERS, FORKLIFT_CORNERS])
    if tensor:
        rows = [{"xyxyxyxy": box} for box in corners] if with_corners_column else None
        return Detections(
            xyxy=torch.as_tensor(xyxy),
            class_id=torch.as_tensor(class_id),
            confidence=torch.as_tensor(confidence),
            image_metadata={"class_names": {3: "car", 5: "bus"}},
            bboxes_metadata=rows,
        )
    data = {"class_name": np.array(["car", "bus"])}
    if with_corners_column:
        data["xyxyxyxy"] = corners
    return sv.Detections(xyxy=xyxy, class_id=class_id, confidence=confidence, data=data)


def upright_class_names(detections: Union[sv.Detections, Detections]) -> list:
    if isinstance(detections, sv.Detections):
        return detections.data["class_name"].tolist()
    names = detections.image_metadata["class_names"]
    return [names[int(class_id)] for class_id in detections.class_id]


def rows_of(detections: Union[sv.Detections, Detections]) -> list:
    """(class, class id, heading, [cx, cy, width, height, degrees]) per row."""
    return [
        (
            row["class"],
            row["class_id"],
            row["heading"],
            row["obb"][:4] + [math.degrees(row["obb"][4])],
        )
        for row in serialise_native_obb(detections)["predictions"]
    ]


def bounds_of(detections: Union[sv.Detections, Detections]) -> list:
    return np.asarray(detections.xyxy, dtype=np.float64).tolist()


@pytest.fixture(params=[False, True], ids=["numpy", "tensor"])
def tensor(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setattr(
        detections_base, "ENABLE_TENSOR_DATA_REPRESENTATION", request.param
    )
    monkeypatch.setattr(
        detection_base, "ENABLE_TENSOR_DATA_REPRESENTATION", request.param
    )
    return request.param


def test_fixture_matches_the_hand_computed_box(tensor: bool) -> None:
    detections = oriented(tensor, FORKLIFT)

    np.testing.assert_allclose(
        native_corners(detections)[0], FORKLIFT_CORNERS, atol=1e-4
    )
    assert bounds_of(detections)[0] == pytest.approx(FORKLIFT_BOUNDS, abs=1e-4)


def test_shift_moves_the_corners_and_the_bounds(tensor: bool) -> None:
    detections = oriented(tensor, FORKLIFT)
    before = serialise_native_obb(detections)

    result = execute_operations(detections, operations=[SHIFT])

    assert_native_invariants(result)
    np.testing.assert_allclose(
        native_corners(result)[0], np.add(FORKLIFT_CORNERS, [30, 20]), atol=1e-4
    )
    assert bounds_of(result)[0] == pytest.approx(
        [168.0385, 122.6795, 291.9615, 217.3205], abs=1e-4
    )
    (row,) = rows_of(result)
    assert row[:3] == ("forklift", 0, True)
    assert row[3] == pytest.approx([230.0, 170.0, 120.0, 40.0, 30.0], abs=1e-6)
    assert serialise_native_obb(detections) == before
    assert bounds_of(detections)[0] == pytest.approx(FORKLIFT_BOUNDS, abs=1e-4)


def test_offset_grows_the_box_along_its_own_axes(tensor: bool) -> None:
    detections = oriented(tensor, FORKLIFT)
    before = serialise_native_obb(detections)

    result = execute_operations(detections, operations=[OFFSET])

    # 140x50 at 30 degrees around the same centre. Its bounds are
    # 140*cos30 + 50*sin30 = 146.2436 wide and 140*sin30 + 50*cos30 = 113.3013
    # high. Growing the old bounds by 20 and 10 would give 143.9230 x 104.6410.
    assert_native_invariants(result)
    (row,) = rows_of(result)
    assert row[:3] == ("forklift", 0, True)
    assert row[3] == pytest.approx([200.0, 150.0, 140.0, 50.0, 30.0], abs=1e-6)
    assert bounds_of(result)[0] == pytest.approx(
        [126.8782, 93.3494, 273.1218, 206.6506], abs=1e-4
    )
    assert serialise_native_obb(detections) == before


def test_offset_does_not_clamp_to_the_image(tensor: bool) -> None:
    detections = oriented(tensor, FORKLIFT)

    result = execute_operations(
        detections,
        operations=[{"type": "DetectionsOffset", "offset_x": 600, "offset_y": 0}],
    )

    # 720x40 at 30 degrees: the bounds are 643.5383 wide in a 400 px image.
    assert_native_invariants(result)
    assert rows_of(result)[0][3] == pytest.approx(
        [200.0, 150.0, 720.0, 40.0, 30.0], abs=1e-6
    )
    assert bounds_of(result)[0] == pytest.approx(
        [-121.7691, -47.3205, 521.7691, 347.3205], abs=1e-4
    )


@pytest.mark.parametrize("degrees", [0.0, 30.0])
@pytest.mark.parametrize("offset_x, offset_y", [(-10, 0), (-12, 0), (0, -6)])
def test_offset_raises_when_it_uses_up_a_side_of_an_oriented_box(
    tensor: bool, offset_x: int, offset_y: int, degrees: float
) -> None:
    # A 10x6 box: grow_obb stops the used-up side at zero and such a box does
    # not serialize.
    detections = oriented(tensor, (50.0, 50.0, 10.0, 6.0, degrees, 0, True, "forklift"))
    before = serialise_native_obb(detections)

    with pytest.raises(RuntimeInputError, match="used up the width or the height"):
        execute_operations(
            detections,
            operations=[
                {
                    "type": "DetectionsOffset",
                    "offset_x": offset_x,
                    "offset_y": offset_y,
                }
            ],
        )

    assert serialise_native_obb(detections) == before


@pytest.mark.parametrize("degrees", [0.0, 30.0])
def test_offset_shrinks_an_oriented_box_that_keeps_both_sides(
    tensor: bool, degrees: float
) -> None:
    detections = oriented(tensor, (50.0, 50.0, 10.0, 6.0, degrees, 0, True, "forklift"))

    result = execute_operations(
        detections,
        operations=[{"type": "DetectionsOffset", "offset_x": -9, "offset_y": 0}],
    )

    assert_native_invariants(result)
    assert rows_of(result)[0][3] == pytest.approx(
        [50.0, 50.0, 1.0, 6.0, degrees], abs=1e-6
    )


def test_rename_in_strict_mode_keeps_heading_and_rebuilds_the_class_table(
    tensor: bool,
) -> None:
    detections = oriented(tensor, FORKLIFT, PALLET)
    before = serialise_native_obb(detections)

    result = execute_operations(
        detections,
        operations=[
            {
                "type": "DetectionsRename",
                "class_map": {"forklift": "truck", "pallet": "box"},
            }
        ],
    )

    # Strict mode numbers the new names in alphabetical order: box 0, truck 1.
    assert_native_invariants(result)
    assert [row[:3] for row in rows_of(result)] == [
        ("truck", 1, True),
        ("box", 0, False),
    ]
    assert serialise_native_obb(result)["class_heading"] == {
        "truck": True,
        "box": False,
    }
    np.testing.assert_allclose(native_corners(result)[0], FORKLIFT_CORNERS, atol=1e-4)
    assert serialise_native_obb(detections) == before


def test_rename_in_non_strict_mode_gives_new_classes_ids_from_the_offset(
    tensor: bool,
) -> None:
    detections = oriented(tensor, FORKLIFT, PALLET)

    result = execute_operations(
        detections,
        operations=[
            {
                "type": "DetectionsRename",
                "class_map": {"forklift": "truck"},
                "strict": False,
            }
        ],
    )

    assert_native_invariants(result)
    assert [row[:3] for row in rows_of(result)] == [
        ("truck", 1024, True),
        ("pallet", 1, False),
    ]
    assert serialise_native_obb(result)["class_heading"] == {
        "truck": True,
        "pallet": False,
    }


def test_rename_in_strict_mode_requires_every_class_in_the_map(tensor: bool) -> None:
    detections = oriented(tensor, FORKLIFT, PALLET)

    with pytest.raises(detections_base.OperationError, match="'pallet' not found"):
        execute_operations(
            detections,
            operations=[{"type": "DetectionsRename", "class_map": {"forklift": "x"}}],
        )


def test_rename_raises_when_one_name_gets_boxes_with_and_without_a_front(
    tensor: bool,
) -> None:
    detections = oriented(tensor, FORKLIFT, PALLET)
    before = serialise_native_obb(detections)

    with pytest.raises(RuntimeInputError, match="with and without a heading"):
        execute_operations(
            detections,
            operations=[
                {
                    "type": "DetectionsRename",
                    "class_map": {"forklift": "vehicle", "pallet": "vehicle"},
                }
            ],
        )

    assert serialise_native_obb(detections) == before


def test_size_is_the_area_of_the_box_not_of_its_bounds(tensor: bool) -> None:
    detections = oriented(tensor, FORKLIFT, PALLET)

    sizes = execute_operations(detections, operations=[SIZE])

    assert sizes == pytest.approx([4800.0, 5600.0], abs=1e-6)
    assert all(type(size) is float for size in sizes)


def test_sort_by_size_uses_the_area_of_the_box(tensor: bool) -> None:
    # By bounds the forklift (11728.2) would be larger than the pallet (5600).
    detections = oriented(tensor, PALLET, FORKLIFT)

    ascending = execute_operations(detections, operations=[sort_by_size(True)])
    descending = execute_operations(detections, operations=[sort_by_size(False)])

    assert_native_invariants(ascending)
    assert_native_invariants(descending)
    assert [row[0] for row in rows_of(ascending)] == ["forklift", "pallet"]
    assert [row[0] for row in rows_of(descending)] == ["pallet", "forklift"]


def test_filter_by_size_uses_the_area_of_the_box(tensor: bool) -> None:
    # By bounds both boxes would pass a threshold of 5000.
    detections = oriented(tensor, FORKLIFT, PALLET)

    result = execute_operations(detections, operations=[size_above(5000)])

    assert_native_invariants(result)
    assert [row[0] for row in rows_of(result)] == ["pallet"]


def test_size_of_a_warped_quadrilateral_is_its_shoelace_area(tensor: bool) -> None:
    # A trapezoid: parallel sides of 100 and 60, 50 apart -> (100 + 60) / 2 * 50.
    response = payload(FORKLIFT)
    del response["predictions"][0]["obb"]
    response["predictions"][0].update(
        geometry_type="quadrilateral",
        corners=[[100.0, 100.0], [200.0, 100.0], [180.0, 150.0], [120.0, 150.0]],
    )
    detections = native_obb_from_inference(response)
    if tensor:
        detections = native_obb_to_tensor(detections)

    assert execute_operations(detections, operations=[SIZE]) == pytest.approx([4000.0])
    assert len(execute_operations(detections, operations=[size_above(4500)])) == 0
    shifted = execute_operations(detections, operations=[SHIFT])
    assert_native_invariants(shifted)
    np.testing.assert_allclose(
        native_corners(shifted)[0],
        [[130.0, 120.0], [230.0, 120.0], [210.0, 170.0], [150.0, 170.0]],
    )


@pytest.mark.parametrize(
    "operation",
    [
        SHIFT,
        OFFSET,
        {"type": "DetectionsRename", "class_map": {"forklift": "truck"}},
        {
            "type": "DetectionsRename",
            "class_map": {"forklift": "truck"},
            "strict": False,
        },
        sort_by_size(True),
        size_above(5000),
    ],
    ids=["shift", "offset", "rename", "rename-non-strict", "sort", "filter"],
)
def test_empty_oriented_prediction_stays_an_oriented_prediction(
    tensor: bool, operation: dict
) -> None:
    detections = oriented(tensor)

    result = execute_operations(detections, operations=[operation])

    expected = serialise_native_obb(detections)
    if operation["type"] == "DetectionsRename":
        # The class table follows the map on an image without detections too.
        expected["class_heading"] = {"truck": True, "pallet": False}
    assert_native_invariants(result)
    assert len(result) == 0
    assert serialise_native_obb(result) == expected


def test_size_of_an_empty_oriented_prediction_is_an_empty_list(tensor: bool) -> None:
    assert execute_operations(oriented(tensor), operations=[SIZE]) == []


def test_operations_chain_on_oriented_detections(tensor: bool) -> None:
    detections = oriented(tensor, FORKLIFT, PALLET)

    result = execute_operations(
        detections,
        operations=[
            SHIFT,
            OFFSET,
            {
                "type": "DetectionsRename",
                "class_map": {"forklift": "truck"},
                "strict": False,
            },
            sort_by_size(False),
        ],
    )

    # 140x50 = 7000 px2 for the forklift, 100x80 = 8000 px2 for the pallet.
    assert_native_invariants(result)
    assert [row[:3] for row in rows_of(result)] == [
        ("pallet", 1, False),
        ("truck", 1024, True),
    ]
    assert rows_of(result)[0][3] == pytest.approx([120.0, 80.0, 100.0, 80.0, 0.0])
    assert rows_of(result)[1][3] == pytest.approx(
        [230.0, 170.0, 140.0, 50.0, 30.0], abs=1e-6
    )


@pytest.mark.parametrize("with_corners_column", [False, True])
def test_upright_detections_keep_their_results(
    tensor: bool, with_corners_column: bool
) -> None:
    """Ordinary boxes: bounds arithmetic, as before the oriented path was added.

    A corners column without the oriented flag does not make a prediction
    oriented.
    """
    detections = upright(tensor, with_corners_column)
    assert not is_native_obb(detections)

    shifted = execute_operations(detections, operations=[SHIFT])
    grown = execute_operations(detections, operations=[OFFSET])
    renamed = execute_operations(
        detections,
        operations=[
            {"type": "DetectionsRename", "class_map": {"car": "van", "bus": "bus"}}
        ],
    )
    sizes = execute_operations(detections, operations=[SIZE])
    ascending = execute_operations(detections, operations=[sort_by_size(True)])
    descending = execute_operations(detections, operations=[sort_by_size(False)])
    large = execute_operations(detections, operations=[size_above(1000)])

    assert bounds_of(shifted) == [[40.0, 40.0, 60.0, 80.0], [130.0, 70.0, 430.0, 170.0]]
    assert bounds_of(grown) == [[0.0, 15.0, 40.0, 65.0], [90.0, 45.0, 410.0, 155.0]]
    assert upright_class_names(renamed) == ["van", "bus"]
    assert [int(class_id) for class_id in renamed.class_id] == [1, 0]
    assert sizes == [800.0, 30000.0]
    assert bounds_of(ascending) == bounds_of(detections)
    assert bounds_of(descending) == bounds_of(detections)[::-1]
    assert bounds_of(large) == bounds_of(detections)[1:]
    for result in (shifted, grown, renamed, ascending, descending, large):
        assert type(result) is type(detections)
        assert not is_native_obb(result)
    assert bounds_of(detections) == [
        [10.0, 20.0, 30.0, 60.0],
        [100.0, 50.0, 400.0, 150.0],
    ]


@pytest.mark.parametrize(
    "operation", [DetectionsShift, DetectionsOffset, DetectionsRename]
)
def test_operation_declares_the_oriented_kind(
    operation: Type[OperationDefinition],
) -> None:
    schema = operation.model_json_schema()

    for kinds in (schema["input_kind"], schema["output_kind"]):
        assert [kind.name for kind in kinds] == [
            "object_detection_prediction",
            "oriented_object_detection_prediction",
            "instance_segmentation_prediction",
            "keypoint_detection_prediction",
        ]


def _step(name: str, predictions: str, operations: list) -> dict:
    return {
        "type": "roboflow_core/detections_filter@v1",
        "name": name,
        "predictions": predictions,
        "operations": operations,
    }


WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {
            "type": "WorkflowBatchInput",
            "name": "predictions",
            "kind": ["oriented_object_detection_prediction"],
        },
    ],
    "steps": [
        _step(
            "transformed",
            "$inputs.predictions",
            [
                SHIFT,
                OFFSET,
                {
                    "type": "DetectionsRename",
                    "class_map": {"forklift": "truck"},
                    "strict": False,
                },
                sort_by_size(False),
            ],
        ),
        _step("large", "$inputs.predictions", [size_above(5000)]),
        {
            "type": "roboflow_core/property_definition@v1",
            "name": "sizes",
            "data": "$inputs.predictions",
            "operations": [SIZE],
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": name,
            "selector": selector,
            "coordinates_system": "own",
        }
        for name, selector in [
            ("transformed", "$steps.transformed.predictions"),
            ("large", "$steps.large.predictions"),
            ("sizes", "$steps.sizes.output"),
        ]
    ],
}


def _run_workflow(predictions: dict, serialize_results: bool) -> dict:
    engine = ExecutionEngine.init(workflow_definition=WORKFLOW)
    try:
        return engine.run(
            runtime_parameters={"predictions": [predictions]},
            serialize_results=serialize_results,
        )[0]
    finally:
        engine.close()


def test_workflow_with_query_language_blocks_on_oriented_input() -> None:
    result = _run_workflow(payload(FORKLIFT, PALLET), serialize_results=True)

    transformed = result["transformed"]
    assert transformed["task_type"] == "oriented-object-detection"
    assert transformed["image"] == {"width": WIDTH, "height": HEIGHT}
    assert transformed["class_heading"] == {"truck": True, "pallet": False}
    pallet, truck = transformed["predictions"]
    assert (pallet["class"], pallet["class_id"], pallet["heading"]) == (
        "pallet",
        1,
        False,
    )
    assert pallet["obb"] == pytest.approx([120.0, 80.0, 100.0, 80.0, 0.0])
    assert (truck["class"], truck["class_id"], truck["heading"]) == (
        "truck",
        1024,
        True,
    )
    assert truck["obb"] == pytest.approx(
        [230.0, 170.0, 140.0, 50.0, math.radians(30.0)], abs=1e-6
    )
    assert [row["class"] for row in result["large"]["predictions"]] == ["pallet"]
    assert result["sizes"] == pytest.approx([4800.0, 5600.0], abs=1e-6)


def test_workflow_outputs_keep_the_oriented_invariants() -> None:
    result = _run_workflow(payload(FORKLIFT, PALLET), serialize_results=False)

    expected_type = Detections if ENABLE_TENSOR_DATA_REPRESENTATION else sv.Detections
    for name in ("transformed", "large"):
        assert isinstance(result[name], expected_type)
        assert_native_invariants(result[name])


def test_workflow_with_query_language_blocks_on_empty_oriented_input() -> None:
    result = _run_workflow(payload(), serialize_results=True)

    for name in ("transformed", "large"):
        assert result[name]["task_type"] == "oriented-object-detection"
        assert result[name]["predictions"] == []
    # `transformed` renames forklift to truck: the class table follows the map
    # on an image without detections too.
    assert result["transformed"]["class_heading"] == {"truck": True, "pallet": False}
    assert result["large"]["class_heading"] == CLASS_HEADING
    assert result["sizes"] == []


class SlicedImageModel:
    """An oriented model: one 10x6 box at 30 degrees in the first tile only."""

    def add_model(self, **_: Optional[str]) -> None:
        pass

    def run_oriented_object_detection(self, images: List[dict], **_: Any) -> List[dict]:
        responses = []
        for index, image in enumerate(images):
            height, width = image["value"].shape[:2]
            response = payload()
            response["image"] = {"width": width, "height": height}
            if index == 0:
                response["predictions"] = [
                    {
                        "obb": [50.0, 50.0, 10.0, 6.0, math.radians(30.0)],
                        "confidence": 0.9,
                        "class_id": 0,
                        "heading": True,
                        "detection_id": "detection-0",
                        "class": "forklift",
                    }
                ]
            responses.append(response)
        return responses


X_MIN = {"type": "DetectionsPropertyExtract", "property_name": "x_min"}
# Bounds of a 10x6 box at 30 degrees around (50, 50): 11.6603 wide (from
# x = 44.1699) and 10.1962 high, an area of 118.8897 px2; the box covers 60 px2.
# Detections Stitch v1 with non-max merging drops the corners in tensor mode
# and keeps them in NumPy mode.
STITCHED_SIZE = 118.8897 if ENABLE_TENSOR_DATA_REPRESENTATION else 60.0


@pytest.mark.parametrize(
    "operations, expected",
    [
        ([SIZE], STITCHED_SIZE),
        ([sort_by_size(True), X_MIN], 44.1699),
        ([size_above(1), X_MIN], 44.1699),
    ],
    ids=["size", "sort-by-size", "filter-by-size"],
)
def test_size_of_oriented_model_output_merged_by_detections_stitch_v1(
    operations: list, expected: float
) -> None:
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/image_slicer@v2",
                "name": "slicer",
                "image": "$inputs.image",
                "slice_width": 200,
                "slice_height": 200,
                "overlap_ratio_width": 0.0,
                "overlap_ratio_height": 0.0,
            },
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "model",
                "images": "$steps.slicer.slices",
                "model_id": "forklifts/1",
            },
            _step("filtered", "$steps.model.predictions", []),
            {
                "type": "roboflow_core/detections_stitch@v1",
                "name": "stitched",
                "reference_image": "$inputs.image",
                "predictions": "$steps.filtered.predictions",
                "overlap_filtering_strategy": "nmm",
                "iou_threshold": 0.3,
            },
            {
                "type": "roboflow_core/property_definition@v1",
                "name": "property",
                "data": "$steps.stitched.predictions",
                "operations": operations,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "property",
                "selector": "$steps.property.output",
            }
        ],
    }
    engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={
            "workflows_core.model_manager": SlicedImageModel(),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    try:
        [result] = engine.run(
            runtime_parameters={"image": np.zeros((400, 400, 3), dtype=np.uint8)},
            serialize_results=True,
        )
    finally:
        engine.close()

    assert result["property"] == pytest.approx([expected], abs=1e-3)


# ------------------------------------------- rename: the whole class table

FRAMES = {
    "both": (FORKLIFT, PALLET),
    "forklift": (FORKLIFT,),
    "pallet": (PALLET,),
    "empty": (),
}
SWAP = {"forklift": "pallet", "pallet": "forklift"}
TWO_NEW_NAMES = {"forklift": "truck", "pallet": "box"}
# Each of these gives one name to a class with a front and a class without.
MERGING_MAPS = [
    {"forklift": "vehicle", "pallet": "vehicle"},
    {"forklift": "pallet"},
]


def rename(class_map: dict, strict: bool) -> dict:
    return {"type": "DetectionsRename", "class_map": class_map, "strict": strict}


def class_heading_of(detections: Union[sv.Detections, Detections]) -> dict:
    return serialise_native_obb(detections)["class_heading"]


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
@pytest.mark.parametrize("frame", ["both", "forklift", "pallet", "empty"])
def test_rename_swap_gives_one_class_table_whatever_the_image_holds(
    tensor: bool, strict: bool, frame: str
) -> None:
    detections = oriented(tensor, *FRAMES[frame])
    before = serialise_native_obb(detections)

    result = execute_operations(detections, operations=[rename(SWAP, strict)])

    assert_native_invariants(result)
    assert class_heading_of(result) == {"pallet": True, "forklift": False}
    expected_rows = {"forklift": ("pallet", True), "pallet": ("forklift", False)}
    assert [(row[0], row[2]) for row in rows_of(result)] == [
        expected_rows[row[-1]] for row in FRAMES[frame]
    ]
    assert serialise_native_obb(detections) == before


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
def test_rename_swap_class_ids(tensor: bool, strict: bool) -> None:
    both = execute_operations(
        oriented(tensor, FORKLIFT, PALLET), operations=[rename(SWAP, strict)]
    )
    one = execute_operations(
        oriented(tensor, FORKLIFT), operations=[rename(SWAP, strict)]
    )

    # Strict mode numbers the new names in alphabetical order. Non-strict mode
    # reuses the id of a name that the image holds and takes the offset for a
    # name that it does not hold.
    assert [row[:3] for row in rows_of(both)] == [
        ("pallet", 1, True),
        ("forklift", 0, False),
    ]
    assert [row[:3] for row in rows_of(one)] == [
        ("pallet", 1 if strict else 1024, True)
    ]


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
@pytest.mark.parametrize("frame", ["both", "forklift", "pallet", "empty"])
def test_rename_moves_the_table_entry_of_a_class_without_a_detection(
    tensor: bool, strict: bool, frame: str
) -> None:
    detections = oriented(tensor, *FRAMES[frame])

    result = execute_operations(detections, operations=[rename(TWO_NEW_NAMES, strict)])

    assert_native_invariants(result)
    assert class_heading_of(result) == {"truck": True, "box": False}
    assert [row[0] for row in rows_of(result)] == [
        TWO_NEW_NAMES[row[-1]] for row in FRAMES[frame]
    ]


@pytest.mark.parametrize("frame", ["both", "forklift", "pallet", "empty"])
def test_rename_of_one_class_gives_one_class_table_whatever_the_image_holds(
    tensor: bool, frame: str
) -> None:
    detections = oriented(tensor, *FRAMES[frame])

    result = execute_operations(
        detections, operations=[rename({"forklift": "truck"}, False)]
    )

    assert_native_invariants(result)
    assert class_heading_of(result) == {"truck": True, "pallet": False}


@pytest.mark.parametrize("frame", ["both", "forklift", "pallet", "empty"])
def test_rename_chain_is_applied_in_one_step(tensor: bool, frame: str) -> None:
    detections = oriented(tensor, *FRAMES[frame])

    result = execute_operations(
        detections,
        operations=[rename({"forklift": "pallet", "pallet": "box"}, False)],
    )

    # The forklift becomes a pallet and stays one; the pallet becomes a box.
    assert_native_invariants(result)
    assert class_heading_of(result) == {"pallet": True, "box": False}


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
@pytest.mark.parametrize("frame", ["both", "forklift", "pallet", "empty"])
def test_rename_that_merges_a_headed_and_an_unheaded_class_raises_on_every_image(
    tensor: bool, strict: bool, frame: str
) -> None:
    detections = oriented(tensor, *FRAMES[frame])
    before = serialise_native_obb(detections)

    with pytest.raises(
        RuntimeInputError,
        match="Cannot assign class 'vehicle' to oriented detections with and "
        "without a heading",
    ):
        execute_operations(detections, operations=[rename(MERGING_MAPS[0], strict)])

    assert serialise_native_obb(detections) == before


@pytest.mark.parametrize("frame", ["both", "forklift", "pallet", "empty"])
def test_rename_onto_a_class_with_another_heading_raises_on_every_image(
    tensor: bool, frame: str
) -> None:
    # Non-strict mode: strict mode first requires the pallet in the map.
    detections = oriented(tensor, *FRAMES[frame])

    with pytest.raises(RuntimeInputError, match="Cannot assign class 'pallet'"):
        execute_operations(detections, operations=[rename(MERGING_MAPS[1], False)])


def test_rename_may_merge_two_classes_with_the_same_heading(tensor: bool) -> None:
    reach_truck = (300.0, 200.0, 50.0, 20.0, 10.0, 2, True, "reach_truck")
    response = payload(FORKLIFT, reach_truck)
    response["class_heading"]["reach_truck"] = True
    detections = native_obb_from_inference(response)
    if tensor:
        detections = native_obb_to_tensor(detections)

    result = execute_operations(
        detections,
        operations=[rename({"forklift": "vehicle", "reach_truck": "vehicle"}, False)],
    )

    assert_native_invariants(result)
    assert class_heading_of(result) == {"vehicle": True, "pallet": False}
    assert [row[:3] for row in rows_of(result)] == [
        ("vehicle", 1024, True),
        ("vehicle", 1024, True),
    ]


def test_rename_after_a_filter_drops_the_stale_tensor_class_names_entry() -> None:
    # Tensor mode: a filtered prediction keeps the id -> name entry of a class
    # that lost its rows. The rename removes the entry of a renamed class.
    detections = oriented(True, PALLET)
    detections.image_metadata["class_names"][0] = "forklift"

    result = detections_base._rename_native_obb_tensor_native(
        detections=detections,
        class_map=TWO_NEW_NAMES,
        strict=False,
        new_classes_id_offset=1024,
    )

    assert result.image_metadata["class_heading"] == {"truck": True, "box": False}
    assert result.image_metadata["class_names"] == {1024: "box"}
    assert detections.image_metadata["class_names"] == {0: "forklift", 1: "pallet"}


def test_upright_rename_does_not_reach_the_oriented_helper(
    tensor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("relabel_native called for upright detections")

    monkeypatch.setattr(detections_base, "relabel_native", fail)

    renamed = execute_operations(
        upright(tensor), operations=[rename({"car": "van", "bus": "car"}, True)]
    )

    assert upright_class_names(renamed) == ["van", "car"]
    assert [int(class_id) for class_id in renamed.class_id] == [1, 0]


class TileModel:
    """An oriented model that answers each tile with the rows given for it."""

    def __init__(self, rows_per_tile: Dict[int, tuple]) -> None:
        self._rows_per_tile = rows_per_tile

    def add_model(self, **_: Optional[str]) -> None:
        pass

    def run_oriented_object_detection(self, images: List[dict], **_: Any) -> List[dict]:
        responses = []
        for index, image in enumerate(images):
            height, width = image["value"].shape[:2]
            response = payload(*self._rows_per_tile.get(index, ()))
            response["image"] = {"width": width, "height": height}
            responses.append(response)
        return responses


SMALL_FORKLIFT = (50.0, 50.0, 10.0, 6.0, 30.0, 0, True, "forklift")
SMALL_PALLET = (60.0, 70.0, 12.0, 8.0, 0.0, 1, False, "pallet")


def _rename_and_stitch(rows_per_tile: Dict[int, tuple], class_map: dict) -> dict:
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/image_slicer@v2",
                "name": "slicer",
                "image": "$inputs.image",
                "slice_width": 200,
                "slice_height": 200,
                "overlap_ratio_width": 0.0,
                "overlap_ratio_height": 0.0,
            },
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "model",
                "images": "$steps.slicer.slices",
                "model_id": "forklifts/1",
            },
            _step("renamed", "$steps.model.predictions", [rename(class_map, False)]),
            {
                "type": "roboflow_core/detections_stitch@v1",
                "name": "stitched",
                "reference_image": "$inputs.image",
                "predictions": "$steps.renamed.predictions",
                "overlap_filtering_strategy": "none",
                "iou_threshold": 0.3,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "stitched",
                "selector": "$steps.stitched.predictions",
            }
        ],
    }
    engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={
            "workflows_core.model_manager": TileModel(rows_per_tile),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    try:
        [result] = engine.run(
            runtime_parameters={"image": np.zeros((400, 400, 3), dtype=np.uint8)},
            serialize_results=True,
        )
    finally:
        engine.close()
    return result["stitched"]


# The expected values are literals, so the NumPy run and the tensor run of this
# test (the process flag chooses) are held to the same result.
@pytest.mark.parametrize(
    "class_map, class_heading, expected_rows",
    [
        (
            {"forklift": "truck"},
            {"truck": True, "pallet": False},
            [("truck", 1024, True), ("pallet", 1, False)],
        ),
        (
            TWO_NEW_NAMES,
            {"truck": True, "box": False},
            [("truck", 1025, True), ("box", 1024, False)],
        ),
        # Non-strict ids are given per tile: each tile holds one class, so each
        # new name takes the offset (the id rule of the ordinary path).
        (
            SWAP,
            {"pallet": True, "forklift": False},
            [("pallet", 1024, True), ("forklift", 1024, False)],
        ),
    ],
    ids=["one-class", "two-classes", "swap"],
)
def test_rename_then_detections_stitch_v1_with_different_classes_per_tile(
    class_map: dict, class_heading: dict, expected_rows: list
) -> None:
    # The forklift is in the first tile only, the pallet in the second only.
    stitched = _rename_and_stitch({0: (SMALL_FORKLIFT,), 1: (SMALL_PALLET,)}, class_map)

    assert stitched["task_type"] == "oriented-object-detection"
    assert stitched["class_heading"] == class_heading
    assert [
        (row["class"], row["class_id"], row["heading"])
        for row in stitched["predictions"]
    ] == expected_rows
    # The second tile starts at x = 200.
    assert [row["obb"][:2] for row in stitched["predictions"]] == [
        pytest.approx([50.0, 50.0]),
        pytest.approx([260.0, 70.0]),
    ]


def test_rename_then_detections_stitch_v1_with_the_same_classes_per_tile() -> None:
    both = (SMALL_FORKLIFT, SMALL_PALLET)

    stitched = _rename_and_stitch({0: both, 1: both}, {"forklift": "truck"})

    assert stitched["class_heading"] == {"truck": True, "pallet": False}
    assert [row["class"] for row in stitched["predictions"]] == [
        "truck",
        "pallet",
        "truck",
        "pallet",
    ]
