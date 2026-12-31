"""Detections List Roll-Up v2: upright input as v1, oriented boxes rolled up as oriented."""

import json
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.oriented import (
    deserialize_native_obb,
    native_corners,
    native_obb_to_sv,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.utils import sv_detections_to_root_coordinates
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData

from tests.unit_tests.core_steps._oriented_geometry_writers import (
    CLASS_HEADING,
    COS_30,
    HEIGHT,
    ORIENTED_KIND,
    SIN_30,
    TENSOR,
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
    numbers,
    oriented,
    output_kinds,
    quadrilateral,
    reference_image,
    response,
    run_workflow,
    serialized_boxes,
    serialized_rows,
    source_mapping,
    stored,
    upright,
)
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

V1 = block_module("fusion.detections_list_rollup.v1")
V2 = block_module("fusion.detections_list_rollup.v2")

REFERENCE = reference_image()
# Two 200 x 200 px crops of the 400 x 300 px image, 50 px apart.
LEFT = crop_of(REFERENCE, 100, 50, 200, 200)
RIGHT = crop_of(REFERENCE, 150, 50, 200, 200)
# The detections the crops were made from. The first box has fractional
# coordinates: for upright children the block truncates them to the crop
# origin (100, 50); for oriented children it reads the origin from the crop.
PARENT_BOXES = [[100.4, 50.7, 300.0, 250.0], [150.0, 50.0, 350.0, 250.0]]

# The box of the plan, as the model sees it in the left crop: (200, 150) of the
# image is (100, 100) of a crop that starts at (100, 50).
IN_LEFT = box(100.0, 100.0, 120.0, 40.0, 30.0, detection_id="a")
# The same box found again in the right crop, 2 px off: (202, 150) of the image.
AGAIN_IN_RIGHT = box(52.0, 100.0, 120.0, 40.0, 30.0, confidence=0.8, detection_id="b")


def _parent(boxes: Optional[List[List[float]]] = None) -> Any:
    boxes = PARENT_BOXES if boxes is None else boxes
    detections = sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
        confidence=np.array([0.9] * len(boxes), dtype=np.float32),
        class_id=np.array([0] * len(boxes), dtype=int),
    )
    detections.data["root_parent_dimensions"] = [(HEIGHT, WIDTH)] * len(boxes)
    return carrier(detections)


def _run(
    children: list,
    parent: Optional[Any] = None,
    block: Optional[Any] = None,
    **arguments: Any,
) -> dict:
    result = (V2.DetectionsListRollUpBlockV2() if block is None else block).run(
        parent_detection=_parent() if parent is None else parent,
        child_detections=children,
        **arguments,
    )
    if block is None:
        # Every oriented output of v2 must keep the carrier rules.
        checked(result["rolled_up_detections"])
    return result


def _rolled_up(children: list, **arguments: Any) -> Any:
    return _run(children, **arguments)["rolled_up_detections"]


def _child_boxes(
    image: WorkflowImageData,
    boxes: List[List[float]],
    confidence: List[float],
    class_id: Optional[List[int]] = None,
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
            class_id=class_id,
            class_names=None if class_id is None else [f"c{i}" for i in class_id],
            image=image,
            mask=mask,
            prediction_type=(
                "instance-segmentation" if with_masks else "object-detection"
            ),
        )
    )


def _upright_children(with_masks: bool = False) -> list:
    # (60, 40)-(140, 120) of the left crop and (12, 41)-(92, 121) of the right
    # crop overlap in the image; the other two boxes stand alone.
    return [
        _child_boxes(
            LEFT,
            [[60, 40, 140, 120], [10, 150, 40, 190]],
            [0.9, 0.5],
            [0, 1],
            with_masks,
        ),
        _child_boxes(
            RIGHT,
            [[12, 41, 92, 121], [150, 10, 190, 60]],
            [0.8, 0.7],
            [0, 0],
            with_masks,
        ),
    ]


def _bare_children() -> list:
    # Detections without any data column, as in the tests of v1.
    def bare(boxes: List[List[float]], confidence: List[float]) -> Any:
        return carrier(
            sv.Detections(
                xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
                confidence=np.array(confidence, dtype=np.float32),
                class_id=np.array([0] * len(boxes), dtype=int),
            )
        )

    return [bare([[60, 40, 140, 120]], [0.9]), bare([[12, 41, 92, 121]], [0.8])]


def _keypoint_children() -> list:
    def child(shift: float) -> Any:
        detections = sv.Detections(
            xyxy=np.array([[10 + shift, 10, 50 + shift, 50]], dtype=np.float32),
            confidence=np.array([0.85], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            data={
                "keypoints_xy": np.array(
                    [[[20.0 + shift, 25.0], [15.0 + shift, 35.0]]], dtype=np.float32
                ),
                "keypoints_confidence": np.array([[0.9, 0.8]], dtype=np.float32),
                "keypoints_class_name": np.array([["nose", "eye"]], dtype=object),
                "keypoints_class_id": np.array([[0, 1]], dtype=int),
                "prediction_type": np.array(["keypoint-detection"]),
            },
        )
        if not TENSOR:
            return detections
        from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
            sv_detections_to_native_key_point_prediction,
        )

        return sv_detections_to_native_key_point_prediction(detections)

    # The same pose in both crops: 3 px apart in the image.
    return [child(53.0), child(0.0)]


UPRIGHT_INPUTS = {
    "boxes": lambda: _upright_children(),
    "boxes with masks": lambda: _upright_children(with_masks=True),
    "boxes without columns": _bare_children,
    "key points": _keypoint_children,
    "one empty child": lambda: [_upright_children()[0], _child_boxes(RIGHT, [], [])],
    "empty children": lambda: [
        _child_boxes(LEFT, [], []),
        _child_boxes(RIGHT, [], []),
    ],
}


# T2: upright input gives the output of v1.


@pytest.mark.parametrize("fixture", sorted(UPRIGHT_INPUTS))
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"confidence_strategy": "mean", "overlap_threshold": 0.5},
        {"confidence_strategy": "min", "keypoint_merge_threshold": 1.0},
    ],
    ids=["defaults", "mean above half", "min, close key points"],
)
def test_upright_input_gives_the_output_of_v1(fixture: str, arguments: dict) -> None:
    # when
    with fixed_uuids():
        expected = _run(
            UPRIGHT_INPUTS[fixture](),
            block=V1.DetectionsListRollUpBlockV1(),
            **arguments,
        )
    with fixed_uuids():
        result = _run(UPRIGHT_INPUTS[fixture](), **arguments)

    # then
    assert_identical(result, expected)


def test_upright_parity_cases_exercise_merging() -> None:
    # then: the two overlapping boxes of class 0 become one row
    assert len(_rolled_up(_upright_children())) == 3
    assert len(_rolled_up(_upright_children(), overlap_threshold=0.99)) == 4


def test_oriented_parent_with_upright_children_gives_the_output_of_v1() -> None:
    # given: the crops were made from oriented detections. The block reads the
    # upright bounds of the parent boxes: (100, 50)-(300, 250) and
    # (150, 50)-(350, 250), as in the other cases.
    parent = lambda: oriented(
        box(200.0, 150.0, 200.0, 200.0, 0.0, detection_id="zone-0"),
        box(250.0, 150.0, 200.0, 200.0, 0.0, detection_id="zone-1"),
    )

    # when
    with fixed_uuids():
        expected = _run(_upright_children(), parent(), V1.DetectionsListRollUpBlockV1())
    with fixed_uuids():
        result = _run(_upright_children(), parent())

    # then
    assert_identical(result, expected)
    assert len(result["rolled_up_detections"]) == 3


# T3: oriented input.


def test_tilted_box_moves_into_the_parent_image() -> None:
    # given: 120 x 40 px at 30 degrees around (100, 100) of the left crop
    children = [oriented(IN_LEFT, image=LEFT), oriented(image=RIGHT)]

    # when
    result = _run(children)
    rolled_up = result["rolled_up_detections"]

    # then: around (200, 150) of the image, the corners of the plan's box
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(native_corners(rolled_up), [TILTED_CORNERS], atol=1e-4)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[200.0, 150.0, 120.0, 40.0, 30.0]], atol=1e-9
    )
    (row,) = serialized_rows(rolled_up)
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["confidence"] == pytest.approx(0.9)
    assert row["detection_id"] != "a" and len(row["detection_id"]) == 36
    # the crop rectangles are those of the parent boxes, as for upright children
    assert result["crop_zones"] == [
        [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        for x1, y1, x2, y2 in np.array(PARENT_BOXES, dtype=np.float32).tolist()
    ]


def test_oriented_parent_gives_the_crop_origin_of_its_upright_bounds() -> None:
    # given: a parent box turned by 90 degrees. Its bounds are
    # (100, 50)-(300, 250), which is where the crop was cut.
    parent = oriented(box(200.0, 150.0, 200.0, 200.0, 90.0, detection_id="zone-0"))

    # when
    result = _run([oriented(IN_LEFT, image=LEFT)], parent=parent)

    # then
    np.testing.assert_allclose(
        native_corners(result["rolled_up_detections"]), [TILTED_CORNERS], atol=1e-4
    )
    np.testing.assert_allclose(
        result["crop_zones"],
        [[(100.0, 50.0), (300.0, 50.0), (300.0, 250.0), (100.0, 250.0)]],
        atol=1e-9,
    )


# The crop origin is the one the crop records, also when Dynamic Crop clipped it.


def test_box_in_two_crops_clipped_at_the_image_edge_is_rolled_up_once() -> None:
    # given: two parent boxes that start left of the image, at x = -50 and
    # x = -10, as Detection Offset v2 leaves oriented boxes. Dynamic Crop cuts
    # both crops at x = 0, and the model finds one box at (70, 100) of each.
    parent = _parent([[-50.0, 0.0, 150.0, 200.0], [-10.0, 0.0, 190.0, 200.0]])
    found = box(70.0, 100.0, 20.0, 10.0, 30.0)
    children = [
        oriented(found, image=crop_of(REFERENCE, 0, 0, 150, 200)),
        oriented(found, image=crop_of(REFERENCE, 0, 0, 190, 200)),
    ]

    # when
    rolled_up = _rolled_up(children, parent=parent)

    # then: one box where the model found it, not one at x = 20 and one at x = 60
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[70.0, 100.0, 20.0, 10.0, 30.0]], atol=1e-6
    )


def test_child_without_a_recorded_crop_origin_is_moved_as_dynamic_crop_cuts() -> None:
    # given: a child that states no parent coordinates, as a carrier built
    # outside the model blocks can. Its parent box starts at (-50.4, 50.7):
    # Dynamic Crop rounds to (-50, 51) and clips to (0, 51).
    child = oriented(box(70.0, 100.0, 20.0, 10.0, 30.0), image=LEFT)
    header_of(child).pop("parent_coordinates")
    if isinstance(child, sv.Detections):
        child.data.pop("parent_coordinates")
    else:
        for entry in child.bboxes_metadata:
            entry.pop("parent_coordinates")

    # when
    rolled_up = _rolled_up([child], parent=_parent([[-50.4, 50.7, 150.0, 250.0]]))

    # then
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[70.0, 151.0, 20.0, 10.0, 30.0]], atol=1e-6
    )


def test_output_describes_the_parent_image() -> None:
    # given
    child = oriented(IN_LEFT, image=LEFT)
    assert header_of(child)["image_dimensions"] == [200, 200]
    assert header_of(child)["root_parent_coordinates"] == [100, 50]

    # when
    rolled_up = _rolled_up([child, oriented(image=RIGHT)])

    # then
    header = header_of(rolled_up)
    assert header["image_dimensions"] == [HEIGHT, WIDTH]
    assert header["root_parent_dimensions"] == [HEIGHT, WIDTH]
    assert header["parent_dimensions"] == [HEIGHT, WIDTH]
    assert header["root_parent_coordinates"] == [0, 0]
    assert header["parent_coordinates"] == [0, 0]
    assert (header["parent_id"], header["root_parent_id"]) == ("image", "image")
    assert header["class_heading"] == CLASS_HEADING
    assert [str(value) for value in stored(rolled_up, "prediction_type")] == [
        "oriented-object-detection"
    ]
    assert stored(rolled_up, "inference_id") == stored(child, "inference_id")


def test_output_carries_the_source_mapping_of_the_parent_image() -> None:
    # given: the parent image is a half-size copy of an 800 x 600 px source
    reference = downscaled_reference_image()
    children = [
        oriented(IN_LEFT, image=crop_of(reference, 100, 50, 200, 200)),
        oriented(AGAIN_IN_RIGHT, image=crop_of(reference, 150, 50, 200, 200)),
    ]
    assert source_mapping(children[1])["perspective_transform"] == pytest.approx(
        [0.5, 0.0, -150.0, 0.0, 0.5, -50.0, 0.0, 0.0, 1.0]
    )

    # when
    rolled_up = _rolled_up(children)

    # then: the mapping of a prediction made on the parent image itself
    assert source_mapping(rolled_up) == source_mapping(oriented(image=reference))
    assert source_mapping(rolled_up) == {
        "image": {"height": HEIGHT, "width": WIDTH},
        "original_image": {"height": 2 * HEIGHT, "width": 2 * WIDTH},
        "perspective_transform": [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
    }


# Finding R19: crops inside a crop. The parent prediction was made on a crop of
# the image and its boxes were cropped again. The rolled-up boxes are stated in
# that first crop, so the output must describe that crop: its size, its parents
# and its place in the image. Before, the header described the whole image, and
# (80, 80) of the crop was read as (80, 80) of the image.

# A 200 x 200 px crop at (100, 50) of the image and a 100 x 100 px crop at
# (30, 30) of that crop. A 20 x 10 px box at (50, 50) of the inner crop is at
# (80, 80) of the outer crop and at (180, 130) of the image.
INNER_ZONE = box(80.0, 80.0, 100.0, 100.0, 0.0, detection_id="inner")
IN_INNER_CROP = box(50.0, 50.0, 20.0, 10.0, 30.0, detection_id="found")
PARENT_KINDS = pytest.mark.parametrize("parent_kind", ["oriented", "upright"])


def _outer_crop(reference: WorkflowImageData = REFERENCE) -> WorkflowImageData:
    return crop_of(reference, 100, 50, 200, 200)


def _inner_crop(reference: WorkflowImageData = REFERENCE) -> WorkflowImageData:
    return crop_of(_outer_crop(reference), 30, 30, 100, 100)


def _parent_on(image: WorkflowImageData, parent_kind: str) -> Any:
    """Build the prediction whose box at (30, 30)-(130, 130) is the inner crop."""
    if parent_kind == "oriented":
        return oriented(INNER_ZONE, image=image)
    return carrier(upright([[30, 30, 130, 130]], image=image))


def _in_root_image(detections: Any) -> sv.Detections:
    """Move an oriented prediction to its root image, as the JSON output does."""
    return sv_detections_to_root_coordinates(native_obb_to_sv(detections))


@PARENT_KINDS
def test_box_of_a_crop_inside_a_crop_is_stated_in_the_crop_of_the_parent(
    parent_kind: str,
) -> None:
    # given
    parent = _parent_on(_outer_crop(), parent_kind)
    child = oriented(IN_INNER_CROP, image=_inner_crop())

    # when
    rolled_up = _rolled_up([child], parent=parent)

    # then: the box is at (80, 80) of the outer crop
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
    )
    # and the header is the frame of the parent prediction: the outer crop,
    # 200 x 200 px at (100, 50) of the 400 x 300 px image
    header = header_of(rolled_up)
    assert header["image_dimensions"] == [200, 200]
    assert (header["parent_id"], header["root_parent_id"]) == ("crop-100-50", "image")
    assert header["parent_coordinates"] == [100, 50]
    assert header["parent_dimensions"] == [HEIGHT, WIDTH]
    assert header["root_parent_coordinates"] == [100, 50]
    assert header["root_parent_dimensions"] == [HEIGHT, WIDTH]
    assert header["class_heading"] == CLASS_HEADING
    assert source_mapping(rolled_up) == source_mapping(oriented(image=_outer_crop()))
    assert source_mapping(rolled_up) == {
        "image": {"height": 200, "width": 200},
        "original_image": {"height": HEIGHT, "width": WIDTH},
        "perspective_transform": [1.0, 0.0, -100.0, 0.0, 1.0, -50.0, 0.0, 0.0, 1.0],
    }


@PARENT_KINDS
def test_box_of_a_crop_inside_a_crop_is_at_its_place_in_the_image(
    parent_kind: str,
) -> None:
    # given
    parent = _parent_on(_outer_crop(), parent_kind)
    child = oriented(IN_INNER_CROP, image=_inner_crop())

    # when: the output is moved to the image, as a JSON output in parent
    # coordinates is
    in_image = _in_root_image(_rolled_up([child], parent=parent))

    # then: (180, 130) of the image, not (80, 80)
    np.testing.assert_allclose(
        serialized_boxes(in_image), [[180.0, 130.0, 20.0, 10.0, 30.0]], atol=1e-9
    )
    assert source_mapping(in_image) == source_mapping(oriented(image=REFERENCE))
    assert in_image.metadata["image_dimensions"] == [HEIGHT, WIDTH]
    assert in_image.metadata["parent_id"] == "image"


@PARENT_KINDS
def test_crop_inside_a_crop_keeps_the_source_mapping_of_the_parent_crop(
    parent_kind: str,
) -> None:
    # given: the image is a half-size copy of an 800 x 600 px source
    reference = downscaled_reference_image()
    parent = _parent_on(_outer_crop(reference), parent_kind)
    child = oriented(IN_INNER_CROP, image=_inner_crop(reference))
    assert source_mapping(child)["perspective_transform"] == pytest.approx(
        [0.5, 0.0, -130.0, 0.0, 0.5, -80.0, 0.0, 0.0, 1.0]
    )

    # when
    rolled_up = _rolled_up([child], parent=parent)

    # then: the mapping of a prediction made on the outer crop itself
    expected = source_mapping(oriented(image=_outer_crop(reference)))
    assert source_mapping(rolled_up)["perspective_transform"] == pytest.approx(
        [0.5, 0.0, -100.0, 0.0, 0.5, -50.0, 0.0, 0.0, 1.0]
    )
    assert source_mapping(rolled_up)["perspective_transform"] == pytest.approx(
        expected["perspective_transform"]
    )
    assert source_mapping(rolled_up)["image"] == {"height": 200, "width": 200}
    assert source_mapping(rolled_up)["original_image"] == expected["original_image"]
    assert expected["original_image"] == {"height": 2 * HEIGHT, "width": 2 * WIDTH}


def test_crops_inside_a_crop_take_the_header_from_a_crop_without_boxes() -> None:
    # given: two inner crops of the outer crop, at (30, 30) and at (40, 30).
    # The first holds nothing; the second sees the box 10 px further left.
    outer = _outer_crop()
    parent = carrier(upright([[30, 30, 130, 130], [40, 30, 140, 130]], image=outer))
    children = [
        oriented(image=crop_of(outer, 30, 30, 100, 100)),
        oriented(
            box(40.0, 50.0, 20.0, 10.0, 30.0), image=crop_of(outer, 40, 30, 100, 100)
        ),
    ]

    # when
    rolled_up = _rolled_up(children, parent=parent)

    # then: the header comes from the first crop, which holds no box
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
    )
    assert source_mapping(rolled_up) == source_mapping(oriented(image=outer))
    np.testing.assert_allclose(
        serialized_boxes(_in_root_image(rolled_up)),
        [[180.0, 130.0, 20.0, 10.0, 30.0]],
        atol=1e-9,
    )


@PARENT_KINDS
def test_rolled_up_box_of_a_crop_inside_a_crop_survives_workflow_json(
    parent_kind: str,
) -> None:
    # given
    parent = _parent_on(_outer_crop(), parent_kind)
    child = oriented(IN_INNER_CROP, image=_inner_crop())
    rolled_up = _rolled_up([child], parent=parent)

    # when: the output is written as Workflow JSON and read back
    saved = json.loads(json.dumps(serialise_native_obb(rolled_up)))
    replayed = deserialize_native_obb("predictions", saved)

    # then: the box and the mapping of its crop to the image come back
    assert_native_invariants(replayed)
    np.testing.assert_allclose(
        serialized_boxes(replayed), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
    )
    assert source_mapping(replayed) == source_mapping(rolled_up)
    # and that mapping puts (80, 80) of the crop at (180, 130) of the image
    to_crop = np.asarray(saved["perspective_transform"]).reshape(3, 3)
    centre = np.linalg.solve(to_crop, [80.0, 80.0, 1.0])
    np.testing.assert_allclose(centre[:2] / centre[2], [180.0, 130.0], atol=1e-9)
    assert saved["original_image"] == {"height": HEIGHT, "width": WIDTH}


@PARENT_KINDS
def test_parent_prediction_of_the_whole_image_gives_the_header_of_before(
    parent_kind: str,
) -> None:
    # given: one crop of the image. The parent prediction was made on the
    # image itself and states its frame; `_parent` states the image size only.
    def children() -> list:
        return [oriented(IN_LEFT, image=LEFT)]

    if parent_kind == "oriented":
        parent = oriented(box(200.0, 150.0, 200.0, 200.0, 0.0), image=REFERENCE)
    else:
        parent = carrier(upright([[100, 50, 300, 250]], image=REFERENCE))

    size_only = _parent([[100, 50, 300, 250]])

    # when
    with fixed_uuids():
        expected = _rolled_up(children(), parent=size_only)
    with fixed_uuids():
        rolled_up = _rolled_up(children(), parent=parent)

    # then: nothing changes for crops of the image itself
    assert_identical(rolled_up, expected)
    assert header_of(rolled_up)["image_dimensions"] == [HEIGHT, WIDTH]
    assert header_of(rolled_up)["parent_id"] == "image"


# Finding R22: the crop of the parent prediction starts at (0, 0) of the image.
# Such a crop has no offset in the image, so an offset cannot tell it from the
# image. Before, the result described the image: Detections Consensus then
# refused it next to a detector that ran on the crop.

# Where the outer crop starts: at the image corner, 1 px off it on either
# axis, and the place of finding R19.
OUTER_ORIGINS = pytest.mark.parametrize(
    "origin", [(0, 0), (1, 0), (0, 1), (100, 50)], ids=str
)
FRAME_KEYS = (
    "image_dimensions",
    "parent_id",
    "parent_coordinates",
    "parent_dimensions",
    "root_parent_id",
    "root_parent_coordinates",
    "root_parent_dimensions",
)
SAW_ON_OUTER_CROP = box(80.0, 80.0, 20.0, 10.0, 30.0, detection_id="direct")


def _crops_at(
    origin: Tuple[int, int],
    reference: WorkflowImageData = REFERENCE,
    width: int = 200,
    height: int = 200,
) -> Tuple[WorkflowImageData, WorkflowImageData]:
    """Build the outer crop at ``origin`` and the inner crop at (30, 30) of it."""
    outer = crop_of(reference, origin[0], origin[1], width, height)
    return outer, crop_of(outer, 30, 30, 100, 100)


def _frame(detections: Any) -> dict:
    """Read the values that state the image frame of an oriented prediction."""
    return {
        key: np.asarray(header_of(detections)[key]).tolist() for key in FRAME_KEYS
    }


def _stitched(children: list, reference_image: WorkflowImageData) -> Any:
    stitch = block_module("fusion.detections_stitch.v2")
    return stitch.DetectionsStitchBlockV2().run(
        reference_image=reference_image,
        predictions=children,
        overlap_filtering_strategy="none",
        iou_threshold=0.3,
    )["predictions"]


def _saved_frame_and_rows(detections: Any) -> tuple:
    """Read what Workflow JSON states, without the ids made for each run."""
    saved = serialise_native_obb(detections)
    frame = {key: value for key, value in saved.items() if key != "predictions"}
    rows = [
        {key: value for key, value in row.items() if key != "detection_id"}
        for row in saved["predictions"]
    ]
    return frame, rows


@OUTER_ORIGINS
@PARENT_KINDS
def test_parent_crop_gives_the_frame_of_a_detector_on_that_crop(
    origin: Tuple[int, int], parent_kind: str
) -> None:
    # given
    outer, inner = _crops_at(origin)
    parent = _parent_on(outer, parent_kind)
    child = oriented(IN_INNER_CROP, image=inner)
    direct = oriented(SAW_ON_OUTER_CROP, image=outer)

    # when
    rolled_up = _rolled_up([child], parent=parent)

    # then: the box is at (80, 80) of the outer crop, and the header is the
    # frame of a prediction made on that crop
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
    )
    assert _frame(rolled_up) == _frame(direct)
    assert _frame(rolled_up)["image_dimensions"] == [200, 200]
    assert header_of(rolled_up)["parent_id"] == f"crop-{origin[0]}-{origin[1]}"
    assert header_of(rolled_up)["root_parent_id"] == "image"
    assert source_mapping(rolled_up) == source_mapping(direct)
    # and in the image the box is moved by the place of the outer crop
    in_image = _in_root_image(rolled_up)
    np.testing.assert_allclose(
        serialized_boxes(in_image),
        [[80.0 + origin[0], 80.0 + origin[1], 20.0, 10.0, 30.0]],
        atol=1e-9,
    )
    assert source_mapping(in_image) == source_mapping(oriented(image=REFERENCE))
    assert in_image.metadata["parent_id"] == "image"


def test_parent_crop_at_the_image_origin_gives_the_header_of_that_crop() -> None:
    # given: the parent prediction was made on a crop that starts at (0, 0) of
    # the image. Coordinates of that crop are coordinates of the image, but
    # the crop is another image: 200 x 200 px, with an id of its own.
    at_origin = crop_of(REFERENCE, 0, 0, 200, 200)
    parent = _parent_on(at_origin, "oriented")
    child = oriented(IN_INNER_CROP, image=crop_of(at_origin, 30, 30, 100, 100))

    # when
    rolled_up = _rolled_up([child], parent=parent)

    # then: the box is at (80, 80) of the crop and of the image
    for detections in (rolled_up, _in_root_image(rolled_up)):
        np.testing.assert_allclose(
            serialized_boxes(detections), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
        )
    # and the header describes the crop, as for a crop anywhere else
    header = header_of(rolled_up)
    assert header["image_dimensions"] == [200, 200]
    assert (header["parent_id"], header["root_parent_id"]) == ("crop-0-0", "image")
    assert header["parent_coordinates"] == [0, 0]
    assert header["parent_dimensions"] == [HEIGHT, WIDTH]
    assert header["root_parent_coordinates"] == [0, 0]
    assert header["root_parent_dimensions"] == [HEIGHT, WIDTH]
    assert source_mapping(rolled_up) == source_mapping(oriented(image=at_origin))
    assert source_mapping(rolled_up) == {
        "image": {"height": 200, "width": 200},
        "original_image": {"height": HEIGHT, "width": WIDTH},
        "perspective_transform": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    }
    # and moved to the image, the header describes the image
    in_image = _in_root_image(rolled_up)
    assert source_mapping(in_image) == source_mapping(oriented(image=REFERENCE))
    assert in_image.metadata["parent_id"] == "image"


@OUTER_ORIGINS
def test_box_of_a_crop_inside_a_crop_is_stated_as_detections_stitch_states_it(
    origin: Tuple[int, int],
) -> None:
    # given: Detections Stitch v2 moves the same box into the outer crop
    outer, inner = _crops_at(origin)
    child = oriented(IN_INNER_CROP, image=inner)
    stitched = _stitched([child], reference_image=outer)

    # when
    rolled_up = _rolled_up([child], parent=_parent_on(outer, "oriented"))

    # then: both state the same frame, box and parent, in the outer crop ...
    assert _frame(rolled_up) == _frame(stitched)
    frame, rows = _saved_frame_and_rows(rolled_up)
    stitched_frame, stitched_rows = _saved_frame_and_rows(stitched)
    assert frame == stitched_frame
    assert frame["image"] == {"height": 200, "width": 200}
    assert rows == stitched_rows
    assert rows[0]["parent_id"] == f"crop-{origin[0]}-{origin[1]}"
    # ... and in the image, as a JSON output in parent coordinates states them
    frame, rows = _saved_frame_and_rows(_in_root_image(rolled_up))
    stitched_frame, stitched_rows = _saved_frame_and_rows(_in_root_image(stitched))
    assert frame == stitched_frame
    assert frame["image"] == {"height": HEIGHT, "width": WIDTH}
    assert rows == stitched_rows
    assert rows[0]["parent_id"] == "image"
    assert rows[0]["obb"][:2] == pytest.approx([80.0 + origin[0], 80.0 + origin[1]])


@OUTER_ORIGINS
@PARENT_KINDS
def test_rolled_up_box_is_of_the_image_of_a_detector_on_the_parent_crop(
    origin: Tuple[int, int], parent_kind: str
) -> None:
    # given: a second detector that ran on the outer crop
    outer, inner = _crops_at(origin)
    child = oriented(IN_INNER_CROP, image=inner)
    direct = oriented(SAW_ON_OUTER_CROP, image=outer)
    consensus = block_module("fusion.detections_consensus.v1")
    combine = block_module("transformations.detections_combine.v1")

    # when
    rolled_up = _rolled_up([child], parent=_parent_on(outer, parent_kind))

    # then: Detections Consensus v1 reads one parent from both. Before, it
    # refused them for the crop at (0, 0): "different parent identifiers".
    assert (
        consensus.get_parent_id_of_detections_from_sources([rolled_up, direct])
        == f"crop-{origin[0]}-{origin[1]}"
    )
    # and Detections Combine v1 joins them as boxes of the outer crop
    combined = combine.DetectionsCombineBlockV1().run(rolled_up, direct)["predictions"]
    assert _frame(combined) == _frame(direct)
    np.testing.assert_allclose(
        serialized_boxes(combined)[:, :2], [[80.0, 80.0], [80.0, 80.0]], atol=1e-9
    )


@OUTER_ORIGINS
def test_rolled_up_box_of_a_crop_at_any_origin_survives_workflow_json(
    origin: Tuple[int, int],
) -> None:
    # given
    outer, inner = _crops_at(origin)
    child = oriented(IN_INNER_CROP, image=inner)
    rolled_up = _rolled_up([child], parent=_parent_on(outer, "oriented"))

    # when: the output is written as Workflow JSON and read back
    saved = json.loads(json.dumps(serialise_native_obb(rolled_up)))
    replayed = deserialize_native_obb("predictions", saved)

    # then: the JSON describes the outer crop and names it as the parent
    assert saved["image"] == {"height": 200, "width": 200}
    assert saved["original_image"] == {"height": HEIGHT, "width": WIDTH}
    assert saved["predictions"][0]["parent_id"] == f"crop-{origin[0]}-{origin[1]}"
    # and the box and the mapping of the crop to the image come back
    assert_native_invariants(replayed)
    np.testing.assert_allclose(
        serialized_boxes(replayed), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
    )
    assert source_mapping(replayed) == source_mapping(rolled_up)
    assert json.loads(json.dumps(serialise_native_obb(replayed))) == saved
    to_crop = np.asarray(saved["perspective_transform"]).reshape(3, 3)
    centre = np.linalg.solve(to_crop, [80.0, 80.0, 1.0])
    np.testing.assert_allclose(
        centre[:2] / centre[2], [80.0 + origin[0], 80.0 + origin[1]], atol=1e-9
    )


@pytest.mark.parametrize("parent_kind", ["oriented", "upright"])
def test_grown_parent_prediction_of_the_whole_image_gives_the_header_of_before(
    parent_kind: str,
) -> None:
    # given: one crop of the image. The parent prediction was made on the
    # image itself and went through Detection Offset v2. The row of a grown
    # upright box names the detection it grew from, not the image.
    def children() -> list:
        return [oriented(IN_LEFT, image=LEFT)]

    if parent_kind == "oriented":
        zone = box(200.0, 150.0, 196.0, 196.0, 0.0)
        parent = grown(oriented(zone, image=REFERENCE), offset=4)
    else:
        parent = grown(
            carrier(upright([[102, 52, 298, 248]], image=REFERENCE)), offset=4
        )
        assert stored(parent, "parent_id") == ["det-0"]

    size_only = _parent([[100, 50, 300, 250]])

    # when
    with fixed_uuids():
        expected = _rolled_up(children(), parent=size_only)
    with fixed_uuids():
        rolled_up = _rolled_up(children(), parent=parent)

    # then: nothing changes for crops of the image itself
    assert_identical(rolled_up, expected)
    assert header_of(rolled_up)["image_dimensions"] == [HEIGHT, WIDTH]
    assert header_of(rolled_up)["parent_id"] == "image"


def test_oriented_parent_on_a_crop_that_covers_the_whole_image_names_that_crop() -> (
    None
):
    # given: the outer crop starts at (0, 0) and has the size of the image.
    # Only its id tells it from the image.
    outer, inner = _crops_at((0, 0), width=WIDTH, height=HEIGHT)
    child = oriented(IN_INNER_CROP, image=inner)
    direct = oriented(SAW_ON_OUTER_CROP, image=outer)

    # when
    rolled_up = _rolled_up([child], parent=_parent_on(outer, "oriented"))

    # then
    assert _frame(rolled_up) == _frame(direct)
    assert header_of(rolled_up)["parent_id"] == "crop-0-0"
    assert source_mapping(rolled_up) == source_mapping(direct)


def test_upright_parent_on_a_crop_that_covers_the_whole_image_is_read_as_on_the_image() -> (
    None
):
    # given: the same crop, with an upright parent prediction. Its row names
    # the crop, as the row of a box grown by Detection Offset on the image
    # names a detection: the two cannot be told apart, in NumPy or in tensor.
    outer, inner = _crops_at((0, 0), width=WIDTH, height=HEIGHT)
    child = oriented(IN_INNER_CROP, image=inner)

    # when
    rolled_up = _rolled_up([child], parent=_parent_on(outer, "upright"))

    # then: the header describes the image, as before
    assert _frame(rolled_up) == _frame(oriented(image=REFERENCE))
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
    )


@pytest.mark.parametrize("parent_kind", ["upright", "oriented"])
def test_grown_parent_on_a_crop_at_the_image_origin_names_the_parent_of_any_other_crop(
    parent_kind: str,
) -> None:
    # given: the parent box on the outer crop went through Detection Offset v2
    def saved_for(origin: Tuple[int, int]) -> dict:
        outer, inner = _crops_at(origin)
        if parent_kind == "upright":
            plain = carrier(upright([[32, 32, 128, 128]], image=outer))
        else:
            plain = oriented(box(80.0, 80.0, 96.0, 96.0, 0.0), image=outer)
        child = oriented(IN_INNER_CROP, image=inner)
        return serialise_native_obb(_rolled_up([child], parent=grown(plain, offset=4)))

    # when
    at_origin, elsewhere = saved_for((0, 0)), saved_for((100, 50))

    # then: the crop at (0, 0) names its parent by the rule of any other crop:
    # the detection an upright box grew from, the crop for an oriented box
    expected = {"upright": ("det-0", "det-0"), "oriented": ("crop-0-0", "crop-100-50")}
    assert (
        at_origin["predictions"][0]["parent_id"],
        elsewhere["predictions"][0]["parent_id"],
    ) == expected[parent_kind]
    assert at_origin["image"] == elsewhere["image"] == {"height": 200, "width": 200}
    assert at_origin["predictions"][0]["obb"] == pytest.approx(
        elsewhere["predictions"][0]["obb"]
    )


def test_upright_parent_grown_by_offset_names_one_parent_in_both_representations() -> (
    None
):
    # given: an upright box on the outer crop, grown by Detection Offset v2 from
    # (32, 32)-(128, 128) to the inner crop (30, 30)-(130, 130). Its row then
    # names the detection it grew from ("det-0") as its parent. A NumPy carrier
    # keeps the parent in that row only; a tensor carrier also keeps the crop
    # in its header.
    plain = carrier(upright([[32, 32, 128, 128]], image=_outer_crop()))
    after_offset = grown(plain, offset=4)

    def rolled_up(parent: Any) -> Any:
        child = oriented(IN_INNER_CROP, image=_inner_crop())
        return _rolled_up([child], parent=parent)

    # when
    saved = serialise_native_obb(rolled_up(after_offset))
    saved_without_offset = serialise_native_obb(rolled_up(plain))

    # then: the parent the row of the grown box names, in NumPy and in tensor
    (row,) = saved["predictions"]
    assert row["parent_id"] == "det-0"
    assert row["obb"] == pytest.approx([80.0, 80.0, 20.0, 10.0, np.radians(30)])
    assert saved["image"] == {"height": 200, "width": 200}
    # and without Detection Offset the parent is the outer crop
    assert saved_without_offset["predictions"][0]["parent_id"] == "crop-100-50"
    assert saved_without_offset["image"] == saved["image"]


def test_grown_upright_parent_stitched_onto_the_outer_crop_names_that_crop() -> None:
    # given: an upright box on a 150 x 150 px tile at (10, 10) of the outer
    # crop, grown by Detection Offset v2 from (22, 22)-(118, 118) by 4 px. Its
    # row names the detection it grew from ("det-0"). Detections Stitch v2 then
    # moves it onto the outer crop, where it is the inner crop
    # (30, 30)-(130, 130), and states the outer crop as the parent of every row.
    tile = crop_of(_outer_crop(), 10, 10, 150, 150)
    after_offset = grown(carrier(upright([[22, 22, 118, 118]], image=tile)), offset=4)
    stitch = block_module("fusion.detections_stitch.v2")
    parent = stitch.DetectionsStitchBlockV2().run(
        reference_image=_outer_crop(),
        predictions=[after_offset],
        overlap_filtering_strategy="none",
        iou_threshold=0.3,
    )["predictions"]
    child = oriented(IN_INNER_CROP, image=_inner_crop())

    # when
    saved = serialise_native_obb(_rolled_up([child], parent=parent))

    # then: the parent is the outer crop, in NumPy and in tensor
    (row,) = saved["predictions"]
    assert row["parent_id"] == "crop-100-50"
    assert row["obb"] == pytest.approx([80.0, 80.0, 20.0, 10.0, np.radians(30)])
    assert saved["image"] == {"height": 200, "width": 200}
    # and the output of Detection Offset still names the detection it grew from
    assert stored(after_offset, "parent_id") == ["det-0"]


def test_box_of_a_crop_inside_a_crop_of_an_image_without_a_source_mapping_combines_with_its_parent() -> (
    None
):
    # given: the image has no mapping to a source image, as Camera Calibration
    # v1 leaves it. Predictions on it are then of one image frame only when
    # they state the same frame id; every crop has its own.
    local = WorkflowImageData.copy_and_replace(
        REFERENCE, source_projection_unavailable=True
    )
    parent = _parent_on(_outer_crop(local), "oriented")
    child = oriented(IN_INNER_CROP, image=_inner_crop(local))
    combine = block_module("transformations.detections_combine.v1")

    # when
    rolled_up = _rolled_up([child], parent=parent)
    combined = combine.DetectionsCombineBlockV1().run(rolled_up, parent)

    # then: the rolled-up box and the parent box are boxes of the outer crop
    np.testing.assert_allclose(
        serialized_boxes(combined["predictions"])[:, :4],
        [[80.0, 80.0, 20.0, 10.0], [80.0, 80.0, 100.0, 100.0]],
        atol=1e-9,
    )
    # and a box of another crop of that image is still refused
    elsewhere = oriented(INNER_ZONE, image=crop_of(local, 0, 0, 200, 200))
    with pytest.raises(RuntimeInputError):
        combine.DetectionsCombineBlockV1().run(rolled_up, elsewhere)


def test_box_of_a_crop_at_the_origin_of_an_image_without_a_source_mapping_combines_with_its_parent() -> (
    None
):
    # given: as above, with the outer crop at (0, 0) of the image
    local = WorkflowImageData.copy_and_replace(
        REFERENCE, source_projection_unavailable=True
    )
    outer, inner = _crops_at((0, 0), reference=local)
    parent = _parent_on(outer, "oriented")
    child = oriented(IN_INNER_CROP, image=inner)
    combine = block_module("transformations.detections_combine.v1")

    # when
    rolled_up = _rolled_up([child], parent=parent)
    combined = combine.DetectionsCombineBlockV1().run(rolled_up, parent)

    # then: the rolled-up box and the parent box are boxes of the outer crop
    assert _frame(rolled_up) == _frame(parent)
    np.testing.assert_allclose(
        serialized_boxes(combined["predictions"])[:, :4],
        [[80.0, 80.0, 20.0, 10.0], [80.0, 80.0, 100.0, 100.0]],
        atol=1e-9,
    )
    # and a box of another crop of that image is still refused
    elsewhere = oriented(INNER_ZONE, image=crop_of(local, 100, 50, 200, 200))
    with pytest.raises(RuntimeInputError):
        combine.DetectionsCombineBlockV1().run(rolled_up, elsewhere)


def test_oriented_parent_on_a_warped_crop_names_that_crop() -> None:
    # given: the outer crop went through a perspective warp. Oriented
    # detections on the warped canvas count their offset from that canvas, so
    # it is (0, 0) wherever the crop was cut.
    half_size = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
    crop = crop_of(REFERENCE, 100, 50, 400, 400)
    warped = WorkflowImageData.copy_and_replace(
        crop,
        numpy_image=np.zeros((200, 200, 3), dtype=np.uint8),
        perspective_transform=crop.compose_source_transform(half_size),
    )
    parent = _parent_on(warped, "oriented")
    assert header_of(parent)["root_parent_coordinates"] == [0, 0]
    child = oriented(IN_INNER_CROP, image=crop_of(warped, 30, 30, 100, 100))
    direct = oriented(SAW_ON_OUTER_CROP, image=warped)

    # when
    rolled_up = _rolled_up([child], parent=parent)

    # then: the frame and the source mapping of a detector on the warped crop
    assert _frame(rolled_up) == _frame(direct)
    assert header_of(rolled_up)["parent_id"] == "crop-100-50"
    assert source_mapping(rolled_up) == source_mapping(direct)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[80.0, 80.0, 20.0, 10.0, 30.0]], atol=1e-9
    )


@pytest.mark.parametrize(
    "strategy,expected_confidence", [("max", 0.9), ("mean", 0.85), ("min", 0.8)]
)
def test_box_found_in_two_crops_becomes_the_rotated_box_around_both(
    strategy: str, expected_confidence: float
) -> None:
    # given: the same box in two crops, 2 px apart along x in the image
    children = [oriented(IN_LEFT, image=LEFT), oriented(AGAIN_IN_RIGHT, image=RIGHT)]

    # when
    rolled_up = _rolled_up(children, confidence_strategy=strategy)

    # then: the 2 px are 2 cos 30 along the front and 2 sin 30 across it, so the
    # box around both is 121.73 x 41 px at 30 degrees around (201, 150)
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up),
        [[201.0, 150.0, 120.0 + 2 * COS_30, 40.0 + 2 * SIN_30, 30.0]],
        atol=1e-6,
    )
    (row,) = serialized_rows(rolled_up)
    assert (row["class"], row["heading"]) == ("forklift", True)
    assert row["confidence"] == pytest.approx(expected_confidence)


def test_merged_box_does_not_name_the_source_detection_of_a_member() -> None:
    # given: the same grown box in two crops; each names the detection it grew from
    children = [
        grown(oriented(IN_LEFT, image=LEFT)),
        grown(oriented(AGAIN_IN_RIGHT, image=RIGHT)),
    ]

    # when
    rolled_up = _rolled_up(children)

    # then: the merged box is a new detection of the image
    (row,) = serialized_rows(rolled_up)
    assert row["parent_id"] == "image"


def test_merged_box_differs_from_the_union_of_upright_bounds() -> None:
    # given
    children = lambda: [
        oriented(IN_LEFT, image=LEFT),
        oriented(AGAIN_IN_RIGHT, image=RIGHT),
    ]

    # when
    rolled_up = _rolled_up(children())
    upright_result = _run(children(), block=V1.DetectionsListRollUpBlockV1())

    # then: v1 merges the upright bounds, 125.9 x 94.6 px, and loses the corners
    np.testing.assert_allclose(
        numbers(upright_result["rolled_up_detections"].xyxy),
        [[138.0385, 102.6795, 263.9615, 197.3205]],
        atol=1e-3,
    )
    width, height = serialized_boxes(rolled_up)[0, 2:4]
    assert width * height == pytest.approx((120 + 2 * COS_30) * 41)


def test_boxes_below_the_overlap_threshold_stay_apart() -> None:
    # given
    children = [oriented(IN_LEFT, image=LEFT), oriented(AGAIN_IN_RIGHT, image=RIGHT)]

    # when: the two boxes overlap by about 0.94
    rolled_up = _rolled_up(children, overlap_threshold=0.99)

    # then
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up),
        [[200.0, 150.0, 120.0, 40.0, 30.0], [202.0, 150.0, 120.0, 40.0, 30.0]],
        atol=1e-9,
    )
    assert [row["confidence"] for row in serialized_rows(rolled_up)] == [0.9, 0.8]


def test_crossing_boxes_merge_when_any_overlap_counts() -> None:
    # given: the same box at +30 and at -30 degrees around (200, 150)
    crossing = box(50.0, 100.0, 120.0, 40.0, -30.0, confidence=0.8, detection_id="b")
    children = lambda: [
        oriented(IN_LEFT, image=LEFT),
        oriented(crossing, image=RIGHT),
    ]

    # when: they overlap by 0.238 (see the Detections Stitch tests)
    merged = _rolled_up(children())
    apart = _rolled_up(children(), overlap_threshold=0.3)

    # then: the smallest rectangle around both is upright, 123.9 x 94.6 px
    assert_native_invariants(merged)
    np.testing.assert_allclose(
        serialized_boxes(merged)[0, :4],
        [
            200.0,
            150.0,
            2 * (60 * COS_30 + 20 * SIN_30),
            2 * (60 * SIN_30 + 20 * COS_30),
        ],
        atol=1e-6,
    )
    assert len(apart) == 2


def test_boxes_of_different_classes_are_not_merged() -> None:
    # given
    pallet = {**AGAIN_IN_RIGHT, "class": "pallet", "class_id": 1, "heading": False}
    children = [oriented(IN_LEFT, image=LEFT), oriented(pallet, image=RIGHT)]

    # when
    rolled_up = _rolled_up(children)

    # then
    assert_native_invariants(rolled_up)
    assert [(row["class"], row["heading"]) for row in serialized_rows(rolled_up)] == [
        ("forklift", True),
        ("pallet", False),
    ]


def test_merged_box_of_a_class_with_a_front_keeps_the_front_direction() -> None:
    # given: the two boxes point the other way (210 degrees)
    first = {**IN_LEFT, "obb": [100.0, 100.0, 120.0, 40.0, np.radians(210)]}
    second = {**AGAIN_IN_RIGHT, "obb": [52.0, 100.0, 120.0, 40.0, np.radians(210)]}
    children = [oriented(first, image=LEFT), oriented(second, image=RIGHT)]

    # when
    rolled_up = _rolled_up(children)

    # then: the same rectangle as for 30 degrees, pointing at 210 = -150 degrees
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up),
        [[201.0, 150.0, 120.0 + 2 * COS_30, 40.0 + 2 * SIN_30, -150.0]],
        atol=1e-6,
    )


def test_merged_box_of_a_class_without_a_front_has_the_canonical_order() -> None:
    # given: pallets have no front; the boxes are stored at 210 degrees
    first = {
        **IN_LEFT,
        "obb": [100.0, 100.0, 120.0, 40.0, np.radians(210)],
        "class": "pallet",
        "class_id": 1,
        "heading": False,
    }
    second = {**first, "obb": [52.0, 100.0, 120.0, 40.0, np.radians(210)]}
    children = [oriented(first, image=LEFT), oriented(second, image=RIGHT)]

    # when
    rolled_up = _rolled_up(children)

    # then: the long side points right, as `min_area_obb` orders it
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up),
        [[201.0, 150.0, 120.0 + 2 * COS_30, 40.0 + 2 * SIN_30, 30.0]],
        atol=1e-6,
    )


def test_chain_of_overlapping_boxes_becomes_one_box() -> None:
    # given: three boxes in a row, 90 px apart along their front; the outer
    # two do not touch each other
    rows = [
        box(40.0 + 90 * COS_30 * i, 60.0 + 90 * SIN_30 * i, 120.0, 40.0, 30.0)
        for i in range(3)
    ]
    children = [oriented(*rows, image=LEFT), oriented(image=RIGHT)]

    # when
    rolled_up = _rolled_up(children)

    # then: 300 x 40 px around the middle box, moved by the crop origin
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up),
        [[140.0 + 90 * COS_30, 110.0 + 90 * SIN_30, 300.0, 40.0, 30.0]],
        atol=1e-6,
    )


def test_quadrilateral_is_moved_as_it_is() -> None:
    # given: a trapezoid left by a perspective warp, in the right crop
    corners = np.array([[10.0, 20.0], [110.0, 30.0], [110.0, 70.0], [10.0, 80.0]])
    children = [
        oriented(image=LEFT),
        oriented(quadrilateral(corners.tolist()), image=RIGHT),
    ]

    # when
    rolled_up = _rolled_up(children)

    # then
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(native_corners(rolled_up), [corners + [150.0, 50.0]])
    assert serialized_rows(rolled_up)[0]["geometry_type"] == "quadrilateral"


def test_empty_children_give_an_empty_oriented_prediction() -> None:
    # when
    result = _run([oriented(image=LEFT), oriented(image=RIGHT)])
    rolled_up = result["rolled_up_detections"]

    # then
    assert len(rolled_up) == 0
    assert_native_invariants(rolled_up)
    assert header_of(rolled_up)["image_dimensions"] == [HEIGHT, WIDTH]
    assert header_of(rolled_up)["class_heading"] == CLASS_HEADING
    assert len(result["crop_zones"]) == 2


def test_bare_empty_child_is_skipped() -> None:
    # given: an older block answered the empty left crop with a prediction
    # that has no rows and no header
    children = [carrier(sv.Detections.empty()), oriented(AGAIN_IN_RIGHT, image=RIGHT)]

    # when
    rolled_up = _rolled_up(children)

    # then: the box of the right crop, moved by (150, 50)
    assert_native_invariants(rolled_up)
    np.testing.assert_allclose(
        serialized_boxes(rolled_up), [[202.0, 150.0, 120.0, 40.0, 30.0]], atol=1e-9
    )
    assert header_of(rolled_up)["image_dimensions"] == [HEIGHT, WIDTH]


def test_oriented_and_ordinary_children_cannot_be_rolled_up_together() -> None:
    # given
    children = [oriented(IN_LEFT, image=LEFT), _upright_children()[1]]

    # when
    with pytest.raises(RuntimeInputError, match="another kind"):
        _rolled_up(children)


def test_class_tables_of_the_children_are_combined() -> None:
    # given
    children = [
        oriented(IN_LEFT, image=LEFT, class_heading={"forklift": True}),
        oriented(image=RIGHT, class_heading={"crate": False}),
    ]

    # when
    rolled_up = _rolled_up(children)

    # then
    assert_native_invariants(rolled_up)
    assert header_of(rolled_up)["class_heading"] == {"forklift": True, "crate": False}


def _children_with_two_names_for_one_class_id() -> list:
    # Two boxes that do not overlap in the image, both with class id 0, as
    # Detections Classes Replacement gives every text label.
    truck = {**IN_LEFT, "class": "truck", "heading": False}
    crate = box(
        150.0, 40.0, 40.0, 20.0, 0.0, confidence=0.8, name="crate", heading=False
    )
    return [
        oriented(truck, image=LEFT, class_heading={"truck": False}),
        oriented(crate, image=RIGHT, class_heading={"crate": False}),
    ]


@pytest.mark.skipif(not TENSOR, reason="only the tensor manifest has the setting")
def test_two_names_for_one_class_id_are_rejected_when_asked() -> None:
    # given
    children = _children_with_two_names_for_one_class_id()

    # when
    with pytest.raises(ValueError, match="Conflicting class names"):
        _rolled_up(children, raise_on_class_name_conflict=True)


@pytest.mark.skipif(not TENSOR, reason="only the tensor manifest has the setting")
def test_two_names_for_one_class_id_are_kept_by_default() -> None:
    # given
    children = _children_with_two_names_for_one_class_id()

    # when
    rolled_up = _rolled_up(children, raise_on_class_name_conflict=False)

    # then: both rows stay, each with its own name
    assert_native_invariants(rolled_up)
    assert [(row["class"], row["class_id"]) for row in serialized_rows(rolled_up)] == [
        ("truck", 0),
        ("crate", 0),
    ]


def test_children_that_disagree_on_a_front_are_rejected() -> None:
    # given
    other = {**AGAIN_IN_RIGHT, "heading": False}
    children = [
        oriented(IN_LEFT, image=LEFT, class_heading={"forklift": True}),
        oriented(other, image=RIGHT, class_heading={"forklift": False}),
    ]

    # when
    with pytest.raises(RuntimeInputError, match="'forklift'"):
        _rolled_up(children)


def test_number_of_children_must_match_the_parent_boxes() -> None:
    # when
    with pytest.raises(ValueError, match="must match number of child predictions"):
        _rolled_up([oriented(IN_LEFT, image=LEFT)])


def test_parent_must_state_the_size_of_its_image() -> None:
    # given
    parent = carrier(
        sv.Detections(
            xyxy=np.array(PARENT_BOXES[:1], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
        )
    )

    # when
    with pytest.raises(ValueError, match="root_parent_dimensions"):
        _run([oriented(IN_LEFT, image=LEFT)], parent=parent)


def test_input_predictions_are_not_modified() -> None:
    # given
    child = oriented(IN_LEFT, image=LEFT)
    before = native_corners(child)

    # when
    _rolled_up([child, oriented(AGAIN_IN_RIGHT, image=RIGHT)])

    # then
    np.testing.assert_array_equal(native_corners(child), before)
    assert header_of(child)["image_dimensions"] == [200, 200]
    assert_native_invariants(child)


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
WORKFLOW = {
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
            "type": "roboflow_core/dimension_collapse@v1",
            "name": "collapse",
            "data": "$steps.model.predictions",
        },
        {
            "type": "roboflow_core/detections_list_rollup@v2",
            "name": "rollup",
            "parent_detection": "$inputs.zones",
            "child_detections": "$steps.collapse.output",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.rollup.rolled_up_detections",
        },
        {
            "type": "JsonField",
            "name": "zones",
            "selector": "$steps.rollup.crop_zones",
        },
    ],
}


def test_block_runs_in_a_workflow_behind_an_oriented_model_on_crops() -> None:
    # given: the image is cropped at (100, 50) and (150, 50); the model finds
    # the same forklift in both crops
    model_manager = FixtureModelManager(
        lambda width, height, index: [IN_LEFT] if index == 0 else [AGAIN_IN_RIGHT]
    )

    # when
    (result,) = run_workflow(
        WORKFLOW,
        {
            "image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)],
            "zones": [CROP_ZONES],
        },
        model_manager,
    )

    # then
    rolled_up = result["result"]
    assert rolled_up["task_type"] == "oriented-object-detection"
    assert rolled_up["image"] == {"width": WIDTH, "height": HEIGHT}
    assert rolled_up["class_heading"] == CLASS_HEADING
    (row,) = rolled_up["predictions"]
    assert row["obb"] == pytest.approx(
        [201.0, 150.0, 120.0 + 2 * COS_30, 40.0 + 2 * SIN_30, np.radians(30)]
    )
    assert (row["class"], row["heading"], row["confidence"]) == ("forklift", True, 0.9)
    assert np.asarray(result["zones"]).tolist() == [
        [[100.0, 50.0], [300.0, 50.0], [300.0, 250.0], [100.0, 250.0]],
        [[150.0, 50.0], [350.0, 50.0], [350.0, 250.0], [150.0, 250.0]],
    ]


CLIPPED_CROPS_WORKFLOW = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "zones",
            "images": "$inputs.image",
            "model_id": "zones/1",
        },
        {
            "type": "roboflow_core/detection_offset@v2",
            "name": "grow",
            "predictions": "$steps.zones.predictions",
            "offset_width": 100,
            "offset_height": 100,
        },
        {
            "type": "roboflow_core/dynamic_crop@v1",
            "name": "crop",
            "images": "$inputs.image",
            "predictions": "$steps.grow.predictions",
        },
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$steps.crop.crops",
            "model_id": "forklifts/1",
        },
        {
            "type": "roboflow_core/dimension_collapse@v1",
            "name": "collapse",
            "data": "$steps.model.predictions",
        },
        {
            "type": "roboflow_core/detections_list_rollup@v2",
            "name": "rollup",
            "parent_detection": "$steps.grow.predictions",
            "child_detections": "$steps.collapse.output",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.rollup.rolled_up_detections",
        },
    ],
}


def test_object_in_crops_clipped_at_the_image_edge_is_rolled_up_once() -> None:
    # given: the first model finds two 100 x 100 px boxes around (50, 100) and
    # (90, 100). Detection Offset v2 grows them to 200 x 200 px and does not
    # clip them: they start at x = -50 and x = -10. Dynamic Crop cuts both
    # crops at x = 0. The second model finds one 20 x 10 px box at (70, 100)
    # of each crop, which is (70, 100) of the image.
    zones = [
        box(50.0, 100.0, 100.0, 100.0, 0.0, detection_id="zone-0"),
        box(90.0, 100.0, 100.0, 100.0, 0.0, detection_id="zone-1"),
    ]
    found = box(70.0, 100.0, 20.0, 10.0, 30.0, detection_id="found")
    model_manager = FixtureModelManager(
        lambda width, height, index: (
            zones if (width, height) == (WIDTH, HEIGHT) else [found]
        )
    )

    # when
    (result,) = run_workflow(
        CLIPPED_CROPS_WORKFLOW,
        {"image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)]},
        model_manager,
    )

    # then: one object where it is in the image
    (row,) = result["result"]["predictions"]
    assert row["obb"] == pytest.approx([70.0, 100.0, 20.0, 10.0, np.radians(30)])
    assert (row["class"], row["heading"], row["confidence"]) == ("forklift", True, 0.9)


NESTED_CROPS_WORKFLOW = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "outer",
            "images": "$inputs.image",
            "model_id": "outer/1",
        },
        {
            "type": "roboflow_core/dynamic_crop@v1",
            "name": "outer_crop",
            "images": "$inputs.image",
            "predictions": "$steps.outer.predictions",
        },
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "inner",
            "images": "$steps.outer_crop.crops",
            "model_id": "inner/1",
        },
        {
            "type": "roboflow_core/dynamic_crop@v1",
            "name": "inner_crop",
            "images": "$steps.outer_crop.crops",
            "predictions": "$steps.inner.predictions",
        },
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$steps.inner_crop.crops",
            "model_id": "forklifts/1",
        },
        {
            "type": "roboflow_core/dimension_collapse@v1",
            "name": "inner_collapse",
            "data": "$steps.model.predictions",
        },
        {
            "type": "roboflow_core/detections_list_rollup@v2",
            "name": "inner_rollup",
            "parent_detection": "$steps.inner.predictions",
            "child_detections": "$steps.inner_collapse.output",
        },
        {
            "type": "roboflow_core/dimension_collapse@v1",
            "name": "outer_collapse",
            "data": "$steps.inner_rollup.rolled_up_detections",
        },
        {
            "type": "roboflow_core/detections_list_rollup@v2",
            "name": "outer_rollup",
            "parent_detection": "$steps.outer.predictions",
            "child_detections": "$steps.outer_collapse.output",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.outer_rollup.rolled_up_detections",
        },
    ],
}


def test_object_in_a_crop_of_a_crop_is_rolled_up_twice_into_the_image() -> None:
    # given: the first model finds a 200 x 200 px box at (100, 50) of the
    # image. The second model finds a 100 x 100 px box at (20, 30) of that
    # crop. The third model finds a 20 x 10 px box at (40, 50) of the inner
    # crop. That is (60, 80) of the outer crop and (160, 130) of the image.
    answers = {
        (WIDTH, HEIGHT): box(200.0, 150.0, 200.0, 200.0, 0.0, detection_id="outer"),
        (200, 200): box(70.0, 80.0, 100.0, 100.0, 0.0, detection_id="inner"),
        (100, 100): box(40.0, 50.0, 20.0, 10.0, 30.0, detection_id="found"),
    }
    model_manager = FixtureModelManager(
        lambda width, height, index: [answers[(width, height)]]
    )

    # when: the inner Roll-Up moves the box to the outer crop, the outer
    # Roll-Up moves its output to the image
    (result,) = run_workflow(
        NESTED_CROPS_WORKFLOW,
        {"image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)]},
        model_manager,
    )

    # then
    (row,) = result["result"]["predictions"]
    assert row["obb"] == pytest.approx([160.0, 130.0, 20.0, 10.0, np.radians(30)])


# Finding R19 through the Execution Engine: one Roll-Up on crops of a crop.


def _model_step(name: str, images: str) -> dict:
    return {
        "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
        "name": name,
        "images": images,
        "model_id": f"{name}/1",
    }


CROP_INSIDE_A_CROP_WORKFLOW = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        _model_step("outer", "$inputs.image"),
        {
            "type": "roboflow_core/dynamic_crop@v1",
            "name": "outer_crop",
            "images": "$inputs.image",
            "predictions": "$steps.outer.predictions",
        },
        _model_step("inner", "$steps.outer_crop.crops"),
        {
            "type": "roboflow_core/dynamic_crop@v1",
            "name": "inner_crop",
            "images": "$steps.outer_crop.crops",
            "predictions": "$steps.inner.predictions",
        },
        _model_step("model", "$steps.inner_crop.crops"),
        {
            "type": "roboflow_core/dimension_collapse@v1",
            "name": "collapse",
            "data": "$steps.model.predictions",
        },
        {
            "type": "roboflow_core/detections_list_rollup@v2",
            "name": "rollup",
            "parent_detection": "$steps.inner.predictions",
            "child_detections": "$steps.collapse.output",
        },
        # The rolled-up boxes and the parent boxes are boxes of one image.
        {
            "type": "roboflow_core/detections_combine@v1",
            "name": "combine",
            "prediction_one": "$steps.rollup.rolled_up_detections",
            "prediction_two": "$steps.inner.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": f"{name}_{coordinates_system}",
            "selector": selector,
            "coordinates_system": coordinates_system,
        }
        for name, selector in (
            ("rolled_up", "$steps.rollup.rolled_up_detections"),
            ("inner", "$steps.inner.predictions"),
            ("combined", "$steps.combine.predictions"),
        )
        for coordinates_system in ("own", "parent")
    ],
}


def _run_crop_inside_a_crop_workflow() -> dict:
    """Run a Roll-Up on the crops of a crop.

    The first model finds a 200 x 200 px box, cut at (100, 50) of the image.
    The second model finds a 100 x 100 px box, cut at (30, 30) of that crop.
    The third model finds a 20 x 10 px box at (50, 50) of the inner crop: that
    is (80, 80) of the outer crop and (180, 130) of the image.

    Returns:
        The outputs of the one outer crop, by output name.
    """
    answers = {
        (WIDTH, HEIGHT): box(200.0, 150.0, 200.0, 200.0, 0.0, detection_id="outer"),
        (200, 200): INNER_ZONE,
        (100, 100): IN_INNER_CROP,
    }
    (result,) = run_workflow(
        CROP_INSIDE_A_CROP_WORKFLOW,
        {"image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)]},
        FixtureModelManager(lambda width, height, index: [answers[(width, height)]]),
    )
    assert all(len(per_outer_crop) == 1 for per_outer_crop in result.values())
    return {name: per_outer_crop[0] for name, per_outer_crop in result.items()}


def _frame_in_json(payload: dict) -> dict:
    return {
        key: payload.get(key)
        for key in ("image", "original_image", "perspective_transform")
    }


def test_workflow_states_a_box_of_a_crop_inside_a_crop_in_the_outer_crop() -> None:
    # when
    result = _run_crop_inside_a_crop_workflow()

    # then: in its own coordinates the box is at (80, 80) of the outer crop,
    # and the JSON describes that crop, as the JSON of the parent boxes does
    own = result["rolled_up_own"]
    (row,) = own["predictions"]
    assert row["obb"] == pytest.approx([80.0, 80.0, 20.0, 10.0, np.radians(30)])
    assert _frame_in_json(own) == _frame_in_json(result["inner_own"])
    assert _frame_in_json(own) == {
        "image": {"height": 200, "width": 200},
        "original_image": {"height": HEIGHT, "width": WIDTH},
        "perspective_transform": [1.0, 0.0, -100.0, 0.0, 1.0, -50.0, 0.0, 0.0, 1.0],
    }
    assert row["parent_id"] == result["inner_own"]["predictions"][0]["parent_id"]


def test_workflow_states_a_box_of_a_crop_inside_a_crop_in_the_image() -> None:
    # when
    result = _run_crop_inside_a_crop_workflow()

    # then: in parent coordinates the box is at (180, 130) of the image
    in_image = result["rolled_up_parent"]
    (row,) = in_image["predictions"]
    assert row["obb"] == pytest.approx([180.0, 130.0, 20.0, 10.0, np.radians(30)])
    assert _frame_in_json(in_image) == _frame_in_json(result["inner_parent"])
    assert _frame_in_json(in_image) == {
        "image": {"height": HEIGHT, "width": WIDTH},
        "original_image": None,
        "perspective_transform": None,
    }
    assert row["parent_id"] == result["inner_parent"]["predictions"][0]["parent_id"]


def test_workflow_combines_rolled_up_boxes_with_the_boxes_of_their_parent() -> None:
    # when: Detections Combine v1 joins the rolled-up box and the parent box.
    # It refuses predictions of two different image frames.
    result = _run_crop_inside_a_crop_workflow()

    # then: both are boxes of the outer crop ...
    own, in_image = result["combined_own"], result["combined_parent"]
    assert _frame_in_json(own) == _frame_in_json(result["inner_own"])
    assert [row["obb"][:4] for row in own["predictions"]] == [
        pytest.approx([80.0, 80.0, 20.0, 10.0]),
        pytest.approx([80.0, 80.0, 100.0, 100.0]),
    ]
    # ... and both move to the image by the offset of that crop
    assert _frame_in_json(in_image) == _frame_in_json(result["inner_parent"])
    assert [row["obb"][:4] for row in in_image["predictions"]] == [
        pytest.approx([180.0, 130.0, 20.0, 10.0]),
        pytest.approx([180.0, 130.0, 100.0, 100.0]),
    ]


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
# Two Workflow inputs of oriented detections of one image, each behind a
# Detections Filter that keeps every row (Detections Consensus v1 takes
# oriented detections from a step), and a vote that needs both.
TWO_DETECTORS_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowBatchInput", "name": name, "kind": [ORIENTED_KIND]}
        for name in ("a", "b")
    ],
    "steps": [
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
    "outputs": [
        {
            "type": "JsonField",
            "name": "object_present",
            "selector": "$steps.vote.object_present",
        }
    ],
}


def _as_input_of_the_whole_image(payload: dict) -> dict:
    """State the lineage of the whole image in every row of Workflow JSON.

    Workflow JSON of oriented detections holds no parent coordinates, and
    Detections Consensus v1 builds its output rows from them.
    """
    whole_image = {"offset_x": 0, "offset_y": 0, "width": WIDTH, "height": HEIGHT}
    lineage = {
        "parent_id": "image",
        "parent_origin": whole_image,
        "root_parent_id": "image",
        "root_parent_origin": whole_image,
    }
    return {
        **payload,
        "predictions": [{**row, **lineage} for row in payload["predictions"]],
    }


@pytest.mark.parametrize(
    "position,expected", [((180.0, 130.0), True), ((80.0, 80.0), False)]
)
def test_replayed_box_of_a_crop_inside_a_crop_matches_a_detector_at_its_place_only(
    position: Tuple[float, float], expected: bool
) -> None:
    # given: the rolled-up box in image coordinates, saved as Workflow JSON,
    # and a second detector that finds a 20 x 10 px box at `position`
    saved = json.loads(
        json.dumps(_run_crop_inside_a_crop_workflow()["rolled_up_parent"])
    )
    second = response([box(*position, 20.0, 10.0, 30.0, detection_id="second")])

    # when: both go into a second workflow, and Detections Consensus v1 asks
    # for two votes
    (result,) = run_workflow(
        TWO_DETECTORS_WORKFLOW,
        {
            "a": [_as_input_of_the_whole_image(saved)],
            "b": [_as_input_of_the_whole_image(second)],
        },
    )

    # then: the object is confirmed at (180, 130) of the image, where it is.
    # Before, it was confirmed at (80, 80) and rejected at (180, 130).
    assert result["object_present"] is expected


# Finding R22 through the Execution Engine: the outer crop starts at (0, 0).


class _ModelsById(FixtureModelManager):
    """Answer every image with the one row registered for the model id."""

    def __init__(self, rows: dict) -> None:
        self._rows = rows

    def run_oriented_object_detection(
        self, images: list, model_id: str, **_: Any
    ) -> list:
        self._answer = lambda width, height, index: [self._rows[model_id]]
        return super().run_oriented_object_detection(images)


def _nested_crops_workflow(extra_steps: tuple = (), extra_outputs: tuple = ()) -> dict:
    """Build the workflow of finding R22.

    `outer` finds a box on the image and Dynamic Crop cuts it. `inner` finds a
    box on that crop and Dynamic Crop cuts it again. `model` finds the object
    on the inner crop. Roll-Up moves the object to the outer crop;
    Detections Stitch v2 does the same and is the reference. `other` is a
    second detector that runs on the outer crop.
    """
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            _model_step("outer", "$inputs.image"),
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "outer_crop",
                "images": "$inputs.image",
                "predictions": "$steps.outer.predictions",
            },
            _model_step("inner", "$steps.outer_crop.crops"),
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "inner_crop",
                "images": "$steps.outer_crop.crops",
                "predictions": "$steps.inner.predictions",
            },
            _model_step("model", "$steps.inner_crop.crops"),
            {
                "type": "roboflow_core/dimension_collapse@v1",
                "name": "collapse",
                "data": "$steps.model.predictions",
            },
            {
                "type": "roboflow_core/detections_list_rollup@v2",
                "name": "rollup",
                "parent_detection": "$steps.inner.predictions",
                "child_detections": "$steps.collapse.output",
            },
            {
                "type": "roboflow_core/detections_stitch@v2",
                "name": "stitch",
                "reference_image": "$steps.outer_crop.crops",
                "predictions": "$steps.model.predictions",
                "overlap_filtering_strategy": "none",
            },
            _model_step("other", "$steps.outer_crop.crops"),
            {
                "type": "roboflow_core/detections_combine@v1",
                "name": "combine",
                "prediction_one": "$steps.rollup.rolled_up_detections",
                "prediction_two": "$steps.other.predictions",
            },
            *extra_steps,
        ],
        "outputs": [
            *(
                {
                    "type": "JsonField",
                    "name": f"{name}_{coordinates_system}",
                    "selector": selector,
                    "coordinates_system": coordinates_system,
                }
                for name, selector in (
                    ("rolled_up", "$steps.rollup.rolled_up_detections"),
                    ("stitched", "$steps.stitch.predictions"),
                    ("other", "$steps.other.predictions"),
                    ("combined", "$steps.combine.predictions"),
                )
                for coordinates_system in ("own", "parent")
            ),
            *extra_outputs,
        ],
    }


def _run_nested_crops_workflow(outer_centre: tuple, **workflow_parts: tuple) -> dict:
    """Run the workflow of finding R22 with the outer box around ``outer_centre``.

    The outer box is 200 x 200 px, so the outer crop starts 100 px left of and
    above ``outer_centre``, or at the image edge. The inner box is cut at
    (30, 30) of the outer crop, and the object is at (50, 50) of the inner
    crop: (80, 80) of the outer crop. `other` finds it there.

    Returns:
        The outputs of the one outer crop, by output name.
    """
    rows = {
        "outer/1": box(*outer_centre, 200.0, 200.0, 0.0, detection_id="outer"),
        "inner/1": INNER_ZONE,
        "model/1": IN_INNER_CROP,
        "other/1": SAW_ON_OUTER_CROP,
    }
    (result,) = run_workflow(
        _nested_crops_workflow(**workflow_parts),
        {"image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)]},
        _ModelsById(rows),
    )
    assert all(len(per_outer_crop) == 1 for per_outer_crop in result.values())
    return {name: per_outer_crop[0] for name, per_outer_crop in result.items()}


def _json_frame_and_rows(payload: dict) -> tuple:
    """Read what Workflow JSON states, without the ids made for each run."""
    frame = {key: value for key, value in payload.items() if key != "predictions"}
    rows = [
        {key: value for key, value in row.items() if key != "detection_id"}
        for row in payload["predictions"]
    ]
    return frame, rows


# The centre of the outer box, the place where Dynamic Crop cuts it and the
# size of the crop. The last box reaches 10 px outside the image, so its crop
# is clipped to start at (0, 0).
OUTER_CROPS = pytest.mark.parametrize(
    "outer_centre,origin,size",
    [
        ((100.0, 100.0), (0, 0), 200),
        ((101.0, 100.0), (1, 0), 200),
        ((100.0, 101.0), (0, 1), 200),
        ((200.0, 150.0), (100, 50), 200),
        ((90.0, 90.0), (0, 0), 190),
    ],
    ids=["at (0, 0)", "at (1, 0)", "at (0, 1)", "at (100, 50)", "clipped to (0, 0)"],
)


@OUTER_CROPS
def test_workflow_states_a_box_of_a_crop_at_any_origin_as_detections_stitch_states_it(
    outer_centre: Tuple[float, float], origin: Tuple[int, int], size: int
) -> None:
    # when
    result = _run_nested_crops_workflow(outer_centre)

    # then: in its own coordinates the box is at (80, 80) of the outer crop.
    # The JSON is that of Detections Stitch v2 and names the frame and the
    # parent of the second detector, which ran on the outer crop.
    frame, rows = _json_frame_and_rows(result["rolled_up_own"])
    assert (frame, rows) == _json_frame_and_rows(result["stitched_own"])
    assert frame == _json_frame_and_rows(result["other_own"])[0]
    assert frame["image"] == {"height": size, "width": size}
    assert frame["original_image"] == {"height": HEIGHT, "width": WIDTH}
    assert frame["perspective_transform"] == pytest.approx(
        [1.0, 0.0, -origin[0], 0.0, 1.0, -origin[1], 0.0, 0.0, 1.0]
    )
    assert rows[0]["obb"] == pytest.approx([80.0, 80.0, 20.0, 10.0, np.radians(30)])
    assert rows[0]["parent_id"] == result["other_own"]["predictions"][0]["parent_id"]
    assert rows[0]["parent_id"] == "outer"
    # and in parent coordinates it is in the image, moved by the crop origin
    frame, rows = _json_frame_and_rows(result["rolled_up_parent"])
    assert (frame, rows) == _json_frame_and_rows(result["stitched_parent"])
    assert frame == _json_frame_and_rows(result["other_parent"])[0]
    assert frame["image"] == {"height": HEIGHT, "width": WIDTH}
    assert rows[0]["obb"] == pytest.approx(
        [80.0 + origin[0], 80.0 + origin[1], 20.0, 10.0, np.radians(30)]
    )
    assert rows[0]["parent_id"] == result["other_parent"]["predictions"][0]["parent_id"]


@OUTER_CROPS
def test_workflow_combines_a_box_of_a_crop_at_any_origin_with_a_detector_on_that_crop(
    outer_centre: Tuple[float, float], origin: Tuple[int, int], size: int
) -> None:
    # when: Detections Combine v1 joins the rolled-up box and the box of the
    # second detector
    result = _run_nested_crops_workflow(outer_centre)

    # then: both are boxes of the outer crop, with one parent
    frame, rows = _json_frame_and_rows(result["combined_own"])
    assert frame == _json_frame_and_rows(result["other_own"])[0]
    assert frame["image"] == {"height": size, "width": size}
    assert [row["parent_id"] for row in rows] == ["outer", "outer"]
    assert [row["obb"][:2] for row in rows] == [pytest.approx([80.0, 80.0])] * 2
    # and both move to the image by the offset of that crop
    frame, rows = _json_frame_and_rows(result["combined_parent"])
    assert frame == _json_frame_and_rows(result["other_parent"])[0]
    assert [row["obb"][:2] for row in rows] == [
        pytest.approx([80.0 + origin[0], 80.0 + origin[1]])
    ] * 2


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


@OUTER_CROPS
@pytest.mark.parametrize("second", ["other_own", "stitched_own"])
def test_replayed_box_of_a_crop_at_any_origin_matches_a_detector_on_that_crop(
    outer_centre: Tuple[float, float],
    origin: Tuple[int, int],
    size: int,
    second: str,
) -> None:
    # given: the rolled-up box and the box of the second detector (or of
    # Detections Stitch v2), saved as Workflow JSON in their own coordinates
    result = _run_nested_crops_workflow(outer_centre)
    saved = {
        name: _with_parent_coordinates(json.loads(json.dumps(result[name])))
        for name in ("rolled_up_own", second)
    }

    # when: both go into a second workflow, and Detections Consensus v1 asks
    # for two votes
    (replayed,) = run_workflow(
        TWO_DETECTORS_WORKFLOW,
        {"a": [saved["rolled_up_own"]], "b": [saved[second]]},
    )

    # then: the object is confirmed. Before, the crop at (0, 0) was refused:
    # the rolled-up box named the image as its parent, the other box the crop.
    assert replayed["object_present"] is True


@pytest.mark.skipif(
    not TENSOR,
    reason="Detections Consensus v1 of NumPy cannot join these rows without a "
    "replay: their columns differ, at any crop origin. Its parent check is "
    "tested on the block, and its vote after a replay.",
)
@OUTER_CROPS
@pytest.mark.parametrize(
    "second", ["$steps.other.predictions", "$steps.stitch.predictions"]
)
def test_workflow_matches_a_box_of_a_crop_at_any_origin_with_a_detector_on_that_crop(
    outer_centre: Tuple[float, float],
    origin: Tuple[int, int],
    size: int,
    second: str,
) -> None:
    # given: Detections Consensus v1 behind Detections Filters that keep every
    # row, with the rolled-up box and the box of the second detector (or of
    # Detections Stitch v2)
    sources = {"rollup": "$steps.rollup.rolled_up_detections", "second": second}
    steps = (
        *(
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": f"keep_{name}",
                "predictions": selector,
                "operations": KEEP_ALL,
            }
            for name, selector in sources.items()
        ),
        {
            "type": "roboflow_core/detections_consensus@v1",
            "name": "vote",
            "predictions_batches": [
                "$steps.keep_rollup.predictions",
                "$steps.keep_second.predictions",
            ],
            "required_votes": 2,
        },
    )
    output = {
        "type": "JsonField",
        "name": "object_present",
        "selector": "$steps.vote.object_present",
    }

    # when
    result = _run_nested_crops_workflow(
        outer_centre, extra_steps=steps, extra_outputs=(output,)
    )

    # then: two votes, without a replay
    assert result["object_present"] is True


def test_workflow_on_the_image_itself_states_the_image_as_before() -> None:
    # given: no outer crop. `inner` finds its box on the image, Dynamic Crop
    # cuts it at (30, 30), and `other` runs on the image.
    definition = _nested_crops_workflow()
    definition["steps"] = [
        {
            **step,
            **{
                key: "$inputs.image"
                for key in ("images", "reference_image")
                if step.get(key) == "$steps.outer_crop.crops"
            },
        }
        for step in definition["steps"]
        if step["name"] not in ("outer", "outer_crop")
    ]
    rows = {
        "inner/1": INNER_ZONE,
        "model/1": IN_INNER_CROP,
        "other/1": SAW_ON_OUTER_CROP,
    }

    # when
    (result,) = run_workflow(
        definition,
        {"image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)]},
        _ModelsById(rows),
    )

    # then: the box is at (80, 80) of the image, in both coordinate systems,
    # with the frame and the parent of a detector on the image
    for coordinates_system in ("own", "parent"):
        frame, rows = _json_frame_and_rows(result[f"rolled_up_{coordinates_system}"])
        other_frame, other_rows = _json_frame_and_rows(
            result[f"other_{coordinates_system}"]
        )
        assert (frame, rows) == _json_frame_and_rows(
            result[f"stitched_{coordinates_system}"]
        )
        assert frame == other_frame
        assert frame == {
            "task_type": "oriented-object-detection",
            "image": {"height": HEIGHT, "width": WIDTH},
            "class_heading": CLASS_HEADING,
        }
        assert rows[0]["obb"] == pytest.approx(
            [80.0, 80.0, 20.0, 10.0, np.radians(30)]
        )
        assert rows[0]["parent_id"] == other_rows[0]["parent_id"]


# T5: manifest.


def test_manifest_parses_the_new_type_only() -> None:
    # given
    raw = {
        "type": "roboflow_core/detections_list_rollup@v2",
        "name": "rollup",
        "parent_detection": "$steps.model.predictions",
        "child_detections": "$steps.collapse.output",
    }

    # when
    manifest = V2.BlockManifest.model_validate(raw)

    # then
    assert manifest.type == "roboflow_core/detections_list_rollup@v2"
    assert manifest.confidence_strategy == "max"
    assert manifest.overlap_threshold == 0.0
    for other in ("roboflow_core/detections_list_rollup@v1", "DetectionsListRollUp"):
        with pytest.raises(ValidationError):
            V2.BlockManifest.model_validate({**raw, "type": other})


def test_manifest_declares_oriented_detections_on_input_and_output() -> None:
    # then: the kinds of v1 in their order, plus the oriented kind
    assert input_kinds(V2.BlockManifest, "parent_detection") == [
        "object_detection_prediction",
        ORIENTED_KIND,
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
    ]
    assert input_kinds(V1.BlockManifest, "parent_detection") == [
        "object_detection_prediction",
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
    ]
    assert output_kinds(V2.BlockManifest, "rolled_up_detections") == [
        "instance_segmentation_prediction",
        "object_detection_prediction",
        ORIENTED_KIND,
        "keypoint_detection_prediction",
    ]
    assert output_kinds(V1.BlockManifest, "rolled_up_detections") == [
        "instance_segmentation_prediction",
        "object_detection_prediction",
        "keypoint_detection_prediction",
    ]
    assert [o.name for o in V2.BlockManifest.describe_outputs()] == [
        "rolled_up_detections",
        "crop_zones",
    ]
    assert input_kinds(V2.BlockManifest, "child_detections") == ["list_of_values"]
    assert V2.BlockManifest.model_json_schema()["version"] == "v2"


def test_manifest_differs_between_representations_only_as_v1_does() -> None:
    # given
    numpy_manifest, tensor_manifest = both_manifests("fusion.detections_list_rollup.v2")
    numpy_v1, tensor_v1 = both_manifests("fusion.detections_list_rollup.v1")

    # then: the tensor sibling of v1 has one more field, and so has v2
    assert list(numpy_manifest.model_fields) == list(numpy_v1.model_fields)
    assert list(tensor_manifest.model_fields) == list(tensor_v1.model_fields)
    assert set(tensor_manifest.model_fields) - set(numpy_manifest.model_fields) == {
        "raise_on_class_name_conflict"
    }
    assert input_kinds(numpy_manifest, "parent_detection") == input_kinds(
        tensor_manifest, "parent_detection"
    )
    assert output_kinds(numpy_manifest, "rolled_up_detections") == output_kinds(
        tensor_manifest, "rolled_up_detections"
    )
