"""Carrier helpers for oriented detections, on both carriers.

Every test runs for the NumPy carrier (``sv.Detections``) and for the tensor
carrier (``inference_models`` ``Detections``), whichever representation the
process is configured for. The helpers pick their branch from the carrier type.
"""

import math
from copy import deepcopy

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common import oriented
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS,
    assert_native_invariants,
    combined_native_header,
    empty_native_like,
    is_native_obb,
    native_corners,
    native_obb_from_inference,
    native_obb_in_frame,
    native_obb_to_sv,
    native_obb_to_tensor,
    relabel_native,
    replace_native_corners,
    serialise_native_obb,
    sync_xyxy_from_corners,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    corners_to_xyxy,
    translate_obb,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    HOST_CLASS_ID_KEY,
    HOST_CONFIDENCE_KEY,
    HOST_MIRROR_KEYS,
    HOST_XYXY_KEY,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

HEIGHT, WIDTH = 300, 400
# (centre x, centre y, width, height, degrees, class id, heading, class name)
FORKLIFT = (200.0, 150.0, 120.0, 40.0, 30.0, 0, True, "forklift")
PALLET = (90.0, 60.0, 60.0, 30.0, -20.0, 1, False, "pallet")
TILTED_BOUNDS = [138.0385, 102.6795, 261.9615, 197.3205]


@pytest.fixture(params=["numpy", "tensor"])
def kind(request) -> str:
    return request.param


def build(kind: str, *rows, class_heading: dict = None):
    """Build the carrier a model block emits for the given rows."""
    response = {
        "task_type": "oriented-object-detection",
        "image": {"width": WIDTH, "height": HEIGHT},
        "class_heading": class_heading or {"forklift": True, "pallet": False},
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
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
    )
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response), image
    )
    return native_obb_to_tensor(detections) if kind == "tensor" else detections


def with_host_mirror(detections):
    """Attach the per-box host mirror a tensor model block would attach."""
    xyxy = detections.xyxy.detach().cpu().numpy()
    for index, entry in enumerate(detections.bboxes_metadata):
        entry[HOST_XYXY_KEY] = [float(value) for value in xyxy[index]]
        entry[HOST_CLASS_ID_KEY] = int(detections.class_id[index])
        entry[HOST_CONFIDENCE_KEY] = float(detections.confidence[index])
    return detections


def header(detections) -> dict:
    if isinstance(detections, sv.Detections):
        return detections.metadata
    return detections.image_metadata


def xyxy(detections) -> np.ndarray:
    values = detections.xyxy
    if not isinstance(detections, sv.Detections):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def class_ids(detections) -> list:
    values = detections.class_id
    if not isinstance(detections, sv.Detections):
        values = values.detach().cpu().numpy()
    return [int(value) for value in values]


def rows(detections) -> list:
    """Read (class, class id, heading, geometry) of every serialized row."""
    return [
        (
            row["class"],
            row["class_id"],
            row["heading"],
            np.round(row.get("obb", row.get("corners")), 6).tolist(),
        )
        for row in serialise_native_obb(detections)["predictions"]
    ]


def test_public_names_are_the_existing_private_functions() -> None:
    assert native_obb_to_sv is oriented._native_obb_to_sv
    assert native_obb_in_frame is oriented._native_obb_in_frame
    assert combined_native_header is oriented._combined_native_header


# ---------------------------------------------------------------- corners


def test_native_corners_returns_a_copy_of_every_row(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    corners = native_corners(detections)
    corners[:] = 0.0

    assert corners.shape == (2, 4, 2) and corners.dtype == np.float64
    assert corners_to_xyxy(native_corners(detections))[0] == pytest.approx(
        TILTED_BOUNDS, abs=1e-4
    )


def test_native_corners_of_an_empty_carrier(kind: str) -> None:
    assert native_corners(build(kind)).shape == (0, 4, 2)
    assert native_corners(empty_native_like(build(kind, FORKLIFT))).shape == (0, 4, 2)


def test_native_corners_rejects_rows_without_corners(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    if kind == "numpy":
        del detections.data[CORNERS]
    else:
        del detections.bboxes_metadata[0][CORNERS]

    with pytest.raises(ValueError, match="corners are required"):
        native_corners(detections)


def test_replace_native_corners_writes_corners_and_bounds(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = deepcopy(detections)
    moved = translate_obb(native_corners(detections), [10.0, 0.0], [-5.0, 0.0])

    result = replace_native_corners(detections, moved)

    assert type(result) is type(detections)
    assert native_corners(result) == pytest.approx(moved)
    assert xyxy(result) == pytest.approx(corners_to_xyxy(moved))
    assert xyxy(result)[0] == pytest.approx(
        np.array(TILTED_BOUNDS) + [10, -5, 10, -5], abs=1e-4
    )
    assert header(result) == header(before)
    assert [row[:3] for row in rows(result)] == [row[:3] for row in rows(before)]
    assert_native_invariants(result)
    # The input is not modified.
    assert native_corners(detections) == pytest.approx(native_corners(before))
    assert xyxy(detections) == pytest.approx(xyxy(before))


def test_replace_native_corners_accepts_lists_and_tensors(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    moved = translate_obb(native_corners(detections), 3.0, 4.0)

    from_list = replace_native_corners(detections, moved.tolist())
    from_tensor = replace_native_corners(detections, torch.as_tensor(moved))

    assert native_corners(from_list) == pytest.approx(moved)
    assert native_corners(from_tensor) == pytest.approx(moved)


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
)
def test_replace_native_corners_accepts_tensors_of_any_real_dtype(
    kind: str, dtype: torch.dtype
) -> None:
    detections = build(kind, FORKLIFT)
    # Coordinates that every one of these dtypes holds exactly.
    upright = [[[20.0, 10.0], [60.0, 10.0], [60.0, 30.0], [20.0, 30.0]]]

    result = replace_native_corners(detections, torch.tensor(upright, dtype=dtype))
    with_gradients = replace_native_corners(
        detections, torch.tensor(upright, dtype=torch.float32, requires_grad=True)
    )

    for value in (result, with_gradients):
        assert native_corners(value).tolist() == upright
        assert xyxy(value).tolist() == [[20.0, 10.0, 60.0, 30.0]]
        assert_native_invariants(value)


def per_row_arrays(detections) -> dict:
    """Read the stored per-row NumPy arrays of row 0, without copying them."""
    if isinstance(detections, sv.Detections):
        return {
            key: value[0]
            for key, value in detections.data.items()
            if isinstance(value, np.ndarray) and value.ndim > 1
        }
    return {
        key: value
        for key, value in detections.bboxes_metadata[0].items()
        if isinstance(value, np.ndarray) and value.ndim > 0
    }


def assert_in_place_edits_do_not_reach(source, result) -> None:
    before = deepcopy(source)
    edited = per_row_arrays(result)
    assert {CORNERS, "image_dimensions"} <= set(edited)

    for value in edited.values():
        value += 1
    header(result)["class_heading"]["crate"] = True
    header(result)["image_dimensions"][0] += 1

    after = per_row_arrays(source)
    assert set(after) == set(per_row_arrays(before))
    for key, value in per_row_arrays(before).items():
        assert np.array_equal(after[key], value), key
    assert header(source) == header(before)
    assert serialise_native_obb(source) == serialise_native_obb(before)


def test_replace_native_corners_result_can_be_edited_in_place(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "tensor":
        detections = with_host_mirror(detections)
    moved = translate_obb(native_corners(detections), 10.0, 0.0)

    result = replace_native_corners(detections, moved)

    assert_in_place_edits_do_not_reach(detections, result)
    # The new corners are not views of the array the caller passed in.
    assert moved == pytest.approx(translate_obb(native_corners(detections), 10.0, 0.0))


def test_sync_xyxy_from_corners_result_can_be_edited_in_place(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    assert_in_place_edits_do_not_reach(detections, sync_xyxy_from_corners(detections))


def test_replace_native_corners_shares_only_tensors_in_tensor_mode() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT))

    result = replace_native_corners(detections, native_corners(detections))

    # Tensors are replaced as a whole and never written in place, so they are
    # shared, as in the rest of the tensor code.
    assert result.confidence is detections.confidence
    assert result.class_id is detections.class_id
    assert result.xyxy is not detections.xyxy
    for key, value in detections.bboxes_metadata[0].items():
        if isinstance(value, np.ndarray) and value.ndim > 0:
            assert not np.shares_memory(result.bboxes_metadata[0][key], value), key


def test_replace_native_corners_keeps_the_dtype_of_xyxy(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    if kind == "numpy":
        detections.xyxy = detections.xyxy.astype(np.float32)
    else:
        detections.xyxy = detections.xyxy.to(torch.float32)

    result = replace_native_corners(detections, native_corners(detections))

    assert result.xyxy.dtype == detections.xyxy.dtype
    assert_native_invariants(result)


@pytest.mark.parametrize("shape", [(1, 4, 2), (2, 3, 2), (2, 8), (0, 4, 2)])
def test_replace_native_corners_rejects_a_wrong_shape(kind: str, shape) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    with pytest.raises(ValueError, match=r"\(2, 4, 2\)"):
        replace_native_corners(detections, np.zeros(shape))


def test_replace_native_corners_drops_the_host_mirror() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT))
    moved = translate_obb(native_corners(detections), 10.0, 0.0)

    result = replace_native_corners(detections, moved)

    assert not any(key in result.bboxes_metadata[0] for key in HOST_MIRROR_KEYS)
    assert all(key in detections.bboxes_metadata[0] for key in HOST_MIRROR_KEYS)
    assert_native_invariants(result)


def test_sync_xyxy_from_corners_restores_the_bounds(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    expected = corners_to_xyxy(native_corners(detections))
    # A block rewrote `xyxy` and left the corners alone.
    if kind == "numpy":
        detections.xyxy = detections.xyxy + 25.0
    else:
        detections = with_host_mirror(detections)
        detections.xyxy = detections.xyxy + 25.0
    with pytest.raises(AssertionError, match="upright bounds"):
        assert_native_invariants(detections)

    result = sync_xyxy_from_corners(detections)

    assert xyxy(result) == pytest.approx(expected)
    assert xyxy(detections) == pytest.approx(expected + 25.0)
    assert_native_invariants(result)


def test_sync_xyxy_from_corners_of_an_empty_carrier(kind: str) -> None:
    result = sync_xyxy_from_corners(build(kind))

    assert len(result) == 0
    assert_native_invariants(result)


# ---------------------------------------------------------------- empty


def test_empty_native_like_keeps_the_header_and_the_columns(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = deepcopy(header(detections))

    empty = empty_native_like(detections)

    assert type(empty) is type(detections)
    assert len(empty) == 0 and len(detections) == 2
    assert is_native_obb(empty)
    assert header(empty) == before
    assert_native_invariants(empty)
    serialized = serialise_native_obb(empty)
    assert serialized["predictions"] == []
    assert serialized["image"] == {"height": HEIGHT, "width": WIDTH}
    assert serialized["class_heading"] == {"forklift": True, "pallet": False}
    if kind == "numpy":
        assert empty.data[CORNERS].shape == (0, 4, 2)
        assert set(empty.data) == set(detections.data)
    else:
        assert empty.bboxes_metadata == []


def test_empty_native_like_does_not_share_the_header(kind: str) -> None:
    detections = build(kind, FORKLIFT)

    empty = empty_native_like(detections)
    header(empty)["class_heading"]["crate"] = False

    assert header(detections)["class_heading"] == {"forklift": True, "pallet": False}


def test_empty_native_like_of_an_empty_carrier(kind: str) -> None:
    empty = empty_native_like(build(kind))

    assert len(empty) == 0 and is_native_obb(empty)
    assert_native_invariants(empty)


def test_supervision_empty_is_not_an_oriented_carrier() -> None:
    # The reason `empty_native_like` exists.
    assert not is_native_obb(sv.Detections.empty())
    with pytest.raises(AssertionError, match="not a native oriented"):
        assert_native_invariants(sv.Detections.empty())


# ---------------------------------------------------------------- relabel


def test_relabel_native_keeps_each_row_heading(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = rows(detections)

    result = relabel_native(detections, ["truck", "pallet"])

    assert type(result) is type(detections)
    assert [(row[0], row[1], row[2]) for row in rows(result)] == [
        ("truck", 0, True),
        ("pallet", 1, False),
    ]
    assert [row[3] for row in rows(result)] == [row[3] for row in before]
    # "forklift" lost its only row, so it leaves the table.
    assert header(result)["class_heading"] == {"truck": True, "pallet": False}
    assert_native_invariants(result)
    # The input is not modified.
    assert rows(detections) == before
    assert header(detections)["class_heading"] == {"forklift": True, "pallet": False}


def test_relabel_native_keeps_classes_that_have_no_rows(kind: str) -> None:
    detections = build(
        kind,
        FORKLIFT,
        class_heading={"forklift": True, "pallet": False, "crate": False},
    )

    result = relabel_native(detections, ["truck"])

    assert header(result)["class_heading"] == {
        "truck": True,
        "pallet": False,
        "crate": False,
    }


def test_relabel_native_with_unchanged_names_changes_nothing(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    result = relabel_native(detections, ["forklift", "pallet"])

    assert rows(result) == rows(detections)
    assert header(result)["class_heading"] == header(detections)["class_heading"]


def test_relabel_native_allows_a_swap_of_two_names(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    result = relabel_native(detections, ["pallet", "forklift"])

    assert [(row[0], row[2]) for row in rows(result)] == [
        ("pallet", True),
        ("forklift", False),
    ]
    assert header(result)["class_heading"] == {"pallet": True, "forklift": False}
    assert_native_invariants(result)


def test_relabel_native_raises_when_a_class_gets_two_heading_values(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = rows(detections)

    # The forklift has a front; "pallet" keeps its row and has none.
    with pytest.raises(RuntimeInputError, match="'pallet'"):
        relabel_native(detections, ["pallet", "pallet"])

    assert rows(detections) == before


def test_relabel_native_raises_on_a_conflict_with_a_class_without_rows(
    kind: str,
) -> None:
    detections = build(kind, FORKLIFT)

    # No row is a pallet, but the table says a pallet has no front.
    with pytest.raises(RuntimeInputError, match="with and without a heading"):
        relabel_native(detections, ["pallet"])


def test_relabel_native_raises_when_two_rows_disagree_on_a_new_class(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    with pytest.raises(RuntimeInputError, match="'crate'"):
        relabel_native(detections, ["crate", "crate"])


def test_relabel_native_with_new_class_ids(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "tensor":
        detections = with_host_mirror(detections)

    result = relabel_native(detections, ["truck", "box"], new_class_ids=[5, 9])

    assert [(row[0], row[1], row[2]) for row in rows(result)] == [
        ("truck", 5, True),
        ("box", 9, False),
    ]
    assert class_ids(result) == [5, 9] and class_ids(detections) == [0, 1]
    assert result.class_id.dtype == detections.class_id.dtype
    assert_native_invariants(result)
    if kind == "tensor":
        assert result.image_metadata["class_names"] == {5: "truck", 9: "box"}
        assert not any(key in result.bboxes_metadata[0] for key in HOST_MIRROR_KEYS)
        assert all(key in detections.bboxes_metadata[0] for key in HOST_MIRROR_KEYS)


def colliding(kind: str):
    """Two rows that share class id 0 under two names, as two models can give."""
    stone = (90.0, 60.0, 60.0, 30.0, -20.0, 0, False, "stone")
    return build(
        kind, FORKLIFT, stone, class_heading={"forklift": True, "stone": False}
    )


def test_relabel_native_rejects_a_split_of_one_class_id(kind: str) -> None:
    # Two forklifts, both with class id 0.
    second = (90.0, 60.0, 60.0, 30.0, -20.0, 0, True, "forklift")
    detections = build(kind, FORKLIFT, second)
    before = rows(detections)

    with pytest.raises(
        ValueError, match="Class id 0 would stand for 2 class names"
    ) as error:
        relabel_native(detections, ["truck", "van"])

    assert "truck, van" in str(error.value)
    assert "Pass `new_class_ids` with a distinct class id" in str(error.value)
    assert not isinstance(error.value, RuntimeInputError)
    assert rows(detections) == before


def test_relabel_native_splits_a_class_when_ids_are_distinct(kind: str) -> None:
    second = (90.0, 60.0, 60.0, 30.0, -20.0, 0, True, "forklift")
    detections = build(kind, FORKLIFT, second)

    result = relabel_native(detections, ["truck", "van"], new_class_ids=[3, 4])

    assert [(row[0], row[1], row[2]) for row in rows(result)] == [
        ("truck", 3, True),
        ("van", 4, True),
    ]
    assert_native_invariants(result)
    if kind == "tensor":
        # Consumers that resolve names through the header read the same names.
        names = result.image_metadata["class_names"]
        assert [names[class_id] for class_id in class_ids(result)] == ["truck", "van"]
        assert [str(row["class_name"]) for row in result.bboxes_metadata] == [
            "truck",
            "van",
        ]


@pytest.mark.parametrize("new_class_ids", [[5, 5], [0, 0], [1, 1]])
def test_relabel_native_rejects_new_class_ids_with_two_names_on_one_id(
    kind: str, new_class_ids
) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    with pytest.raises(ValueError, match="would stand for 2 class names"):
        relabel_native(detections, ["truck", "box"], new_class_ids=new_class_ids)


def test_relabel_native_accepts_one_name_on_two_class_ids(kind: str) -> None:
    # The rule is about one id with several names, not about one name on two ids.
    second = (90.0, 60.0, 60.0, 30.0, -20.0, 1, True, "pallet")
    detections = build(
        kind, FORKLIFT, second, class_heading={"forklift": True, "pallet": True}
    )

    result = relabel_native(detections, ["truck", "truck"])

    assert [(row[0], row[1]) for row in rows(result)] == [("truck", 0), ("truck", 1)]
    assert_native_invariants(result)


def test_relabel_native_keeps_names_that_already_shared_a_class_id(kind: str) -> None:
    detections = colliding(kind)

    unchanged = relabel_native(detections, ["forklift", "stone"])
    renamed = relabel_native(detections, ["truck", "rock"])

    assert rows(unchanged) == rows(detections)
    assert [(row[0], row[1], row[2]) for row in rows(renamed)] == [
        ("truck", 0, True),
        ("rock", 0, False),
    ]
    assert header(renamed)["class_heading"] == {"truck": True, "rock": False}
    assert_native_invariants(renamed)
    if kind == "tensor":
        # One id cannot hold two names in the header: the last row wins, as it
        # did before the call. The rows keep their own names.
        assert detections.image_metadata["class_names"] == {0: "stone"}
        assert renamed.image_metadata["class_names"] == {0: "rock"}


def test_relabel_native_rejects_new_ids_for_names_that_shared_a_class_id(
    kind: str,
) -> None:
    detections = colliding(kind)

    # Passing ids is a statement about them, so they must be unambiguous.
    with pytest.raises(ValueError, match="Class id 0 would stand for 2 class names"):
        relabel_native(detections, ["truck", "rock"], new_class_ids=[0, 0])

    result = relabel_native(detections, ["truck", "rock"], new_class_ids=[0, 1])
    assert [(row[0], row[1]) for row in rows(result)] == [("truck", 0), ("rock", 1)]


def test_relabel_native_rejects_a_third_name_on_a_shared_class_id(kind: str) -> None:
    third = (40.0, 200.0, 30.0, 20.0, 5.0, 0, True, "forklift")
    stone = (90.0, 60.0, 60.0, 30.0, -20.0, 0, False, "stone")
    detections = build(
        kind, FORKLIFT, stone, third, class_heading={"forklift": True, "stone": False}
    )

    with pytest.raises(ValueError, match="Class id 0 would stand for 3 class names"):
        relabel_native(detections, ["truck", "stone", "van"])


def test_relabel_native_result_can_be_edited_in_place(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "tensor":
        detections = with_host_mirror(detections)

    kept_ids = relabel_native(detections, ["truck", "pallet"])
    new_ids = relabel_native(detections, ["truck", "box"], new_class_ids=[5, 9])

    assert_in_place_edits_do_not_reach(detections, kept_ids)
    assert_in_place_edits_do_not_reach(detections, new_ids)


def test_relabel_native_shares_only_tensors_in_tensor_mode() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT))

    result = relabel_native(detections, ["truck"])
    result.bboxes_metadata[0][HOST_XYXY_KEY][0] += 5.0

    assert result.xyxy is detections.xyxy
    assert result.confidence is detections.confidence
    assert result.class_id is detections.class_id
    for key, value in detections.bboxes_metadata[0].items():
        if isinstance(value, np.ndarray) and value.ndim > 0:
            assert not np.shares_memory(result.bboxes_metadata[0][key], value), key
    # The host mirror is a list; it is copied too.
    assert_native_invariants(detections)


def test_relabel_native_keeps_the_host_mirror_when_class_ids_stay() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT))

    result = relabel_native(detections, ["truck"])

    assert all(key in result.bboxes_metadata[0] for key in HOST_MIRROR_KEYS)
    assert result.image_metadata["class_names"] == {0: "truck"}
    assert_native_invariants(result)


def test_relabel_native_gives_the_same_result_on_both_carriers() -> None:
    numpy_result = relabel_native(
        build("numpy", FORKLIFT, PALLET), ["truck", "box"], new_class_ids=[5, 9]
    )
    tensor_result = relabel_native(
        build("tensor", FORKLIFT, PALLET), ["truck", "box"], new_class_ids=[5, 9]
    )

    assert serialise_native_obb(tensor_result) == serialise_native_obb(numpy_result)
    # The tensor result equals the converted NumPy result, header included.
    converted = native_obb_to_tensor(numpy_result)
    assert tensor_result.image_metadata["class_names"] == (
        converted.image_metadata["class_names"]
    )
    assert tensor_result.image_metadata["class_heading"] == (
        converted.image_metadata["class_heading"]
    )


def test_relabel_native_of_an_empty_carrier(kind: str) -> None:
    result = relabel_native(build(kind), [])

    assert len(result) == 0
    assert header(result)["class_heading"] == {"forklift": True, "pallet": False}
    assert_native_invariants(result)


@pytest.mark.parametrize(
    "names,ids,message",
    [
        (["truck"], None, "Expected 2 class names"),
        (["truck", "box", "crate"], None, "Expected 2 class names"),
        (["truck", "box"], [1], "Expected 2 class ids"),
    ],
)
def test_relabel_native_rejects_a_wrong_number_of_values(
    kind: str, names, ids, message
) -> None:
    with pytest.raises(ValueError, match=message):
        relabel_native(build(kind, FORKLIFT, PALLET), names, new_class_ids=ids)


def test_relabel_native_requires_the_class_heading_table(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    del header(detections)["class_heading"]

    with pytest.raises(ValueError, match="class_heading metadata is required"):
        relabel_native(detections, ["truck"])


# ---------------------------------------------------------------- invariants


def test_assert_native_invariants_accepts_what_a_model_block_emits(kind: str) -> None:
    assert_native_invariants(build(kind, FORKLIFT, PALLET))
    assert_native_invariants(build(kind))


def test_assert_native_invariants_rejects_an_ordinary_detection(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    del header(detections)["native_obb"]
    if kind == "numpy":
        del detections.data["native_obb"]
    else:
        del detections.bboxes_metadata[0]["native_obb"]

    with pytest.raises(AssertionError, match="not a native oriented"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_stale_bounds(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    detections.xyxy = detections.xyxy + 1.0

    with pytest.raises(AssertionError, match="`xyxy` differs from the upright bounds"):
        assert_native_invariants(detections)
    # A larger tolerance accepts the same carrier.
    assert_native_invariants(detections, atol=1.5)


def test_assert_native_invariants_rejects_a_heading_that_disagrees(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    header(detections)["class_heading"]["pallet"] = True

    with pytest.raises(AssertionError, match="row 1: `heading` is False"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_a_class_missing_from_the_table(
    kind: str,
) -> None:
    detections = build(kind, FORKLIFT)
    del header(detections)["class_heading"]["forklift"]

    with pytest.raises(AssertionError, match="'forklift' is not in `class_heading`"):
        assert_native_invariants(detections)


def test_assert_native_invariants_lists_every_broken_rule(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    del header(detections)["class_heading"]
    del header(detections)["image_dimensions"]
    detections.xyxy = detections.xyxy + 1.0

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "`class_heading` is not a dict" in message
    assert "`image_dimensions` is missing" in message
    assert "`xyxy` differs" in message


def test_assert_native_invariants_rejects_missing_or_broken_corners(kind: str) -> None:
    missing, broken = build(kind, FORKLIFT), build(kind, FORKLIFT)
    if kind == "numpy":
        del missing.data[CORNERS]
        broken.data[CORNERS][0, 0, 0] = np.nan
    else:
        del missing.bboxes_metadata[0][CORNERS]
        broken.bboxes_metadata[0][CORNERS][0, 0] = np.nan

    with pytest.raises(AssertionError, match="corners cannot be read"):
        assert_native_invariants(missing)
    with pytest.raises(AssertionError, match="corners are not finite"):
        assert_native_invariants(broken)


def test_assert_native_invariants_rejects_flattened_corners(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "numpy":
        detections.data[CORNERS] = detections.data[CORNERS].reshape(-1, 8)
        message = r"corners column has shape \(2, 8\); expected \(2, 4, 2\)"
    else:
        for entry in detections.bboxes_metadata:
            entry[CORNERS] = entry[CORNERS].reshape(8)
        message = r"row 0: corners have shape \(8,\); expected \(4, 2\)"
    # The readers reshape silently; the serializer does not.
    assert native_corners(detections).shape == (2, 4, 2)
    with pytest.raises(ValueError, match="Malformed native OBB ordered corners"):
        serialise_native_obb(detections)

    with pytest.raises(AssertionError, match=message):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_a_tensor_row_without_class_name() -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    del detections.bboxes_metadata[1]["class_name"]
    # The header still resolves the name, but the serializer reads the row.
    assert detections.image_metadata["class_names"][1] == "pallet"
    with pytest.raises(KeyError, match="class_name"):
        serialise_native_obb(detections)

    with pytest.raises(AssertionError, match="row 1: no `class_name`"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_rows_without_detection_id(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "numpy":
        del detections.data["detection_id"]
        message = "rows have no `detection_id`"
    else:
        del detections.bboxes_metadata[0]["detection_id"]
        message = "row 0: no `detection_id`"
    with pytest.raises(KeyError, match="detection_id"):
        serialise_native_obb(detections)

    with pytest.raises(AssertionError, match=message):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_numpy_rows_without_class_name() -> None:
    detections = build("numpy", FORKLIFT)
    del detections.data["class_name"]

    with pytest.raises(AssertionError, match="rows have no `class_name`"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_mismatched_row_counts(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "numpy":
        detections.data["heading"] = detections.data["heading"][:1]
        detections.data[CORNERS] = detections.data[CORNERS][:1]
        message = "column `heading` has 1 rows for 2 detections"
    else:
        detections.bboxes_metadata = detections.bboxes_metadata[:1]
        message = "1 per-row entries for 2 detections"

    with pytest.raises(AssertionError, match=message) as error:
        assert_native_invariants(detections)

    if kind == "numpy":
        assert f"column `{CORNERS}` has 1 rows for 2 detections" in str(error.value)


def test_assert_native_invariants_accepts_an_empty_carrier_without_columns(
    kind: str,
) -> None:
    empty = build(kind)
    if kind == "numpy":
        empty.data = {}
    else:
        empty.bboxes_metadata = None

    assert_native_invariants(empty)


def test_assert_native_invariants_rejects_a_stale_host_mirror() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT))
    assert_native_invariants(detections)
    detections.bboxes_metadata[0][HOST_XYXY_KEY][0] += 5.0

    with pytest.raises(AssertionError, match="row 0: stale host mirror"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_a_dropped_header() -> None:
    # Rows still carry the flag, so the value still counts as oriented.
    detections = build("numpy", FORKLIFT)
    detections.metadata = {}

    with pytest.raises(AssertionError, match="header `native_obb` is not True"):
        assert_native_invariants(detections)


# ---------------------------------------------------------------- parity


def test_helpers_give_the_same_serialized_result_on_both_carriers() -> None:
    def pipeline(kind: str) -> list:
        detections = build(kind, FORKLIFT, PALLET)
        moved = replace_native_corners(
            detections, translate_obb(native_corners(detections), 7.0, -3.0)
        )
        return [
            serialise_native_obb(moved),
            serialise_native_obb(sync_xyxy_from_corners(moved)),
            serialise_native_obb(empty_native_like(moved)),
            serialise_native_obb(relabel_native(moved, ["truck", "pallet"])),
        ]

    assert pipeline("tensor") == pipeline("numpy")
