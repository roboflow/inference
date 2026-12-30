"""Carrier helpers for oriented detections, on both carriers.

Every test runs for the NumPy carrier (``sv.Detections``) and for the tensor
carrier (``inference_models`` ``Detections``), whichever representation the
process is configured for. The helpers pick their branch from the carrier type.
"""

import json
import math
from copy import deepcopy
from datetime import datetime

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common import oriented, tensor_native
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
    grow_obb,
    quad_area,
    translate_obb,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    HOST_CLASS_ID_KEY,
    HOST_CONFIDENCE_KEY,
    HOST_MIRROR_KEYS,
    HOST_XYXY_KEY,
    read_host_mirror,
    take_detections_by_indices,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.core_steps.transformations.detections_combine import (
    v1_tensor as detections_combine_tensor,
)
from roboflow_workflows.core_steps.transformations.track_class_lock import (
    v1_tensor as track_class_lock_tensor,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import CLASS_NAME_KEY
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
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


def same_value(first, second) -> bool:
    """Compare two carrier values of any depth, dtypes and types included."""
    if isinstance(first, dict):
        return (
            isinstance(second, dict)
            and first.keys() == second.keys()
            and all(same_value(first[key], second[key]) for key in first)
        )
    if isinstance(first, (list, tuple)):
        return (
            type(first) is type(second)
            and len(first) == len(second)
            and all(same_value(a, b) for a, b in zip(first, second))
        )
    if isinstance(first, torch.Tensor):
        return (
            isinstance(second, torch.Tensor)
            and first.dtype == second.dtype
            and first.device == second.device
            and torch.equal(first, second)
        )
    if isinstance(first, np.ndarray):
        return (
            isinstance(second, np.ndarray)
            and first.dtype == second.dtype
            and np.array_equal(first, second)
        )
    return type(first) is type(second) and first == second


def assert_same_carrier(first, second) -> None:
    """Both carriers hold the same values in every field, host mirror included."""
    assert type(first) is type(second)
    for field in ("xyxy", "confidence", "class_id"):
        assert same_value(getattr(first, field), getattr(second, field)), field
    if isinstance(first, sv.Detections):
        assert same_value(dict(first.data), dict(second.data))
        assert same_value(first.metadata, second.metadata)
    else:
        assert same_value(first.bboxes_metadata, second.bboxes_metadata)
        assert same_value(first.image_metadata, second.image_metadata)


def with_class_id_dtype(detections, dtype: str):
    """Store the class ids of a carrier in another dtype, as a model could.

    A tensor case is skipped when the installed torch has no such dtype
    (``torch.uint64`` is missing from older releases that the package allows).
    """
    if isinstance(detections, sv.Detections):
        detections.class_id = detections.class_id.astype(getattr(np, dtype))
    else:
        if not hasattr(torch, dtype):
            pytest.skip(f"torch {torch.__version__} has no `{dtype}` dtype")
        detections.class_id = detections.class_id.to(getattr(torch, dtype))
    return detections


def class_id_dtype(detections) -> str:
    return str(detections.class_id.dtype).replace("torch.", "")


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
    assert native_obb_in_frame is oriented._native_obb_in_frame
    assert combined_native_header is oriented._combined_native_header


def test_native_obb_to_sv_gives_the_values_of_the_private_function(kind: str) -> None:
    for detections in (build(kind, FORKLIFT, PALLET), build(kind)):
        public = native_obb_to_sv(detections)
        private = oriented._native_obb_to_sv(detections)

        assert type(public) is sv.Detections
        assert public == private
        assert public.xyxy.dtype == private.xyxy.dtype
        assert public.class_id.dtype == private.class_id.dtype
        assert public.confidence.dtype == private.confidence.dtype
        assert serialise_native_obb(public) == serialise_native_obb(detections)


def test_native_obb_to_sv_result_shares_no_memory_with_the_source(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "tensor":
        detections = with_host_mirror(detections)
    before = deepcopy(detections)

    result = native_obb_to_sv(detections)
    result.xyxy[:, [0, 2]] += 50.0
    result.confidence[:] = 0.1
    result.class_id[:] = 7
    result.data[CORNERS] += 50.0
    result.data["image_dimensions"] += 1
    result.metadata["class_heading"]["crate"] = True
    result.metadata["image_dimensions"][0] += 1

    assert xyxy(detections).tolist() == xyxy(before).tolist()
    assert class_ids(detections) == class_ids(before) == [0, 1]
    assert np.asarray(detections.confidence).tolist() == (
        np.asarray(before.confidence).tolist()
    )
    assert np.array_equal(native_corners(detections), native_corners(before))
    assert header(detections) == header(before)
    assert serialise_native_obb(detections) == serialise_native_obb(before)
    assert_native_invariants(detections)


def test_private_conversion_shares_host_tensors_and_the_public_one_does_not() -> None:
    # The reason `native_obb_to_sv` is a function of its own: on the host,
    # `.numpy()` gives views of the source tensors.
    detections = build("tensor", FORKLIFT, PALLET)
    sources = {
        "xyxy": detections.xyxy.numpy(),
        "confidence": detections.confidence.numpy(),
        "class_id": detections.class_id.numpy(),
    }

    private = oriented._native_obb_to_sv(detections)
    public = native_obb_to_sv(detections)

    for name, source in sources.items():
        assert np.shares_memory(getattr(private, name), source), name
        assert not np.shares_memory(getattr(public, name), source), name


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


def with_stored_corners(detections, rows: list):
    """Store one value per row in the corner column, without any check."""
    assert len(rows) == len(detections)
    rows = [np.asarray(row, dtype=np.float64) for row in rows]
    if not isinstance(detections, sv.Detections):
        for entry, row in zip(detections.bboxes_metadata, rows):
            entry[CORNERS] = row
        return detections
    if len({row.shape for row in rows}) == 1:
        detections.data[CORNERS] = np.array(rows)
    else:
        column = np.empty(len(rows), dtype=object)
        column[:] = rows
        detections.data[CORNERS] = column
    return detections


RECTANGLE = [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]
# Corner columns that do not hold four points per detection: the number of
# rows of the carrier, then the stored value of each row.
MALFORMED_CORNERS = {
    "a row without points": [np.empty((0, 2))],
    "a row of 8 points": [np.zeros((8, 2))],
    "a row of 3 points": [np.zeros((3, 2))],
    "2 rows of 2 points": [np.zeros((2, 2)), np.ones((2, 2))],
    "rows of unequal size": [RECTANGLE, np.zeros((3, 2))],
    "one row of 8 points and one without": [np.zeros((8, 2)), np.empty((0, 2))],
}


@pytest.mark.parametrize("name", list(MALFORMED_CORNERS))
def test_native_corners_rejects_rows_that_do_not_hold_four_points(
    kind: str, name: str
) -> None:
    """A reshape to ``(-1, 4, 2)`` gave these carriers 0, 2 or 1 boxes.

    The corners of a detection would then be read as those of another one.
    """
    stored = MALFORMED_CORNERS[name]
    detections = with_stored_corners(
        build(kind, *(FORKLIFT, PALLET)[: len(stored)]), stored
    )

    with pytest.raises(ValueError):
        native_corners(detections)
    with pytest.raises(ValueError):
        sync_xyxy_from_corners(detections)
    # The stored corners are no valid new corners either.
    column = (
        detections.data[CORNERS]
        if kind == "numpy"
        else [entry[CORNERS] for entry in detections.bboxes_metadata]
    )
    with pytest.raises(ValueError):
        replace_native_corners(detections, column)
    with pytest.raises(AssertionError):
        assert_native_invariants(detections)


@pytest.mark.parametrize(
    "name", ["a row without points", "a row of 8 points", "2 rows of 2 points"]
)
def test_native_corners_names_the_shape_it_rejects(kind: str, name: str) -> None:
    stored = MALFORMED_CORNERS[name]
    detections = with_stored_corners(
        build(kind, *(FORKLIFT, PALLET)[: len(stored)]), stored
    )

    with pytest.raises(ValueError, match="exactly four points per detection"):
        native_corners(detections)


@pytest.mark.parametrize("flat", [False, True], ids=["(4, 2) rows", "flat rows"])
def test_native_corners_accepts_four_points_per_row_also_as_8_numbers(
    kind: str, flat: bool
) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    expected = native_corners(detections)
    stored = [row.reshape(8) if flat else row for row in expected.copy()]

    corners = native_corners(with_stored_corners(detections, stored))

    assert corners.shape == (2, 4, 2) and corners.dtype == np.float64
    assert np.array_equal(corners, expected)
    # One box: the smallest carrier with rows.
    single = build(kind, FORKLIFT)
    single = with_stored_corners(single, [np.array(RECTANGLE).reshape(8)])
    assert native_corners(single).tolist() == [RECTANGLE]


def test_native_corners_of_an_empty_carrier_with_an_empty_corner_column() -> None:
    # A zero-row NumPy carrier keeps its columns: the corner column is empty.
    empty = build("numpy", FORKLIFT)[:0]
    assert CORNERS in empty.data and len(empty) == 0

    assert native_corners(empty).shape == (0, 4, 2)
    empty.data[CORNERS] = np.empty((0, 8))
    assert native_corners(empty).shape == (0, 4, 2)


def test_replace_native_corners_overwrites_malformed_corners(kind: str) -> None:
    """``replace_native_corners`` does not read the stored corners.

    Given valid new corners it returns a well-formed carrier, also when the
    stored ones were malformed. Pinned as it is; not a rule for callers.
    """
    detections = with_stored_corners(build(kind, FORKLIFT), [np.zeros((8, 2))])
    corners = native_corners(build(kind, FORKLIFT))

    result = replace_native_corners(detections, corners)

    assert np.array_equal(native_corners(result), corners)
    assert_native_invariants(result)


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


def with_object_rows(detections, structured: bool):
    """Add a per-row NumPy array that holds a mutable Python object."""

    def value(index: int) -> np.ndarray:
        nested = {"labels": [f"original-{index}"]}
        if structured:
            array = np.zeros(1, dtype=[("rank", "i4"), ("notes", "O")])
            array[0] = (index, nested)
            return array
        array = np.empty(1, dtype=object)
        array[0] = nested
        return array

    if isinstance(detections, sv.Detections):
        detections.data["notes"] = np.stack(
            [value(index) for index in range(len(detections))]
        )
    else:
        for index, entry in enumerate(detections.bboxes_metadata):
            entry["notes"] = value(index)
    return detections


def nested_labels(detections, structured: bool) -> list:
    """Read the list nested in the per-row object array of every row."""
    if isinstance(detections, sv.Detections):
        stored = [row[0] for row in detections.data["notes"]]
    else:
        stored = [entry["notes"][0] for entry in detections.bboxes_metadata]
    return [(item["notes"] if structured else item)["labels"] for item in stored]


@pytest.mark.parametrize("structured", [False, True], ids=["object", "structured"])
@pytest.mark.parametrize(
    "helper",
    [
        lambda d: relabel_native(d, ["truck", "pallet"]),
        lambda d: relabel_native(d, ["truck", "box"], new_class_ids=[5, 9]),
        lambda d: replace_native_corners(
            d, translate_obb(native_corners(d), 10.0, 0.0)
        ),
        sync_xyxy_from_corners,
        native_obb_to_sv,
    ],
    ids=["relabel", "relabel_with_ids", "replace_corners", "sync_xyxy", "to_sv"],
)
def test_an_edit_of_an_object_nested_in_a_per_row_array_does_not_reach_the_source(
    kind: str, helper, structured: bool
) -> None:
    detections = with_object_rows(build(kind, FORKLIFT, PALLET), structured)
    if kind == "tensor":
        assert detections.bboxes_metadata[0]["notes"].dtype.hasobject
        # A structured dtype with an object field is not the dtype `object`.
        assert (detections.bboxes_metadata[0]["notes"].dtype == object) is (
            not structured
        )

    result = helper(detections)

    # The values are equal and the objects that hold them are not shared.
    assert nested_labels(result, structured) == [["original-0"], ["original-1"]]
    for labels in nested_labels(result, structured):
        labels.append("edited")
    assert nested_labels(result, structured) == [
        ["original-0", "edited"],
        ["original-1", "edited"],
    ]
    assert nested_labels(detections, structured) == [["original-0"], ["original-1"]]


def test_a_numeric_per_row_array_is_copied_and_keeps_its_dtype() -> None:
    detections = build("tensor", FORKLIFT)
    detections.bboxes_metadata[0]["embedding"] = np.arange(3, dtype=np.float32)

    result = relabel_native(detections, ["truck"])

    copied = result.bboxes_metadata[0]["embedding"]
    assert copied.dtype == np.float32
    assert copied.tolist() == [0.0, 1.0, 2.0]
    assert not np.shares_memory(copied, detections.bboxes_metadata[0]["embedding"])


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


def with_xyxy_dtype(detections, dtype: str):
    """Store the bounds of a carrier in another dtype, as a block could."""
    if isinstance(detections, sv.Detections):
        detections.xyxy = detections.xyxy.astype(getattr(np, dtype))
    else:
        detections.xyxy = detections.xyxy.to(getattr(torch, dtype))
    return detections


# An upright 12x10 box far from the origin; its bounds are whole numbers.
FAR_UPRIGHT = (3040.0, 2040.0, 12.0, 10.0, 0.0, 0, True, "forklift")
FAR_BOUNDS = [3034.0, 2035.0, 3046.0, 2045.0]
FAR_TILTED = (3000.0, 2000.0, 120.0, 40.0, 30.0, 0, True, "forklift")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_replace_native_corners_keeps_a_float32_or_float64_xyxy_dtype(
    kind: str, dtype: str
) -> None:
    detections = with_xyxy_dtype(build(kind, FORKLIFT), dtype)

    result = replace_native_corners(detections, native_corners(detections))
    synced = sync_xyxy_from_corners(detections)

    assert result.xyxy.dtype == detections.xyxy.dtype
    assert synced.xyxy.dtype == detections.xyxy.dtype
    assert_native_invariants(result)
    assert_native_invariants(synced)


@pytest.mark.parametrize(
    "dtype,numpy_result,tensor_result",
    [
        ("int64", "float64", "float32"),
        ("int32", "float64", "float32"),
        ("uint8", "float32", "float32"),
        ("float16", "float32", "float32"),
    ],
)
def test_replace_native_corners_promotes_other_xyxy_dtypes_to_floating_point(
    kind: str, dtype: str, numpy_result: str, tensor_result: str
) -> None:
    detections = with_xyxy_dtype(build(kind, FORKLIFT), dtype)

    result = replace_native_corners(detections, native_corners(detections))

    expected = numpy_result if kind == "numpy" else tensor_result
    assert str(result.xyxy.dtype).replace("torch.", "") == expected
    assert_native_invariants(result)
    if kind == "tensor":
        assert result.xyxy.device == detections.xyxy.device


def test_replace_native_corners_promotes_bfloat16_bounds_of_a_tensor_carrier() -> None:
    detections = with_xyxy_dtype(build("tensor", FORKLIFT), "bfloat16")

    result = replace_native_corners(detections, native_corners(detections))

    assert result.xyxy.dtype == torch.float32
    assert_native_invariants(result)


@pytest.mark.parametrize("helper", ["replace", "sync"])
def test_integer_bounds_are_not_truncated_after_a_half_pixel_move(
    kind: str, helper: str
) -> None:
    detections = with_xyxy_dtype(build(kind, FAR_UPRIGHT), "int64")
    assert xyxy(detections).tolist() == [FAR_BOUNDS]
    moved = translate_obb(native_corners(detections), 0.5, 0.5)

    if helper == "replace":
        result = replace_native_corners(detections, moved)
    else:
        # A block moved the corners and left the bounds alone.
        if kind == "numpy":
            detections.data[CORNERS] = moved
        else:
            detections.bboxes_metadata[0][CORNERS] = moved[0]
        result = sync_xyxy_from_corners(detections)

    # Casting back to int64 gave [3034, 2035, 3046, 2045] in tensor mode.
    assert xyxy(result).tolist() == [[3034.5, 2035.5, 3046.5, 2045.5]]
    assert_native_invariants(result)


@pytest.mark.parametrize("dtype", ["int64", "float16", "float32", "float64"])
def test_bounds_follow_a_half_pixel_move_far_from_the_origin(
    kind: str, dtype: str
) -> None:
    # float16 holds only even numbers near 3000, so the old bounds are coarse.
    detections = with_xyxy_dtype(build(kind, FAR_TILTED, FAR_UPRIGHT), dtype)
    moved = translate_obb(native_corners(detections), 0.5, 0.5)

    replaced = replace_native_corners(detections, moved)
    synced = sync_xyxy_from_corners(replaced)

    for result in (replaced, synced):
        assert xyxy(result) == pytest.approx(corners_to_xyxy(moved), abs=1e-3)
        assert_native_invariants(result)


def test_integer_bounds_give_equal_values_on_both_carriers() -> None:
    def moved_bounds(kind: str) -> list:
        detections = with_xyxy_dtype(build(kind, FAR_UPRIGHT), "int64")
        moved = translate_obb(native_corners(detections), 0.5, 0.25)
        return xyxy(replace_native_corners(detections, moved)).tolist()

    assert moved_bounds("numpy") == moved_bounds("tensor")
    assert moved_bounds("tensor") == [[3034.5, 2035.25, 3046.5, 2045.25]]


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


@pytest.mark.parametrize("dtype", ["uint16", "uint32", "uint64"])
def test_empty_native_like_of_a_relabelled_carrier_with_unsigned_class_ids(
    kind: str, dtype: str
) -> None:
    """``empty_native_like`` raised for these tensor carriers.

    torch 2.6.0 cannot select rows of a ``uint16``, ``uint32`` or ``uint64``
    tensor with an index tensor (``"index_cpu" not implemented``), which is
    how the tensor row selection works. A zero-length slice has no such
    limit. ``relabel_native`` keeps these dtypes, so its result could not be
    emptied.
    """
    detections = with_class_id_dtype(build(kind, FORKLIFT, PALLET), dtype)
    relabelled = relabel_native(detections, ["truck", "crate"], new_class_ids=[5, 9])
    assert class_id_dtype(relabelled) == (dtype if kind == "tensor" else "int64")

    for carrier in (relabelled, detections):
        empty = empty_native_like(carrier)

        assert type(empty) is type(carrier)
        assert len(empty) == 0 and len(carrier) == 2
        assert class_id_dtype(empty) == class_id_dtype(carrier)
        assert header(empty) == header(carrier)
        assert header(empty) is not header(carrier)
        assert is_native_obb(empty)
        assert_native_invariants(empty)
        assert serialise_native_obb(empty)["predictions"] == []
    assert header(empty_native_like(relabelled))["class_heading"] == {
        "truck": True,
        "crate": False,
    }


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8", "float32"])
def test_empty_native_like_of_a_tensor_carrier_equals_an_empty_row_selection(
    dtype: str,
) -> None:
    detections = with_class_id_dtype(build("tensor", FORKLIFT, PALLET), dtype)
    detections = with_host_mirror(detections)
    before = deepcopy(detections)
    expected = take_detections_by_indices(detections, [])

    empty = empty_native_like(detections)

    assert type(empty) is type(expected)
    for field in ("xyxy", "class_id", "confidence"):
        ours, theirs = getattr(empty, field), getattr(expected, field)
        assert ours.dtype == theirs.dtype == getattr(detections, field).dtype, field
        assert ours.device == theirs.device, field
        assert ours.shape == theirs.shape, field
    assert empty.xyxy.shape == (0, 4)
    assert empty.bboxes_metadata == expected.bboxes_metadata == []
    assert empty.image_metadata == expected.image_metadata
    assert expected.image_metadata is detections.image_metadata
    assert empty.image_metadata is not detections.image_metadata
    # The input is not modified.
    assert_same_carrier(detections, before)


def test_empty_native_like_of_a_tensor_carrier_without_row_metadata() -> None:
    detections = build("tensor", FORKLIFT)
    detections.bboxes_metadata = None

    empty = empty_native_like(detections)

    assert len(empty) == 0 and empty.bboxes_metadata == []
    assert detections.bboxes_metadata is None


def test_empty_native_like_selects_rows_only_for_a_carrier_with_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A carrier with a ``mask`` field keeps the row selection it always used."""
    selected = []
    real_take = tensor_native.take_detections_by_indices

    def recording_take(detections, indices):
        selected.append(type(detections).__name__)
        return real_take(detections, indices)

    monkeypatch.setattr(tensor_native, "take_detections_by_indices", recording_take)
    plain = build("tensor", FORKLIFT, PALLET)
    with_masks = tensor_native.InstanceDetections(
        xyxy=plain.xyxy,
        class_id=plain.class_id,
        confidence=plain.confidence,
        mask=torch.zeros((2, HEIGHT, WIDTH), dtype=torch.bool),
        image_metadata={"image_dimensions": [HEIGHT, WIDTH]},
        bboxes_metadata=[{}, {}],
    )

    assert len(empty_native_like(plain)) == 0
    assert selected == []
    empty = empty_native_like(with_masks)

    assert selected == ["InstanceDetections"]
    assert type(empty) is tensor_native.InstanceDetections
    assert len(empty) == 0 and empty.mask.shape == (0, HEIGHT, WIDTH)
    assert empty.bboxes_metadata == []
    assert empty.image_metadata == with_masks.image_metadata
    assert empty.image_metadata is not with_masks.image_metadata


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
        # One id cannot hold two names in the header. `native_obb_to_tensor`
        # selected "stone" (its last row wins); the entry follows that class.
        # The rows keep their own names.
        assert detections.image_metadata["class_names"] == {0: "stone"}
        assert unchanged.image_metadata["class_names"] == {0: "stone"}
        assert renamed.image_metadata["class_names"] == {0: "rock"}


STONE = (90.0, 60.0, 60.0, 30.0, -20.0, 0, False, "stone")


def combined_models():
    """The real output of tensor Detections Combine for two classes on one id."""
    forklift = build("tensor", FORKLIFT, class_heading={"forklift": True})
    stone = build("tensor", STONE, class_heading={"stone": False})
    combined = detections_combine_tensor.DetectionsCombineBlockV1().run(
        forklift, stone
    )["predictions"]
    # The first input owns the id; both rows keep their own names.
    assert combined.image_metadata["class_names"] == {0: "forklift"}
    assert [str(row["class_name"]) for row in combined.bboxes_metadata] == [
        "forklift",
        "stone",
    ]
    return combined


def names_through_the_header(detections) -> list:
    """Resolve each row's class name the way Vision Events v1_tensor does."""
    names = detections.image_metadata["class_names"]
    return [names[class_id] for class_id in class_ids(detections)]


def test_relabel_native_with_unchanged_names_keeps_the_class_names_map() -> None:
    combined = combined_models()
    before = deepcopy(combined.image_metadata["class_names"])

    result = relabel_native(combined, ["forklift", "stone"])

    # Rebuilding the map from the rows gave {0: "stone"}: the last row won.
    assert result.image_metadata["class_names"] == before == {0: "forklift"}
    assert names_through_the_header(result) == names_through_the_header(combined)
    assert rows(result) == rows(combined)
    assert combined.image_metadata["class_names"] == before


def test_relabel_native_renames_the_class_the_header_selected() -> None:
    combined = combined_models()

    result = relabel_native(combined, ["truck", "stone"])

    assert result.image_metadata["class_names"] == {0: "truck"}
    assert [row[0] for row in rows(result)] == ["truck", "stone"]
    assert combined.image_metadata["class_names"] == {0: "forklift"}


def test_relabel_native_of_the_other_class_keeps_the_class_names_map() -> None:
    combined = combined_models()

    result = relabel_native(combined, ["forklift", "rock"])

    assert result.image_metadata["class_names"] == {0: "forklift"}
    assert [row[0] for row in rows(result)] == ["forklift", "rock"]
    assert names_through_the_header(result) == names_through_the_header(combined)


def test_relabel_native_follows_the_first_row_the_header_selected() -> None:
    # Two forklifts and a stone on one id; the header selects "forklift".
    second = (40.0, 200.0, 30.0, 20.0, 5.0, 0, True, "forklift")
    forklifts = build("tensor", FORKLIFT, second, class_heading={"forklift": True})
    stone = build("tensor", STONE, class_heading={"stone": False})
    combined = detections_combine_tensor.DetectionsCombineBlockV1().run(
        stone, forklifts
    )["predictions"]
    assert combined.image_metadata["class_names"] == {0: "stone"}

    result = relabel_native(combined, ["rock", "forklift", "forklift"])

    assert result.image_metadata["class_names"] == {0: "rock"}


def test_relabel_native_keeps_class_names_of_ids_without_rows() -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    filtered = take_detections_by_indices(detections, [0])
    assert filtered.image_metadata["class_names"] == {0: "forklift", 1: "pallet"}

    unchanged = relabel_native(filtered, ["forklift"])
    renamed = relabel_native(filtered, ["truck"])
    emptied = relabel_native(take_detections_by_indices(detections, []), [])

    assert unchanged.image_metadata["class_names"] == {0: "forklift", 1: "pallet"}
    assert renamed.image_metadata["class_names"] == {0: "truck", 1: "pallet"}
    assert emptied.image_metadata["class_names"] == {0: "forklift", 1: "pallet"}
    assert filtered.image_metadata["class_names"] == {0: "forklift", 1: "pallet"}


def test_relabel_native_of_rows_that_never_had_the_selected_name() -> None:
    # Only the stone is left; the header still selects "forklift" for id 0.
    filtered = take_detections_by_indices(combined_models(), [1])
    assert filtered.image_metadata["class_names"] == {0: "forklift"}

    unchanged = relabel_native(filtered, ["stone"])
    renamed = relabel_native(filtered, ["rock"])

    # Nothing changed for id 0, so its entry stays as it is.
    assert unchanged.image_metadata["class_names"] == {0: "forklift"}
    # The only row of id 0 has a new name; the entry takes it.
    assert renamed.image_metadata["class_names"] == {0: "rock"}


def test_relabel_native_with_new_class_ids_drops_the_vacated_ids() -> None:
    combined = combined_models()
    filtered = take_detections_by_indices(build("tensor", FORKLIFT, PALLET), [0])

    split = relabel_native(combined, ["truck", "rock"], new_class_ids=[3, 4])
    moved = relabel_native(filtered, ["truck"], new_class_ids=[5])
    kept = relabel_native(combined, ["forklift", "stone"], new_class_ids=[0, 4])

    assert split.image_metadata["class_names"] == {3: "truck", 4: "rock"}
    assert names_through_the_header(split) == ["truck", "rock"]
    # Id 0 lost its only row; id 1 never had one here and keeps its entry.
    assert moved.image_metadata["class_names"] == {5: "truck", 1: "pallet"}
    # Supplied ids take the name of their first row.
    assert kept.image_metadata["class_names"] == {0: "forklift", 4: "stone"}
    assert combined.image_metadata["class_names"] == {0: "forklift"}


def test_relabel_native_builds_class_names_when_the_header_has_none() -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    del detections.image_metadata["class_names"]

    result = relabel_native(detections, ["truck", "pallet"])

    assert result.image_metadata["class_names"] == {0: "truck", 1: "pallet"}
    assert "class_names" not in detections.image_metadata


def test_relabel_native_rejects_a_new_id_for_names_that_shared_a_class_id(
    kind: str,
) -> None:
    detections = colliding(kind)

    # Both rows move to a new id, so that id must be unambiguous.
    with pytest.raises(ValueError, match="Class id 7 would stand for 2 class names"):
        relabel_native(detections, ["truck", "rock"], new_class_ids=[7, 7])

    # Restating the stored ids changes no id: the two names may stay on id 0.
    restated = relabel_native(detections, ["truck", "rock"], new_class_ids=[0, 0])
    assert_same_carrier(restated, relabel_native(detections, ["truck", "rock"]))
    assert [(row[0], row[1]) for row in rows(restated)] == [("truck", 0), ("rock", 0)]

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


def test_relabel_native_with_restated_ids_keeps_the_map_of_a_filtered_carrier() -> None:
    # Only the stone is left; the header still selects "forklift" for id 0.
    filtered = with_host_mirror(take_detections_by_indices(combined_models(), [1]))
    assert filtered.image_metadata["class_names"] == {0: "forklift"}

    omitted = relabel_native(filtered, ["stone"])
    restated = relabel_native(filtered, ["stone"], new_class_ids=[0])

    # Neither the name nor the id of the row changed, so the map stays.
    assert restated.image_metadata["class_names"] == {0: "forklift"}
    assert_same_carrier(restated, omitted)
    # Nothing changed, so the stored tensor and the host mirror are kept.
    assert restated.class_id is filtered.class_id
    assert all(key in restated.bboxes_metadata[0] for key in HOST_MIRROR_KEYS)
    assert_native_invariants(restated)


@pytest.mark.parametrize(
    "restated_ids",
    [[0, 0], [0.0, 0.0], np.array([0, 0]), torch.tensor([0, 0]), (0, 0)],
    ids=["ints", "floats", "array", "tensor", "tuple"],
)
def test_relabel_native_with_restated_ids_equals_the_call_without_ids(
    restated_ids,
) -> None:
    combined = combined_models()
    before = deepcopy(combined.image_metadata)

    for names in (["forklift", "stone"], ["truck", "stone"], ["forklift", "rock"]):
        omitted = relabel_native(combined, names)
        restated = relabel_native(combined, names, new_class_ids=restated_ids)

        assert_same_carrier(restated, omitted)
        assert restated.class_id is combined.class_id

    unchanged = relabel_native(
        combined, ["forklift", "stone"], new_class_ids=restated_ids
    )
    assert unchanged.image_metadata["class_names"] == {0: "forklift"}
    assert same_value(combined.image_metadata, before)


def test_relabel_native_with_restated_ids_raises_what_the_call_without_ids_raises(
    kind: str,
) -> None:
    second = (90.0, 60.0, 60.0, 30.0, -20.0, 0, True, "forklift")
    detections = build(kind, FORKLIFT, second)
    messages = []

    for ids in (None, [0, 0]):
        # One class id is split into two names.
        with pytest.raises(ValueError, match="would stand for 2 class names") as error:
            relabel_native(detections, ["truck", "van"], new_class_ids=ids)
        messages.append(str(error.value))
        # One class gets both heading values.
        mixed = build(kind, FORKLIFT, PALLET)
        with pytest.raises(RuntimeInputError, match="'pallet'"):
            relabel_native(mixed, ["pallet", "pallet"], new_class_ids=ids and [0, 1])

    assert messages[0] == messages[1]


def three_rows_on_two_ids():
    """Tensor rows forklift (id 0) and pallet (id 1); the header selects "stone".

    The real output of Detections Combine for a stone carrier and a carrier of
    a forklift and a pallet, with the stone row filtered out afterwards.
    """
    stone = build("tensor", STONE, class_heading={"stone": False})
    others = build(
        "tensor", FORKLIFT, PALLET, class_heading={"forklift": True, "pallet": False}
    )
    combined = detections_combine_tensor.DetectionsCombineBlockV1().run(stone, others)[
        "predictions"
    ]
    assert combined.image_metadata["class_names"] == {0: "stone", 1: "pallet"}
    assert class_ids(combined) == [0, 0, 1]
    return combined


def test_relabel_native_keeps_the_entry_of_an_id_whose_rows_stay() -> None:
    combined = three_rows_on_two_ids()
    filtered = take_detections_by_indices(combined, [1, 2])
    assert filtered.image_metadata["class_names"] == {0: "stone", 1: "pallet"}

    # Only the pallet moves, from id 1 to id 2. Id 0 keeps its row.
    moved = relabel_native(filtered, ["forklift", "box"], new_class_ids=[0, 2])
    # The same on the whole carrier: id 0 keeps its two rows and its two names.
    renamed = relabel_native(
        combined, ["rock", "forklift", "box"], new_class_ids=[0, 0, 2]
    )

    # Rule b: no row of id 0 changed its name, so the entry stays as it is.
    assert moved.image_metadata["class_names"] == {0: "stone", 2: "box"}
    # Rule a: the class the header selected for id 0 was renamed.
    assert renamed.image_metadata["class_names"] == {0: "rock", 2: "box"}
    assert class_ids(moved) == [0, 2] and class_ids(renamed) == [0, 0, 2]
    assert [row[0] for row in rows(renamed)] == ["rock", "forklift", "box"]
    assert_native_invariants(moved)
    assert_native_invariants(renamed)
    assert filtered.image_metadata["class_names"] == {0: "stone", 1: "pallet"}


def test_relabel_native_rejects_two_names_on_an_id_that_gains_a_row() -> None:
    combined = three_rows_on_two_ids()

    # A real split: two names put on one new id.
    with pytest.raises(ValueError, match="Class id 7 would stand for 2 class names"):
        relabel_native(combined, ["stone", "truck", "box"], new_class_ids=[7, 7, 1])
    # Id 1 held the pallet only; the forklift joins it under another name.
    with pytest.raises(ValueError, match="Class id 1 would stand for 2 class names"):
        relabel_native(
            combined, ["stone", "forklift", "pallet"], new_class_ids=[0, 1, 1]
        )
    # Id 0 loses a row, so it is not kept and may hold one name only.
    wider = detections_combine_tensor.DetectionsCombineBlockV1().run(
        combined, build("tensor", FORKLIFT, class_heading={"forklift": True})
    )["predictions"]
    assert class_ids(wider) == [0, 0, 1, 0]
    with pytest.raises(ValueError, match="Class id 0 would stand for 2 class names"):
        relabel_native(
            wider,
            ["stone", "forklift", "pallet", "forklift"],
            new_class_ids=[0, 0, 1, 5],
        )


def test_relabel_native_with_restated_ids_gives_the_same_numpy_carrier() -> None:
    # `uint8` ids: a rebuilt `class_id` array would be `int64`.
    detections = with_class_id_dtype(colliding("numpy"), "uint8")

    for names in (["forklift", "stone"], ["truck", "rock"]):
        omitted = relabel_native(detections, names)
        restated = relabel_native(detections, names, new_class_ids=[0, 0])

        assert_same_carrier(restated, omitted)
        assert class_id_dtype(restated) == "uint8"
    assert_same_carrier(
        relabel_native(detections, ["forklift", "stone"], new_class_ids=[0, 0]),
        detections,
    )


def test_relabel_native_stores_a_negative_class_id_of_an_unsigned_carrier(
    kind: str,
) -> None:
    detections = with_class_id_dtype(build(kind, FORKLIFT, PALLET), "uint8")

    result = relabel_native(detections, ["stone", "pallet"], new_class_ids=[-1, 1])

    # `uint8` cannot hold -1: it would store 255.
    assert class_ids(result) == [-1, 1]
    assert class_id_dtype(result) == "int64"
    assert [(row[0], row[1]) for row in rows(result)] == [("stone", -1), ("pallet", 1)]
    assert_native_invariants(result)
    if kind == "tensor":
        # The key of the header map equals the stored id.
        assert result.image_metadata["class_names"] == {-1: "stone", 1: "pallet"}
        assert names_through_the_header(result) == ["stone", "pallet"]
        assert result.class_id.device == detections.class_id.device
    # The input is not modified.
    assert class_ids(detections) == [0, 1]
    assert class_id_dtype(detections) == "uint8"


def test_relabel_native_stores_a_class_id_beyond_the_range_of_the_carrier(
    kind: str,
) -> None:
    detections = with_class_id_dtype(build(kind, FORKLIFT, PALLET), "int8")

    result = relabel_native(detections, ["stone", "pallet"], new_class_ids=[300, 1])

    assert class_ids(result) == [300, 1]
    assert class_id_dtype(result) == "int64"
    assert [row[1] for row in rows(result)] == [300, 1]
    assert_native_invariants(result)
    if kind == "tensor":
        assert result.image_metadata["class_names"] == {300: "stone", 1: "pallet"}
        assert names_through_the_header(result) == ["stone", "pallet"]


@pytest.mark.parametrize(
    "dtype,new_id",
    [
        # uint64 wraps -1 to 2**64 - 1, and wraps it back to -1 in int64.
        ("uint64", -1),
        # float16 stores -2**63 as -inf; that converts back to -2**63 on arm64.
        ("float16", -(2**63)),
        # 2**63 - 1 is no float: float16 gives inf, the others give 2**63.
        ("float16", 2**63 - 1),
        ("float32", 2**63 - 1),
        ("float64", 2**63 - 1),
    ],
)
def test_relabel_native_stores_an_id_the_carrier_dtype_would_corrupt_as_int64(
    kind: str, dtype: str, new_id: int
) -> None:
    detections = with_class_id_dtype(build(kind, FORKLIFT, PALLET), dtype)

    result = relabel_native(detections, ["stone", "pallet"], new_class_ids=[new_id, 1])

    assert class_id_dtype(result) == "int64"
    stored = result.class_id.tolist()
    assert stored == [new_id, 1]
    assert all(type(value) is int for value in stored)
    assert [row[1] for row in rows(result)] == [new_id, 1]
    assert_native_invariants(result)
    if kind == "tensor":
        # The keys of the header map are the stored ids (in map order).
        assert sorted(result.image_metadata["class_names"]) == sorted(stored)
        assert result.image_metadata["class_names"] == {new_id: "stone", 1: "pallet"}
        assert names_through_the_header(result) == ["stone", "pallet"]
        assert result.class_id.device == detections.class_id.device
    # The input is not modified.
    assert class_id_dtype(detections) == dtype
    assert detections.class_id.tolist() == [0, 1]


@pytest.mark.parametrize(
    "dtype,new_id",
    [("uint64", 2**62), ("float16", 2048), ("float32", 2**24), ("float64", 2**53)],
)
def test_relabel_native_keeps_a_wide_or_float_dtype_that_holds_the_new_ids(
    dtype: str, new_id: int
) -> None:
    detections = with_class_id_dtype(build("tensor", FORKLIFT, PALLET), dtype)

    result = relabel_native(detections, ["stone", "pallet"], new_class_ids=[new_id, 1])

    assert class_id_dtype(result) == dtype
    assert result.class_id.tolist() == [new_id, 1]
    assert result.image_metadata["class_names"] == {new_id: "stone", 1: "pallet"}


@pytest.mark.parametrize("new_class_ids", [[-1, 1], [300, 1], [2**40, -(2**40)]])
def test_relabel_native_stores_the_same_class_ids_on_both_carriers(
    new_class_ids,
) -> None:
    payloads = [
        serialise_native_obb(
            relabel_native(
                with_class_id_dtype(build(kind, FORKLIFT, PALLET), "uint8"),
                ["stone", "crate"],
                new_class_ids=new_class_ids,
            )
        )
        for kind in ("numpy", "tensor")
    ]

    assert payloads[0] == payloads[1]
    assert [row["class_id"] for row in payloads[0]["predictions"]] == new_class_ids


@pytest.mark.parametrize("dtype", ["uint8", "int8", "int16", "int32", "int64"])
def test_relabel_native_keeps_a_class_id_dtype_that_holds_the_new_ids(
    kind: str, dtype: str
) -> None:
    detections = with_class_id_dtype(build(kind, FORKLIFT, PALLET), dtype)

    result = relabel_native(detections, ["truck", "box"], new_class_ids=[5, 127])

    assert class_ids(result) == [5, 127]
    # The tensor keeps its dtype; the NumPy carrier always gets `int64`.
    assert class_id_dtype(result) == (dtype if kind == "tensor" else "int64")
    assert_native_invariants(result)
    if kind == "tensor":
        assert result.class_id.device == detections.class_id.device
        assert result.image_metadata["class_names"] == {5: "truck", 127: "box"}


@pytest.mark.parametrize(
    "value,shown",
    [
        (1.9, "1.9"),
        (math.nan, "nan"),
        (math.inf, "inf"),
        (-math.inf, "-inf"),
        (None, "None"),
        ("x", "'x'"),
        (True, "True"),
        (2**63, "9223372036854775808"),
        (-(2**63) - 1, "-9223372036854775809"),
        (np.float64(1.9), "1.9"),
        (np.float32("nan"), "nan"),
        ([1], "[1]"),
    ],
)
def test_relabel_native_rejects_a_class_id_that_is_not_a_whole_number(
    value, shown: str
) -> None:
    messages = []
    for kind in ("numpy", "tensor"):
        detections = build(kind, FORKLIFT, PALLET)
        before = rows(detections)

        with pytest.raises(ValueError) as error:
            relabel_native(detections, ["truck", "box"], new_class_ids=[5, value])

        assert not isinstance(error.value, RuntimeInputError)
        assert rows(detections) == before
        messages.append(str(error.value))

    # The same message in both modes, naming the value.
    assert messages[0] == messages[1]
    assert messages[0].startswith(
        f"Class id {shown} is not a whole number within the int64 range."
    )


def test_relabel_native_rejects_class_ids_that_are_no_sequence(kind: str) -> None:
    with pytest.raises(ValueError, match="must hold one class id per row; got 5"):
        relabel_native(build(kind, FORKLIFT), ["truck"], new_class_ids=5)


@pytest.mark.parametrize(
    "new_class_ids",
    [
        [1.0, 2.0],
        [np.float32(1.0), np.int16(2)],
        np.array([1.0, 2.0]),
        np.array([1, 2], dtype=np.uint8),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([1.0, 2.0]),
        [torch.tensor(1), torch.tensor(2.0)],
    ],
    ids=[
        "floats",
        "numpy scalars",
        "float array",
        "uint8 array",
        "int32 tensor",
        "float tensor",
        "tensor scalars",
    ],
)
def test_relabel_native_accepts_whole_class_ids_of_any_number_type(
    kind: str, new_class_ids
) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    result = relabel_native(detections, ["truck", "box"], new_class_ids=new_class_ids)

    # 1.0 is stored as 1.
    assert class_ids(result) == [1, 2]
    assert class_id_dtype(result) == class_id_dtype(detections)
    assert [row[1] for row in rows(result)] == [1, 2]
    assert all(type(row[1]) is int for row in rows(result))
    assert_native_invariants(result)


def class_locked(*rows):
    """Run tensor Track Class Lock on one frame and return its real output.

    The block writes the class it decided on into the per-row ``class`` entry
    and reads that entry before ``class_name`` on the next frame.
    """
    detections = build("tensor", *rows)
    for tracker_id, entry in enumerate(detections.bboxes_metadata):
        entry["tracker_id"] = 7 + tracker_id
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
        video_metadata=VideoMetadata(
            video_identifier="video",
            frame_number=0,
            frame_timestamp=datetime.fromtimestamp(1_700_000_000),
            fps=30,
        ),
    )
    output = track_class_lock_tensor.TrackClassLockBlockV1().run(
        image=image,
        detections=detections,
        min_votes=1,
        vote_confidence=0.8,
        lead_margin=1,
        switch_after=15,
        state_ttl=300,
        reattach_window=30,
        reattach_iou=0.3,
    )["tracked_detections"]
    assert all(CLASS_NAME_KEY in entry for entry in output.bboxes_metadata)
    return output


def test_relabel_native_rewrites_the_class_override_of_track_class_lock() -> None:
    locked = class_locked(FORKLIFT, PALLET)
    # Before the call every name the row states agrees.
    assert [
        (str(entry[CLASS_NAME_KEY]), str(entry["class_name"]))
        for entry in locked.bboxes_metadata
    ] == [("forklift", "forklift"), ("pallet", "pallet")]
    assert_native_invariants(locked)

    result = relabel_native(locked, ["truck", "crate"])

    assert [entry[CLASS_NAME_KEY] for entry in result.bboxes_metadata] == [
        "truck",
        "crate",
    ]
    assert [str(entry["class_name"]) for entry in result.bboxes_metadata] == [
        "truck",
        "crate",
    ]
    assert result.image_metadata["class_names"] == {0: "truck", 1: "crate"}
    # Track Class Lock reads the override first: its next vote sees the new names.
    assert track_class_lock_tensor._resolve_class_names(result) == ["truck", "crate"]
    assert [row["class"] for row in serialise_native_obb(result)["predictions"]] == [
        "truck",
        "crate",
    ]
    assert_native_invariants(result)
    # The input keeps its names.
    assert track_class_lock_tensor._resolve_class_names(locked) == [
        "forklift",
        "pallet",
    ]


@pytest.mark.parametrize("overridden_row", [0, 1])
def test_relabel_native_gives_every_row_the_override_when_some_rows_have_it(
    overridden_row: int,
) -> None:
    """The override on some rows only: what merged carriers can hold.

    The serializer indexes every row with every key that any row holds, so it
    rejects that layout. The relabelled carrier has the override on all rows.
    """
    mixed = class_locked(FORKLIFT, PALLET)
    del mixed.bboxes_metadata[1 - overridden_row][CLASS_NAME_KEY]
    with pytest.raises(KeyError, match=CLASS_NAME_KEY):
        serialise_native_obb(mixed)
    with pytest.raises(AssertionError, match="KeyError"):
        assert_native_invariants(mixed)

    result = relabel_native(mixed, ["truck", "crate"])

    assert [entry[CLASS_NAME_KEY] for entry in result.bboxes_metadata] == [
        "truck",
        "crate",
    ]
    assert [str(entry["class_name"]) for entry in result.bboxes_metadata] == [
        "truck",
        "crate",
    ]
    assert [row["class"] for row in serialise_native_obb(result)["predictions"]] == [
        "truck",
        "crate",
    ]
    assert_native_invariants(result)
    assert track_class_lock_tensor._resolve_class_names(result) == ["truck", "crate"]
    # The input keeps its layout and its names.
    assert CLASS_NAME_KEY not in mixed.bboxes_metadata[1 - overridden_row]
    assert (
        mixed.bboxes_metadata[overridden_row][CLASS_NAME_KEY]
        == (
            "forklift",
            "pallet",
        )[overridden_row]
    )
    assert [str(entry["class_name"]) for entry in mixed.bboxes_metadata] == [
        "forklift",
        "pallet",
    ]


def test_relabel_native_adds_no_override_when_no_row_has_one() -> None:
    plain = build("tensor", FORKLIFT, PALLET)
    assert all(CLASS_NAME_KEY not in entry for entry in plain.bboxes_metadata)

    result = relabel_native(plain, ["truck", "crate"])

    assert all(CLASS_NAME_KEY not in entry for entry in result.bboxes_metadata)
    # A row without the override is resolved through `class_name`.
    assert track_class_lock_tensor._resolve_class_names(result) == ["truck", "crate"]
    assert [row["class"] for row in serialise_native_obb(result)["predictions"]] == [
        "truck",
        "crate",
    ]
    assert_native_invariants(result)


def test_relabel_native_has_no_class_override_on_the_numpy_carrier() -> None:
    result = relabel_native(build("numpy", FORKLIFT, PALLET), ["truck", "crate"])

    assert CLASS_NAME_KEY not in result.data
    assert result.data["class_name"].tolist() == ["truck", "crate"]


@pytest.mark.parametrize("new_class_ids", [None, [0, 1], [5, 9]])
@pytest.mark.parametrize("names", [["forklift", "pallet"], ["truck", "crate"]])
def test_relabel_native_adds_no_column_and_no_header_key_to_a_numpy_carrier(
    names: list, new_class_ids
) -> None:
    """An ordinary NumPy carrier: no ``class`` column, no ``class_names`` map."""
    for detections in (build("numpy", FORKLIFT, PALLET), build("numpy")):
        assert CLASS_NAME_KEY not in detections.data
        assert "class_names" not in detections.metadata
        rows_given = len(detections)
        data_keys, header_keys = list(detections.data), list(detections.metadata)

        result = relabel_native(
            detections,
            names[:rows_given],
            new_class_ids=None if new_class_ids is None else new_class_ids[:rows_given],
        )

        assert list(result.data) == data_keys
        assert list(result.metadata) == header_keys
        assert list(detections.data) == data_keys
        assert list(detections.metadata) == header_keys
        assert_native_invariants(result)


def every_stored_name(detections) -> dict:
    """Read every place a carrier states the class of its rows."""
    if isinstance(detections, sv.Detections):
        return {
            "class_name": [str(name) for name in detections.data["class_name"]],
            "override": [str(name) for name in detections.data[CLASS_NAME_KEY]],
            "class_names": dict(detections.metadata["class_names"]),
            "class_heading": dict(detections.metadata["class_heading"]),
        }
    return {
        "class_name": [str(e["class_name"]) for e in detections.bboxes_metadata],
        "override": [str(e[CLASS_NAME_KEY]) for e in detections.bboxes_metadata],
        "class_names": dict(detections.image_metadata["class_names"]),
        "class_heading": dict(detections.image_metadata["class_heading"]),
    }


@pytest.mark.parametrize("new_class_ids", [None, [4]], ids=["ids kept", "new ids"])
def test_relabel_native_rewrites_the_override_of_a_numpy_carrier_from_a_tensor_one(
    new_class_ids,
) -> None:
    """Tensor carrier -> NumPy carrier -> relabel -> tensor carrier.

    The NumPy carrier keeps the per-row override of Track Class Lock as a
    ``class`` column and the header ``class_names`` map. Both kept the old
    name: Track Class Lock then read "forklift" where the serializer wrote
    "truck".
    """
    source = native_obb_to_sv(class_locked(FORKLIFT))
    before = deepcopy(source)
    class_id = 0 if new_class_ids is None else 4
    assert every_stored_name(source) == {
        "class_name": ["forklift"],
        "override": ["forklift"],
        "class_names": {0: "forklift"},
        "class_heading": {"forklift": True, "pallet": False},
    }
    assert_native_invariants(source)

    renamed = relabel_native(source, ["truck"], new_class_ids=new_class_ids)

    expected = {
        "class_name": ["truck"],
        "override": ["truck"],
        "class_names": {class_id: "truck"},
        "class_heading": {"pallet": False, "truck": True},
    }
    assert every_stored_name(renamed) == expected
    assert class_ids(renamed) == [class_id]
    assert list(renamed.data) == list(source.data)
    assert list(renamed.metadata) == list(source.metadata)
    assert_native_invariants(renamed)
    assert [row["class"] for row in serialise_native_obb(renamed)["predictions"]] == [
        "truck"
    ]
    # The source is not modified.
    assert_same_carrier(source, before)

    restored = native_obb_to_tensor(renamed)

    assert every_stored_name(restored) == expected
    assert class_ids(restored) == [class_id]
    assert_native_invariants(restored)
    assert track_class_lock_tensor._resolve_class_names(restored) == ["truck"]
    assert names_through_the_header(restored) == ["truck"]
    assert [row["class"] for row in serialise_native_obb(restored)["predictions"]] == [
        "truck"
    ]
    # The same relabel on the tensor carrier itself gives the same names.
    direct = relabel_native(
        class_locked(FORKLIFT), ["truck"], new_class_ids=new_class_ids
    )
    assert every_stored_name(direct) == expected


def test_relabel_native_keeps_the_kind_of_the_numpy_override_column() -> None:
    source = native_obb_to_sv(class_locked(FORKLIFT, PALLET))
    names = ["a-much-longer-class-name", "crate"]
    # A string array is too narrow for the longer name: it is rebuilt.
    assert source.data[CLASS_NAME_KEY].dtype.kind == "U"
    assert source.data[CLASS_NAME_KEY].dtype.itemsize < np.dtype("U24").itemsize

    as_strings = relabel_native(source, names)

    assert as_strings.data[CLASS_NAME_KEY].dtype.kind == "U"
    assert as_strings.data[CLASS_NAME_KEY].tolist() == names
    assert source.data[CLASS_NAME_KEY].tolist() == ["forklift", "pallet"]

    as_objects = deepcopy(source)
    as_objects.data[CLASS_NAME_KEY] = np.array(["forklift", "pallet"], dtype=object)
    renamed = relabel_native(as_objects, names)
    assert renamed.data[CLASS_NAME_KEY].dtype == object
    assert renamed.data[CLASS_NAME_KEY].tolist() == names
    assert as_objects.data[CLASS_NAME_KEY].tolist() == ["forklift", "pallet"]

    as_list = deepcopy(source)
    as_list.data[CLASS_NAME_KEY] = ["forklift", "pallet"]
    renamed = relabel_native(as_list, names)
    assert renamed.data[CLASS_NAME_KEY] == names
    assert as_list.data[CLASS_NAME_KEY] == ["forklift", "pallet"]
    for result in (as_strings, renamed):
        assert result.metadata["class_names"] == {0: names[0], 1: "crate"}
        assert_native_invariants(result)


def test_relabel_native_updates_a_numpy_class_names_map_like_the_tensor_one() -> None:
    """The header map follows the same rules on both carriers."""
    for names, new_class_ids in (
        (["forklift", "pallet"], None),
        (["truck", "pallet"], None),
        (["truck", "crate"], [5, 9]),
        (["truck", "crate"], [1, 0]),
    ):
        locked = class_locked(FORKLIFT, PALLET)
        # An entry of a class id that no row holds must survive.
        locked.image_metadata["class_names"][7] = "stone"
        on_tensor = relabel_native(locked, names, new_class_ids=new_class_ids)
        on_numpy = relabel_native(
            native_obb_to_sv(locked), names, new_class_ids=new_class_ids
        )

        assert (
            on_numpy.metadata["class_names"] == on_tensor.image_metadata["class_names"]
        )
        assert on_numpy.metadata["class_names"][7] == "stone"
        assert every_stored_name(on_numpy)["override"] == names


def test_relabel_native_leaves_a_numpy_class_names_value_that_is_no_dict() -> None:
    detections = build("numpy", FORKLIFT)
    detections.metadata["class_names"] = ["forklift"]

    result = relabel_native(detections, ["truck"])

    assert result.metadata["class_names"] == ["forklift"]
    assert result.data["class_name"].tolist() == ["truck"]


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


def test_assert_native_invariants_accepts_a_host_mirror_that_is_current() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))

    assert all(
        key in entry for entry in detections.bboxes_metadata for key in HOST_MIRROR_KEYS
    )
    assert_native_invariants(detections)
    # A row may hold some of the three values only.
    del detections.bboxes_metadata[0][HOST_XYXY_KEY]
    del detections.bboxes_metadata[1][HOST_CONFIDENCE_KEY]
    assert_native_invariants(detections)


@pytest.mark.parametrize(
    "key,stale,name",
    [
        (HOST_XYXY_KEY, [0.0, 0.0, 5.0, 5.0], "xyxy"),
        (HOST_CLASS_ID_KEY, 0, "class_id"),
        (HOST_CONFIDENCE_KEY, 0.1, "confidence"),
        # Within the tolerance of the bounds, far outside that of a score.
        (HOST_CONFIDENCE_KEY, 0.8 + 1e-4, "confidence"),
    ],
)
def test_assert_native_invariants_rejects_each_stale_host_mirror_value(
    key: str, stale, name: str
) -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))
    assert_native_invariants(detections)
    # Row 1: class id 1, confidence 0.8. The tensors stay as they are.
    detections.bboxes_metadata[1][key] = stale
    payload = serialise_native_obb(detections)["predictions"][1]
    assert payload["class_id"] == 1
    assert payload["confidence"] == pytest.approx(0.8)
    # The visualization blocks read the mirror first: they get the stale value.
    mirror = read_host_mirror(detections.bboxes_metadata, 2)
    assert np.allclose(mirror[HOST_MIRROR_KEYS.index(key)][1], stale, atol=1e-6)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert f"row 1: stale host mirror of `{name}`" in message
    assert message.count("\n- ") == 1


@pytest.mark.parametrize(
    "key,name",
    [
        (HOST_XYXY_KEY, "xyxy"),
        (HOST_CLASS_ID_KEY, "class_id"),
        (HOST_CONFIDENCE_KEY, "confidence"),
    ],
)
@pytest.mark.parametrize("broken", ["text", [1.0, 2.0]])
def test_assert_native_invariants_reports_a_host_mirror_value_it_cannot_read(
    key: str, name: str, broken
) -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))
    detections.bboxes_metadata[0][key] = broken

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert f"row 0: host mirror of `{name}` cannot be read" in message
    assert message.count("\n- ") == 1


def with_class_id(detections, class_id: int):
    """Give the one row of a tensor carrier another class id and a full mirror."""
    detections.class_id = torch.tensor([class_id], dtype=torch.int64)
    detections.image_metadata["class_names"] = {class_id: "forklift"}
    return with_host_mirror(detections)


def test_assert_native_invariants_tells_class_id_mirrors_above_2_to_53_apart() -> None:
    class_id = 2**53 + 1
    detections = with_class_id(build("tensor", FORKLIFT), class_id)
    assert detections.bboxes_metadata[0][HOST_CLASS_ID_KEY] == class_id
    # Equal ids above 2**53 pass.
    assert_native_invariants(detections)

    # float64 cannot tell these two ids apart; the blocks that read them can.
    detections.bboxes_metadata[0][HOST_CLASS_ID_KEY] = class_id - 1
    assert float(class_id) == float(class_id - 1)
    assert read_host_mirror(detections.bboxes_metadata, 1)[1].tolist() == [2**53]
    assert serialise_native_obb(detections)["predictions"][0]["class_id"] == class_id

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "row 0: stale host mirror of `class_id`" in message
    assert message.count("\n- ") == 1


@pytest.mark.parametrize(
    "mirror",
    [
        1,
        1.0,
        np.int64(1),
        np.float32(1.0),
        np.array(1),
        np.array([1]),
        torch.tensor(1),
        torch.tensor([1.0]),
    ],
    ids=lambda value: f"{type(value).__name__}-{getattr(value, 'shape', '')}",
)
def test_assert_native_invariants_accepts_a_class_id_mirror_of_any_number_type(
    mirror,
) -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))
    # Row 1 has class id 1.
    detections.bboxes_metadata[1][HOST_CLASS_ID_KEY] = mirror

    assert_native_invariants(detections)


def test_assert_native_invariants_compares_a_float_class_id_with_its_mirror() -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    detections.class_id = detections.class_id.to(torch.float32)
    detections = with_host_mirror(detections)
    assert detections.bboxes_metadata[1][HOST_CLASS_ID_KEY] == 1
    assert_native_invariants(detections)

    detections.bboxes_metadata[1][HOST_CLASS_ID_KEY] = 0

    with pytest.raises(AssertionError, match="row 1: stale host mirror of `class_id`"):
        assert_native_invariants(detections)


def test_assert_native_invariants_accepts_a_float32_mirror_of_a_float64_score() -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    detections.confidence = detections.confidence.double() + 1e-9
    detections = with_host_mirror(detections)
    for entry in detections.bboxes_metadata:
        entry[HOST_CONFIDENCE_KEY] = float(np.float32(entry[HOST_CONFIDENCE_KEY]))

    # The mirror is a float32 value: it differs by less than 1e-6.
    assert_native_invariants(detections)


def test_assert_native_invariants_skips_the_mirror_of_values_it_cannot_read() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))
    detections.class_id = detections.class_id[:1]

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "1 `class_id` values for 2 rows" in message
    assert "host mirror" not in message


def test_assert_native_invariants_rejects_a_dropped_header() -> None:
    # Rows still carry the flag, so the value still counts as oriented.
    detections = build("numpy", FORKLIFT)
    detections.metadata = {}

    with pytest.raises(AssertionError, match="header `native_obb` is not True"):
        assert_native_invariants(detections)


UPRIGHT = (200.0, 150.0, 120.0, 40.0, 0.0, 0, True, "forklift")


@pytest.mark.parametrize("degrees", [0.0, 30.0, 113.0, 200.0])
@pytest.mark.parametrize("axis", ["width", "height", "both"])
def test_assert_native_invariants_rejects_a_collapsed_footprint(
    kind: str, degrees: float, axis: str
) -> None:
    turned = (200.0, 150.0, 120.0, 40.0, degrees, 0, True, "forklift")
    detections = build(kind, turned, PALLET)
    corners = native_corners(detections)
    collapsed = grow_obb(
        corners,
        [-121.0 if axis in ("width", "both") else 0.0, 0.0],
        [-41.0 if axis in ("height", "both") else 0.0, 0.0],
    )
    # Exactly zero at every angle: a turned box used to keep an area of 6e-13.
    assert quad_area(collapsed).tolist() == [0.0, pytest.approx(1800.0)]

    result = replace_native_corners(detections, collapsed)

    # Finite corners of shape (4, 2), matching bounds, same header and rows:
    # only the serializer rejects the box.
    with pytest.raises(ValueError, match="nondegenerate convex footprint"):
        serialise_native_obb(result)
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(result)
    message = str(error.value)
    assert (
        "the carrier does not serialize: ValueError: Native OBB corners must "
        "form a nondegenerate convex footprint"
    ) in message
    assert message.count("\n- ") == 1


def test_assert_native_invariants_rejects_a_key_that_only_some_rows_have() -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    detections.bboxes_metadata[0]["tracker_id"] = 7
    with pytest.raises(KeyError, match="tracker_id"):
        serialise_native_obb(detections)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "the carrier does not serialize: KeyError: 'tracker_id'" in message
    assert message.count("\n- ") == 1
    # The same key on every row is an ordinary column.
    detections.bboxes_metadata[1]["tracker_id"] = 8
    assert_native_invariants(detections)


def test_assert_native_invariants_rejects_image_dimensions_that_are_no_pair(
    kind: str,
) -> None:
    for broken in (300, "ab", [300], [300, 400, 3], {"height": 300}):
        detections = build(kind, FORKLIFT)
        header(detections)["image_dimensions"] = broken

        # `len(300)` used to raise TypeError before any rule was reported.
        with pytest.raises(AssertionError) as error:
            assert_native_invariants(detections)

        assert (
            "header `image_dimensions` is not a sequence of two numbers: " f"{broken!r}"
        ) in str(error.value)


@pytest.mark.parametrize("dimensions", [(300, 400), np.array([300, 400])])
def test_assert_native_invariants_accepts_image_dimensions_of_other_types(
    kind: str, dimensions
) -> None:
    detections = build(kind, FORKLIFT)
    header(detections)["image_dimensions"] = dimensions

    assert_native_invariants(detections)


@pytest.mark.parametrize("entry", [None, 5, "row", ["a"]])
def test_assert_native_invariants_rejects_a_row_entry_that_is_not_a_dict(
    entry,
) -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    detections.bboxes_metadata[1] = entry

    # `CORNERS not in None` used to raise TypeError.
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert (
        f"row 1: the per-row entry is a {type(entry).__name__}, not a dict" in message
    )
    assert "the carrier does not serialize" in message


def test_assert_native_invariants_rejects_row_entries_that_are_not_a_list() -> None:
    detections = build("tensor", FORKLIFT)
    detections.bboxes_metadata = {"row": detections.bboxes_metadata[0]}

    with pytest.raises(AssertionError, match="per-row entries are a dict, not a list"):
        assert_native_invariants(detections)


def test_assert_native_invariants_reads_bfloat16_bounds() -> None:
    # Bounds that bfloat16 holds exactly: [20, 10, 60, 30].
    upright = (40.0, 20.0, 40.0, 20.0, 0.0, 0, True, "forklift")
    detections = build("tensor", upright)
    detections.xyxy = detections.xyxy.to(torch.bfloat16)
    with pytest.raises(TypeError, match="BFloat16"):
        serialise_native_obb(detections)

    # `.numpy()` used to raise TypeError before any rule was reported.
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "the carrier does not serialize: TypeError: " in message
    assert "BFloat16" in message
    # The bounds themselves were read and are right.
    assert "`xyxy`" not in message
    detections.xyxy = detections.xyxy + 8.0
    with pytest.raises(AssertionError, match="`xyxy` differs from the upright bounds"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_a_malformed_carrier_without_the_flag() -> (
    None
):
    detections = build("tensor", FORKLIFT, PALLET)
    del detections.image_metadata["native_obb"]
    detections.bboxes_metadata[0] = 5

    with pytest.raises(AssertionError, match="not a native oriented"):
        assert_native_invariants(detections)


def test_assert_native_invariants_reports_unreadable_bounds(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    detections.xyxy = detections.xyxy[:, :3]

    with pytest.raises(AssertionError, match="`xyxy`"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_a_stale_class_override() -> None:
    locked = class_locked(FORKLIFT, PALLET)
    assert_native_invariants(locked)
    # What a relabel that forgets the override leaves behind.
    locked.bboxes_metadata[0]["class_name"] = np.str_("truck")
    locked.image_metadata["class_heading"]["truck"] = True

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(locked)

    message = str(error.value)
    assert "row 0: `class` is 'forklift' but `class_name` is 'truck'" in message
    assert message.count("\n- ") == 1
    # The serializer does not see the override; Track Class Lock does.
    assert serialise_native_obb(locked)["predictions"][0]["class"] == "truck"
    assert track_class_lock_tensor._resolve_class_names(locked)[0] == "forklift"


def set_confidence(detections, values):
    if isinstance(detections, sv.Detections):
        detections.confidence = None if values is None else np.asarray(values)
    else:
        detections.confidence = torch.as_tensor(values, dtype=torch.float32)
    return detections


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -0.1, 1.5])
def test_assert_native_invariants_rejects_a_confidence_outside_zero_to_one(
    kind: str, value: float
) -> None:
    detections = set_confidence(build(kind, FORKLIFT, PALLET), [0.9, value])
    # The serializer writes the value; the output can then not be read back,
    # and NaN or infinity is not valid JSON.
    serialized = serialise_native_obb(detections)
    with pytest.raises(ValueError, match="confidence must be finite and in"):
        native_obb_from_inference(serialized)
    if not math.isfinite(value):
        with pytest.raises(ValueError, match="Out of range float values"):
            json.dumps(serialized, allow_nan=False)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "row 1: `confidence` is " in message
    assert "expected a finite number in [0, 1]" in message
    assert "row 0" not in message
    # Rule 3 names the row; rule 7 reports the payload that cannot be used.
    assert (
        "the serialized carrier cannot be read back as a workflow input: "
        "ValueError: Native OBB confidence must be finite and in [0,1]"
    ) in message
    assert (
        "the serialized carrier does not match `OrientedWorkflowInferenceResponse`"
    ) in message
    strict_json = "the serialized carrier is not strict JSON: ValueError: "
    assert (strict_json in message) is (not math.isfinite(value))
    assert message.count("\n- ") == (3 if math.isfinite(value) else 4)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_assert_native_invariants_accepts_a_confidence_at_the_limits(
    kind: str, value: float
) -> None:
    assert_native_invariants(set_confidence(build(kind, FORKLIFT), [value]))


def test_assert_native_invariants_rejects_a_missing_confidence() -> None:
    detections = set_confidence(build("numpy", FORKLIFT, PALLET), None)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    assert "`confidence` is missing" in str(error.value)
    # A carrier with zero rows needs no confidences.
    assert_native_invariants(set_confidence(build("numpy"), None))


def test_assert_native_invariants_rejects_a_wrong_number_of_confidences(
    kind: str,
) -> None:
    detections = set_confidence(build(kind, FORKLIFT, PALLET), [0.9])

    with pytest.raises(AssertionError, match="1 `confidence` values for 2 rows"):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_an_empty_detection_id(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "numpy":
        detections.data["detection_id"][1] = ""
    else:
        detections.bboxes_metadata[1]["detection_id"] = ""
    # The serializer writes the empty identity; the input parser rejects it.
    serialized = serialise_native_obb(detections)
    assert serialized["predictions"][1]["detection_id"] == ""
    with pytest.raises(ValueError, match="detection identity is required"):
        native_obb_from_inference(serialized)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "row 1: `detection_id` is empty" in message
    # Rule 3 names the row; rule 7 reports the payload that cannot be read back.
    assert (
        "the serialized carrier cannot be read back as a workflow input: "
        "ValueError: Native OBB detection identity is required"
    ) in message
    assert message.count("\n- ") == 2


def set_detection_id(detections, index: int, value):
    if isinstance(detections, sv.Detections):
        column = detections.data["detection_id"].astype(object)
        column[index] = value
        detections.data["detection_id"] = column
    else:
        detections.bboxes_metadata[index]["detection_id"] = value
    return detections


@pytest.mark.parametrize(
    "value, type_name, serialized_as",
    [(None, "NoneType", "None"), (5, "int", "5")],
)
def test_assert_native_invariants_rejects_a_detection_id_that_is_not_a_string(
    kind: str, value, type_name: str, serialized_as: str
) -> None:
    detections = set_detection_id(build(kind, FORKLIFT, PALLET), 1, value)
    # The serializer applies `str()`: the payload holds a made-up id that every
    # payload check of rule 7 accepts. Only the stored value shows the problem.
    serialized = serialise_native_obb(detections)
    assert serialized["predictions"][1]["detection_id"] == serialized_as
    native_obb_from_inference(serialized)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert f"row 1: `detection_id` is a {type_name}, not a string" in message
    assert "row 0" not in message
    assert message.count("\n- ") == 1


def test_assert_native_invariants_accepts_detection_ids_of_both_string_types(
    kind: str,
) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    set_detection_id(detections, 0, "plain")
    set_detection_id(detections, 1, np.str_("numpy"))

    assert_native_invariants(detections)


def set_class_id(detections, values):
    if isinstance(detections, sv.Detections):
        detections.class_id = None if values is None else np.asarray(values)
    else:
        detections.class_id = None if values is None else torch.tensor(values)
    return detections


def test_assert_native_invariants_rejects_a_fractional_class_id(kind: str) -> None:
    detections = set_class_id(build(kind, FORKLIFT, PALLET), [0.0, 0.5])
    # The serializer applies `int()`: the payload holds class id 0, which every
    # payload check of rule 7 accepts.
    serialized = serialise_native_obb(detections)
    assert serialized["predictions"][1]["class_id"] == 0
    native_obb_from_inference(serialized)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "row 1: `class_id` is 0.5; expected a whole number" in message
    assert "row 0" not in message
    assert message.count("\n- ") == 1


def test_assert_native_invariants_rejects_a_class_id_that_is_not_a_number(
    kind: str,
) -> None:
    detections = set_class_id(build(kind, FORKLIFT, PALLET), [0.0, math.nan])

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    assert "row 1: `class_id` is nan; expected a whole number" in str(error.value)


@pytest.mark.parametrize("values", [[0.0, 1.0], [0, 1], [-1, 7]])
def test_assert_native_invariants_accepts_whole_class_ids_of_any_number_type(
    kind: str, values: list
) -> None:
    # The dtype is not checked: a float column of whole numbers passes. So does
    # a negative id; the rule is about a fraction the serializer would cut off.
    detections = set_class_id(build(kind, FORKLIFT, PALLET), values)

    assert_native_invariants(detections)


def test_assert_native_invariants_rejects_missing_class_ids(kind: str) -> None:
    detections = set_class_id(build(kind, FORKLIFT, PALLET), None)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    assert "`class_id` is missing" in str(error.value)
    # A carrier with zero rows needs no class ids.
    assert_native_invariants(set_class_id(build("numpy"), None))


def test_assert_native_invariants_rejects_a_wrong_number_of_class_ids(
    kind: str,
) -> None:
    detections = set_class_id(build(kind, FORKLIFT, PALLET), [0])

    with pytest.raises(AssertionError, match="1 `class_id` values for 2 rows"):
        assert_native_invariants(detections)


@pytest.mark.parametrize(
    "dimensions, serialized_as",
    [
        ([-1, 0], {"height": -1, "width": 0}),
        ([0, 400], {"height": 0, "width": 400}),
        ([300.5, 400], {"height": 300, "width": 400}),
    ],
)
def test_assert_native_invariants_rejects_image_dimensions_that_are_no_image_size(
    kind: str, dimensions: list, serialized_as: dict
) -> None:
    detections = build(kind, FORKLIFT)
    header(detections)["image_dimensions"] = dimensions
    # The serializer applies `int()` and checks no range: the payload passes
    # every payload check of rule 7.
    serialized = serialise_native_obb(detections)
    assert serialized["image"] == serialized_as
    native_obb_from_inference(serialized)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert (
        "header `image_dimensions` are not two positive whole numbers: "
        f"{dimensions!r}"
    ) in message
    assert message.count("\n- ") == 1


@pytest.mark.parametrize("dimensions", [[300.0, 400.0], [1, 1]])
def test_assert_native_invariants_accepts_whole_image_dimensions_of_any_number_type(
    kind: str, dimensions: list
) -> None:
    detections = build(kind, FORKLIFT)
    header(detections)["image_dimensions"] = dimensions

    assert_native_invariants(detections)


def test_assert_native_invariants_reports_a_class_id_of_infinity(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    if kind == "numpy":
        detections.class_id = np.array([np.inf])
    else:
        detections.class_id = torch.tensor([math.inf])

    # `int(inf)` used to leave the helper as OverflowError.
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert ("rows cannot be read: cannot convert float infinity to integer") in message
    assert "the carrier does not serialize: OverflowError" in message


@pytest.mark.parametrize(
    "centre, width, degrees", [(8000.0, 0.5, 32.0), (4000.0, 0.1, 26.0)]
)
def test_assert_native_invariants_rejects_a_footprint_collapsed_far_from_the_origin(
    kind: str, centre: float, width: float, degrees: float
) -> None:
    thin = (centre, centre, width, 40.0, degrees, 0, True, "forklift")
    detections = build(kind, thin, PALLET)
    collapsed = grow_obb(native_corners(detections), [-width, 0.0], 0.0)
    # Exactly zero: this box used to keep a width of 9e-13 px and an area of
    # 3e-11, pass every rule and serialize as a quadrilateral.
    assert quad_area(collapsed).tolist() == [0.0, pytest.approx(1800.0)]
    assert collapsed[0, 0].tolist() == collapsed[0, 1].tolist()

    result = replace_native_corners(detections, collapsed)

    with pytest.raises(ValueError, match="nondegenerate convex footprint"):
        serialise_native_obb(result)
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(result)
    message = str(error.value)
    assert (
        "the carrier does not serialize: ValueError: Native OBB corners must "
        "form a nondegenerate convex footprint"
    ) in message
    assert message.count("\n- ") == 1


def test_assert_native_invariants_rejects_a_transform_that_is_not_finite(
    kind: str,
) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    header(detections)["perspective_transform"] = [math.nan] * 9
    # The serializer writes the nine values; the output is not valid JSON.
    serialized = serialise_native_obb(detections)
    assert len(serialized["perspective_transform"]) == 9
    with pytest.raises(ValueError, match="Out of range float values"):
        json.dumps(serialized, allow_nan=False)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert (
        "the serialized carrier is not strict JSON: ValueError: Out of range "
        "float values are not JSON compliant"
    ) in message
    assert (
        "the serialized carrier does not match `OrientedWorkflowInferenceResponse`: "
        "ValidationError: "
    ) in message
    assert "perspective_transform.0" in message
    assert (
        "the serialized carrier cannot be read back as a workflow input: "
        "ValueError: perspective_transform must contain nine finite numbers."
    ) in message
    assert "the carrier does not serialize" not in message
    assert message.count("\n- ") == 3


def test_assert_native_invariants_rejects_an_empty_header_parent_id(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    assert header(detections)["parent_id"] == "image"
    header(detections)["parent_id"] = ""
    # The serializer writes the empty identity on every row; the input parser
    # rejects it. The payload is valid JSON and matches the schema.
    serialized = serialise_native_obb(detections)
    assert [row["parent_id"] for row in serialized["predictions"]] == ["", ""]
    with pytest.raises(ValueError, match="parent identity must be provided"):
        native_obb_from_inference(serialized)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert (
        "the serialized carrier cannot be read back as a workflow input: "
        "ValueError: Native OBB parent identity must be provided for every row"
    ) in message
    assert message.count("\n- ") == 1


def test_assert_native_invariants_accepts_what_can_be_read_back(kind: str) -> None:
    # The three payload steps of rule 7 pass for the carriers blocks emit: with
    # rows, without rows, moved, and with a transform whose source is unknown.
    detections = build(kind, FORKLIFT, PALLET)
    moved = replace_native_corners(
        detections, translate_obb(native_corners(detections), 7.0, -3.0)
    )
    unprojectable = build(kind, FORKLIFT)
    header(unprojectable)["perspective_transform"] = None

    for carrier in (detections, build(kind), moved, unprojectable):
        assert_native_invariants(carrier)


def test_assert_native_invariants_reports_missing_bounds(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    detections.xyxy = None

    # `len(detections)` used to leave the helper as TypeError (NumPy carrier)
    # or AttributeError (tensor carrier).
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    expected = (
        "TypeError: object of type 'NoneType' has no len()"
        if kind == "numpy"
        else "AttributeError: 'NoneType' object has no attribute 'shape'"
    )
    assert f"bounds `xyxy` are missing or cannot be counted: {expected}" in message
    # The rules that need the row count are skipped; the serializer still runs.
    assert "the carrier does not serialize: " in message
    assert message.count("\n- ") == 2


def test_assert_native_invariants_reports_what_stops_the_inspection(
    kind: str, monkeypatch
) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    header(detections)["image_dimensions"] = [300]

    def broken(*args, **kwargs):
        raise LookupError("no such row")

    # An exception type that no specific guard of the helper expects.
    monkeypatch.setattr(oriented, "native_corners", broken)

    # Only AssertionError leaves the helper; what was found before stays listed.
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    message = str(error.value)
    assert "header `image_dimensions` is not a sequence of two numbers" in message
    assert "the carrier cannot be inspected: LookupError: no such row" in message
    assert message.count("\n- ") == 2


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


def test_assert_native_invariants_reports_a_stale_class_override_on_numpy() -> None:
    """The rule the tensor carrier has: an override equals ``class_name``."""
    detections = native_obb_to_sv(class_locked(FORKLIFT, PALLET))
    assert detections.data[CLASS_NAME_KEY].tolist() == ["forklift", "pallet"]
    assert_native_invariants(detections)

    detections.data["class_name"] = np.array(["forklift", "crate"])
    detections.metadata["class_heading"] = {"forklift": True, "crate": False}

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)
    assert "row 1: `class` is 'pallet' but `class_name` is 'crate'" in str(error.value)
    assert "row 0: `class`" not in str(error.value)
    # The same finding on the tensor carrier this converts to.
    with pytest.raises(AssertionError) as error:
        assert_native_invariants(native_obb_to_tensor(detections))
    assert "row 1: `class` is 'pallet' but `class_name` is 'crate'" in str(error.value)


def test_assert_native_invariants_reads_a_numpy_override_of_any_kind() -> None:
    detections = native_obb_to_sv(class_locked(FORKLIFT, PALLET))
    for column in (
        ["forklift", "pallet"],
        np.array(["forklift", "pallet"], dtype=object),
        np.array([np.str_("forklift"), np.str_("pallet")]),
    ):
        detections.data[CLASS_NAME_KEY] = column
        assert_native_invariants(detections)
    # A column that is no sequence of rows is reported once, as such.
    detections.data[CLASS_NAME_KEY] = 5
    with pytest.raises(AssertionError, match="column `class` is not a sequence"):
        assert_native_invariants(detections)
