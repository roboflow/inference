"""Carrier helpers for oriented detections, on both carriers.

Every test that takes ``kind`` runs for the NumPy carrier (``sv.Detections``)
and for the tensor carrier (``inference_models`` ``Detections``), whichever
representation the process is configured for. The helpers pick their branch
from the carrier type.
"""

import inspect
import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import roboflow_workflows
import supervision as sv
import torch
from roboflow_workflows.core_steps.common import oriented
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS,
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
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAME_KEY,
    INFERENCE_ID_KEY,
    PREDICTION_TYPE_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

HEIGHT, WIDTH = 300, 400
# (centre x, centre y, width, height, degrees, class id, heading, class name)
FORKLIFT = (200.0, 150.0, 120.0, 40.0, 30.0, 0, True, "forklift")
PALLET = (90.0, 60.0, 60.0, 30.0, -20.0, 1, False, "pallet")
TILTED_BOUNDS = [138.0385, 102.6795, 261.9615, 197.3205]


@pytest.fixture(params=["numpy", "tensor"])
def kind(request: pytest.FixtureRequest) -> str:
    return request.param


def build(
    kind: str, *rows: tuple, class_heading: dict = None, inference_id: str = None
) -> Any:
    """Build the carrier a model block emits for the given rows.

    ``inference_id`` is the id the model response states; ``None`` is a
    response without one.
    """
    response = {
        **({} if inference_id is None else {INFERENCE_ID_KEY: inference_id}),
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


def with_host_mirror(detections: Any) -> Any:
    """Attach the per-box host mirror a tensor block can attach."""
    xyxy = detections.xyxy.detach().cpu().numpy()
    for index, entry in enumerate(detections.bboxes_metadata):
        entry[HOST_XYXY_KEY] = [float(value) for value in xyxy[index]]
        entry[HOST_CLASS_ID_KEY] = int(detections.class_id[index])
        entry[HOST_CONFIDENCE_KEY] = float(detections.confidence[index])
    return detections


def header(detections: Any) -> dict:
    if isinstance(detections, sv.Detections):
        return detections.metadata
    return detections.image_metadata


def xyxy(detections: Any) -> np.ndarray:
    values = detections.xyxy
    if not isinstance(detections, sv.Detections):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def class_ids(detections: Any) -> list:
    values = detections.class_id
    if not isinstance(detections, sv.Detections):
        values = values.detach().cpu().numpy()
    return [int(value) for value in values]


def row_values(detections: Any, key: str) -> list:
    """Read one per-row value of every row, from either carrier."""
    if isinstance(detections, sv.Detections):
        return [value for value in detections.data[key]]
    return [entry[key] for entry in detections.bboxes_metadata]


def same_value(first: Any, second: Any) -> bool:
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


def assert_same_carrier(first: Any, second: Any) -> None:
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


def rows(detections: Any) -> list:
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


# ------------------------------------------------------------ public names


def test_public_names_are_the_existing_private_functions() -> None:
    assert native_obb_in_frame is oriented._native_obb_in_frame
    assert combined_native_header is oriented._combined_native_header


STATED_IN_ROWS = (PREDICTION_TYPE_KEY, INFERENCE_ID_KEY)


def test_native_obb_to_sv_gives_the_values_of_the_private_function(kind: str) -> None:
    for detections in (build(kind, FORKLIFT, PALLET), build(kind)):
        public = native_obb_to_sv(detections)
        private = oriented._native_obb_to_sv(detections)
        # The one difference: the public result never states the prediction
        # type or the inference id in its header. Its rows state them.
        if kind == "tensor":
            assert PREDICTION_TYPE_KEY in private.metadata
        for key in STATED_IN_ROWS:
            private.metadata.pop(key, None)
            assert key not in public.metadata
            assert key in public.data

        assert type(public) is sv.Detections
        assert_same_carrier(public, private)
        assert serialise_native_obb(public) == serialise_native_obb(detections)


def test_native_obb_to_sv_drops_header_copies_of_a_numpy_carrier() -> None:
    detections = build("numpy", FORKLIFT, inference_id="A")
    detections.metadata[PREDICTION_TYPE_KEY] = "oriented-object-detection"
    detections.metadata[INFERENCE_ID_KEY] = "A"
    before = deepcopy(detections)

    result = native_obb_to_sv(detections)

    assert not set(STATED_IN_ROWS) & set(result.metadata)
    assert row_values(result, INFERENCE_ID_KEY) == ["A"]
    assert_same_carrier(detections, before)


def test_two_converted_tensor_carriers_merge_and_keep_their_inference_ids() -> None:
    # Two predictions have two inference ids. A tensor carrier states its id in
    # the header as well; `sv.Detections.merge` needs equal headers.
    # Both predictions hold the same class, so the two headers differ only in
    # the inference id.
    first = native_obb_to_tensor(build("numpy", FORKLIFT, inference_id="A"))
    second = native_obb_to_tensor(build("numpy", FORKLIFT, inference_id="B"))
    assert header(first)[INFERENCE_ID_KEY] == "A"
    assert header(second)[INFERENCE_ID_KEY] == "B"
    with pytest.raises(ValueError, match="Conflicting metadata.*'inference_id'"):
        sv.Detections.merge(
            [oriented._native_obb_to_sv(first), oriented._native_obb_to_sv(second)]
        )

    merged = sv.Detections.merge([native_obb_to_sv(first), native_obb_to_sv(second)])

    assert row_values(merged, INFERENCE_ID_KEY) == ["A", "B"]
    assert row_values(merged, PREDICTION_TYPE_KEY) == ["oriented-object-detection"] * 2
    assert not set(STATED_IN_ROWS) & set(merged.metadata)
    assert [row[0] for row in rows(merged)] == ["forklift", "forklift"]
    # The way back states the id in the header again, from the rows.
    again = native_obb_to_tensor(native_obb_to_sv(first))
    assert header(again)[INFERENCE_ID_KEY] == "A"
    assert header(again)[PREDICTION_TYPE_KEY] == "oriented-object-detection"
    assert row_values(again, INFERENCE_ID_KEY) == ["A"]


def test_native_obb_to_sv_result_can_be_edited_in_place(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = deepcopy(detections)

    result = native_obb_to_sv(detections)
    result.xyxy[:, [0, 2]] += 50.0
    result.confidence[:] = 0.1
    result.class_id[:] = 7
    result.data[CORNERS] += 50.0
    result.metadata["class_heading"]["crate"] = True

    assert_same_carrier(detections, before)
    if kind == "tensor":
        # The reason this function exists: on the host, the private conversion
        # returns views of the source tensors.
        private = oriented._native_obb_to_sv(detections)
        assert np.shares_memory(private.xyxy, detections.xyxy.numpy())
        assert not np.shares_memory(result.xyxy, detections.xyxy.numpy())


# ------------------------------------------- optional values blocks add

# One value per row, as blocks write them (tracker id, time in zone, ...).
TRACKER_IDS = [7, 9]
OPTIONAL_COLUMNS = {
    "path_deviation": [12.5, 3.25],
    "time_in_zone": [1.5, 0.0],
    "data": ["code-a", "code-b"],
    "velocity": [[1.0, -2.0], [0.5, 0.25]],
    "speed": [2.25, 0.5],
    "smoothed_velocity": [[0.5, -1.0], [0.25, 0.125]],
    "smoothed_speed": [1.125, 0.25],
    "area_px": [4800.0, 1800.0],
    "area_converted": [48.0, 18.0],
    # `None` is a value here: no target was found for the second row.
    "nearest_target_distance": [33.5, None],
}


def with_optional_values(detections: Any, only_rows: tuple = (0, 1)) -> Any:
    """Add a tracker id and every optional value where blocks put them.

    A NumPy carrier holds them for all rows. A tensor carrier holds them in the
    rows listed in ``only_rows``.
    """
    if isinstance(detections, sv.Detections):
        result = deepcopy(detections)
        result.tracker_id = np.array(TRACKER_IDS)
        for key, values in OPTIONAL_COLUMNS.items():
            result.data[key] = np.array(values)
        return result
    entries = [dict(entry) for entry in detections.bboxes_metadata]
    for index in only_rows:
        entries[index]["tracker_id"] = TRACKER_IDS[index]
        for key, values in OPTIONAL_COLUMNS.items():
            entries[index][key] = values[index]
    return replace(detections, bboxes_metadata=entries)


def optional_values(detections: Any) -> list:
    """Read, per row, the optional values a carrier holds, as plain values."""
    plain = lambda value: value.tolist() if hasattr(value, "tolist") else value
    if isinstance(detections, sv.Detections):
        result = [{} for _ in range(len(detections))]
        if detections.tracker_id is not None:
            for row, value in zip(result, detections.tracker_id):
                row["tracker_id"] = plain(value)
        for key in OPTIONAL_COLUMNS:
            if key in detections.data:
                for row, value in zip(result, detections.data[key]):
                    row[key] = plain(value)
        return result
    return [
        {
            key: plain(entry[key])
            for key in ("tracker_id", *OPTIONAL_COLUMNS)
            if key in entry
        }
        for entry in detections.bboxes_metadata
    ]


EVERY_OPTIONAL_VALUE = [
    {
        "tracker_id": TRACKER_IDS[index],
        **{key: values[index] for key, values in OPTIONAL_COLUMNS.items()},
    }
    for index in range(2)
]


def serialized_optional_values(detections: Any) -> list:
    return [
        {key: row[key] for key in ("tracker_id", *OPTIONAL_COLUMNS) if key in row}
        for row in serialise_native_obb(detections)["predictions"]
    ]


def test_conversion_to_the_other_carrier_keeps_optional_values(kind: str) -> None:
    source = with_optional_values(build(kind, FORKLIFT, PALLET))
    before = deepcopy(source)
    to_other, to_same = native_obb_to_tensor, native_obb_to_sv
    if kind == "tensor":
        to_other, to_same = to_same, to_other

    other = to_other(source)
    back = to_same(other)

    assert type(other) is not type(source) and type(back) is type(source)
    for carrier in (source, other, back):
        assert optional_values(carrier) == EVERY_OPTIONAL_VALUE
        assert serialized_optional_values(carrier) == EVERY_OPTIONAL_VALUE
        assert_native_invariants(carrier)
    assert serialise_native_obb(other) == serialise_native_obb(source)
    assert serialise_native_obb(back) == serialise_native_obb(source)
    assert_same_carrier(source, before)


def test_tracker_ids_live_where_each_carrier_holds_them() -> None:
    tensor = with_optional_values(build("tensor", FORKLIFT, PALLET))

    converted = native_obb_to_sv(tensor)

    # `sv.Detections` holds tracker ids in `tracker_id`, not in a data column.
    assert converted.tracker_id.tolist() == TRACKER_IDS
    assert converted.tracker_id.dtype.kind == "i"
    assert "tracker_id" not in converted.data
    again = native_obb_to_tensor(converted)
    assert [entry["tracker_id"] for entry in again.bboxes_metadata] == TRACKER_IDS
    assert all(type(entry["tracker_id"]) is int for entry in again.bboxes_metadata)
    # A carrier without tracker ids gets none.
    plain = build("tensor", FORKLIFT, PALLET)
    assert native_obb_to_sv(plain).tracker_id is None
    assert all(
        "tracker_id" not in entry
        for entry in native_obb_to_tensor(native_obb_to_sv(plain)).bboxes_metadata
    )
    columns = set(native_obb_to_sv(tensor).data)
    assert set(native_obb_to_sv(plain).data) == columns - set(OPTIONAL_COLUMNS)


def test_tensor_rows_with_different_optional_values_convert_and_serialize() -> None:
    """Tensor Detections Combine of a tracked and an untracked input gives such rows."""
    partial = with_optional_values(build("tensor", FORKLIFT, PALLET), only_rows=(0,))
    del partial.bboxes_metadata[0]["nearest_target_distance"]
    expected = [
        {
            key: value
            for key, value in EVERY_OPTIONAL_VALUE[0].items()
            if key != "nearest_target_distance"
        },
        {},
    ]
    assert serialized_optional_values(partial) == expected

    converted = native_obb_to_sv(partial)

    # `sv.Detections` states tracker ids for every row or for none, so the
    # tracker id of one row is not copied: the tracking blocks would take the
    # `None` of the other row for a track.
    assert converted.tracker_id is None
    expected_as_numpy = [
        {key: value for key, value in expected[0].items() if key != "tracker_id"},
        {},
    ]
    # A row without a value holds `None`; a vector value holds it in every
    # cell, so the column merges with one that has a value in every row.
    assert converted.data["time_in_zone"].tolist() == [1.5, None]
    assert converted.data["velocity"].tolist() == [[1.0, -2.0], [None, None]]
    assert serialized_optional_values(converted) == expected_as_numpy
    again = native_obb_to_tensor(converted)
    assert optional_values(again) == expected_as_numpy
    # A tensor row holds the vector as a list, not as an object array, which a
    # JSON encoder refuses.
    assert type(again.bboxes_metadata[0]["velocity"]) is list
    assert json.dumps(again.bboxes_metadata[0]["velocity"]) == "[1.0, -2.0]"
    without_tracker_id = serialise_native_obb(partial)
    assert without_tracker_id["predictions"][0].pop("tracker_id") == 7
    assert serialise_native_obb(again) == without_tracker_id
    # A workflow input states the two vector values in every row or in none,
    # so the payload of `partial` cannot come back; check a copy without them.
    without_vectors = replace(
        partial,
        bboxes_metadata=[
            {
                key: value
                for key, value in entry.items()
                if key not in ("velocity", "smoothed_velocity")
            }
            for entry in partial.bboxes_metadata
        ],
    )
    assert_native_invariants(without_vectors)


def test_carrier_helpers_keep_optional_values(kind: str) -> None:
    detections = with_optional_values(build(kind, FORKLIFT, PALLET))

    moved = replace_native_corners(
        detections, translate_obb(native_corners(detections), 12, -7)
    )
    renamed = relabel_native(moved, ["truck", "pallet"], new_class_ids=[3, 1])
    synced = sync_xyxy_from_corners(renamed)
    nothing = empty_native_like(synced)

    for result in (moved, renamed, synced):
        assert optional_values(result) == EVERY_OPTIONAL_VALUE
        assert_native_invariants(result)
    assert serialise_native_obb(nothing)["predictions"] == []
    assert_native_invariants(nothing)


def test_two_carriers_with_the_same_optional_columns_merge(kind: str) -> None:
    first = native_obb_to_sv(with_optional_values(build(kind, FORKLIFT, PALLET)))
    second = native_obb_to_sv(with_optional_values(build(kind, FORKLIFT, PALLET)))

    merged = sv.Detections.merge([first, second])

    assert optional_values(merged) == EVERY_OPTIONAL_VALUE * 2
    assert serialized_optional_values(merged) == EVERY_OPTIONAL_VALUE * 2
    assert merged.tracker_id.tolist() == TRACKER_IDS * 2
    # Carriers without optional values merge as before, to rows without them.
    plain = sv.Detections.merge(
        [
            native_obb_to_sv(build(kind, FORKLIFT)),
            native_obb_to_sv(build(kind, FORKLIFT)),
        ]
    )
    assert plain.tracker_id is None
    assert serialized_optional_values(plain) == [{}, {}]


# ---------------------------------------------------------------- corners


def test_native_corners_returns_a_copy_of_every_row(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    corners = native_corners(detections)
    corners[:] = 0.0

    assert corners.shape == (2, 4, 2) and corners.dtype == np.float64
    assert corners_to_xyxy(native_corners(detections))[0] == pytest.approx(
        TILTED_BOUNDS, abs=1e-4
    )


def test_native_corners_rejects_rows_without_corners(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    if kind == "numpy":
        del detections.data[CORNERS]
    else:
        del detections.bboxes_metadata[1][CORNERS]

    with pytest.raises(ValueError, match="corners are required"):
        native_corners(detections)


def test_native_corners_never_changes_the_number_of_rows(kind: str) -> None:
    # One row that holds 8 points must not be read as two boxes.
    detections = build(kind, FORKLIFT)
    eight_points = np.zeros((8, 2))
    if kind == "numpy":
        detections.data[CORNERS] = eight_points[None]
    else:
        detections.bboxes_metadata[0][CORNERS] = eight_points

    with pytest.raises(ValueError):
        native_corners(detections)


def test_replace_native_corners_sets_corners_and_bounds(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = deepcopy(detections)
    moved = translate_obb(native_corners(detections), 10, -5)

    result = replace_native_corners(detections, moved)

    assert type(result) is type(detections)
    assert np.array_equal(native_corners(result), moved)
    assert xyxy(result) == pytest.approx(xyxy(detections) + [10, -5, 10, -5])
    assert header(result) == header(detections)
    assert header(result) is not header(detections)
    assert [row[:3] for row in rows(result)] == [row[:3] for row in rows(detections)]
    assert_native_invariants(result)
    assert_same_carrier(detections, before)


def test_replace_native_corners_accepts_lists_and_tensors(kind: str) -> None:
    detections = build(kind, FORKLIFT)
    grown = grow_obb(native_corners(detections), 20, 10)

    from_list = replace_native_corners(detections, grown.tolist())
    from_tensor = replace_native_corners(detections, torch.tensor(grown))
    grown[:] = 0.0  # the carrier keeps its own copy of the corners

    assert quad_area(native_corners(from_list)) == pytest.approx([140.0 * 50.0])
    assert np.array_equal(native_corners(from_tensor), native_corners(from_list))


def test_replace_native_corners_rejects_another_number_of_rows(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    with pytest.raises(ValueError, match=r"\(2, 4, 2\)"):
        replace_native_corners(detections, native_corners(detections)[:1])
    with pytest.raises(ValueError):
        replace_native_corners(detections, np.zeros((2, 8)))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_replace_native_corners_keeps_the_dtype_of_the_bounds(
    kind: str, dtype: str
) -> None:
    detections = build(kind, FORKLIFT)
    if kind == "numpy":
        detections.xyxy = detections.xyxy.astype(dtype)
    else:
        detections.xyxy = detections.xyxy.to(getattr(torch, dtype))

    result = sync_xyxy_from_corners(detections)

    assert str(result.xyxy.dtype).replace("torch.", "") == dtype
    assert xyxy(result)[0] == pytest.approx(TILTED_BOUNDS, abs=1e-4)
    if kind == "tensor":
        assert result.xyxy.device == detections.xyxy.device


def test_replace_native_corners_drops_the_host_mirror_of_the_old_bounds() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))
    moved = translate_obb(native_corners(detections), 10, -5)

    result = replace_native_corners(detections, moved)

    for entry in result.bboxes_metadata:
        assert not set(HOST_MIRROR_KEYS) & set(entry)
    assert all(HOST_XYXY_KEY in entry for entry in detections.bboxes_metadata)
    assert_native_invariants(result)


def test_sync_xyxy_from_corners_repairs_stale_bounds(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    moved = native_corners(detections) + 25.0
    # A block that writes the corners and forgets the bounds.
    if kind == "numpy":
        detections.data[CORNERS] = moved
    else:
        for entry, corners in zip(detections.bboxes_metadata, moved):
            entry[CORNERS] = corners
    with pytest.raises(AssertionError, match="upright bounds"):
        assert_native_invariants(detections)

    result = sync_xyxy_from_corners(detections)

    assert xyxy(result) == pytest.approx(corners_to_xyxy(moved))
    assert_native_invariants(result)


# ------------------------------------------------------------------ empty


def test_empty_native_like_keeps_the_header_and_every_column(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = deepcopy(detections)

    result = empty_native_like(detections)

    assert type(result) is type(detections) and len(result) == 0
    assert is_native_obb(result)
    assert header(result) == header(detections)
    assert header(result) is not header(detections)
    assert serialise_native_obb(result)["predictions"] == []
    assert serialise_native_obb(result)["class_heading"] == {
        "forklift": True,
        "pallet": False,
    }
    assert_native_invariants(result)
    assert_same_carrier(detections, before)
    if kind == "numpy":
        assert set(result.data) == set(detections.data)
        assert all(len(column) == 0 for column in result.data.values())
        # `sv.Detections.empty()` is what this helper replaces.
        assert not is_native_obb(sv.Detections.empty())
    else:
        assert result.bboxes_metadata == []
        for field in ("xyxy", "class_id", "confidence"):
            assert getattr(result, field).dtype == getattr(detections, field).dtype
            assert getattr(result, field).device == getattr(detections, field).device


def test_empty_native_like_of_an_empty_carrier(kind: str) -> None:
    result = empty_native_like(build(kind))

    assert len(result) == 0 and is_native_obb(result)
    assert (
        native_corners(result).shape == native_corners(build(kind)).shape == (0, 4, 2)
    )
    assert_native_invariants(result)


# ---------------------------------------------------------------- relabel


def test_relabel_native_keeps_each_heading_and_rebuilds_class_heading(
    kind: str,
) -> None:
    detections = build(kind, FORKLIFT, PALLET, FORKLIFT)
    before = deepcopy(detections)

    result = relabel_native(detections, ["truck", "pallet", "forklift"])

    assert [row[:3] for row in rows(result)] == [
        ("truck", 0, True),
        ("pallet", 1, False),
        ("forklift", 0, True),
    ]
    # No row was renamed away from `pallet`; one was renamed away from
    # `forklift`, and the row that keeps the name puts it back.
    assert header(result)["class_heading"] == {
        "pallet": False,
        "truck": True,
        "forklift": True,
    }
    assert [bool(value) for value in row_values(result, "heading")] == [
        True,
        False,
        True,
    ]
    assert_native_invariants(result)
    assert_same_carrier(detections, before)


def test_relabel_native_drops_a_class_that_every_row_left(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    result = relabel_native(detections, ["truck", "crate"], new_class_ids=[5, 6])

    assert header(result)["class_heading"] == {"truck": True, "crate": False}
    assert [row[:3] for row in rows(result)] == [
        ("truck", 5, True),
        ("crate", 6, False),
    ]
    assert_native_invariants(result)


def test_relabel_native_allows_a_swap_of_two_names(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    result = relabel_native(detections, ["pallet", "forklift"], new_class_ids=[1, 0])

    assert header(result)["class_heading"] == {"pallet": True, "forklift": False}
    assert [row[:3] for row in rows(result)] == [
        ("pallet", 1, True),
        ("forklift", 0, False),
    ]
    assert_native_invariants(result)


def test_relabel_native_raises_on_a_heading_conflict(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    before = deepcopy(detections)

    # The pallet has no front; `forklift` keeps its entry, which says it has one.
    with pytest.raises(RuntimeInputError, match="with and without a heading"):
        relabel_native(detections, ["forklift", "forklift"])
    # Two rows with different headings get one new name.
    with pytest.raises(RuntimeInputError, match="'crate'"):
        relabel_native(detections, ["crate", "crate"])
    assert_same_carrier(detections, before)


def test_relabel_native_writes_new_class_ids(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET, FORKLIFT)

    for ids in ([7, 1, 0], np.array([7, 1, 0]), torch.tensor([7, 1, 0])):
        result = relabel_native(
            detections, ["truck", "pallet", "forklift"], new_class_ids=ids
        )

        assert class_ids(result) == [7, 1, 0]
        assert class_ids(detections) == [0, 1, 0]
        assert result.class_id.dtype == detections.class_id.dtype
        if kind == "tensor":
            assert result.class_id.device == detections.class_id.device
            assert header(result)["class_names"] == {
                0: "forklift",
                1: "pallet",
                7: "truck",
            }
        assert_native_invariants(result)


def test_relabel_native_updates_the_tensor_class_names_map() -> None:
    detections = build("tensor", FORKLIFT, PALLET)
    # An entry for a class that no row holds, as a filtered prediction has.
    detections.image_metadata["class_names"][9] = "crate"

    renamed = relabel_native(detections, ["truck", "pallet"])
    moved = relabel_native(detections, ["truck", "pallet"], new_class_ids=[4, 1])

    assert renamed.image_metadata["class_names"] == {
        0: "truck",
        1: "pallet",
        9: "crate",
    }
    # Id 0 has no row any more, so its entry goes; the unrelated entry stays.
    assert moved.image_metadata["class_names"] == {4: "truck", 1: "pallet", 9: "crate"}
    assert detections.image_metadata["class_names"] == {
        0: "forklift",
        1: "pallet",
        9: "crate",
    }


def test_relabel_native_handles_the_host_mirror() -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))

    names_only = relabel_native(detections, ["truck", "pallet"])
    with_ids = relabel_native(detections, ["truck", "pallet"], new_class_ids=[4, 1])

    # The mirror of the class id is still right when only names change.
    assert all(HOST_CLASS_ID_KEY in entry for entry in names_only.bboxes_metadata)
    assert not any(
        set(HOST_MIRROR_KEYS) & set(entry) for entry in with_ids.bboxes_metadata
    )
    assert_native_invariants(names_only)
    assert_native_invariants(with_ids)


def test_relabel_native_rewrites_the_class_override_of_track_class_lock(
    kind: str,
) -> None:
    # Track Class Lock stores the locked name under `class` and reads it before
    # `class_name`. A NumPy carrier converted from a tensor carrier holds it as
    # a data column.
    detections = build("tensor", FORKLIFT, PALLET)
    for entry in detections.bboxes_metadata:
        entry[CLASS_NAME_KEY] = str(entry["class_name"])
    if kind == "numpy":
        detections = native_obb_to_sv(detections)

    result = relabel_native(detections, ["truck", "pallet"])

    assert [str(value) for value in row_values(result, CLASS_NAME_KEY)] == [
        "truck",
        "pallet",
    ]
    assert [str(value) for value in row_values(detections, CLASS_NAME_KEY)] == [
        "forklift",
        "pallet",
    ]
    assert [row[0] for row in rows(result)] == ["truck", "pallet"]
    if kind == "numpy":
        assert result.metadata["class_names"] == {0: "truck", 1: "pallet"}


def test_relabel_native_adds_no_override_and_no_map_to_a_numpy_carrier() -> None:
    detections = build("numpy", FORKLIFT, PALLET)

    result = relabel_native(detections, ["truck", "pallet"], new_class_ids=[4, 1])

    assert set(result.data) == set(detections.data)
    assert set(result.metadata) == set(detections.metadata)


def test_relabel_native_of_an_empty_carrier(kind: str) -> None:
    detections = build(kind)

    result = relabel_native(detections, [], new_class_ids=[])

    assert len(result) == 0 and is_native_obb(result)
    assert header(result)["class_heading"] == {"forklift": True, "pallet": False}
    assert_native_invariants(result)


SWAP = {"forklift": "pallet", "pallet": "forklift"}
# What a caller that renames by a map passes for a row of each class.
ROWS_BY_CONTENT = {
    "both": (FORKLIFT, PALLET),
    "forklift": (FORKLIFT,),
    "pallet": (PALLET,),
    "empty": (),
}


def relabel_by_map(detections: Any, class_map: dict) -> Any:
    names = [class_map.get(row[0], row[0]) for row in rows(detections)]
    return relabel_native(detections, names, class_map=class_map)


@pytest.mark.parametrize("content", ["both", "forklift", "pallet", "empty"])
@pytest.mark.parametrize(
    "class_map, expected",
    [
        (SWAP, {"pallet": True, "forklift": False}),
        ({"forklift": "truck", "pallet": "box"}, {"truck": True, "box": False}),
        ({"forklift": "truck"}, {"truck": True, "pallet": False}),
        # A chain is one step: the forklift does not go on to `box`.
        ({"forklift": "pallet", "pallet": "box"}, {"pallet": True, "box": False}),
        ({"crate": "box"}, {"forklift": True, "pallet": False}),
        ({}, {"forklift": True, "pallet": False}),
    ],
    ids=["swap", "two-new-names", "one-new-name", "chain", "unknown-class", "empty"],
)
def test_relabel_native_with_class_map_renames_the_whole_class_table(
    kind: str, content: str, class_map: dict, expected: dict
) -> None:
    detections = build(kind, *ROWS_BY_CONTENT[content])
    before = deepcopy(detections)

    result = relabel_by_map(detections, class_map)

    assert header(result)["class_heading"] == expected
    assert [row[0] for row in rows(result)] == [
        class_map.get(row[-1], row[-1]) for row in ROWS_BY_CONTENT[content]
    ]
    assert_native_invariants(result)
    assert_same_carrier(detections, before)


@pytest.mark.parametrize("content", ["both", "forklift", "pallet", "empty"])
@pytest.mark.parametrize(
    "class_map, name",
    [
        ({"forklift": "vehicle", "pallet": "vehicle"}, "vehicle"),
        ({"forklift": "pallet"}, "pallet"),
        ({"pallet": "forklift"}, "forklift"),
    ],
    ids=["two-onto-new", "headed-onto-unheaded", "unheaded-onto-headed"],
)
def test_relabel_native_with_class_map_raises_on_a_merge_of_two_headings(
    kind: str, content: str, class_map: dict, name: str
) -> None:
    detections = build(kind, *ROWS_BY_CONTENT[content])
    before = deepcopy(detections)

    with pytest.raises(
        RuntimeInputError,
        match=f"Cannot assign class '{name}' to oriented detections with and "
        "without a heading",
    ) as error:
        relabel_by_map(detections, class_map)

    assert error.value.context == "workflow_execution | native_obb"
    assert_same_carrier(detections, before)


def test_relabel_native_with_class_map_merges_classes_with_one_heading(
    kind: str,
) -> None:
    detections = build(
        kind,
        FORKLIFT,
        class_heading={"forklift": True, "reach_truck": True, "pallet": False},
    )

    result = relabel_by_map(
        detections, {"forklift": "vehicle", "reach_truck": "vehicle"}
    )

    assert header(result)["class_heading"] == {"vehicle": True, "pallet": False}
    assert_native_invariants(result)


def test_relabel_native_with_class_map_still_checks_every_row(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    # The map moves the table entry of `forklift` to `truck` (with a front);
    # the caller gives that name to the pallet, which has none.
    with pytest.raises(RuntimeInputError, match="'truck'"):
        relabel_native(detections, ["truck", "truck"], class_map={"forklift": "truck"})


def test_relabel_native_without_class_map_follows_the_rows_only(kind: str) -> None:
    detections = build(kind, PALLET)

    result = relabel_native(detections, ["box"])
    explicit = relabel_native(detections, ["box"], class_map=None)

    # No row was renamed away from `forklift`: its entry stays.
    assert header(result)["class_heading"] == {"forklift": True, "box": False}
    assert header(explicit)["class_heading"] == {"forklift": True, "box": False}
    # Without a map, a row may take the name of a class that has no row.
    swapped = relabel_native(build(kind, FORKLIFT, PALLET), ["pallet", "forklift"])
    assert header(swapped)["class_heading"] == {"pallet": True, "forklift": False}


def test_relabel_native_with_class_map_drops_stale_tensor_class_names() -> None:
    detections = build("tensor", PALLET)
    # Entries for classes that no row holds, as a filtered prediction has.
    detections.image_metadata["class_names"].update({0: "forklift", 9: "crate"})
    class_map = {"forklift": "truck", "pallet": "box"}

    with_map = relabel_native(
        detections, ["box"], new_class_ids=[1024], class_map=class_map
    )
    without_map = relabel_native(detections, ["box"], new_class_ids=[1024])

    # `forklift` is renamed and no row holds id 0: the entry would name a class
    # that the table no longer lists. The entry of the other class stays.
    assert with_map.image_metadata["class_heading"] == {"truck": True, "box": False}
    assert with_map.image_metadata["class_names"] == {9: "crate", 1024: "box"}
    assert without_map.image_metadata["class_names"] == {
        0: "forklift",
        9: "crate",
        1024: "box",
    }


def test_relabel_native_rejects_wrong_lengths_and_a_missing_class_table(
    kind: str,
) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    with pytest.raises(ValueError, match="Expected 2 class names; got 1"):
        relabel_native(detections, ["truck"])
    with pytest.raises(ValueError, match="Expected 2 class ids; got 3"):
        relabel_native(detections, ["truck", "pallet"], new_class_ids=[1, 2, 3])
    del header(detections)["class_heading"]
    with pytest.raises(ValueError, match="class_heading metadata is required"):
        relabel_native(detections, ["truck", "pallet"])


# ------------------------------------------------------------- invariants

_INVARIANTS_COPIES = (
    "workflows/tests/unit_tests/core_steps/_oriented_invariants.py",
    "tests/workflows/integration_tests/execution/_oriented_invariants.py",
)


def test_no_production_module_names_the_invariants_check() -> None:
    # Maintainer decision (2026-12-30): `assert_native_invariants` is test
    # code only. No file of the package may hold or mention it.
    package = Path(roboflow_workflows.__file__).resolve().parent
    files = [
        path
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    assert any(path.name == "oriented.py" for path in files)

    offenders = [
        str(path.relative_to(package))
        for path in files
        if b"assert_native_invariants" in path.read_bytes()
    ]

    assert offenders == []


def test_the_two_copies_of_the_invariants_check_are_identical() -> None:
    # The two test trees cannot import each other, so each holds a copy.
    repository = Path(__file__).resolve().parents[4]
    first, second = (repository / path for path in _INVARIANTS_COPIES)
    assert first.samefile(inspect.getsourcefile(assert_native_invariants))
    if not second.parent.is_dir():
        pytest.skip(f"{_INVARIANTS_COPIES[1]}: this tree is not present")

    assert second.is_file(), f"{_INVARIANTS_COPIES[1]} is missing"
    assert first.read_bytes() == second.read_bytes()


def test_assert_native_invariants_accepts_what_the_producers_emit(kind: str) -> None:
    for detections in (
        build(kind, FORKLIFT, PALLET),
        build(kind),
        with_host_mirror(build("tensor", FORKLIFT, PALLET)),
    ):
        assert_native_invariants(detections)


def test_assert_native_invariants_rejects_what_is_not_a_native_carrier() -> None:
    for value in (sv.Detections.empty(), None, {"task_type": "object-detection"}):
        with pytest.raises(AssertionError, match="not a native oriented"):
            assert_native_invariants(value)


def break_header_flag(detections: Any) -> None:
    header(detections)[oriented.NATIVE_OBB] = 1


def break_class_heading(detections: Any) -> None:
    del header(detections)["class_heading"]


def break_image_dimensions(detections: Any) -> None:
    del header(detections)["image_dimensions"]


def break_bounds(detections: Any) -> None:
    detections.xyxy = detections.xyxy + 5.0


def drop_prediction_type(detections: Any) -> None:
    # The NumPy carrier states it per row; the tensor carrier in its header.
    stated = getattr(detections, "data", None) or detections.image_metadata
    del stated["prediction_type"]


def break_heading(detections: Any) -> None:
    header(detections)["class_heading"]["forklift"] = False


def break_corners(detections: Any) -> None:
    if isinstance(detections, sv.Detections):
        del detections.data[CORNERS]
    else:
        del detections.bboxes_metadata[0][CORNERS]


def collapse_a_box(detections: Any) -> None:
    flat = grow_obb(native_corners(detections), -500, 0)
    if isinstance(detections, sv.Detections):
        detections.data[CORNERS] = flat
        detections.xyxy = corners_to_xyxy(flat)
    else:
        for entry, corners in zip(detections.bboxes_metadata, flat):
            entry[CORNERS] = corners
        detections.xyxy = torch.as_tensor(corners_to_xyxy(flat))


@pytest.mark.parametrize(
    "damage, message",
    [
        (break_header_flag, "header `native_obb` is not True"),
        (break_class_heading, "header `class_heading` is not a dict"),
        (break_image_dimensions, "header `image_dimensions` is missing"),
        (break_bounds, "`xyxy` differs from the upright bounds"),
        (break_heading, "row 0: `heading` is True but `class_heading`"),
        (break_corners, "rows cannot be read"),
        (drop_prediction_type, "does not state `prediction_type`"),
        (collapse_a_box, "does not serialize and read back"),
    ],
)
def test_assert_native_invariants_names_the_broken_rule(
    kind: str, damage: Callable[[Any], None], message: str
) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    damage(detections)

    with pytest.raises(AssertionError, match=message):
        assert_native_invariants(detections)


@pytest.mark.parametrize("key", [HOST_XYXY_KEY, HOST_CLASS_ID_KEY])
def test_assert_native_invariants_reports_a_stale_host_mirror(key: str) -> None:
    detections = with_host_mirror(build("tensor", FORKLIFT, PALLET))
    stale = {HOST_XYXY_KEY: [0.0, 0.0, 1.0, 1.0], HOST_CLASS_ID_KEY: 5}

    detections.bboxes_metadata[1][key] = stale[key]

    with pytest.raises(AssertionError, match="row 1: stale host mirror"):
        assert_native_invariants(detections)


def test_assert_native_invariants_lists_every_broken_rule(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)
    break_bounds(detections)
    break_heading(detections)

    with pytest.raises(AssertionError) as error:
        assert_native_invariants(detections)

    assert "upright bounds" in str(error.value)
    assert "row 0: `heading`" in str(error.value)


# -------------------------------------------------- helpers used together


def test_a_block_can_move_grow_relabel_and_empty_a_prediction(kind: str) -> None:
    detections = build(kind, FORKLIFT, PALLET)

    corners = grow_obb(translate_obb(native_corners(detections), 12, -7), 10, 4)
    moved = replace_native_corners(detections, corners)
    renamed = relabel_native(moved, ["truck", "pallet"], new_class_ids=[3, 1])
    nothing = empty_native_like(renamed)

    assert rows(renamed) == [
        ("truck", 3, True, [212.0, 143.0, 130.0, 44.0, round(math.radians(30), 6)]),
        ("pallet", 1, False, [102.0, 53.0, 70.0, 34.0, round(math.radians(-20), 6)]),
    ]
    for result in (moved, renamed, nothing):
        assert type(result) is type(detections)
        assert_native_invariants(result)
    assert header(nothing)["class_heading"] == {"truck": True, "pallet": False}
    # The same steps give the same serialized result on both carriers.
    other = build("tensor" if kind == "numpy" else "numpy", FORKLIFT, PALLET)
    other = relabel_native(
        replace_native_corners(other, corners),
        ["truck", "pallet"],
        new_class_ids=[3, 1],
    )
    assert serialise_native_obb(other) == serialise_native_obb(renamed)
