"""Native OBB Workflow transport. Ordered corners carry the front through warps.

Inside a Workflow the first edge points along the native positive width/front
axis. Perspective/anisotropic warps retain that order as quadrilaterals; they
are never silently refitted into native rectangle annotations.
"""

import math
from copy import deepcopy
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from uuid import uuid4

import cv2
import numpy as np
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.oriented_geometry import (
    _as_corners,
    corners_to_xyxy,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    AREA_CONVERTED_KEY_IN_INFERENCE_RESPONSE,
    AREA_CONVERTED_KEY_IN_SV_DETECTIONS,
    AREA_KEY_IN_INFERENCE_RESPONSE,
    AREA_KEY_IN_SV_DETECTIONS,
    CLASS_NAME_KEY,
    DETECTED_CODE_KEY,
    INFERENCE_ID_KEY,
    NEAREST_TARGET_DISTANCE_KEY,
    PATH_DEVIATION_KEY_IN_INFERENCE_RESPONSE,
    PATH_DEVIATION_KEY_IN_SV_DETECTIONS,
    PERSPECTIVE_TRANSFORM_KEY,
    PREDICTION_TYPE_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    SMOOTHED_SPEED_KEY_IN_INFERENCE_RESPONSE,
    SMOOTHED_SPEED_KEY_IN_SV_DETECTIONS,
    SMOOTHED_VELOCITY_KEY_IN_INFERENCE_RESPONSE,
    SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS,
    SPEED_KEY_IN_INFERENCE_RESPONSE,
    SPEED_KEY_IN_SV_DETECTIONS,
    TIME_IN_ZONE_KEY_IN_INFERENCE_RESPONSE,
    TIME_IN_ZONE_KEY_IN_SV_DETECTIONS,
    TRACKER_ID_KEY,
    VELOCITY_KEY_IN_INFERENCE_RESPONSE,
    VELOCITY_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import (
    WorkflowImageData,
    compose_perspective_transform,
)

NATIVE_OBB = "native_obb"
# Prediction type and inference id (maintainer decision D3b, 2026-12-30).
# Oriented detections built by this module state both, as ordinary ones do:
# * a NumPy carrier, per row, in the data columns `prediction_type` and
#   `inference_id`. Never in its header: `sv.Detections.merge` needs equal
#   headers, and two predictions have two inference ids;
# * a tensor carrier, per row as well, and once per image in its header. A
#   carrier without rows has no row to take the id from, so its header states
#   the type only. The header id is the id of the first row when the carrier
#   is built, and a block that removes rows keeps the header. So a block that
#   needs the inference of a row reads the row (the tensor siblings of Custom
#   Metadata and Model Monitoring Inference Aggregator do);
# * a prediction without an inference id (a VLM answer, a workflow input
#   without one, a carrier built outside this module) gets a fresh uuid4, as
#   the outputs of the VLM detection formatters do. Every carrier then has the
#   same columns, which `sv.Detections.merge` requires;
# * `serialise_native_obb` writes neither, as for ordinary detections.
# Accepted regression: a carrier built without the two columns outside this
# module no longer merges directly with one built here (Detections Stitch v1,
# Detections Consensus v1). `_native_obb_to_sv` adds the columns, so workflow
# inputs and Detections Combine keep working for such a carrier.
NATIVE_OBB_PREDICTION_TYPE = "oriented-object-detection"
_MAX_TRANSFORM_COEFFICIENT = 1e12
UNPROJECTABLE_FRAME_ID_KEY = "_native_obb_unprojectable_frame_id"
CORNERS = "xyxyxyxy"
_NATIVE_FRAME_KEYS = (
    "image_dimensions",
    "parent_id",
    "parent_coordinates",
    "parent_dimensions",
    "root_parent_id",
    "root_parent_coordinates",
    "root_parent_dimensions",
    "scaling_relative_to_parent",
    "scaling_relative_to_root_parent",
)


def _plain(value: Any) -> Any:
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value


# Optional values that blocks add to a row: a tracker id and the data values
# listed below. Oriented detections hold them where ordinary detections do:
# * a NumPy carrier in `tracker_id` and in data columns;
# * a tensor carrier in its per-row entries.
# `serialise_native_obb` writes them under the keys and with the value types of
# `serialise_sv_detections`, after the fields it always wrote, and only in a
# row that has the value. `native_obb_from_inference` reads them back.
# `None` means "this row has no value". One exception: the `None` of
# `nearest_target_distance` means "no target" and is written as null, as for
# ordinary detections. So a response states `nearest_target_distance` in every
# row or in none: `native_obb_from_inference` refuses one that states it in
# some rows only, because it could not tell "no key" from null afterwards.
# A response also states `velocity` and `smoothed_velocity` in every row or in
# none: a NumPy column of vectors cannot hold "no value" for one row, so the
# blocks that read it (Property Definition, Detections Filter) would take the
# row as having one.
# A carrier states `tracker_id` in every row or in none as well, as ordinary
# detections do: the tracking blocks only check whether a carrier has tracker
# ids. `native_obb_from_inference` does not refuse a response that states
# `tracker_id` in some rows only. It reads such a response without tracker
# ids, as the reader of ordinary detections does.
# Not written, as before:
# * `points`, `polygon`, `rect`/`width`/`height`/`angle` and `keypoints`: they
#   describe a mask or keypoints, which oriented detections do not have;
# * `parent_origin`, `root_parent_id` and `root_parent_origin`: this response
#   states the lineage in `original_image` and `perspective_transform`.
# Each entry: (key on the carrier, key in the response, value in the response).
_OPTIONAL_ROW_FIELDS = (
    (
        PATH_DEVIATION_KEY_IN_SV_DETECTIONS,
        PATH_DEVIATION_KEY_IN_INFERENCE_RESPONSE,
        _plain,
    ),
    (TIME_IN_ZONE_KEY_IN_SV_DETECTIONS, TIME_IN_ZONE_KEY_IN_INFERENCE_RESPONSE, _plain),
    (DETECTED_CODE_KEY, DETECTED_CODE_KEY, _plain),
    (VELOCITY_KEY_IN_SV_DETECTIONS, VELOCITY_KEY_IN_INFERENCE_RESPONSE, _plain),
    (SPEED_KEY_IN_SV_DETECTIONS, SPEED_KEY_IN_INFERENCE_RESPONSE, float),
    (
        SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS,
        SMOOTHED_VELOCITY_KEY_IN_INFERENCE_RESPONSE,
        _plain,
    ),
    (
        SMOOTHED_SPEED_KEY_IN_SV_DETECTIONS,
        SMOOTHED_SPEED_KEY_IN_INFERENCE_RESPONSE,
        float,
    ),
    (AREA_KEY_IN_SV_DETECTIONS, AREA_KEY_IN_INFERENCE_RESPONSE, float),
    (
        AREA_CONVERTED_KEY_IN_SV_DETECTIONS,
        AREA_CONVERTED_KEY_IN_INFERENCE_RESPONSE,
        float,
    ),
    (NEAREST_TARGET_DISTANCE_KEY, NEAREST_TARGET_DISTANCE_KEY, float),
)
# The detection a row was made from. A block that makes one output row from
# one input row and gives it a new detection id (Detection Offset v2) states
# the previous detection id of the row under this key: a data column on a
# NumPy carrier, a per-row entry on a tensor carrier.
# `serialise_native_obb` writes the value as the `parent_id` of the row, as
# the JSON of ordinary detections does. A row without the value keeps the
# parent of the image frame there, as before.
# It is a value of its own because the per-row `parent_id` cannot hold it: the
# header owns the image frame, so every conversion writes the frame parent to
# that column (see `_native_obb_in_frame`), and Detections Consensus compares
# the frame parent of its inputs there.
# Like the optional values above, a row either has the value or holds `None`.
SOURCE_DETECTION_ID_KEY = "source_detection_id"
# Top-level key of a Workflow response: the parent of the image frame. The
# rows that state a source detection write it as their `parent_id`, so the
# frame parent has no place in them. `serialise_native_obb` writes the key only
# when a row states a source detection; every other response is what it was.
# It also leaves the key out when the first row names the frame parent and a
# row states that parent as its source: that is a response read without the key.
# `native_obb_from_inference` reads the frame parent from the key and the
# source detections from the rows. A response without the key is read as
# before: the frame parent is the `parent_id` of the first row.
FRAME_PARENT_ID_KEY = "frame_parent_id"
# Header mark of a NumPy carrier whose rows can state a source detection.
# `sv.Detections.merge` needs equal columns, so `_native_obb_in_frame` gives a
# carrier that joins such a frame the column, holding `None`.
_ROWS_STATE_SOURCE_DETECTION_KEY = "_native_obb_rows_state_source_detection"
_OPTIONAL_ROW_KEYS = tuple(key for key, _, _ in _OPTIONAL_ROW_FIELDS) + (
    SOURCE_DETECTION_ID_KEY,
)


def _vector_length(value: Any) -> Optional[int]:
    """Return the length of a flat sequence of scalars, ``None`` for other values."""
    if isinstance(value, np.ndarray):
        return len(value) if value.ndim == 1 else None
    if isinstance(value, (list, tuple)) and not any(
        isinstance(cell, (list, tuple, np.ndarray)) for cell in value
    ):
        return len(value)
    return None


def _optional_column(values: List[Any]) -> np.ndarray:
    """Build one column of optional values; a row without a value holds ``None``.

    Vector values (``velocity``, ``smoothed_velocity``) keep their second
    dimension when some rows have no value: such a row holds ``None`` in every
    cell. ``sv.Detections.merge`` can then join the column with a column that
    has a value in every row.
    """
    if all(value is not None for value in values):
        return np.asarray(values)
    lengths = {_vector_length(value) for value in values if value is not None}
    length = lengths.pop() if len(lengths) == 1 else None
    shape = (len(values), length) if length else len(values)
    column = np.full(shape, None, dtype=object)
    for index, value in enumerate(values):
        if value is not None:
            column[index] = value
    return column


def _is_vector_without_value(value: Any) -> bool:
    """Tell whether a row of a vector column holds ``None`` in every cell."""
    return (
        isinstance(value, np.ndarray)
        and value.dtype == object
        and value.size > 0
        and all(cell is None for cell in value.flat)
    )


def _optional_row_values(detections: Any) -> list:
    """Read the optional values of every row of either carrier, one dict per row."""
    if isinstance(detections, sv.Detections):
        columns = {
            key: detections.data[key]
            for key in _OPTIONAL_ROW_KEYS
            if key in detections.data
        }
        if detections.tracker_id is not None:
            columns[TRACKER_ID_KEY] = detections.tracker_id
        rows = [
            {
                key: column[index]
                for key, column in columns.items()
                if not _is_vector_without_value(column[index])
            }
            for index in range(len(detections))
        ]
    else:
        rows = [
            {
                key: entry[key]
                for key in (TRACKER_ID_KEY,) + _OPTIONAL_ROW_KEYS
                if key in entry
            }
            for entry in detections.bboxes_metadata or []
        ]
    return [
        {
            key: value
            for key, value in row.items()
            if value is not None or key == NEAREST_TARGET_DISTANCE_KEY
        }
        for row in rows
    ]


def is_native_obb(detections: object, *, include_wire_format: bool = False) -> bool:
    """Identify native oriented detections, including empty predictions.

    Args:
        detections: A value that may carry native oriented detections.
        include_wire_format: Also recognize response dictionaries by their task type.

    Returns:
        Whether the value carries native oriented detections.
    """
    if isinstance(detections, dict):
        return (
            include_wire_format
            and detections.get("task_type") == "oriented-object-detection"
        )

    if isinstance(detections, sv.Detections):
        return bool(
            detections.metadata.get(NATIVE_OBB)
            or np.any(detections.data.get(NATIVE_OBB, False))
        )

    from inference_models.models.base.instance_segmentation import InstanceDetections
    from inference_models.models.base.object_detection import Detections

    return isinstance(detections, (Detections, InstanceDetections)) and (
        bool((detections.image_metadata or {}).get(NATIVE_OBB))
        or any(
            (row or {}).get(NATIVE_OBB, False)
            for row in (detections.bboxes_metadata or [])
        )
    )


def _corners(obb):
    cx, cy, w, h, angle = obb
    c, s = math.cos(angle), math.sin(angle)
    local = np.array(
        [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]
    )
    return local @ np.array([[c, s], [-s, c]]) + [cx, cy]


def _rectangle(corners):
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Malformed native OBB ordered corners")
    edges = np.roll(corners, -1, axis=0) - corners
    next_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if not (np.all(turns > 0) or np.all(turns < 0)):
        raise ValueError(
            "Native OBB corners must form a nondegenerate convex footprint"
        )
    u, v = corners[1] - corners[0], corners[3] - corners[0]
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    if w <= 0 or h <= 0:
        raise ValueError("Native OBB cannot have a zero side")
    if (
        not np.allclose(
            corners[0] + corners[2], corners[1] + corners[3], atol=1e-5, rtol=1e-6
        )
        or abs(np.dot(u, v)) > 1e-6 * w * h
    ):
        return None
    center = corners.mean(0)
    return [
        float(center[0]),
        float(center[1]),
        float(w),
        float(h),
        math.atan2(u[1], u[0]),
    ]


def native_obb_from_inference(response):
    """Parse native tuples or ordered Workflow quadrilaterals without an AABB cast.

    A response that states ``frame_parent_id`` gets that value as the parent
    of its image frame; a row whose ``parent_id`` differs from it states the
    detection it was made from (``SOURCE_DETECTION_ID_KEY``). Without the key
    the parent of the image frame is the ``parent_id`` of the first row.

    Args:
        response: Native inference response dict, including image dimensions.

    Returns:
        Supervision transport with float ordered corners and class/front metadata.

    Raises:
        ValueError: If geometry, direction, class semantics or identity are absent.
    """
    if response.get("task_type") != "oriented-object-detection":
        raise ValueError("Native OBB task identity is required")
    rows = response["predictions"]
    names, ids, confidences, corners, headings, detection_ids = [], [], [], [], [], []
    class_heading = response["class_heading"]
    if not isinstance(class_heading, dict) or any(
        type(value) is not bool for value in class_heading.values()
    ):
        raise ValueError("Native OBB requires frozen boolean class semantics")
    for row in rows:
        name = row["class"]
        if (
            type(row.get("heading")) is not bool
            or class_heading.get(name) is not row["heading"]
        ):
            raise ValueError("Native OBB heading must match frozen class semantics")
        if "obb" in row:
            obb = np.asarray(row["obb"], dtype=float)
            if obb.shape != (5,) or not np.isfinite(obb).all() or (obb[2:4] <= 0).any():
                raise ValueError("Malformed native OBB geometry")
            polygon = _corners(obb)
        elif row.get("geometry_type") == "quadrilateral":
            polygon = np.asarray(row["corners"], dtype=float)
            _rectangle(polygon)
        else:
            raise ValueError("Native geometry is required")
        if not isinstance(row.get("detection_id"), str) or not row["detection_id"]:
            raise ValueError("Native OBB detection identity is required")
        names.append(name)
        ids.append(row["class_id"])
        confidences.append(row["confidence"])
        corners.append(polygon)
        headings.append(row["heading"])
        detection_ids.append(row["detection_id"])
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 4, 2)
    if not np.isfinite(confidences).all() or any(
        not 0 <= value <= 1 for value in confidences
    ):
        raise ValueError("Native OBB confidence must be finite and in [0,1]")
    bounds = (
        np.concatenate((corners.min(1), corners.max(1)), axis=1)
        if rows
        else np.empty((0, 4))
    )
    height, width = response["image"]["height"], response["image"]["width"]
    inference_id = str(response.get(INFERENCE_ID_KEY) or uuid4())
    parent_ids = [row.get("parent_id") for row in rows]
    if any(value is not None for value in parent_ids) and any(
        not isinstance(value, str) or not value for value in parent_ids
    ):
        raise ValueError("Native OBB parent identity must be provided for every row")
    frame_parent_id = response.get(FRAME_PARENT_ID_KEY)
    if frame_parent_id is not None and (
        not isinstance(frame_parent_id, str) or not frame_parent_id
    ):
        raise ValueError("Native OBB frame_parent_id must be a non-empty string")

    result = sv.Detections(
        xyxy=bounds,
        class_id=np.asarray(ids, dtype=int),
        confidence=np.asarray(confidences, dtype=float),
        data={
            CORNERS: corners,
            "heading": np.asarray(headings, dtype=bool),
            "class_name": np.asarray(names, dtype=str),
            "detection_id": np.asarray(detection_ids, dtype=str),
            NATIVE_OBB: np.ones(len(rows), dtype=bool),
            "image_dimensions": np.tile([height, width], (len(rows), 1)),
            PREDICTION_TYPE_KEY: np.asarray(
                [NATIVE_OBB_PREDICTION_TYPE] * len(rows), dtype=str
            ),
            INFERENCE_ID_KEY: np.asarray([inference_id] * len(rows), dtype=str),
        },
        metadata={
            NATIVE_OBB: True,
            "class_heading": dict(class_heading),
            "image_dimensions": [height, width],
        },
    )
    if rows and frame_parent_id is not None:
        # The response states the parent of the image frame itself. A row that
        # names another parent names the detection it was made from.
        result.data["parent_id"] = np.asarray([frame_parent_id] * len(rows), dtype=str)
        sources = [
            None if value in (None, frame_parent_id) else value for value in parent_ids
        ]
        if any(value is not None for value in sources):
            result.data[SOURCE_DETECTION_ID_KEY] = _optional_column(sources)
    elif parent_ids and all(parent_ids):
        # The parent of the image frame is read as before: `_native_obb_to_sv`
        # takes it from the first row. Rows that name different parents also
        # state them as the source detection of each row.
        result.data["parent_id"] = np.asarray(parent_ids, dtype=str)
        if len(set(parent_ids)) > 1:
            result.data[SOURCE_DETECTION_ID_KEY] = np.asarray(parent_ids, dtype=str)
    tracker_ids = [row.get(TRACKER_ID_KEY) for row in rows]
    # Tracker ids are kept only when every row states one (see
    # `_OPTIONAL_ROW_FIELDS`).
    if rows and all(value is not None for value in tracker_ids):
        result.tracker_id = np.asarray(tracker_ids)
    stated = [NEAREST_TARGET_DISTANCE_KEY in row for row in rows]
    if any(stated) and not all(stated):
        raise ValueError(
            "Native OBB nearest_target_distance must be provided for every row"
        )
    for carrier_key, response_key, _ in _OPTIONAL_ROW_FIELDS:
        values = [row.get(response_key) for row in rows]
        if (
            carrier_key
            in (VELOCITY_KEY_IN_SV_DETECTIONS, SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS)
            and len({value is None for value in values}) == 2
        ):
            raise ValueError(
                f"Native OBB {response_key} must be provided for every row"
            )
        if any(value is not None for value in values) or (
            carrier_key == NEAREST_TARGET_DISTANCE_KEY
            and any(response_key in row for row in rows)
        ):
            result.data[carrier_key] = _optional_column(values)

    perspective = response.get(PERSPECTIVE_TRANSFORM_KEY)
    if PERSPECTIVE_TRANSFORM_KEY in response and perspective is None:
        result.metadata[PERSPECTIVE_TRANSFORM_KEY] = None
        result.metadata[UNPROJECTABLE_FRAME_ID_KEY] = str(uuid4())
    elif perspective is not None:
        coefficients = np.asarray(perspective, dtype=np.float64)
        if coefficients.shape != (9,) or not np.isfinite(coefficients).all():
            raise ValueError("perspective_transform must contain nine finite numbers.")

        # Bound both the uploaded values and the scale used for subsequent warps.
        if np.max(np.abs(coefficients)) > _MAX_TRANSFORM_COEFFICIENT:
            raise ValueError(
                "perspective_transform coefficients exceed the magnitude limit."
            )

        transform = compose_perspective_transform(
            coefficients.reshape(3, 3), previous=None
        )
        if np.max(np.abs(transform)) > _MAX_TRANSFORM_COEFFICIENT:
            raise ValueError(
                "Normalized perspective_transform exceeds the magnitude limit."
            )

        # Normalization can underflow a coefficient. Check the matrix we return.
        # A one-pixel perspective output can be singular and still carry zero boxes.
        if rows and any(
            np.linalg.slogdet(np.asarray(matrix).reshape(3, 3))[0] not in (-1, 1)
            for matrix in (coefficients, transform)
        ):
            raise ValueError("perspective_transform must be invertible.")
        result.metadata[PERSPECTIVE_TRANSFORM_KEY] = transform
        original = response.get("original_image")
        if original is not None:
            if not isinstance(original, dict) or any(
                type(original.get(key)) is not int or original[key] <= 0
                for key in ("width", "height")
            ):
                raise ValueError(
                    "original_image.width and original_image.height must be positive integers."
                )
            result.metadata["original_image"] = {
                key: original[key] for key in ("width", "height")
            }

    result = _native_obb_to_sv(result)
    return result


def serialise_native_obb(detections):
    """Serialize a native Workflow result from its current ordered corners.

    Args:
        detections: Native supervision transport after transformations/selection.

    Returns:
        Native response with the source mapping for crop-local coordinates.
        Nonrectangular warps explicitly emit quadrilaterals. A row also holds
        the optional values a block added to it (see ``_OPTIONAL_ROW_FIELDS``).
        The ``parent_id`` of a row is the parent of the image frame, or the
        source detection that a block stated for the row
        (``SOURCE_DETECTION_ID_KEY``). When a row states a source detection,
        the response also holds the parent of the image frame under
        ``frame_parent_id``; otherwise it has no such key. It has no such key
        either when the first row names the parent of the image frame and a
        row states that parent as its source detection.

    Raises:
        ValueError: If front metadata or geometry has been dropped.
    """
    source = detections
    detections = _native_obb_to_sv(source)
    # Read from the carrier as it came in. A tensor carrier can hold a value in
    # some rows only; its NumPy copy holds `None` in the other rows, which for
    # `nearest_target_distance` would read as "no target".
    optional = _optional_row_values(source)
    rows = []
    if not isinstance(detections.metadata.get("class_heading"), dict):
        raise ValueError("Native OBB frozen class_heading metadata is required")
    class_heading = dict(detections.metadata["class_heading"])
    for i in range(len(detections)):
        data = detections.data
        if CORNERS not in data or "heading" not in data:
            raise ValueError("Native OBB corners and heading are required")
        corners = np.asarray(data[CORNERS][i], dtype=np.float64)
        rectangle = _rectangle(corners)
        name = str(data["class_name"][i])
        if not isinstance(data["heading"][i], (bool, np.bool_)):
            raise ValueError("Native OBB heading must be boolean")
        heading = bool(data["heading"][i])
        if name in class_heading and class_heading[name] != heading:
            raise ValueError("Conflicting native class heading semantics")
        class_heading[name] = heading
        row = {
            "class": name,
            "class_id": int(detections.class_id[i]),
            "confidence": float(detections.confidence[i]),
            "heading": heading,
            "detection_id": str(data["detection_id"][i]),
        }
        if rectangle is None:
            row.update(geometry_type="quadrilateral", corners=corners.tolist())
        else:
            row["obb"] = rectangle
        if SOURCE_DETECTION_ID_KEY in optional[i]:
            row["parent_id"] = str(optional[i][SOURCE_DETECTION_ID_KEY])
        elif "parent_id" in data:
            row["parent_id"] = str(data["parent_id"][i])
        if TRACKER_ID_KEY in optional[i]:
            row[TRACKER_ID_KEY] = int(optional[i][TRACKER_ID_KEY])
        for carrier_key, response_key, convert in _OPTIONAL_ROW_FIELDS:
            if carrier_key in optional[i]:
                value = optional[i][carrier_key]
                row[response_key] = None if value is None else convert(value)
        rows.append(row)
    dimensions = detections.metadata.get("image_dimensions")
    if dimensions is None:
        raise ValueError("Native OBB image dimensions are required")
    result = {
        "predictions": rows,
        "image": {"height": int(dimensions[0]), "width": int(dimensions[1])},
        "task_type": "oriented-object-detection",
        "class_heading": class_heading,
    }
    if "parent_id" in detections.metadata and any(
        SOURCE_DETECTION_ID_KEY in values for values in optional
    ):
        frame_parent_id = str(detections.metadata["parent_id"])
        # A response read without the key has its frame parent in the first
        # row and as the source of a row (see `native_obb_from_inference`).
        # It stays without the key: with it, that row would lose its source.
        if rows[0].get("parent_id") != frame_parent_id or all(
            SOURCE_DETECTION_ID_KEY not in values
            or str(values[SOURCE_DETECTION_ID_KEY]) != frame_parent_id
            for values in optional
        ):
            result[FRAME_PARENT_ID_KEY] = frame_parent_id
    if "original_image" in detections.metadata:
        result["original_image"] = dict(detections.metadata["original_image"])
    if PERSPECTIVE_TRANSFORM_KEY in detections.metadata:
        perspective = detections.metadata[PERSPECTIVE_TRANSFORM_KEY]
        result[PERSPECTIVE_TRANSFORM_KEY] = (
            None if perspective is None else list(perspective)
        )
    elif ROOT_PARENT_DIMENSIONS_KEY in detections.metadata:
        # A crop at (0, 0) still needs its source size when replayed from JSON.
        original = _original_image(detections.metadata)
        if original != result["image"] or any(
            detections.metadata.get(ROOT_PARENT_COORDINATES_KEY, ())
        ):
            result["original_image"] = original
            result[PERSPECTIVE_TRANSFORM_KEY] = list(
                _source_projection(detections.metadata)
            )

    return result


def deserialize_native_obb(parameter, detections):
    """Deserialize a native Workflow input.

    Args:
        parameter: Workflow parameter name.
        detections: Native response dict or supervision transport.

    Returns:
        Validated native supervision transport.
    """
    from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION

    result = (
        native_obb_from_inference(detections)
        if isinstance(detections, dict)
        else _native_obb_to_sv(detections)
    )
    if isinstance(detections, dict):
        # Match ordinary prediction inputs, importing lazily to avoid the
        # deserializer registry's dependency on this module.
        from roboflow_workflows.core_steps.common.deserializers import (
            _attach_parent_coordinates_and_dimensions,
        )

        rows = detections["predictions"]
        for prefix in ("parent", "root_parent"):
            key = f"{prefix}_id"
            result.data.setdefault(
                key, np.asarray([row.get(key, parameter) for row in rows], dtype=str)
            )
            _attach_parent_coordinates_and_dimensions(
                parameter=parameter,
                raw_detections=rows,
                parsed_detections=result,
                origin_key=f"{prefix}_origin",
                coordinates_key=f"{prefix}_coordinates",
                dimensions_key=f"{prefix}_dimensions",
            )
    result = _native_obb_to_sv(result)
    serialise_native_obb(result)
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        result = native_obb_to_tensor(result)
    else:
        # Header copies come from a tensor carrier; a NumPy carrier has none.
        for key in (PREDICTION_TYPE_KEY, INFERENCE_ID_KEY):
            result.metadata.pop(key, None)
    return result


def annotate_native_obb(image, detections, *, thickness=2):
    """Draw each current footprint and the designated front edge.

    Args:
        image: BGR uint8 HWC image, modified in place.
        detections: Native transport.
        thickness: Line width in pixels.

    Returns:
        Annotated input image.
    """
    if not len(detections):
        return image

    for i, corners in enumerate(detections.data[CORNERS]):
        points = np.rint(corners).astype(np.int32)
        cv2.polylines(image, [points], True, (251, 81, 163), thickness)
        if detections.data["heading"][i]:
            cv2.line(
                image, tuple(points[1]), tuple(points[2]), (51, 182, 255), thickness + 1
            )
    return image


def native_obb_to_tensor(detections):
    """Convert native corner transport to the standard tensor detection carrier.

    Args:
        detections: Native supervision detections with image/crop lineage.

    Returns:
        Tensor detections; ordered corners and heading remain per-row metadata.
        A tracker id becomes the per-row ``tracker_id`` entry. A row gets no
        entry for an optional value it does not have.
    """
    import torch

    from inference_models.models.base.object_detection import Detections

    detections = _native_obb_to_sv(detections)
    metadata = dict(detections.metadata)
    # Once per image in the header as well; a value it already states is kept.
    metadata.setdefault(PREDICTION_TYPE_KEY, NATIVE_OBB_PREDICTION_TYPE)
    if len(detections):
        metadata.setdefault(INFERENCE_ID_KEY, str(detections.data[INFERENCE_ID_KEY][0]))
    metadata["class_names"] = (
        {
            int(c): str(n)
            for c, n in zip(detections.class_id, detections.data["class_name"])
        }
        if len(detections)
        else {}
    )
    optional = _optional_row_values(detections)
    entries = [
        {
            key: value[i]
            for key, value in detections.data.items()
            if key not in _OPTIONAL_ROW_KEYS or key in optional[i]
        }
        for i in range(len(detections))
    ]
    for entry, values in zip(entries, optional):
        if TRACKER_ID_KEY in values:
            entry[TRACKER_ID_KEY] = _plain(values[TRACKER_ID_KEY])
        # A vector value from a column where some rows have none is an object
        # array, which a JSON encoder refuses. The entry holds a list.
        for key, value in values.items():
            if isinstance(value, np.ndarray) and value.dtype == object:
                entry[key] = value.tolist()
    result = Detections(
        xyxy=torch.as_tensor(detections.xyxy),
        class_id=torch.as_tensor(detections.class_id),
        confidence=torch.as_tensor(detections.confidence),
        image_metadata=metadata,
        bboxes_metadata=entries,
    )
    return result


def _native_obb_to_sv(detections):
    # A carrier, or a tensor row, that states no type or no inference id gets
    # the oriented type and one id: that of the tensor header, or a fresh one.
    header = getattr(detections, "image_metadata", None) or {}
    stated = {
        PREDICTION_TYPE_KEY: NATIVE_OBB_PREDICTION_TYPE,
        INFERENCE_ID_KEY: str(header.get(INFERENCE_ID_KEY) or uuid4()),
    }
    if isinstance(detections, sv.Detections):
        result = deepcopy(detections)
    else:
        from roboflow_workflows.core_steps.common.tensor_native import HOST_MIRROR_KEYS

        entries = [{**stated, **e} for e in detections.bboxes_metadata or []]
        # Device host mirrors are derived caches, not SV detection columns.
        # Tracker ids go where `sv.Detections` holds them, and only when every
        # row has one: `sv.Detections` states them for every row or for none.
        keys = set().union(*(e.keys() for e in entries))
        keys = keys.difference(HOST_MIRROR_KEYS, (TRACKER_ID_KEY,))
        tracker_ids = [e.get(TRACKER_ID_KEY) for e in entries]
        result = sv.Detections(
            xyxy=detections.xyxy.detach().cpu().numpy(),
            confidence=detections.confidence.detach().cpu().numpy(),
            class_id=detections.class_id.detach().cpu().numpy(),
            tracker_id=(
                np.asarray(tracker_ids)
                if entries and all(value is not None for value in tracker_ids)
                else None
            ),
            data={
                key: (
                    _optional_column([e.get(key) for e in entries])
                    if key in _OPTIONAL_ROW_KEYS
                    else np.asarray([e[key] for e in entries])
                )
                for key in keys
            },
            metadata=deepcopy(detections.image_metadata or {}),
        )
    for key, value in stated.items():
        if key not in result.data:
            result.data[key] = np.asarray([value] * len(result), dtype=str)
    if SOURCE_DETECTION_ID_KEY in result.data:
        result.metadata[_ROWS_STATE_SOURCE_DETECTION_KEY] = True
    # The image header owns the frame. Rows only fill absent boundary fields;
    # compatibility copies must follow the header before further transformations.
    for key in _NATIVE_FRAME_KEYS:
        if key not in result.metadata and len(result) and key in result.data:
            value = result.data[key][0]
            result.metadata[key] = (
                value.tolist() if isinstance(value, np.ndarray) else value
            )
    result = _native_obb_in_frame(result, result.metadata)
    return result


def _native_obb_in_frame(detections, metadata):
    """Project compatibility columns into an already selected image frame."""
    # An empty first source can lack a header ID; keep row identity for consensus.
    data = {
        key: value
        for key, value in detections.data.items()
        if key not in _NATIVE_FRAME_KEYS or (key == "parent_id" and key not in metadata)
    }
    for key in _NATIVE_FRAME_KEYS:
        if key in metadata:
            data[key] = np.asarray([metadata[key]] * len(detections))
    if (
        metadata.get(_ROWS_STATE_SOURCE_DETECTION_KEY)
        and SOURCE_DETECTION_ID_KEY not in data
    ):
        # Another carrier of this frame states source detections. Hold the
        # column as well, so that `sv.Detections.merge` can join the two.
        data[SOURCE_DETECTION_ID_KEY] = np.full(len(detections), None, dtype=object)
    result = replace(detections, data=data, metadata=metadata)
    return result


# Optional values that a response states in every row or in none (see
# `_OPTIONAL_ROW_FIELDS`).
_EVERY_ROW_OR_NONE_KEYS = (
    VELOCITY_KEY_IN_SV_DETECTIONS,
    SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS,
    NEAREST_TARGET_DISTANCE_KEY,
)


def align_native_obb_optional_values(carriers: Sequence[Any]) -> Sequence[Any]:
    """Give NumPy carriers of oriented detections the same optional columns.

    ``sv.Detections.merge`` joins carriers only when all of them hold the same
    data columns and when all or none of them hold tracker ids. Oriented
    detections read from Workflow JSON keep the optional values of their rows
    (the tracker id, ``_OPTIONAL_ROW_FIELDS``, the source detection), so two
    inputs of one block can differ in these columns. Call this function on
    the carriers right before ``sv.Detections.merge``. It makes the columns
    equal:

    * every optional value that a row may lack is kept. A carrier without the
      column gets one that holds ``None`` in every row, the form such a column
      has after ``native_obb_from_inference``;
    * tracker ids are stated for every row or for none. When one carrier has
      no tracker ids, they are removed from the others. No carrier gets
      ``None`` as a tracker id: the tracking blocks only check whether
      ``tracker_id`` is set, and would take ``None`` for one track;
    * ``velocity``, ``smoothed_velocity`` and ``nearest_target_distance`` are
      stated in every row or in none. When one carrier lacks such a column, it
      is removed from the others. No value is made up for a row;
    * when the source detection column is kept, every carrier gets its header
      mark, so the headers stay equal as well.

    Only non-empty NumPy carriers of oriented detections are compared and
    changed: ``sv.Detections.merge`` skips empty carriers, and other detections
    keep the behaviour of ``sv.Detections.merge``. The columns
    ``prediction_type`` and ``inference_id`` are not touched (decision D3b).

    When nothing differs, the given sequence itself is returned and nothing is
    copied. A changed carrier is a new object that shares the arrays of its
    source; no input is modified.

    Args:
        carriers: A sequence of the detections that are about to be merged.

    Returns:
        The given sequence, or a new list with the carriers in the same order.
    """
    native = [
        index
        for index, carrier in enumerate(carriers)
        if isinstance(carrier, sv.Detections)
        and len(carrier)
        and is_native_obb(carrier)
    ]
    if len(native) < 2:
        return carriers

    stated = [
        {key for key in _OPTIONAL_ROW_KEYS if key in carriers[index].data}
        for index in native
    ]
    tracked = [carriers[index].tracker_id is not None for index in native]
    marked = [
        bool(carriers[index].metadata.get(_ROWS_STATE_SOURCE_DETECTION_KEY))
        for index in native
    ]
    if (
        all(keys == stated[0] for keys in stated)
        and len(set(tracked)) == 1
        and len(set(marked)) == 1
    ):
        return carriers

    removed = {
        key
        for key in _EVERY_ROW_OR_NONE_KEYS
        if not all(key in keys for keys in stated)
    }
    kept = set().union(*stated) - removed
    mark = SOURCE_DETECTION_ID_KEY in kept or any(marked)
    result = list(carriers)
    for index, keys, has_tracker_ids, has_mark in zip(native, stated, tracked, marked):
        carrier = carriers[index]
        changes = {}
        if keys != kept:
            data = {
                key: value for key, value in carrier.data.items() if key not in removed
            }
            for key in _OPTIONAL_ROW_KEYS:
                if key in kept and key not in data:
                    data[key] = np.full(len(carrier), None, dtype=object)
            changes["data"] = data
        if has_tracker_ids and not all(tracked):
            changes["tracker_id"] = None
        if mark and not has_mark:
            changes["metadata"] = {
                **carrier.metadata,
                _ROWS_STATE_SOURCE_DETECTION_KEY: True,
            }
        if changes:
            result[index] = replace(carrier, **changes)

    return result


def drop_native_obb_values_stated_in_some_rows(entries: List[dict]) -> None:
    """Remove from tensor rows the values that only some of them state.

    The rows of a tensor carrier are separate dicts, so joined rows can state
    ``tracker_id``, ``velocity``, ``smoothed_velocity`` or
    ``nearest_target_distance`` in some rows only. Workflow JSON and a NumPy
    carrier state each of these values in every row or in none (see
    ``_OPTIONAL_ROW_FIELDS``). Call this function on the joined rows of
    oriented detections: the result holds what
    ``align_native_obb_optional_values`` leaves in NumPy carriers.

    A row states a value when it has the key and the value is not ``None``.
    The ``None`` of ``nearest_target_distance`` means "no target" and counts
    as stated.

    Args:
        entries: The per-row dicts of the joined detections. They are changed
            in place, so pass copies of the input rows.
    """
    for key in (TRACKER_ID_KEY,) + _EVERY_ROW_OR_NONE_KEYS:
        stated = [
            key in entry
            and (entry[key] is not None or key == NEAREST_TARGET_DISTANCE_KEY)
            for entry in entries
        ]
        if any(stated) and not all(stated):
            for entry in entries:
                entry.pop(key, None)


def _move_native_obb_perspective_transform_to_root(
    metadata: dict, *, shift_x: float, shift_y: float, root_scale: float = 1.0
) -> None:
    """Apply the geometry's inverse scale and root offset to its perspective transform."""
    if UNPROJECTABLE_FRAME_ID_KEY in metadata and (
        shift_x or shift_y or root_scale != 1.0
    ):
        metadata[UNPROJECTABLE_FRAME_ID_KEY] = str(uuid4())
    previous = metadata.get(PERSPECTIVE_TRANSFORM_KEY)
    if not metadata.get(NATIVE_OBB) or previous is None:
        return

    scale = 1.0 / root_scale
    transform = np.array(
        [[scale, 0.0, shift_x], [0.0, scale, shift_y], [0.0, 0.0, 1.0]]
    )
    metadata[PERSPECTIVE_TRANSFORM_KEY] = compose_perspective_transform(
        transform, previous=previous
    )


def copy_native_source_projection(metadata: dict, image: WorkflowImageData) -> None:
    """Carry the image's source mapping into native prediction metadata.

    Args:
        metadata: Native prediction header to update.
        image: Image in which the native predictions were computed.
    """
    projection = image.perspective_transform
    if projection is not None and image.projection_root_dimensions is not None:
        height, width = image.projection_root_dimensions
        metadata["original_image"] = {"width": width, "height": height}
    else:
        metadata.pop("original_image", None)
    metadata.pop(UNPROJECTABLE_FRAME_ID_KEY, None)
    if image.unprojectable_frame_id is not None:
        metadata[UNPROJECTABLE_FRAME_ID_KEY] = image.unprojectable_frame_id
    if projection is not None or image.source_projection_unavailable:
        metadata[PERSPECTIVE_TRANSFORM_KEY] = projection
    else:
        metadata.pop(PERSPECTIVE_TRANSFORM_KEY, None)


def _same_projection(a, b) -> bool:
    # A scaled upload can trigger the near-zero pivot fallback for only one
    # matrix. Scale the smaller one up so the absolute tolerance stays strict.
    if a[-1] != b[-1]:
        scale_a, scale_b = np.max(np.abs(a)), np.max(np.abs(b))
        if scale_a == 0 or scale_b == 0:
            return False

        if scale_a < scale_b:
            a = np.multiply(a, scale_b / scale_a)
        elif scale_b < scale_a:
            b = np.multiply(b, scale_a / scale_b)

    # A tie in the largest coefficient can make equivalent normalized
    # homographies differ by a global sign after floating-point rounding.
    return np.allclose(a, b, rtol=1e-9, atol=1e-12) or np.allclose(
        a, np.negative(b), rtol=1e-9, atol=1e-12
    )


def image_with_prediction_projection(
    image: WorkflowImageData, metadata: dict
) -> WorkflowImageData:
    """Restore the source mapping when a Workflow receives pixels and predictions separately.

    Args:
        image: Processed pixels supplied to the transformation block.
        metadata: Prediction header in the same pixel coordinates.

    Returns:
        An image carrying the uploaded mapping, or the original image if it
        already has an equivalent mapping or no mapping was supplied.
    """
    if (
        not metadata.get(NATIVE_OBB)
        or PERSPECTIVE_TRANSFORM_KEY not in metadata
        or image.perspective_transform is not None
        or image.source_projection_unavailable
    ):
        return image
    projection = metadata[PERSPECTIVE_TRANSFORM_KEY]
    original = metadata.get("original_image")
    if projection is not None and original is not None:
        # Replaying a live crop's own translation must not start a new pixel
        # grid. A subsequent Dynamic Crop still belongs to the full image.
        root = image.workflow_root_ancestor_metadata.origin_coordinates
        size = (root.origin_height, root.origin_width)
        if (
            size != image.get_height_and_width()
            and size == (original["height"], original["width"])
            and _same_projection(projection, image.compose_source_transform(np.eye(3)))
        ):
            return image

    return WorkflowImageData.copy_and_replace(
        image,
        perspective_transform=projection,
        projection_root_dimensions=(
            (original["height"], original["width"]) if original else None
        ),
        source_projection_unavailable=projection is None,
    )


def _source_projection(metadata):
    if PERSPECTIVE_TRANSFORM_KEY in metadata:
        return metadata[PERSPECTIVE_TRANSFORM_KEY]
    # Before the first warp the mapping is implicit in the crop offset.
    x, y = metadata.get(ROOT_PARENT_COORDINATES_KEY, (0, 0))
    return compose_perspective_transform(
        np.array([[1.0, 0.0, -x], [0.0, 1.0, -y], [0.0, 0.0, 1.0]]), previous=None
    )


def _original_image(source: dict):
    if PERSPECTIVE_TRANSFORM_KEY in source:
        return source.get("original_image")

    height, width = source.get(ROOT_PARENT_DIMENSIONS_KEY, source["image_dimensions"])
    return {"height": int(height), "width": int(width)}


def set_native_projection(
    metadata: dict,
    source: dict,
    transform: np.ndarray,
    dimensions: list[int],
    *,
    image: WorkflowImageData | None = None,
) -> None:
    """Start a warped canvas, preserving the mapping to the original pixels.

    Args:
        metadata: Destination prediction header to update in place.
        source: Prediction header before the warp.
        transform: Homography from current to destination pixels.
        dimensions: Destination height and width, in that order.
        image: Source of the mapping for predictions supplied in local pixels.
    """
    if (
        image is not None
        and PERSPECTIVE_TRANSFORM_KEY not in source
        and ROOT_PARENT_COORDINATES_KEY not in source
    ):
        # An uploaded prediction can describe only the pixels of the supplied image.
        source = dict(source)
        copy_native_source_projection(source, image)
        if PERSPECTIVE_TRANSFORM_KEY not in source:
            root = image.workflow_root_ancestor_metadata.origin_coordinates
            source[ROOT_PARENT_COORDINATES_KEY] = [root.left_top_x, root.left_top_y]
            source[ROOT_PARENT_DIMENSIONS_KEY] = [root.origin_height, root.origin_width]

    metadata["image_dimensions"] = dimensions
    metadata[ROOT_PARENT_DIMENSIONS_KEY] = dimensions
    metadata[ROOT_PARENT_COORDINATES_KEY] = [0, 0]
    previous = _source_projection(source)
    if previous is None:
        metadata[PERSPECTIVE_TRANSFORM_KEY] = None
        metadata[UNPROJECTABLE_FRAME_ID_KEY] = str(uuid4())
        return
    original = _original_image(source)
    if original is not None:
        metadata["original_image"] = original
    metadata[PERSPECTIVE_TRANSFORM_KEY] = compose_perspective_transform(
        transform, previous=previous
    )


def _combined_native_header(first: dict, second: dict, *, class_heading: dict) -> dict:
    """Keep the first input's lineage and reconcile the shared source dimensions."""
    header = {**first, "class_heading": class_heading}
    if second.get(_ROWS_STATE_SOURCE_DETECTION_KEY):
        header[_ROWS_STATE_SOURCE_DETECTION_KEY] = True
    left, right = _original_image(first), _original_image(second)
    if left and right and left != right:
        # Older crop JSON only reported local dimensions. For matching projections
        # and canvases, use the known source rather than treating that size as a root.
        if first["image_dimensions"] == second["image_dimensions"]:
            for local, known in ((first, second), (second, first)):
                if (
                    ROOT_PARENT_DIMENSIONS_KEY not in local
                    and PERSPECTIVE_TRANSFORM_KEY not in local
                ):
                    header["original_image"] = _original_image(known)
                    header[PERSPECTIVE_TRANSFORM_KEY] = _source_projection(known)
                    return header

        raise RuntimeInputError(
            public_message="Both sets of oriented detections must have the same original image dimensions.",
            context="workflow_execution | native_obb",
        )

    # A crop can carry its offset implicitly while a replay carries the same
    # mapping explicitly. Keep the explicit mapping for JSON in either order.
    if PERSPECTIVE_TRANSFORM_KEY in second:
        header.setdefault(PERSPECTIVE_TRANSFORM_KEY, second[PERSPECTIVE_TRANSFORM_KEY])
    if header.get(PERSPECTIVE_TRANSFORM_KEY) is not None and (left or right):
        header["original_image"] = left or right
    return header


def merge_native_semantics(first, second):
    """Reconcile frozen capabilities before combining native prediction rows.

    Args:
        first: NumPy or tensor predictions.
        second: Predictions in the same representation and image frame.

    Returns:
        Combined frozen class map for native inputs, otherwise None.

    Raises:
        ValueError: For mixed tasks or conflicting frozen class capabilities.
        RuntimeInputError: For incompatible image frames.
    """
    maps = []
    native = []
    headers = []
    local_frames = []
    for prediction in (first, second):
        metadata = (
            prediction.metadata
            if isinstance(prediction, sv.Detections)
            else (prediction.image_metadata or {})
        )
        native.append(bool(metadata.get(NATIVE_OBB)))
        maps.append(metadata.get("class_heading"))
        headers.append(metadata)
        local_frames.append(metadata.get(UNPROJECTABLE_FRAME_ID_KEY))
    if not any(native):
        return None
    if not all(native) or any(not isinstance(value, dict) for value in maps):
        raise ValueError(
            "Native OBB combination requires frozen native semantics on both inputs"
        )

    a, b = map(_source_projection, headers)
    if a is None or b is None:
        if (
            a is not None
            or b is not None
            or local_frames[0] is None
            or local_frames[0] != local_frames[1]
        ):
            raise RuntimeInputError(
                public_message="Both sets of oriented detections must use the same image coordinate system. "
                "The original image coordinates are unavailable for one or both inputs.",
                context="workflow_execution | native_obb",
            )
    elif not _same_projection(a, b):
        raise RuntimeInputError(
            public_message="Both sets of oriented detections must use the same image coordinate system.",
            context="workflow_execution | native_obb",
        )

    combined = dict(maps[0])
    for name, heading in maps[1].items():
        if name in combined and combined[name] is not heading:
            raise ValueError("Conflicting native class heading semantics")
        combined[name] = heading
    return combined


def native_obb_to_sv(detections: Any) -> sv.Detections:
    """Copy either carrier into a normalised ``sv.Detections`` in its own frame.

    The public form of ``_native_obb_to_sv``. The values equal those of the
    private function, with one exception: the header never holds
    ``prediction_type`` or ``inference_id``. The rows hold them, in the data
    columns of the same names. A NumPy carrier never states the two values in
    its header: ``sv.Detections.merge`` needs equal headers, and two
    predictions have two inference ids. ``native_obb_to_tensor`` writes the
    header values again from the rows.

    The result shares no array with the input, so it can be edited in place.
    The private function returns ``xyxy``, ``confidence`` and ``class_id`` as
    views of the source tensors when those live on the host; this function
    copies them.

    The header owns the image frame (``image_dimensions``, the parent and root
    parent ids, coordinates and dimensions, the two scalings). A frame key the
    header lacks is first filled from row 0. Every frame key the header then
    holds is written to all rows as one data column.

    Tracker ids of a tensor carrier (the per-row ``tracker_id`` entry) become
    ``tracker_id`` of the result, where ``sv.Detections`` holds them, and not
    a data column. When only some rows of a tensor carrier have a tracker id,
    the result has no tracker ids: ``sv.Detections`` states them for every
    row or for none. When only some rows have another optional value
    (``_OPTIONAL_ROW_FIELDS``), the other rows hold ``None`` (in every cell,
    for ``velocity`` and ``smoothed_velocity``).
    ``native_obb_to_tensor`` gives such a row no entry again, except
    for ``nearest_target_distance``, whose ``None`` is a value ("no target").

    Args:
        detections: Native oriented detections, as ``sv.Detections`` or as
            ``inference_models`` ``Detections``.

    Returns:
        A new ``sv.Detections`` whose frame columns follow the header. Its
        header holds neither ``prediction_type`` nor ``inference_id``.
    """
    result = _native_obb_to_sv(detections)
    for key in (PREDICTION_TYPE_KEY, INFERENCE_ID_KEY):
        result.metadata.pop(key, None)
    if not isinstance(detections, sv.Detections):
        result.xyxy = result.xyxy.copy()
        result.confidence = result.confidence.copy()
        result.class_id = result.class_id.copy()
    return result


# Public names for the other conversion helpers. The underscore names stay
# because other modules import them.
native_obb_in_frame = _native_obb_in_frame
combined_native_header = _combined_native_header


def _copied_rows(detections: Any, *, dropped: Tuple[str, ...] = ()) -> list:
    """Copy the per-row entries of a tensor carrier, without the ``dropped`` keys.

    NumPy arrays, lists and dicts are copied, so an in-place edit of the copy
    cannot reach the source. Other values (strings, numbers, tensors) are
    immutable or are never written in place, so they are shared.
    """
    entries = detections.bboxes_metadata or []
    if len(entries) != len(detections):
        raise ValueError("Native OBB per-row metadata is required")
    return [
        {
            key: (
                deepcopy(value)
                if isinstance(value, (np.ndarray, list, dict))
                else value
            )
            for key, value in entry.items()
            if key not in dropped
        }
        for entry in entries
    ]


def native_corners(detections: Any) -> np.ndarray:
    """Read the ordered corners of every row.

    Args:
        detections: Native oriented detections, as ``sv.Detections`` (NumPy mode)
            or ``inference_models`` ``Detections`` (tensor mode).

    Returns:
        A new ``float64`` array of shape ``(N, 4, 2)``, one box per detection;
        ``(0, 4, 2)`` when empty.

    Raises:
        ValueError: If a row has no corners, or if the stored corners do not
            hold exactly four points per detection.
    """
    count = len(detections)
    if isinstance(detections, sv.Detections):
        stored = detections.data.get(CORNERS, [])
    else:
        stored = [(e or {}).get(CORNERS) for e in detections.bboxes_metadata or []]
    if len(stored) != count or any(box is None for box in stored):
        raise ValueError("Native OBB corners are required")
    return np.array(stored, dtype=np.float64).reshape(count, 4, 2)


def replace_native_corners(detections: Any, corners: Any) -> Any:
    """Return a copy with new corners and matching upright bounds.

    ``xyxy`` becomes the bounds of the new corners, in its existing dtype
    promoted with ``float32`` (so ``float32`` and ``float64`` bounds keep their
    dtype). Headings, classes and the header are kept. In tensor mode the device
    of ``xyxy`` is kept and the per-box host mirror (the copy of the old bounds
    that visualization blocks read) is dropped. The input is not modified.

    What the copy shares with the input: nothing in NumPy mode (a deep copy). In
    tensor mode the header and the per-row values are copied; the ``confidence``
    and ``class_id`` tensors are shared, as everywhere in the tensor blocks,
    which replace tensors and never write into them.

    Args:
        detections: Native oriented detections in either representation.
        corners: New corners of shape ``(N, 4, 2)``, one box per row, in the
            same row order. An array, a nested sequence or a tensor.

    Returns:
        A new carrier of the same type.

    Raises:
        ValueError: If ``corners`` does not hold one box per row.
    """
    corners = _as_corners(corners).copy()
    if len(corners) != len(detections):
        raise ValueError(
            f"Expected corners of shape ({len(detections)}, 4, 2); got {corners.shape}."
        )
    bounds = corners_to_xyxy(corners)
    if isinstance(detections, sv.Detections):
        result = deepcopy(detections)
        result.data[CORNERS] = corners
        result.xyxy = bounds.astype(np.promote_types(result.xyxy.dtype, np.float32))
        return result

    # Imported here: `common/tensor_native.py` imports this module (a cycle).
    from roboflow_workflows.core_steps.common.tensor_native import HOST_MIRROR_KEYS

    entries = _copied_rows(detections, dropped=HOST_MIRROR_KEYS)
    for entry, box in zip(entries, corners):
        entry[CORNERS] = box
    return replace(
        detections,
        xyxy=torch.as_tensor(
            bounds,
            dtype=torch.promote_types(detections.xyxy.dtype, torch.float32),
            device=detections.xyxy.device,
        ),
        image_metadata=deepcopy(detections.image_metadata),
        bboxes_metadata=entries,
    )


def sync_xyxy_from_corners(detections: Any) -> Any:
    """Return a copy whose ``xyxy`` equals the upright bounds of its corners.

    Use it after any change to the corners. See ``replace_native_corners`` for
    the dtype, the device, the host mirror and what the copy shares.

    Args:
        detections: Native oriented detections in either representation.

    Returns:
        A new carrier of the same type.
    """
    return replace_native_corners(detections, native_corners(detections))


def empty_native_like(detections: Any) -> Any:
    """Return a zero-row copy that keeps every column and the whole header.

    Use it for an empty result instead of ``sv.Detections.empty()``, which drops
    the header and with it the native identity, the class table and the image
    frame. A tensor carrier keeps the dtype and the device of its tensors.

    Args:
        detections: Native oriented detections in either representation.

    Returns:
        A new carrier of the same type with zero rows and a copied header.
    """
    if isinstance(detections, sv.Detections):
        result = detections[:0]
        result.metadata = deepcopy(detections.metadata)
        return result
    return replace(
        detections,
        xyxy=detections.xyxy[:0],
        class_id=detections.class_id[:0],
        confidence=detections.confidence[:0],
        image_metadata=deepcopy(detections.image_metadata),
        bboxes_metadata=[],
    )


def _native_rows(
    detections: Any,
) -> Tuple[List[str], List[Any], List[int], Dict[str, Any]]:
    """Read ``(class names, headings, class ids, header)`` of either carrier."""
    if isinstance(detections, sv.Detections):
        data, header = detections.data, detections.metadata
        if len(detections) and ("class_name" not in data or "heading" not in data):
            raise ValueError("Native OBB class names and heading are required")
        return (
            [str(name) for name in data.get("class_name", [])],
            list(data.get("heading", [])),
            [int(value) for value in (detections.class_id if len(detections) else [])],
            header,
        )

    header = detections.image_metadata or {}
    entries = detections.bboxes_metadata or []
    class_ids = [int(value) for value in detections.class_id.detach().cpu().tolist()]
    known = header.get("class_names") or {}
    if len(entries) != len(class_ids) or any(
        "heading" not in entry or ("class_name" not in entry and class_id not in known)
        for entry, class_id in zip(entries, class_ids)
    ):
        raise ValueError("Native OBB class names and heading are required")
    names = [
        str(entry.get("class_name", known.get(class_id)))
        for entry, class_id in zip(entries, class_ids)
    ]
    return names, [entry["heading"] for entry in entries], class_ids, header


def relabel_native(
    detections: Any,
    new_names: Iterable[str],
    *,
    new_class_ids: Optional[Any] = None,
    class_map: Optional[Dict[str, str]] = None,
) -> Any:
    """Return a copy with new class names, keeping each row's heading.

    A row keeps its own ``heading`` flag: the box still has, or still lacks, a
    front. The header ``class_heading`` table is rebuilt in one of two ways.

    Without ``class_map`` the caller gives new names per row only, and the
    table follows the rows, in three steps:

    1. keep the entries of classes that no row was renamed away from;
    2. drop the entries of classes that at least one row was renamed away from;
    3. add ``new name -> heading`` for every row.

    With ``class_map`` (old class name -> new class name) the caller renames
    whole classes, and the table follows the map, in two steps:

    1. rename every entry of the table through the map, in one pass, whether or
       not a row holds that class; a class that the map does not list keeps its
       name;
    2. add ``new name -> heading`` for every row.

    The last step of either way raises when a row disagrees with an entry or
    with another row. With ``class_map``, step 1 raises when two classes with
    different flags get one name. So one class name never stands for both
    headed and unheaded boxes, and a swap of two names is allowed. With
    ``class_map`` the table and the error do not depend on which classes have
    rows: the same table and the same map give the same result for every image,
    also for one without rows.

    Class ids are kept unless ``new_class_ids`` is given. The helper writes what
    it is given and does not check that one class id stands for one class name:
    a caller that changes names passes the matching ids.

    Besides the per-row ``class_name``, two more places name the class of a
    row, and both follow the new names when they exist:

    * the per-row ``class`` value, the override that Track Class Lock writes and
      reads before ``class_name`` (a per-row entry in tensor mode, a data column
      on a NumPy carrier converted from a tensor carrier);
    * the header ``class_names`` map of a tensor carrier (one name per class
      id). The entries of ids that no row holds any more are removed, and every
      id that rows hold gets the new name of the first such row, as Detections
      Combine does. Other entries are kept, except that with ``class_map`` an
      entry whose class the map renames is removed: no row holds its id, so
      the id of the new name is not known.

    When class ids change in tensor mode, the per-box host mirror is dropped and
    the new ``class_id`` tensor keeps the dtype and the device of the old one.
    The input is not modified. The copy shares what
    ``replace_native_corners`` shares (in tensor mode: ``xyxy`` and
    ``confidence``, and ``class_id`` when it is kept).

    Args:
        detections: Native oriented detections in either representation.
        new_names: One class name per row, in row order.
        new_class_ids: Optional whole-number class id per row; a sequence, an
            array or a tensor.
        class_map: Optional map of old class names to new class names. Give it
            when ``new_names`` come from such a map, so that the
            ``class_heading`` table follows the whole map and not only the
            classes that have rows.

    Returns:
        A new carrier of the same type.

    Raises:
        RuntimeInputError: If the new names, or ``class_map`` applied to the
            ``class_heading`` table, give one class two different ``heading``
            values.
        ValueError: If the lengths do not match the rows, or if the carrier
            lacks class names, headings or the ``class_heading`` table.
    """
    count = len(detections)
    new_names = [str(name) for name in new_names]
    if len(new_names) != count:
        raise ValueError(f"Expected {count} class names; got {len(new_names)}.")
    old_names, headings, old_class_ids, header = _native_rows(detections)
    class_ids = old_class_ids
    if new_class_ids is not None:
        if hasattr(new_class_ids, "tolist"):
            new_class_ids = new_class_ids.tolist()
        class_ids = [int(value) for value in new_class_ids]
        if len(class_ids) != count:
            raise ValueError(f"Expected {count} class ids; got {len(class_ids)}.")
    if not isinstance(header.get("class_heading"), dict):
        raise ValueError("Native OBB frozen class_heading metadata is required")
    class_heading: Dict[str, bool] = {}
    assigned: List[Tuple[str, Any]] = []
    if class_map is None:
        renamed_away = {old for old, new in zip(old_names, new_names) if old != new}
        class_heading = {
            name: bool(value)
            for name, value in header["class_heading"].items()
            if name not in renamed_away
        }
    else:
        # Every entry moves in one pass: a swap and a chain do not collide.
        assigned = [
            (str(class_map.get(name, name)), value)
            for name, value in header["class_heading"].items()
        ]
    for name, heading in [*assigned, *zip(new_names, headings)]:
        if class_heading.setdefault(name, bool(heading)) != bool(heading):
            raise RuntimeInputError(
                public_message=f"Cannot assign class '{name}' to oriented detections "
                "with and without a heading. A class either has a front for all of "
                "its detections or for none.",
                context="workflow_execution | native_obb",
            )
    # Ids that no row holds any more leave the map; every id that rows hold
    # gets the new name of its first row.
    vacated = set(old_class_ids).difference(class_ids)
    class_names = {
        class_id: name
        for class_id, name in (header.get("class_names") or {}).items()
        if class_id not in vacated
        and (class_map is None or class_map.get(name, name) == name)
    }
    class_names.update(zip(reversed(class_ids), reversed(new_names)))

    if isinstance(detections, sv.Detections):
        result = deepcopy(detections)
        for key in ("class_name", CLASS_NAME_KEY):
            if key in result.data or (count and key == "class_name"):
                result.data[key] = np.asarray(new_names, dtype=str)
        if new_class_ids is not None:
            result.class_id = np.asarray(class_ids, dtype=int)
        result.metadata["class_heading"] = class_heading
        if "class_names" in result.metadata:
            result.metadata["class_names"] = class_names
        return result

    # Imported here: `common/tensor_native.py` imports this module (a cycle).
    from roboflow_workflows.core_steps.common.tensor_native import HOST_MIRROR_KEYS

    entries = _copied_rows(
        detections, dropped=HOST_MIRROR_KEYS if new_class_ids is not None else ()
    )
    for entry, name in zip(entries, new_names):
        entry["class_name"] = np.str_(name)
        if CLASS_NAME_KEY in entry:
            entry[CLASS_NAME_KEY] = name
    tensor_class_id = detections.class_id
    if new_class_ids is not None:
        tensor_class_id = torch.as_tensor(
            class_ids, dtype=tensor_class_id.dtype, device=tensor_class_id.device
        )
    return replace(
        detections,
        class_id=tensor_class_id,
        image_metadata={
            **deepcopy(detections.image_metadata or {}),
            "class_heading": class_heading,
            "class_names": class_names,
        },
        bboxes_metadata=entries,
    )
