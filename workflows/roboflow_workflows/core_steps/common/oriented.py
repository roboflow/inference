"""Native OBB Workflow transport. Ordered corners carry the front through warps.

Inside a Workflow the first edge points along the native positive width/front
axis. Perspective/anisotropic warps retain that order as quadrilaterals; they
are never silently refitted into native rectangle annotations.
"""

import json
import math
from copy import deepcopy
from dataclasses import replace
from uuid import uuid4

import cv2
import numpy as np
import supervision as sv
from roboflow_workflows.core_steps.common.oriented_geometry import (
    _host_float64,
    corners_to_xyxy,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAME_KEY,
    PERSPECTIVE_TRANSFORM_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    WorkflowImageData,
    compose_perspective_transform,
)

NATIVE_OBB = "native_obb"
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
    parent_ids = [row.get("parent_id") for row in rows]
    if any(value is not None for value in parent_ids) and any(
        not isinstance(value, str) or not value for value in parent_ids
    ):
        raise ValueError("Native OBB parent identity must be provided for every row")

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
        },
        metadata={
            NATIVE_OBB: True,
            "class_heading": dict(class_heading),
            "image_dimensions": [height, width],
        },
    )
    if parent_ids and all(parent_ids):
        result.data["parent_id"] = np.asarray(parent_ids, dtype=str)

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
        Nonrectangular warps explicitly emit quadrilaterals.

    Raises:
        ValueError: If front metadata or geometry has been dropped.
    """
    detections = _native_obb_to_sv(detections)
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
        if "parent_id" in data:
            row["parent_id"] = str(data["parent_id"][i])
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
    """
    import torch

    from inference_models.models.base.object_detection import Detections

    detections = _native_obb_to_sv(detections)
    metadata = dict(detections.metadata)
    metadata["class_names"] = (
        {
            int(c): str(n)
            for c, n in zip(detections.class_id, detections.data["class_name"])
        }
        if len(detections)
        else {}
    )
    entries = [
        {key: value[i] for key, value in detections.data.items()}
        for i in range(len(detections))
    ]
    result = Detections(
        xyxy=torch.as_tensor(detections.xyxy),
        class_id=torch.as_tensor(detections.class_id),
        confidence=torch.as_tensor(detections.confidence),
        image_metadata=metadata,
        bboxes_metadata=entries,
    )
    return result


def _native_obb_to_sv(detections):
    if isinstance(detections, sv.Detections):
        result = deepcopy(detections)
    else:
        from roboflow_workflows.core_steps.common.tensor_native import HOST_MIRROR_KEYS

        entries = detections.bboxes_metadata or []
        # Device host mirrors are derived caches, not SV detection columns.
        keys = set().union(*(e.keys() for e in entries)).difference(HOST_MIRROR_KEYS)
        result = sv.Detections(
            xyxy=detections.xyxy.detach().cpu().numpy(),
            confidence=detections.confidence.detach().cpu().numpy(),
            class_id=detections.class_id.detach().cpu().numpy(),
            data={key: np.asarray([e[key] for e in entries]) for key in keys},
            metadata=deepcopy(detections.image_metadata or {}),
        )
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
    result = replace(detections, data=data, metadata=metadata)
    return result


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


def native_obb_to_sv(detections):
    """Copy either carrier into a normalised ``sv.Detections`` in its own frame.

    The public form of ``_native_obb_to_sv``, with the same values. The result
    shares no memory with the input in either representation, so every array
    and the header can be edited in place.

    The private ``_native_obb_to_sv`` shares more. For ``sv.Detections`` it
    shares nothing (a deep copy). For a tensor carrier its data columns and its
    header are new objects, but ``xyxy``, ``confidence`` and ``class_id`` share
    memory with the source tensors when those live on the host, so these three
    arrays must not be written into. This function copies them.

    Frame columns: the header owns the image frame. Its frame keys are
    ``parent_id``, ``parent_coordinates``, ``parent_dimensions``,
    ``root_parent_id``, ``root_parent_coordinates``, ``root_parent_dimensions``,
    ``image_dimensions``, ``scaling_relative_to_parent`` and
    ``scaling_relative_to_root_parent``. A key the header lacks is first filled
    from row 0. Every frame key the header then holds is written to all rows as
    one data column, and the other frame columns are removed (``parent_id`` is
    kept when the header has none).

    Args:
        detections: Native oriented detections, as ``sv.Detections`` or as
            ``inference_models`` ``Detections``.

    Returns:
        A new ``sv.Detections`` whose frame columns follow the header.
    """
    result = _native_obb_to_sv(detections)
    if not isinstance(detections, sv.Detections):
        # On the host, `.numpy()` gives views of the source tensors.
        result.xyxy = result.xyxy.copy()
        result.confidence = result.confidence.copy()
        result.class_id = result.class_id.copy()
        for key, column in result.data.items():
            if column.dtype.hasobject:
                # A column that holds Python objects (dtype `object`, or a
                # structured dtype with an object field) holds references to
                # the per-row values.
                result.data[key] = deepcopy(column)
    return result


# Public names for the other conversion helpers. The underscore names stay
# because other modules import them.
native_obb_in_frame = _native_obb_in_frame
combined_native_header = _combined_native_header


def _copy_row_entry(entry: dict, *, dropped=()) -> dict:
    """Copy one tensor-mode row so that an in-place edit cannot reach the source.

    NumPy arrays, lists and dicts are copied. An array that holds Python
    objects (dtype ``object``, or a structured dtype with an object field) is
    deep-copied, as lists and dicts are: ``ndarray.copy()`` would copy only the
    references and leave the objects shared. Other values (strings, numbers,
    tensors) are immutable or are never written in place, so they are shared.
    """
    return {
        key: _copy_row_value(value)
        for key, value in (entry or {}).items()
        if key not in dropped
    }


def _copy_row_value(value):
    if isinstance(value, np.ndarray):
        return deepcopy(value) if value.dtype.hasobject else value.copy()
    if isinstance(value, (list, dict)):
        return deepcopy(value)
    return value


def native_corners(detections) -> np.ndarray:
    """Read the ordered corners of every row.

    Args:
        detections: Native oriented detections, as ``sv.Detections`` (NumPy mode)
            or ``inference_models`` ``Detections`` (tensor mode).

    Returns:
        A new ``float64`` array of shape ``(N, 4, 2)``, one box per detection;
        ``(0, 4, 2)`` when empty.

    Raises:
        ValueError: If a row has no corners, or if the rows do not hold exactly
            four points each (8 numbers per detection, as ``(4, 2)`` or flat).
    """
    if isinstance(detections, sv.Detections):
        if CORNERS not in detections.data:
            if len(detections):
                raise ValueError("Native OBB corners are required")
            return np.empty((0, 4, 2), dtype=np.float64)
        return _one_box_per_row(
            np.array(detections.data[CORNERS], dtype=np.float64), len(detections)
        )

    entries = detections.bboxes_metadata or []
    if len(entries) != len(detections) or any(CORNERS not in e for e in entries):
        raise ValueError("Native OBB corners are required")
    return _one_box_per_row(
        np.array([e[CORNERS] for e in entries], dtype=np.float64), len(detections)
    )


def _one_box_per_row(corners: np.ndarray, count: int) -> np.ndarray:
    """Shape the stored corners as ``(count, 4, 2)``, or raise ``ValueError``.

    A plain reshape to ``(-1, 4, 2)`` would turn a row of 8 points into two
    boxes and a row of 0 points into no box: the corners would then belong to
    the wrong detections.
    """
    if corners.size != 8 * count:
        raise ValueError(
            "Native OBB corners must hold exactly four points per detection; "
            f"got shape {corners.shape} for {count} detections."
        )
    return corners.reshape(count, 4, 2)


def replace_native_corners(detections, corners):
    """Return a copy with new corners and matching upright bounds.

    ``xyxy`` becomes the bounds of the new corners. Its dtype is the existing
    dtype promoted with ``float32`` (``np.promote_types`` in NumPy mode,
    ``torch.promote_types`` in tensor mode): ``float32`` and ``float64`` bounds
    keep their dtype; integer, ``float16`` and ``bfloat16`` bounds become
    floating point with at least ``float32`` precision (integers give
    ``float64`` in NumPy mode and ``float32`` in tensor mode), so fractional
    bounds are never truncated. ``float32`` bounds are exact to about 1e-3 px
    for coordinates up to about 16,000 (neighbouring ``float32`` values are
    9.8e-4 px apart there); ``float64`` bounds have no such limit. In tensor
    mode the device of ``xyxy`` is kept and the per-box host mirror of the old
    bounds is dropped. Headings, classes and the header are kept. The input is
    not modified.

    What the copy shares with the input: nothing in NumPy mode (a deep copy). In
    tensor mode the header and every per-row NumPy array, list and dict are
    copied (deep-copied when they hold Python objects), so the per-row values
    can be edited in place; the ``confidence`` and ``class_id`` tensors are
    shared, as everywhere in the tensor blocks, which replace tensors and never
    write into them.

    Args:
        detections: Native oriented detections in either representation.
        corners: New corners of shape ``(N, 4, 2)``, one box per row, in the
            same row order. An array, a nested sequence or a tensor of any real
            dtype.

    Returns:
        A new carrier of the same type.

    Raises:
        ValueError: If ``corners`` does not hold one box per row.
    """
    corners = np.array(_host_float64(corners), dtype=np.float64)
    if corners.size == 0:
        corners = corners.reshape(0, 4, 2)
    if corners.shape != (len(detections), 4, 2):
        raise ValueError(
            f"Expected corners of shape ({len(detections)}, 4, 2); got {corners.shape}."
        )
    bounds = corners_to_xyxy(corners)
    if isinstance(detections, sv.Detections):
        result = deepcopy(detections)
        result.data[CORNERS] = corners
        result.xyxy = bounds.astype(np.promote_types(result.xyxy.dtype, np.float32))
        return result

    import torch
    from roboflow_workflows.core_steps.common.tensor_native import HOST_MIRROR_KEYS

    entries = [
        _copy_row_entry(entry, dropped=HOST_MIRROR_KEYS)
        for entry in (detections.bboxes_metadata or [])
    ]
    if len(entries) != len(detections):
        raise ValueError("Native OBB corners are required")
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


def sync_xyxy_from_corners(detections):
    """Return a copy whose ``xyxy`` equals the upright bounds of its corners.

    Use it after any change to the corners. See ``replace_native_corners`` for
    the dtype, device and host-mirror rules: integer, ``float16`` and
    ``bfloat16`` bounds become floating point with at least ``float32``
    precision, and ``float32`` bounds are exact to about 1e-3 px for coordinates
    up to about 16,000.

    Args:
        detections: Native oriented detections in either representation.

    Returns:
        A new carrier of the same type.
    """
    return replace_native_corners(detections, native_corners(detections))


def empty_native_like(detections):
    """Return a zero-row copy that keeps every column and the whole header.

    Use it for an empty result instead of ``sv.Detections.empty()``, which drops
    the header and with it the native identity, the class table and the image
    frame.

    A tensor carrier keeps the dtype and the device of ``xyxy``, ``class_id``
    and ``confidence``: the result holds zero-length slices of them. This works
    for every class-id dtype, also for those PyTorch cannot select rows from
    with an index tensor (``uint16``, ``uint32`` and ``uint64`` in torch
    2.6.0). A tensor carrier that has a ``mask`` field (instance segmentation;
    never an oriented carrier) is emptied by ``take_detections_by_indices``
    instead, which also empties the masks and has that dtype limit.

    Args:
        detections: Native oriented detections in either representation.

    Returns:
        A new carrier of the same type with zero rows and a copied header.
    """
    if isinstance(detections, sv.Detections):
        result = detections[:0]
        result.metadata = deepcopy(detections.metadata)
        return result

    if not hasattr(detections, "mask"):
        return replace(
            detections,
            xyxy=detections.xyxy[:0],
            class_id=detections.class_id[:0],
            confidence=detections.confidence[:0],
            image_metadata=deepcopy(detections.image_metadata),
            bboxes_metadata=[],
        )

    from roboflow_workflows.core_steps.common.tensor_native import (
        take_detections_by_indices,
    )

    result = take_detections_by_indices(detections, [])
    result.image_metadata = deepcopy(detections.image_metadata)
    if result.bboxes_metadata is None:
        result.bboxes_metadata = []
    return result


def _native_rows(detections):
    """Read ``(class names, headings, class ids, header)`` of either carrier."""
    if isinstance(detections, sv.Detections):
        data, header = detections.data, detections.metadata
        if len(detections) and ("class_name" not in data or "heading" not in data):
            raise ValueError("Native OBB class names and heading are required")
        return (
            [str(name) for name in data.get("class_name", [])],
            [value for value in data.get("heading", [])],
            [int(value) for value in (detections.class_id if len(detections) else [])],
            header,
        )

    header = detections.image_metadata or {}
    entries = detections.bboxes_metadata or []
    class_ids = [int(value) for value in detections.class_id.detach().cpu().tolist()]
    if len(entries) != len(class_ids) or any("heading" not in e for e in entries):
        raise ValueError("Native OBB class names and heading are required")
    known = header.get("class_names") or {}
    names = []
    for entry, class_id in zip(entries, class_ids):
        if "class_name" not in entry and class_id not in known:
            raise ValueError("Native OBB class names and heading are required")
        names.append(str(entry.get("class_name", known.get(class_id))))
    return names, [entry["heading"] for entry in entries], class_ids, header


def relabel_native(detections, new_names, *, new_class_ids=None):
    """Return a copy with new class names, keeping each row's heading.

    A row keeps its own ``heading`` flag: the box still has, or still lacks, a
    front. The header ``class_heading`` table is rebuilt in three steps:

    1. keep the entries of classes that no row was renamed away from;
    2. drop the entries of classes that at least one row was renamed away from;
    3. add ``new name -> heading`` for every row.

    Step 3 raises when a row disagrees with a kept entry or with another row, so
    one class name never stands for both headed and unheaded boxes. A swap of two
    names is therefore allowed. Renaming a row into a class that keeps its entry
    and has the other ``heading`` value raises.

    Class ids: one class id must not come to stand for more class names than
    it did before the call. The tensor header keeps one name per class id
    (``class_names``), so two names on one id make the header contradict the
    rows. The rule is stated per class id, on the values, and is the same in
    both representations. A class id is *kept* when the rows that hold it after
    the call are exactly the rows that held it before the call. With
    ``new_class_ids`` omitted every class id is kept. The call raises
    ``ValueError`` when

    * a kept class id gets more different names than it had (one class is
      split into two), or
    * any other class id (one that gained or lost rows, or a new one) gets more
      than one name.

    A caller that splits a class passes ``new_class_ids`` with a distinct id per
    name. A carrier that already holds several names on one class id (two
    combined models can produce one) keeps working while the call does not add
    another name to that id and leaves the rows of that id alone.

    ``new_class_ids`` that equal the stored class ids row for row change
    nothing: the call then behaves exactly as if ``new_class_ids`` were omitted
    (same result, same errors, the stored ``class_id`` and the host mirror are
    kept).

    In tensor mode the per-row ``class_name`` entries are rewritten. A row can
    also hold a ``class`` entry: the per-row class name override that Track
    Class Lock writes, and that it reads before ``class_name`` and before the
    header. The result has the override on all rows or on no row:

    * no row of the input holds it: no row of the result gets it;
    * at least one row of the input holds it: every row of the result gets it,
      with the new name of that row. So no reader sees the old class, and a
      carrier with the override on some rows only (``serialise_native_obb``
      rejects it with ``KeyError``) comes back in a layout that serialises.

    The input keeps its own layout.

    A NumPy carrier normally has neither a ``class`` column nor a header
    ``class_names`` map, and the result then has neither: its data columns and
    header keys are exactly those of the input. A NumPy carrier that was
    converted from a tensor carrier (``native_obb_to_sv``) can hold both, and
    converting it back keeps the column as the per-row override. So both are
    rewritten when they exist, and only then:

    * a ``class`` data column gets the new name of every row. It stays the
      kind of value it was: a list stays a list, an array of Python objects
      stays one, and any other array becomes a NumPy string array wide enough
      for every new name;
    * a header ``class_names`` map that is a dict is updated by the rules
      below, exactly as in tensor mode.

    The header ``class_names`` map holds one name per class id, and blocks that
    resolve a class name through it (Vision Events, Model Monitoring) must keep
    reading the same class. The map is therefore updated, not rebuilt:

    1. start from a copy of the existing map;
    2. remove the ids that rows held before the call and no row holds after it;
    3. for every id that rows hold after the call, set its name:

       a. the id is kept (see above) and some row with that id had the name
          the map selected before the call: the new name of the first such row;
       b. the id is kept, the map has an entry for that id and no row with that
          id changes its name: the entry stays as it is;
       c. otherwise (the id is not kept, or neither a nor b applies): the new
          name of the first row with that id.

    So a relabel that changes no name and no class id returns an identical map,
    entries of ids that no row holds included, whether the unchanged ids are
    passed or omitted. When only some ids change, the entries of the kept ids
    follow rules a and b. On a carrier with two names on one id (two combined
    models can produce one), renaming the class the map selected renames the
    entry, and renaming the other class leaves it alone.

    The ``class_id`` tensor: when at least one class id changes, a new tensor
    is built on the device of the old one. It keeps the dtype of the old one
    when that dtype stores every new id exactly; otherwise it is ``int64`` (an
    id of -1 on a ``uint8`` or ``uint64`` carrier, an id of 300 on an ``int8``
    carrier, an id of 2**63 - 1 on a floating-point carrier), so a stored id
    always equals the id that was passed and the key of the header map. The
    NumPy carrier gets an ``int64`` array. In both modes the per-box host
    mirror is dropped when a class id changes. The input is not modified.

    What the copy shares with the input: nothing in NumPy mode (a deep copy). In
    tensor mode the header and every per-row NumPy array, list and dict are
    copied (deep-copied when they hold Python objects), so the per-row values
    can be edited in place; the ``xyxy`` and ``confidence`` tensors, and
    ``class_id`` when it is kept, are shared, as everywhere in the tensor
    blocks, which replace tensors and never write into them.

    Args:
        detections: Native oriented detections in either representation.
        new_names: One class name per row, in row order.
        new_class_ids: Optional class id per row; a sequence, an array or a
            tensor. Class ids are kept when omitted. Every value must be a
            whole number within the ``int64`` range: a Python or NumPy integer,
            or a finite float without a fractional part (``1.0`` is stored as
            1). A boolean is not a number here. Values are checked before any
            conversion, so no id is changed silently (``1.9`` is never stored
            as 1).

    Returns:
        A new carrier of the same type.

    Raises:
        RuntimeInputError: If the new names give one class two different
            ``heading`` values.
        ValueError: If the lengths do not match the rows, if a value of
            ``new_class_ids`` is not a whole number within the ``int64`` range
            (``1.9``, NaN, infinity, ``None``, a string, a boolean; the message
            names the value and is the same in both modes), if one class id
            would stand for more class names than before (see above), or if
            the carrier lacks class names, headings or the ``class_heading``
            table.
    """
    count = len(detections)
    new_names = [str(name) for name in new_names]
    if len(new_names) != count:
        raise ValueError(f"Expected {count} class names; got {len(new_names)}.")
    if new_class_ids is not None:
        new_class_ids = _whole_class_ids(new_class_ids)
        if len(new_class_ids) != count:
            raise ValueError(f"Expected {count} class ids; got {len(new_class_ids)}.")
    old_names, headings, class_ids, header = _native_rows(detections)
    old_class_ids = class_ids
    if new_class_ids == old_class_ids:
        # Restating the stored ids is the same request as omitting them.
        new_class_ids = None
    if not isinstance(header.get("class_heading"), dict):
        raise ValueError("Native OBB frozen class_heading metadata is required")
    names_before, names_after = {}, {}
    for old_id, old, new_id, new in zip(
        class_ids, old_names, new_class_ids or class_ids, new_names
    ):
        names_before.setdefault(old_id, set()).add(old)
        names_after.setdefault(new_id, set()).add(new)
    kept_ids = _kept_class_ids(old_class_ids, new_class_ids or class_ids)
    for class_id, names in names_after.items():
        # A kept id may hold what it held. Any other id must be unambiguous.
        allowed = len(names_before[class_id]) if class_id in kept_ids else 1
        if len(names) > allowed:
            raise ValueError(
                f"Class id {class_id} would stand for {len(names)} class names "
                f"({', '.join(sorted(names))}). Pass `new_class_ids` with a "
                "distinct class id for every class name."
            )
    renamed_away = {old for old, new in zip(old_names, new_names) if old != new}
    class_heading = {
        name: bool(value)
        for name, value in header["class_heading"].items()
        if name not in renamed_away
    }
    for name, heading in zip(new_names, headings):
        heading = bool(heading)
        if class_heading.setdefault(name, heading) != heading:
            raise RuntimeInputError(
                public_message=f"Cannot assign class '{name}' to oriented detections "
                "with and without a heading. A class either has a front for all of "
                "its detections or for none.",
                context="workflow_execution | native_obb",
            )
    if new_class_ids is not None:
        class_ids = new_class_ids

    if isinstance(detections, sv.Detections):
        result = deepcopy(detections)
        if count or "class_name" in result.data:
            result.data["class_name"] = np.asarray(new_names, dtype=str)
        if CLASS_NAME_KEY in result.data:
            # A carrier that came from a tensor carrier holds the per-row
            # override as a column. A stale one would outrank the new name in
            # Track Class Lock once the carrier is a tensor carrier again.
            result.data[CLASS_NAME_KEY] = _renamed_column(
                result.data[CLASS_NAME_KEY], new_names
            )
        if new_class_ids is not None:
            result.class_id = np.asarray(class_ids, dtype=int)
        result.metadata["class_heading"] = class_heading
        if isinstance(result.metadata.get("class_names"), dict):
            # The header map of a carrier that came from a tensor carrier.
            result.metadata["class_names"] = _relabelled_class_names(
                result.metadata["class_names"],
                old_class_ids=old_class_ids,
                old_names=old_names,
                class_ids=class_ids,
                new_names=new_names,
                kept_ids=kept_ids,
            )
        return result

    import torch
    from roboflow_workflows.core_steps.common.tensor_native import HOST_MIRROR_KEYS

    dropped = HOST_MIRROR_KEYS if new_class_ids is not None else ()
    entries = [
        _copy_row_entry(entry, dropped=dropped)
        for entry in (detections.bboxes_metadata or [])
    ]
    # The per-row override is on all rows or on none: the serializer indexes
    # every row with every key that any row holds.
    overridden = any(CLASS_NAME_KEY in entry for entry in entries)
    for entry, name in zip(entries, new_names):
        entry["class_name"] = np.str_(name)
        if overridden:
            # A stale override would outrank the new name in Track Class Lock.
            entry[CLASS_NAME_KEY] = name
    image_metadata = deepcopy(detections.image_metadata or {})
    image_metadata["class_heading"] = class_heading
    image_metadata["class_names"] = _relabelled_class_names(
        image_metadata.get("class_names") or {},
        old_class_ids=old_class_ids,
        old_names=old_names,
        class_ids=class_ids,
        new_names=new_names,
        kept_ids=kept_ids,
    )
    tensor_class_id = detections.class_id
    if new_class_ids is not None:
        exact = torch.tensor(class_ids, dtype=torch.int64)
        dtype = tensor_class_id.dtype
        # A dtype that cannot hold an id would store another id (-1 as 255, or
        # as 2**64 - 1 in uint64; 2**63 - 1 as infinity in float16). Compare
        # the stored values with the ids as Python numbers: Python compares an
        # integer with a float exactly. Converting the stored values back to
        # int64 would not tell: an unsigned dtype wraps both ways, and an
        # out-of-range float converts differently on each CPU architecture.
        if exact.to(dtype).tolist() != class_ids:
            dtype = torch.int64
        tensor_class_id = exact.to(dtype=dtype, device=tensor_class_id.device)
    return replace(
        detections,
        class_id=tensor_class_id,
        image_metadata=image_metadata,
        bboxes_metadata=entries,
    )


def _renamed_column(column, new_names: list):
    """Build a class name column of the kind ``column`` is; see ``relabel_native``."""
    if isinstance(column, list):
        return list(new_names)
    if isinstance(column, np.ndarray) and column.dtype == object:
        renamed = np.empty(len(new_names), dtype=object)
        renamed[:] = new_names
        return renamed
    # A string array is rebuilt: its item size may be too short for a new name.
    return np.asarray(new_names, dtype=str)


_INT64_LIMITS = (-(2**63), 2**63 - 1)


def _whole_class_ids(values) -> list:
    """Read class ids as Python integers; reject what is not a whole number.

    Nothing is converted before it is checked: ``int(1.9)`` would be 1, and a
    tensor of another dtype would store another id.
    """
    if hasattr(values, "tolist"):
        # An array or a tensor: read its values as Python numbers.
        values = values.tolist()
    try:
        values = list(values)
    except TypeError:
        raise ValueError(
            f"`new_class_ids` must hold one class id per row; got {values!r}."
        ) from None
    result = []
    for value in values:
        number = value
        if hasattr(number, "item") and not isinstance(number, (str, bytes)):
            # A NumPy scalar or a tensor with one element.
            try:
                number = number.item()
            except (TypeError, ValueError, RuntimeError):
                number = None
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            whole = False
        elif isinstance(number, float):
            whole = math.isfinite(number) and number == math.floor(number)
        else:
            whole = True
        if not whole or not _INT64_LIMITS[0] <= number <= _INT64_LIMITS[1]:
            shown = value if number is None else number
            raise ValueError(
                f"Class id {shown!r} is not a whole number within the int64 "
                "range. `new_class_ids` takes integers and floats without a "
                "fractional part."
            )
        result.append(int(number))
    return result


def _kept_class_ids(old_class_ids: list, class_ids: list) -> set:
    """Return the class ids whose rows are exactly the rows they had."""
    rows_before, rows_after = {}, {}
    for index, (old_id, new_id) in enumerate(zip(old_class_ids, class_ids)):
        rows_before.setdefault(old_id, []).append(index)
        rows_after.setdefault(new_id, []).append(index)
    return {
        class_id
        for class_id, rows in rows_after.items()
        if rows_before.get(class_id) == rows
    }


def _relabelled_class_names(
    class_names: dict,
    *,
    old_class_ids: list,
    old_names: list,
    class_ids: list,
    new_names: list,
    kept_ids: set,
) -> dict:
    """Update a header ``class_names`` map; see ``relabel_native``."""
    result = dict(class_names)
    for class_id in set(old_class_ids).difference(class_ids):
        result.pop(class_id, None)
    rows_of = {}
    for index, class_id in enumerate(class_ids):
        rows_of.setdefault(class_id, []).append(index)
    for class_id, rows in rows_of.items():
        chosen = rows[0]
        if class_id in kept_ids and class_id in class_names:
            selected = str(class_names[class_id])
            had_selected = [index for index in rows if old_names[index] == selected]
            if had_selected:
                chosen = had_selected[0]
            elif all(old_names[index] == new_names[index] for index in rows):
                continue
        result[class_id] = new_names[chosen]
    return result


def assert_native_invariants(detections, *, atol: float = 1e-3) -> None:
    """Check the rules every block output with oriented detections must keep.

    This is a test helper. No block calls it, so it adds nothing to any
    execution path. It lives in this module, next to the carrier it describes,
    because both test trees (the package tests under ``workflows/tests`` and the
    server tests under ``tests/workflows``) and plugin authors can import it
    from the installed package; the two test trees cannot import each other.
    The rules:

    1. the value is a native oriented carrier, also when it has zero rows;
    2. the header holds ``class_heading`` (class name to bool) and
       ``image_dimensions``: a sequence of two numbers, each positive and
       without a fractional part (the serializer would turn ``[300.5, 400]``
       into a height of 300 and would write ``[-1, 0]`` as it is);
    3. every row has finite corners of shape ``(4, 2)``, a boolean ``heading``,
       its own ``class_name`` and its own ``detection_id``. These are checked on
       the stored values, before any conversion: flattened ``(N, 8)`` corners
       and a tensor row that takes its class name from the header
       ``class_names`` map are reported, because ``serialise_native_obb``
       rejects both. In NumPy mode every data column has one value per row. In
       tensor mode every per-row entry is a dict. Four more checks name the
       row whose stored value the serializer would not write as it is. Rule 7
       reports some of these carriers once more, through the serialized
       payload; it cannot see the others, because the serializer converts the
       value first (``str(None)`` is the id ``"None"``, ``int(0.5)`` is the
       class id 0):

       a. every row has a ``confidence`` that is finite and within ``[0, 1]``;
          a carrier that has rows and no confidences, or another number of
          confidences than rows, is reported;
       b. every row's ``detection_id`` is a ``str`` (``np.str_`` counts) and is
          not empty;
       c. a per-row ``class`` value (the class name override of Track Class
          Lock), when present, equals the row's ``class_name``. In tensor mode
          it is a per-row entry. In NumPy mode it is a ``class`` data column,
          which a carrier converted from a tensor carrier holds;
       d. every row's class id is finite and has no fractional part. Any
          number type is accepted (``1.0`` passes, ``0.5`` does not). A
          carrier that has rows and no class ids, or another number of class
          ids than rows, is reported;
    4. ``xyxy`` equals the upright bounds of the corners, within ``atol`` pixels;
    5. every row's ``heading`` equals ``class_heading`` of its class;
    6. in tensor mode, every per-box host mirror value a row holds equals the
       tensor it mirrors (the visualization blocks read the mirror instead of
       the tensors when every row has all three values): ``_host_xyxy`` equals
       ``xyxy`` within ``atol``, ``_host_class_id`` equals the class id
       exactly, and ``_host_confidence`` equals the confidence within 1e-6 (the
       mirror is a ``float32`` value). The class id is compared as an exact
       Python number, not through ``float64``, so two ids above 2**53 that
       differ by one are told apart; a mirror of ``1.0`` equals a class id of
       1. A mirror value that cannot be read is reported (for the class id:
       anything that is not one number);
    7. the carrier can leave the workflow and come back.
       ``serialise_native_obb`` accepts it, and the payload it returns passes
       three more steps, each reported on its own:

       a. ``json.dumps(payload, allow_nan=False)``: the payload is strict JSON
          (no NaN or infinity anywhere, the header ``perspective_transform``
          included);
       b. ``OrientedWorkflowInferenceResponse.model_validate(payload)``: the
          payload matches the response schema of the kind;
       c. ``native_obb_from_inference(payload)``: the payload can be read back
          as a workflow input (an empty header ``parent_id`` cannot).

       A block output that cannot leave the workflow is broken even when rules
       1 to 6 hold (a footprint collapsed to a line, a per-row key that only
       some tensor rows have). This is the second half of plan test T4, so a
       block test needs no separate serialization check.

    A carrier with zero rows needs no row columns; a column it has must be
    empty.

    A malformed carrier is reported, not passed on as another exception. Bounds
    ``xyxy`` that are missing, or rows that cannot be counted, are reported as
    such; rules 3 to 6 need the row count and are then skipped, rules 2 and 7
    still run. A check that cannot run because an earlier one failed is skipped
    or listed as a problem of its own. Any other exception raised while the
    carrier is inspected is added to the problems found so far as "the carrier
    cannot be inspected", so only ``AssertionError`` leaves this function.

    Args:
        detections: A block output in either representation.
        atol: Tolerance in pixels for rule 4 and for the bounds in rule 6.

    Raises:
        AssertionError: Listing every broken rule, also for a malformed
            carrier (a header value, a per-row entry or bounds of the wrong
            type, or bounds that are missing).
    """
    problems = []
    try:
        _collect_native_invariant_problems(detections, problems, atol)
    except AssertionError:
        raise
    except Exception as error:
        # Test-only code: whatever stops the inspection is a finding.
        problems.append(
            f"the carrier cannot be inspected: {type(error).__name__}: {error}"
        )
    if problems:
        raise AssertionError(
            "Native oriented detections break the carrier rules:\n- "
            + "\n- ".join(problems)
        )


def _collect_native_invariant_problems(detections, problems: list, atol: float) -> None:
    """Append every broken rule of ``assert_native_invariants`` to ``problems``."""
    try:
        native = is_native_obb(detections)
    except (AttributeError, TypeError):
        # A header or a per-row entry that is not a dict.
        native = False
    if not native:
        raise AssertionError("not a native oriented detections carrier")
    is_sv = isinstance(detections, sv.Detections)
    header = detections.metadata if is_sv else (detections.image_metadata or {})
    count = None
    try:
        count = len(detections)
    except Exception as error:
        # Both carriers count their rows on `xyxy`.
        problems.append(
            "bounds `xyxy` are missing or cannot be counted: "
            f"{type(error).__name__}: {error}"
        )
    if header.get(NATIVE_OBB) is not True:
        problems.append(f"header `{NATIVE_OBB}` is not True")
    class_heading = header.get("class_heading")
    if not isinstance(class_heading, dict) or any(
        not isinstance(name, str) or type(value) is not bool
        for name, value in class_heading.items()
    ):
        problems.append("header `class_heading` is not a dict of class name to bool")
        class_heading = {}
    dimensions = header.get("image_dimensions")
    if dimensions is None:
        problems.append("header `image_dimensions` is missing")
    else:
        try:
            sizes = _host_float64(dimensions)
        except (TypeError, ValueError):
            sizes = None
        if sizes is None or sizes.shape != (2,):
            problems.append(
                "header `image_dimensions` is not a sequence of two numbers: "
                f"{dimensions!r}"
            )
        elif not (
            np.isfinite(sizes).all()
            and (sizes > 0).all()
            and (sizes == np.floor(sizes)).all()
        ):
            # The serializer applies `int()`: it would hide a fraction and
            # write a size of zero or below as it is.
            problems.append(
                "header `image_dimensions` are not two positive whole numbers: "
                f"{dimensions!r}"
            )

    if count is not None:
        _collect_native_row_problems(
            detections, problems, count=count, class_heading=class_heading, atol=atol
        )

    # Rule 7. Whatever a step raises is the finding, so every exception type is
    # caught here; this is test-only code.
    try:
        payload = serialise_native_obb(detections)
    except Exception as error:
        problems.append(
            f"the carrier does not serialize: {type(error).__name__}: {error}"
        )
        return
    # Imported here: only this test helper needs the response schema.
    from roboflow_workflows.core_steps.common.oriented_entities import (
        OrientedWorkflowInferenceResponse,
    )

    for failure, step in (
        (
            "the serialized carrier is not strict JSON",
            lambda: json.dumps(payload, allow_nan=False),
        ),
        (
            "the serialized carrier does not match "
            "`OrientedWorkflowInferenceResponse`",
            lambda: OrientedWorkflowInferenceResponse.model_validate(payload),
        ),
        (
            "the serialized carrier cannot be read back as a workflow input",
            lambda: native_obb_from_inference(payload),
        ),
    ):
        try:
            step()
        except Exception as error:
            problems.append(f"{failure}: {type(error).__name__}: {error}")


def _collect_native_row_problems(
    detections, problems: list, *, count: int, class_heading: dict, atol: float
) -> None:
    """Append the broken rules 3 to 6 of ``assert_native_invariants``."""
    is_sv = isinstance(detections, sv.Detections)
    # Rule 3 on the stored values. The readers below reshape corners and fall
    # back to the header for a class name; the serializer does neither.
    rows_readable = True
    if is_sv:
        for key, column in detections.data.items():
            try:
                length = len(column)
            except TypeError:
                problems.append(f"column `{key}` is not a sequence of rows")
                rows_readable = False
                continue
            if length != count:
                problems.append(
                    f"column `{key}` has {length} rows for {count} detections"
                )
        if count and CORNERS in detections.data:
            try:
                shape = np.shape(detections.data[CORNERS])
            except ValueError:
                shape = ("ragged",)
            if shape[1:] != (4, 2):
                problems.append(
                    f"corners column has shape {shape}; expected ({count}, 4, 2)"
                )
        for key in ("class_name", "detection_id"):
            if count and key not in detections.data:
                problems.append(f"rows have no `{key}`")
        try:
            identities = list(detections.data.get("detection_id", []))
        except TypeError:
            identities = []  # reported above: not a sequence of rows
        for index, identity in enumerate(identities[:count]):
            _collect_detection_id_problems(identity, index, problems)
        try:
            overrides = list(detections.data.get(CLASS_NAME_KEY, []))[:count]
            stated = list(detections.data.get("class_name", []))[:count]
        except TypeError:
            overrides, stated = [], []  # reported above: not a sequence of rows
        for index, (override, name) in enumerate(zip(overrides, stated)):
            if str(override) != str(name):
                problems.append(
                    f"row {index}: `{CLASS_NAME_KEY}` is '{override}' but "
                    f"`class_name` is '{name}'"
                )
        entries = []
    else:
        entries = detections.bboxes_metadata or []
        if not isinstance(entries, (list, tuple)):
            problems.append(
                f"per-row entries are a {type(entries).__name__}, not a list"
            )
            entries, rows_readable = [], False
        elif len(entries) != count:
            problems.append(f"{len(entries)} per-row entries for {count} detections")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                problems.append(
                    f"row {index}: the per-row entry is a {type(entry).__name__}, "
                    "not a dict"
                )
                rows_readable = False
                continue
            if CORNERS in entry:
                try:
                    shape = np.shape(entry[CORNERS])
                except ValueError:
                    shape = ("ragged",)
                if shape != (4, 2):
                    problems.append(
                        f"row {index}: corners have shape {shape}; expected (4, 2)"
                    )
            for key in ("class_name", "detection_id"):
                if key not in entry:
                    problems.append(f"row {index}: no `{key}`")
            if "detection_id" in entry:
                _collect_detection_id_problems(entry["detection_id"], index, problems)
            if (
                CLASS_NAME_KEY in entry
                and "class_name" in entry
                and str(entry[CLASS_NAME_KEY]) != str(entry["class_name"])
            ):
                problems.append(
                    f"row {index}: `{CLASS_NAME_KEY}` is "
                    f"'{entry[CLASS_NAME_KEY]}' but `class_name` is "
                    f"'{entry['class_name']}'"
                )

    xyxy = None
    try:
        # Through float64 on the host: NumPy has no bfloat16.
        xyxy = _host_float64(detections.xyxy).reshape(-1, 4)
    except (TypeError, ValueError, RuntimeError) as error:
        problems.append(f"`xyxy` cannot be read: {error}")
    if xyxy is not None and len(xyxy) != count:
        problems.append(f"{len(xyxy)} `xyxy` rows for {count} detections")
        xyxy = None

    # The serializer writes any float; JSON and the input parser do not take it.
    confidence = getattr(detections, "confidence", None)
    if confidence is None:
        if count:
            problems.append("`confidence` is missing")
    else:
        try:
            confidence = _host_float64(confidence).reshape(-1)
        except (TypeError, ValueError, RuntimeError) as error:
            problems.append(f"`confidence` cannot be read: {error}")
            confidence = None
    if confidence is not None:
        if len(confidence) != count:
            problems.append(f"{len(confidence)} `confidence` values for {count} rows")
        else:
            for index, value in enumerate(confidence):
                if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                    problems.append(
                        f"row {index}: `confidence` is {value}; expected a "
                        "finite number in [0, 1]"
                    )

    # The serializer applies `int()`, so a class id of 0.5 would leave as 0.
    class_id = getattr(detections, "class_id", None)
    if class_id is None:
        if count:
            problems.append("`class_id` is missing")
    else:
        try:
            class_id = _host_float64(class_id).reshape(-1)
        except (TypeError, ValueError, RuntimeError) as error:
            problems.append(f"`class_id` cannot be read: {error}")
            class_id = None
    if class_id is not None:
        if len(class_id) != count:
            problems.append(f"{len(class_id)} `class_id` values for {count} rows")
        else:
            for index, value in enumerate(class_id):
                if not np.isfinite(value) or value != np.floor(value):
                    problems.append(
                        f"row {index}: `class_id` is {value}; expected a whole number"
                    )

    # The row readers index every entry, so they run only on well-formed rows.
    if rows_readable:
        corners = None
        try:
            corners = native_corners(detections)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ) as error:
            problems.append(f"corners cannot be read: {error}")
        if corners is not None:
            if len(corners) != count:
                problems.append(f"{len(corners)} corner rows for {count} detections")
            elif not np.isfinite(corners).all():
                problems.append("corners are not finite")
            elif xyxy is not None and not np.allclose(
                xyxy, corners_to_xyxy(corners), rtol=0.0, atol=atol
            ):
                problems.append("`xyxy` differs from the upright bounds of the corners")

        try:
            names, headings, _, _ = _native_rows(detections)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ) as error:
            # OverflowError: a class id of infinity cannot become an integer.
            problems.append(f"rows cannot be read: {error}")
            names, headings = [], []
        for index, (name, heading) in enumerate(zip(names, headings)):
            if not isinstance(heading, (bool, np.bool_)):
                problems.append(f"row {index}: `heading` is not boolean")
            elif name not in class_heading:
                problems.append(
                    f"row {index}: class '{name}' is not in `class_heading`"
                )
            elif class_heading[name] != bool(heading):
                problems.append(
                    f"row {index}: `heading` is {bool(heading)} but `class_heading` "
                    f"of '{name}' is {class_heading[name]}"
                )

    if not is_sv:
        from roboflow_workflows.core_steps.common.tensor_native import (
            HOST_CLASS_ID_KEY,
            HOST_CONFIDENCE_KEY,
            HOST_XYXY_KEY,
        )

        # Class ids are compared as exact Python numbers: float64 merges
        # neighbouring integers above 2**53. Ids that could not be read were
        # reported above and are skipped.
        exact_class_ids = None
        if class_id is not None and len(class_id) == count:
            try:
                exact_class_ids = _exact_class_ids(detections.class_id)
            except (TypeError, ValueError, RuntimeError, AttributeError):
                exact_class_ids = None
            if exact_class_ids is not None and len(exact_class_ids) != count:
                exact_class_ids = None
        # (mirror key, name, mirrored values, shape of one value, tolerance).
        # Values that could not be read were reported above and are skipped.
        mirrored = (
            (HOST_XYXY_KEY, "xyxy", xyxy, (4,), atol),
            (HOST_CONFIDENCE_KEY, "confidence", confidence, (), 1e-6),
        )
        for index, entry in enumerate(entries[:count]):
            if not isinstance(entry, dict):
                continue
            if HOST_CLASS_ID_KEY in entry and exact_class_ids is not None:
                try:
                    mirror = _exact_number(entry[HOST_CLASS_ID_KEY])
                except (TypeError, ValueError, RuntimeError):
                    problems.append(
                        f"row {index}: host mirror of `class_id` cannot be read"
                    )
                else:
                    if mirror != exact_class_ids[index]:
                        problems.append(f"row {index}: stale host mirror of `class_id`")
            for key, name, values, shape, tolerance in mirrored:
                if key not in entry or values is None or len(values) != count:
                    continue
                try:
                    mirror = _host_float64(entry[key]).reshape(shape)
                except (TypeError, ValueError, RuntimeError):
                    problems.append(
                        f"row {index}: host mirror of `{name}` cannot be read"
                    )
                    continue
                if not np.allclose(mirror, values[index], rtol=0.0, atol=tolerance):
                    problems.append(f"row {index}: stale host mirror of `{name}`")


def _exact_class_ids(class_id) -> list:
    """Read stored class ids as Python numbers, without a float conversion."""
    if hasattr(class_id, "detach"):
        class_id = class_id.detach().cpu()
    return [_exact_number(value) for value in class_id.reshape(-1).tolist()]


def _exact_number(value):
    """Read one stored number as a Python ``int`` or ``float``, unconverted.

    A Python number is returned as it is. A NumPy scalar, a 0-d array or a
    tensor with one element is read through ``.item()``. Anything else raises:
    it is not one number.
    """
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if not isinstance(value, (int, float)):
        raise TypeError(f"{type(value).__name__} is not a number")
    return value


def _collect_detection_id_problems(identity, index: int, problems: list) -> None:
    """Append what is wrong with one stored ``detection_id`` (rule 3b)."""
    # The serializer applies `str()`, so `None` would leave as the id "None".
    if not isinstance(identity, str):
        problems.append(
            f"row {index}: `detection_id` is a {type(identity).__name__}, "
            "not a string"
        )
    if not str(identity):
        problems.append(f"row {index}: `detection_id` is empty")
