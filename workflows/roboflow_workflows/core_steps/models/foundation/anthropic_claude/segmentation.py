"""Claude 5.6 instance segmentation in absolute pixels of the uploaded image."""

from typing import Any, List, Tuple

import numpy as np
from pycocotools import mask as mask_utils
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.vlm_decoding.json_extraction import (
    extract_json,
)
from roboflow_workflows.core_steps.common.vlm_decoding.segmentation import (
    build_rle_detections,
    extract_segmentation_entries,
    polygon_to_rle,
)
from roboflow_workflows.core_steps.common.vlm_decoding.tensor_native import (
    to_tensor_native_predictions,
)
from roboflow_workflows.environment import (
    WORKFLOWS_VLM_SEGMENTATION_MAX_POLYGON_VERTICES,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData

logger = get_logger(__name__)

# Preserve the line breaks and trailing newline of the vlm-exam prompt.
SEGMENTATION_PROMPT = (
    "Segment every visible instance of these classes: {class_list}.\n"
    "Treat each distinct physical object as ONE instance, even if its visible "
    "regions are disconnected by occlusion. Segment visible surfaces only; do not "
    "infer hidden portions or connect across an occluder. Exclude background, cast "
    "shadows and reflections.\n"
    'Return only JSON with a "segmentations" list. Each instance has "label" and '
    '"components". Each component has "outer" and "holes".\n'
    "Every outer boundary and hole is a flat list of integer polygon coordinates in "
    "boundary order.\n"
    "Represent each ring as [x1, y1, x2, y2, ...], with x horizontal first and y "
    "vertical second. Use ABSOLUTE PIXEL coordinates of the WHOLE uploaded image, "
    "which is {width} pixels wide and {height} pixels high. The origin is at the "
    "top-left. Do not normalize coordinates and do not use coordinates relative to "
    "a bounding box. Coordinates must stay within 0 <= x <= {width} and 0 <= y <= "
    "{height}.\n"
    "Use one component for each disconnected visible region of the SAME physical "
    "object. Use holes for enclosed openings or enclosed occluders that are not "
    "part of that component; use an empty holes list when there are none. Each hole "
    "must lie inside its own outer boundary. Subtract holes ONLY from their own "
    "component, then union all components to form that instance mask. Keep separate "
    "physical objects as separate entries, even when their labels match.\n"
    "Each ring needs at least three distinct vertices. Use as many vertices as "
    "needed to trace the actual outline accurately. Do not return bounding "
    "rectangles instead of object boundaries. Do not connect separate rings with "
    "artificial bridges. Use the exact provided class labels. If no instances are "
    'visible, return {{"segmentations": []}}.\n'
)


def _components_to_rle(
    components: list,
    *,
    upload_width: int,
    upload_height: int,
    image_width: int,
    image_height: int,
) -> dict:
    if not isinstance(components, list) or not components:
        raise ValueError("An instance requires at least one component")

    vertices_left = WORKFLOWS_VLM_SEGMENTATION_MAX_POLYGON_VERTICES

    def encode_ring(ring: list) -> dict:
        nonlocal vertices_left
        if not isinstance(ring, list) or len(ring) < 6 or len(ring) % 2:
            raise ValueError("A ring requires at least three coordinate pairs")
        vertices_left -= len(ring) // 2
        if vertices_left < 0:
            raise ValueError("Instance exceeds the segmentation vertex limit")

        points = []
        for x, y in zip(ring[::2], ring[1::2]):
            if type(x) is not int or type(y) is not int:
                raise ValueError("Ring coordinates must be integers")
            if not (0 <= x <= upload_width and 0 <= y <= upload_height):
                raise ValueError("Ring extends outside the uploaded image")
            points.append(
                (x * image_width / upload_width, y * image_height / upload_height)
            )
        if len(set(points)) < 3:
            raise ValueError("A ring requires three distinct vertices")

        rle = polygon_to_rle(
            np.asarray(points), image_width=image_width, image_height=image_height
        )
        if not mask_utils.area(rle):
            raise ValueError("Ring covers no pixels")
        return rle

    masks = []
    for component in components:
        if not isinstance(component, dict) or not isinstance(
            component.get("holes"), list
        ):
            raise ValueError("Each component requires outer and holes")

        outer = encode_ring(component.get("outer"))
        holes = [encode_ring(hole) for hole in component["holes"]]
        if not holes:
            masks.append(outer)
            continue

        # A separate visible component can lie inside this component's hole.
        visible = mask_utils.decode(outer)
        cutout = mask_utils.decode(mask_utils.merge(holes))
        if np.any(cutout > visible):
            raise ValueError("Hole extends outside its component")
        visible -= cutout
        if not visible.any():
            raise ValueError("Component has no visible pixels")
        masks.append(mask_utils.encode(visible))

    return masks[0] if len(masks) == 1 else mask_utils.merge(masks)


def decode_claude_segmentations(
    raw_output: str,
    *,
    image: WorkflowImageData,
    classes: List[str],
    inference_id: str,
    upload_width: int,
    upload_height: int,
) -> Tuple[bool, Any]:
    """Decode Claude's visible regions into one mask per physical object.

    Args:
        raw_output: Model response with absolute XY rings.
        image: Original image and parent metadata.
        classes: Requested labels used to assign class IDs.
        inference_id: Identifier attached to every prediction.
        upload_width: Width of the uploaded image in pixels.
        upload_height: Height of the uploaded image in pixels.

    Returns:
        Error flag and workflow predictions. Invalid instances are skipped.
        A nonempty response with no valid instances returns an error.
    """
    error, parsed = extract_json(raw_output)
    if error:
        return True, None

    try:
        entries = extract_segmentation_entries(parsed)
        image_height, image_width = image._read_shape_without_materialization()
        instances = []
        for entry in entries:
            try:
                label = entry.get("label")
                if label not in classes:
                    raise ValueError("Instance label is outside the requested classes")
                rle = _components_to_rle(
                    entry.get("components"),
                    upload_width=upload_width,
                    upload_height=upload_height,
                    image_width=image_width,
                    image_height=image_height,
                )
                instances.append((label, rle))
            except ValueError as error:
                logger.warning("Skipping invalid Claude mask: %s", error)

        if entries and not instances:
            raise ValueError("No valid Claude masks in nonempty response")

        detections = build_rle_detections(
            instances, image=image, classes=classes, inference_id=inference_id
        )
        predictions = to_tensor_native_predictions(
            predictions=detections,
            image=image,
            classes=classes,
            inference_id=inference_id,
        )
        return False, predictions
    except Exception as error:
        logger.warning("Could not decode Claude segmentation: %s", error)
        return True, None
