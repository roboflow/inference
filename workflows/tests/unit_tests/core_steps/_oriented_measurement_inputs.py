"""Inputs shared by the tests of the measurement blocks that accept oriented detections.

Size Measurement v2, Mask Area Measurement v2, Distance Measurement v2 and
Overlap Analysis v2 each have a NumPy block and a tensor sibling. The tests
call both in every run, whatever ``ENABLE_TENSOR_DATA_REPRESENTATION`` says:
``tensor=False`` builds ``sv.Detections`` for the NumPy block and
``tensor=True`` builds ``inference_models`` detections for the tensor sibling.
Only the tests that run a whole workflow follow the flag.
"""

import importlib
import math
from types import ModuleType
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.oriented import (
    native_obb_from_inference,
    native_obb_to_tensor,
    replace_native_corners,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections

HEIGHT, WIDTH = 300, 400
CLASS_HEADING = {"forklift": True, "pallet": False, "card": False}
CLASS_IDS = {"forklift": 0, "pallet": 1, "card": 2}

# (centre x, centre y, width, height, degrees, confidence, class name)
# The box every oriented test measures: 120 x 40 px, turned by 30 degrees.
# Its upright bounds are [138.038, 102.679, 261.962, 197.321]: 123.923 x 94.641.
TILTED = (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, "forklift")
TILTED_BOUNDS = [138.038, 102.679, 261.962, 197.321]
# An isosceles trapezoid: what a perspective correction can make of a box.
# Parallel sides of 100 and 60 px, 40 px apart: area 3200 px2; the smallest
# rotated rectangle around it is upright, 100 x 40 px.
TRAPEZOID = [[100.0, 100.0], [200.0, 100.0], [180.0, 140.0], [120.0, 140.0]]
# Rows for ``oriented_from_radians``: three boxes of 10 x 10 px, 20 px apart
# along x. The class names "A" and "B" share class id 0.
SHARED_CLASS_ID_ROWS = (
    ([20.0, 20.0, 10.0, 10.0, 0.0], "A", 0),
    ([50.0, 20.0, 10.0, 10.0, 0.0], "B", 0),
    ([80.0, 20.0, 10.0, 10.0, 0.0], "C", 1),
)


def block_module(path: str, *, tensor: bool) -> ModuleType:
    """Import ``<path>`` or its tensor sibling from ``core_steps``."""
    name = f"roboflow_workflows.core_steps.{path}" + ("_tensor" if tensor else "")
    return importlib.import_module(name)


def oriented_payload(
    *rows: Tuple[float, float, float, float, float, float, str]
) -> dict:
    """Build the JSON an oriented object detection model answers with."""
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": WIDTH, "height": HEIGHT},
        "class_heading": dict(CLASS_HEADING),
        "predictions": [
            {
                "obb": [cx, cy, w, h, math.radians(degrees)],
                "confidence": confidence,
                "class_id": CLASS_IDS[name],
                "heading": CLASS_HEADING[name],
                "detection_id": f"{name}-{index}",
                "class": name,
            }
            for index, (cx, cy, w, h, degrees, confidence, name) in enumerate(rows)
        ],
    }


def oriented(
    *rows: Tuple[float, float, float, float, float, float, str], tensor: bool
) -> Union[sv.Detections, Detections]:
    """Build oriented detections as the Oriented Object Detection Model block does.

    Args:
        rows: Boxes as ``(centre x, centre y, width, height, degrees,
            confidence, class name)``; none gives an empty prediction.
        tensor: Build the tensor carrier instead of ``sv.Detections``.
    """
    return _from_payload(oriented_payload(*rows), tensor=tensor)


def oriented_from_radians(
    *rows: Tuple[Sequence[float], str, int], tensor: bool
) -> Union[sv.Detections, Detections]:
    """Build oriented detections from boxes given exactly as a model reports them.

    Args:
        rows: ``(obb, class name, class id)`` per box, where ``obb`` is
            ``[centre x, centre y, width, height, radians]`` and is passed on
            digit for digit. Two class names can share one class id.
        tensor: Build the tensor carrier instead of ``sv.Detections``.
    """
    payload = {
        "task_type": "oriented-object-detection",
        "image": {"width": WIDTH, "height": HEIGHT},
        "class_heading": {name: False for _, name, _ in rows},
        "predictions": [
            {
                "obb": list(obb),
                "confidence": 0.9,
                "class_id": class_id,
                "heading": False,
                "detection_id": f"{name}-{index}",
                "class": name,
            }
            for index, (obb, name, class_id) in enumerate(rows)
        ],
    }
    return _from_payload(payload, tensor=tensor)


def _from_payload(payload: dict, *, tensor: bool) -> Union[sv.Detections, Detections]:
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
    )
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), image
    )
    return native_obb_to_tensor(detections) if tensor else detections


def oriented_quadrilateral(
    corners: Sequence, *, tensor: bool
) -> Union[sv.Detections, Detections]:
    """Build one oriented detection whose corners are the given quadrilateral."""
    return replace_native_corners(
        oriented(TILTED, tensor=tensor), np.asarray([corners], dtype=np.float64)
    )


def upright(
    boxes: Sequence,
    *,
    tensor: bool,
    class_names: Optional[List[str]] = None,
    confidences: Optional[List[float]] = None,
    masks: Optional[np.ndarray] = None,
) -> Union[sv.Detections, Detections, InstanceDetections]:
    """Build ordinary detections: boxes, or boxes with masks.

    Args:
        boxes: Rows of ``[x_min, y_min, x_max, y_max]``.
        tensor: Build ``inference_models`` detections instead of ``sv.Detections``.
        class_names: One name per row; ``class_<row>`` when omitted.
        confidences: One value per row; evenly spaced values when omitted.
        masks: Boolean masks of shape ``(N, H, W)`` for instance segmentation.
    """
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    count = len(xyxy)
    if class_names is None:
        class_names = [f"class_{index}" for index in range(count)]
    if confidences is None:
        confidences = [0.5 + 0.4 * index / max(count, 1) for index in range(count)]
    unique_names = sorted(set(class_names))
    class_ids = np.asarray([unique_names.index(name) for name in class_names], int)
    detection_ids = [f"upright-{index}" for index in range(count)]
    if not tensor:
        return sv.Detections(
            xyxy=xyxy,
            confidence=np.asarray(confidences, dtype=np.float32),
            class_id=class_ids,
            mask=None if masks is None else np.asarray(masks, dtype=bool),
            data={
                "class_name": np.asarray(class_names, dtype=str),
                "detection_id": np.asarray(detection_ids, dtype=str),
            },
        )
    arguments = dict(
        xyxy=torch.as_tensor(xyxy),
        class_id=torch.as_tensor(class_ids),
        confidence=torch.as_tensor(np.asarray(confidences, dtype=np.float32)),
        image_metadata={"class_names": dict(enumerate(unique_names))},
        bboxes_metadata=[{"detection_id": value} for value in detection_ids],
    )
    if masks is None:
        return Detections(**arguments)
    return InstanceDetections(
        mask=torch.as_tensor(np.asarray(masks, dtype=bool)), **arguments
    )


def box_masks(boxes: Sequence, *, margin: int = 3) -> np.ndarray:
    """Build one mask per box: the box shrunk by ``margin`` pixels on each side."""
    masks = np.zeros((len(boxes), HEIGHT, WIDTH), dtype=bool)
    for index, (x_min, y_min, x_max, y_max) in enumerate(boxes):
        masks[
            index,
            int(y_min) + margin : int(y_max) - margin,
            int(x_min) + margin : int(x_max) - margin,
        ] = True
    return masks


def row_values(
    detections: Union[sv.Detections, Detections, InstanceDetections], key: str
) -> list:
    """Read one per-detection value from either carrier."""
    if isinstance(detections, sv.Detections):
        return list(detections.data[key])
    return [entry[key] for entry in detections.bboxes_metadata]


def kind_names(schema: dict, field: str) -> List[str]:
    """List the kind names a manifest field accepts, in declaration order."""
    names: List[str] = []

    def collect(node: Any) -> None:
        if isinstance(node, dict):
            for kind in node.get("kind", []):
                if kind["name"] not in names:
                    names.append(kind["name"])
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)

    collect(schema["properties"][field])
    return names


def filter_step(name: str, predictions: str, classes: str = "$inputs.classes") -> dict:
    """Define a Detections Filter step that keeps the classes ``classes`` selects."""
    return {
        "type": "roboflow_core/detections_filter@v1",
        "name": name,
        "predictions": predictions,
        "operations": [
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
                                        "property_name": "class_name",
                                    }
                                ],
                            },
                            "comparator": {"type": "in (Sequence)"},
                            "right_operand": {
                                "type": "DynamicOperand",
                                "operand_name": "classes",
                            },
                        }
                    ],
                },
            }
        ],
        "operations_parameters": {"classes": classes},
    }


def run_oriented_workflow(
    steps: List[dict],
    outputs: dict,
    *,
    serialize_results: bool = True,
    classes: Sequence[str] = tuple(CLASS_IDS),
    **predictions: dict,
) -> dict:
    """Compile and run a workflow fed with oriented predictions given as JSON.

    The workflow runs in the data representation the process is configured for,
    so the blocks under test are the ones the loader registered for it.

    Args:
        steps: Step definitions. Oriented inputs are ``$inputs.<name>`` and the
            class list of ``filter_step`` is ``$inputs.classes``.
        outputs: Output name to selector.
        serialize_results: Return JSON, or the values the steps produced.
        classes: Class names ``filter_step`` keeps.
        predictions: Input name to the payload of ``oriented_payload``.

    Returns:
        The outputs for the single input element.
    """
    from roboflow_workflows.execution_engine.core import ExecutionEngine

    workflow = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": name,
                "kind": ["oriented_object_detection_prediction"],
            }
            for name in predictions
        ]
        + [{"type": "WorkflowParameter", "name": "classes"}],
        "steps": steps,
        "outputs": [
            {"type": "JsonField", "name": name, "selector": selector}
            for name, selector in outputs.items()
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        results = engine.run(
            runtime_parameters={
                **{name: [payload] for name, payload in predictions.items()},
                "classes": list(classes),
            },
            serialize_results=serialize_results,
        )
    finally:
        engine.close()
    assert len(results) == 1
    return results[0]
