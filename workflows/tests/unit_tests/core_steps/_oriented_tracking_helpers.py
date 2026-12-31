"""Helpers for the tests of the tracking blocks that accept oriented detections.

Used by the tests of the trackers v2, Detections Stabilizer v3 and Track Class
Lock v2. Every helper works in both representations: ``sv.Detections`` in NumPy
mode and ``inference_models`` objects in tensor mode. The mode is the one the
test process runs in (``ENABLE_TENSOR_DATA_REPRESENTATION``), and ``block``
loads the implementation the loader would register in that mode.

The oriented fixture is the box of ``test_obb_consumer_baseline.py``, which pins
what the previous block versions do with it: 120x40 px, centre (200, 150), turned
by 30 degrees.
"""

import dataclasses
import importlib
import inspect
import math
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np
import supervision as sv
from pydantic_core import PydanticUndefined
from roboflow_workflows.core_steps.common.oriented import (
    native_obb_from_inference,
    native_obb_to_tensor,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.constants import (
    KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS,
    KEYPOINTS_CLASS_NAME_KEY_IN_SV_DETECTIONS,
    KEYPOINTS_CONFIDENCE_KEY_IN_SV_DETECTIONS,
    KEYPOINTS_XY_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)

TENSOR = ENABLE_TENSOR_DATA_REPRESENTATION
HEIGHT, WIDTH = 300, 400
CLASS_HEADING = {"forklift": True, "pallet": False, "truck": True}

# One 120x40 px box at (200, 150), turned by 30 degrees. Corner k is
# centre + (x * cos 30 - y * sin 30, x * sin 30 + y * cos 30) for the local
# points (-60, -20), (60, -20), (60, 20), (-60, 20), with
# 60 * cos 30 = 51.9615242, 60 * sin 30 = 30, 20 * cos 30 = 17.3205081 and
# 20 * sin 30 = 10.
TILTED_CORNERS = np.array(
    [
        [200 - 51.9615242 + 10, 150 - 30 - 17.3205081],
        [200 + 51.9615242 + 10, 150 + 30 - 17.3205081],
        [200 + 51.9615242 - 10, 150 + 30 + 17.3205081],
        [200 - 51.9615242 - 10, 150 - 30 + 17.3205081],
    ]
)
# The smallest and the largest x and y of the four corners.
TILTED_BOUNDS = np.array([138.0384758, 102.6794919, 261.9615242, 197.3205081])


def oriented_row(
    *,
    cx: float = 200.0,
    cy: float = 150.0,
    width: float = 120.0,
    height: float = 40.0,
    degrees: float = 30.0,
    confidence: float = 0.9,
    class_id: int = 0,
    class_name: str = "forklift",
    detection_id: str = "forklift-0",
) -> dict:
    """Build one row of an oriented response; the default is the tilted box."""
    return {
        "obb": [cx, cy, width, height, math.radians(degrees)],
        "confidence": confidence,
        "class_id": class_id,
        "heading": CLASS_HEADING[class_name],
        "detection_id": detection_id,
        "class": class_name,
    }


def quadrilateral_row(
    corners: List[List[float]], **changes: Union[float, int, str]
) -> dict:
    """Build one row whose box is not a rectangle, as a perspective warp leaves it."""
    row = oriented_row(**changes)
    del row["obb"]
    return dict(row, geometry_type="quadrilateral", corners=corners)


def oriented_response(*rows: dict, class_heading: Optional[dict] = None) -> dict:
    """Build the JSON an oriented model answers with; no rows means no detections."""
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": WIDTH, "height": HEIGHT},
        "class_heading": dict(
            CLASS_HEADING if class_heading is None else class_heading
        ),
        "predictions": [dict(row) for row in rows],
    }


def image(frame: int = 0, video: str = "video") -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
        video_metadata=VideoMetadata(
            video_identifier=video,
            frame_number=frame,
            frame_timestamp=datetime.fromtimestamp(1_700_000_000 + frame),
            fps=30,
        ),
    )


def oriented(
    *rows: dict,
    tracker_ids: Optional[List[int]] = None,
    class_heading: Optional[dict] = None,
) -> Any:
    """Build the carrier the Oriented Object Detection Model block emits.

    Without rows the prediction is empty and keeps its header. ``tracker_ids``
    marks the rows as tracked, the way a tracker block does. ``class_heading``
    replaces the class table of the header.
    """
    response = oriented_response(*rows, class_heading=class_heading)
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response), image()
    )
    if not TENSOR:
        if tracker_ids is not None:
            detections.tracker_id = np.asarray(tracker_ids, dtype=int)
        return detections
    detections = native_obb_to_tensor(detections)
    if tracker_ids is not None:
        for entry, tracker_id in zip(detections.bboxes_metadata, tracker_ids):
            entry["tracker_id"] = int(tracker_id)
    return detections


def upright(
    boxes: List[List[float]],
    *,
    class_names: Optional[List[str]] = None,
    confidence: Optional[List[float]] = None,
    tracker_ids: Optional[List[int]] = None,
    kind: str = "object_detection",
) -> Any:
    """Build an ordinary prediction with the given ``xyxy`` boxes.

    ``kind`` is ``object_detection``, ``instance_segmentation`` (every box gets
    a mask that fills it) or ``keypoint_detection`` (every box gets two
    keypoints). Detection ids are fixed, so two builds are equal.
    """
    count = len(boxes)
    class_names = class_names or ["forklift"] * count
    class_ids = {"forklift": 0, "pallet": 1, "truck": 2}
    data = {
        "class_name": np.array(class_names, dtype=str),
        "detection_id": np.array([f"detection-{i}" for i in range(count)], dtype=str),
        "image_dimensions": np.array([[HEIGHT, WIDTH]] * count).reshape(count, 2),
    }
    mask = None
    if kind == "instance_segmentation":
        mask = np.zeros((count, HEIGHT, WIDTH), dtype=bool)
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            mask[index, int(y1) : int(y2), int(x1) : int(x2)] = True
    if kind == "keypoint_detection":
        data[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS] = np.array(
            [[[x1, y1], [x2, y2]] for x1, y1, x2, y2 in boxes], dtype=np.float32
        ).reshape(count, 2, 2)
        data[KEYPOINTS_CONFIDENCE_KEY_IN_SV_DETECTIONS] = np.full(
            (count, 2), 0.5, dtype=np.float32
        )
        data[KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS] = np.tile([0, 1], (count, 1))
        data[KEYPOINTS_CLASS_NAME_KEY_IN_SV_DETECTIONS] = np.tile(
            np.array(["front", "back"], dtype=object), (count, 1)
        )
    detections = sv.Detections(
        xyxy=np.array(boxes, dtype=np.float64).reshape(count, 4),
        confidence=np.array(confidence or [0.9] * count, dtype=np.float64),
        class_id=np.array([class_ids[name] for name in class_names], dtype=int),
        tracker_id=None if tracker_ids is None else np.array(tracker_ids, dtype=int),
        mask=mask,
        data=data,
    )
    if not TENSOR:
        return detections

    from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
        sv_detections_to_native,
        sv_detections_to_native_key_point_prediction,
    )

    if kind == "keypoint_detection":
        return sv_detections_to_native_key_point_prediction(detections)
    return sv_detections_to_native(detections)


def block(path: str, **init_parameters: Any) -> Any:
    """Instantiate the block of ``core_steps.<path>`` for the current mode."""
    module = importlib.import_module(
        f"roboflow_workflows.core_steps.{path}" + ("_tensor" if TENSOR else "")
    )
    classes = [
        value
        for value in vars(module).values()
        if inspect.isclass(value)
        and value.__module__ == module.__name__
        and callable(getattr(value, "run", None))
        and hasattr(value, "get_manifest")
    ]
    assert len(classes) == 1, classes
    return classes[0](**init_parameters)


def run(instance: Any, **overrides: Any) -> Dict[str, Any]:
    """Call ``run`` with the manifest defaults for everything not overridden."""
    fields = instance.get_manifest().model_fields
    arguments = {}
    for name in inspect.signature(instance.run).parameters:
        if name in overrides:
            arguments[name] = overrides[name]
        elif name in fields and fields[name].default is not PydanticUndefined:
            arguments[name] = fields[name].default
        else:
            raise AssertionError(f"the test gives no value for `{name}`")
    return instance.run(**arguments)


def boxes_part(prediction: Any) -> Any:
    """Return the detections of a prediction; a keypoint tuple holds them second."""
    return prediction[1] if isinstance(prediction, tuple) else prediction


def tracker_ids_of(prediction: Any) -> List[int]:
    prediction = boxes_part(prediction)
    if isinstance(prediction, sv.Detections):
        if prediction.tracker_id is None:
            return []
        return [int(value) for value in prediction.tracker_id]
    return [int(entry["tracker_id"]) for entry in prediction.bboxes_metadata or []]


def xyxy_of(prediction: Any) -> np.ndarray:
    xyxy = boxes_part(prediction).xyxy
    if hasattr(xyxy, "detach"):
        xyxy = xyxy.detach().cpu().numpy()
    return np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)


def rows_of(prediction: Any, key: str) -> list:
    """Read one per-row value of either carrier, as stored."""
    prediction = boxes_part(prediction)
    if isinstance(prediction, sv.Detections):
        return list(prediction.data[key])
    return [entry[key] for entry in prediction.bboxes_metadata or []]


def numbers_of(prediction: Any, name: str) -> list:
    """Read ``confidence`` or ``class_id`` of either carrier as Python numbers."""
    values = getattr(boxes_part(prediction), name)
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values).tolist()


def header_of(prediction: Any) -> dict:
    prediction = boxes_part(prediction)
    if isinstance(prediction, sv.Detections):
        return prediction.metadata
    return prediction.image_metadata or {}


def with_renumbered_tracker_ids(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copy the outputs of a run with tracker ids renumbered from 0.

    The tracker library numbers its tracks with one counter per process, so two
    runs over the same frames give different ids. Ids are renumbered in the
    order in which the run first shows them; everything else is left as it is.
    """
    order: Dict[int, int] = {}
    frames = deepcopy(frames)
    for outputs in frames:
        for prediction in outputs.values():
            prediction = boxes_part(prediction)
            if isinstance(prediction, sv.Detections):
                if prediction.tracker_id is not None:
                    prediction.tracker_id = np.array(
                        [
                            order.setdefault(int(v), len(order))
                            for v in prediction.tracker_id
                        ],
                        dtype=prediction.tracker_id.dtype,
                    )
                continue
            for entry in prediction.bboxes_metadata or []:
                entry["tracker_id"] = order.setdefault(
                    int(entry["tracker_id"]), len(order)
                )
    return frames


def differences(first: Any, second: Any, path: str = "output") -> List[str]:
    """List every place where two block outputs differ. Nothing is tolerated.

    Arrays and tensors must have the same dtype, shape and values (and device);
    dicts the same keys; every other value the same type and value.
    """
    if type(first) is not type(second):
        return [f"{path}: {type(first).__name__} != {type(second).__name__}"]
    if isinstance(first, np.ndarray):
        if first.dtype != second.dtype or first.shape != second.shape:
            return [
                f"{path}: {first.dtype}{first.shape} != {second.dtype}{second.shape}"
            ]
        return [] if np.array_equal(first, second) else [f"{path}: values differ"]
    if hasattr(first, "detach"):
        if (
            first.dtype != second.dtype
            or first.shape != second.shape
            or first.device != second.device
        ):
            return [f"{path}: dtype, shape or device differ"]
        return [] if bool((first == second).all()) else [f"{path}: values differ"]
    if isinstance(first, dict):
        if list(first) != list(second):
            return [f"{path}: keys {list(first)} != {list(second)}"]
        return [
            problem
            for key in first
            for problem in differences(first[key], second[key], f"{path}[{key!r}]")
        ]
    if isinstance(first, (list, tuple)):
        if len(first) != len(second):
            return [f"{path}: {len(first)} != {len(second)} items"]
        return [
            problem
            for index, (left, right) in enumerate(zip(first, second))
            for problem in differences(left, right, f"{path}[{index}]")
        ]
    if isinstance(first, sv.Detections):
        names = [
            "xyxy",
            "mask",
            "confidence",
            "class_id",
            "tracker_id",
            "data",
            "metadata",
        ]
    elif dataclasses.is_dataclass(first):
        names = [field.name for field in dataclasses.fields(first)]
    else:
        return [] if first == second else [f"{path}: {first!r} != {second!r}"]
    return [
        problem
        for name in names
        for problem in differences(
            getattr(first, name), getattr(second, name), f"{path}.{name}"
        )
    ]


def kind_names(kinds: List[Any]) -> List[str]:
    return [kind.name for kind in kinds]


def input_kind_names(manifest: Any, field: str = "detections") -> List[str]:
    """Read the kind names a manifest field accepts, in declared order."""
    schema = manifest.model_json_schema()
    return [entry["name"] for entry in schema["properties"][field]["kind"]]


def run_workflow(engine: Any, predictions: dict, *, serialize: bool) -> dict:
    """Run one frame of a workflow with the inputs ``image`` and ``predictions``."""
    return engine.run(
        runtime_parameters={
            "image": np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
            "predictions": [predictions],
        },
        serialize_results=serialize,
    )[0]


def tracker_ids_step(name: str, selector: str) -> dict:
    """A step that reads the tracker ids of detections inside the workflow."""
    return {
        "type": "roboflow_core/property_definition@v1",
        "name": name,
        "data": selector,
        "operations": [
            {"type": "DetectionsPropertyExtract", "property_name": "tracker_id"}
        ],
    }


def serialized_tracker_ids(result: dict) -> List[int]:
    """Read ``tracker_id`` of every row of a serialized oriented prediction.

    Every row must state it, as a plain ``int``.
    """
    ids = [row["tracker_id"] for row in result["predictions"]]
    assert all(type(value) is int for value in ids)
    return ids


ORIENTED_WORKFLOW_INPUTS = [
    {"type": "InferenceImage", "name": "image"},
    {
        "type": "WorkflowBatchInput",
        "name": "predictions",
        "kind": ["oriented_object_detection_prediction"],
    },
]
