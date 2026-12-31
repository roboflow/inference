"""Fixtures for the tests of the blocks that rewrite geometry of oriented detections.

Used by the tests of Detection Offset v2, Detections Merge v3, Detections List
Roll-Up v2, Detections Classes Replacement v2 and Detections Stitch v2. Every
test runs in the representation of the process: NumPy by default, tensor with
``ENABLE_TENSOR_DATA_REPRESENTATION=True``. ``block_module`` picks the sibling
file of that representation, so one test body covers both.
"""

import dataclasses
import importlib
import itertools
import math
import sys
import uuid
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Iterator, List, Optional, Union
from unittest import mock

import numpy as np
import supervision as sv
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import (
    is_native_obb,
    native_obb_from_inference,
    native_obb_to_tensor,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
    compose_perspective_transform,
)

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

TENSOR = ENABLE_TENSOR_DATA_REPRESENTATION
HEIGHT, WIDTH = 300, 400
CLASS_HEADING = {"forklift": True, "pallet": False}
ORIENTED_KIND = "oriented_object_detection_prediction"
COS_30, SIN_30 = math.sqrt(3) / 2, 0.5


def box(
    cx: float,
    cy: float,
    width: float,
    height: float,
    degrees: float,
    *,
    confidence: float = 0.9,
    class_id: int = 0,
    name: str = "forklift",
    heading: bool = True,
    detection_id: str = "forklift-0",
) -> dict:
    """Build one row of an oriented model response."""
    return {
        "obb": [cx, cy, width, height, math.radians(degrees)],
        "confidence": confidence,
        "class_id": class_id,
        "heading": heading,
        "detection_id": detection_id,
        "class": name,
    }


def quadrilateral(corners: list, **overrides: Union[float, str, bool]) -> dict:
    """Build one row whose footprint is a general quadrilateral (after a warp)."""
    row = box(0, 0, 1, 1, 0, **overrides)
    del row["obb"]
    return {**row, "geometry_type": "quadrilateral", "corners": corners}


# The box of the plan: 120 x 40 px, turned by 30 degrees, centred at (200, 150).
TILTED = box(200.0, 150.0, 120.0, 40.0, 30.0)
# Half of the front axis is 60 * (cos 30, sin 30) = (51.9615, 30); half of the
# side axis is 20 * (-sin 30, cos 30) = (-10, 17.3205). Corner 0 is the centre
# minus both, and the corners continue clockwise on screen.
TILTED_CORNERS = [
    [158.0385, 102.6795],
    [261.9615, 162.6795],
    [241.9615, 197.3205],
    [138.0385, 137.3205],
]
PALLET = box(
    90.0,
    60.0,
    60.0,
    30.0,
    -20.0,
    confidence=0.8,
    class_id=1,
    name="pallet",
    heading=False,
    detection_id="pallet-1",
)


def response(
    rows: List[dict],
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
    class_heading: Optional[dict] = None,
) -> dict:
    """Build the response of an oriented object detection model."""
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": width, "height": height},
        "class_heading": dict(
            CLASS_HEADING if class_heading is None else class_heading
        ),
        "predictions": [dict(row) for row in rows],
    }


def reference_image(width: int = WIDTH, height: int = HEIGHT) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((height, width, 3), dtype=np.uint8),
    )


def downscaled_reference_image() -> WorkflowImageData:
    """Build a 400 x 300 px image that is a half-size copy of an 800 x 600 px source.

    It carries the mapping of its pixels to the source, as an image resized
    inside a workflow does. Predictions made on it, or on crops of it, state
    that mapping (``perspective_transform`` and ``original_image``).
    """
    half_size = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
    return WorkflowImageData.copy_and_replace(
        reference_image(),
        perspective_transform=compose_perspective_transform(half_size, previous=None),
        projection_root_dimensions=(2 * HEIGHT, 2 * WIDTH),
    )


def source_mapping(detections: Any) -> dict:
    """Read the serialized fields that map a prediction to its source image."""
    serialized = serialise_native_obb(detections)
    return {
        key: serialized.get(key)
        for key in ("image", "original_image", "perspective_transform")
    }


def crop_of(
    image: WorkflowImageData, offset_x: int, offset_y: int, width: int, height: int
) -> WorkflowImageData:
    return WorkflowImageData.create_crop(
        origin_image_data=image,
        crop_identifier=f"crop-{offset_x}-{offset_y}",
        cropped_image=np.zeros((height, width, 3), dtype=np.uint8),
        offset_x=offset_x,
        offset_y=offset_y,
    )


def oriented(
    *rows: dict,
    image: Optional[WorkflowImageData] = None,
    class_heading: Optional[dict] = None,
) -> Any:
    """Build the carrier the Oriented Object Detection Model block emits.

    Args:
        rows: Response rows; none gives an empty prediction.
        image: The image the model saw; a 400 x 300 px workflow input by default.
        class_heading: The class table of the model.

    Returns:
        ``sv.Detections`` in NumPy mode, ``inference_models`` ``Detections`` in
        tensor mode.
    """
    image = reference_image() if image is None else image
    height, width = image.get_height_and_width()
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(
            response(
                list(rows), width=width, height=height, class_heading=class_heading
            )
        ),
        image,
    )
    return native_obb_to_tensor(detections) if TENSOR else detections


def upright(
    boxes: list,
    *,
    confidence: Optional[list] = None,
    class_id: Optional[list] = None,
    class_names: Optional[list] = None,
    image: Optional[WorkflowImageData] = None,
    mask: Optional[np.ndarray] = None,
    prediction_type: str = "object-detection",
) -> sv.Detections:
    """Build ordinary detections with the columns the model blocks write."""
    image = reference_image() if image is None else image
    height, width = image.get_height_and_width()
    count = len(boxes)
    class_id = [0] * count if class_id is None else class_id
    class_names = ["thing"] * count if class_names is None else class_names
    detections = sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float64).reshape(count, 4),
        confidence=np.asarray(
            (
                [0.5 + 0.1 * index for index in range(count)]
                if confidence is None
                else confidence
            ),
            dtype=np.float64,
        ),
        class_id=np.asarray(class_id, dtype=int),
        mask=mask,
        data={
            "class_name": np.asarray(class_names, dtype=str),
            "detection_id": np.asarray([f"det-{index}" for index in range(count)]),
            "inference_id": np.asarray(["inference-1"] * count),
            "prediction_type": np.asarray([prediction_type] * count),
            "image_dimensions": np.asarray([[height, width]] * count).reshape(count, 2),
        },
    )
    return attach_parents_coordinates_to_sv_detections(detections, image)


def carrier(detections: sv.Detections) -> Any:
    """Hand ordinary detections over in the representation of the process."""
    if not TENSOR:
        return detections
    from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
        sv_detections_to_native,
    )

    return sv_detections_to_native(detections)


def block_module(path: str) -> Any:
    """Import a block file, or its tensor sibling in tensor mode.

    Args:
        path: Dotted path under ``core_steps``, like ``fusion.detections_stitch.v2``.
    """
    name = f"roboflow_workflows.core_steps.{path}" + ("_tensor" if TENSOR else "")
    return importlib.import_module(name)


def grown(prediction: Any, offset: int = 2) -> Any:
    """Grow every box by ``offset`` px with Detection Offset v2.

    Each row of the result is a new detection that names the detection it
    grew from as its source (``parent_id`` in Workflow JSON).
    """
    block = block_module("transformations.detection_offset.v2")
    (result,) = block.DetectionOffsetBlockV2().run(
        predictions=[prediction],
        offset_width=offset,
        offset_height=offset,
        units="Pixels",
    )
    return result["predictions"]


def checked(output: Any) -> Any:
    """Check the carrier rules of an output that is an oriented prediction.

    The tests pass every output of a new block version through here, so each
    oriented output is checked with ``assert_native_invariants``. Any other
    output is returned as it is.
    """
    if is_native_obb(output):
        assert_native_invariants(output)
    return output


def serialized_rows(detections: Any) -> List[dict]:
    """Serialize oriented detections and return their rows."""
    return serialise_native_obb(detections)["predictions"]


def serialized_boxes(detections: Any) -> np.ndarray:
    """Read ``[cx, cy, width, height, degrees]`` of every serialized row."""
    rows = np.asarray(
        [row["obb"] for row in serialized_rows(detections)], dtype=float
    ).reshape(-1, 5)
    rows[:, 4] = np.degrees(rows[:, 4])
    return rows


def header_of(detections: Any) -> dict:
    if isinstance(detections, sv.Detections):
        return detections.metadata
    return detections.image_metadata


def stored(detections: Any, key: str) -> list:
    """Read one per-row value of either carrier as it is stored."""
    if isinstance(detections, sv.Detections):
        return [value for value in detections.data[key]]
    return [entry[key] for entry in detections.bboxes_metadata]


def numbers(values: Any) -> list:
    """Read ``xyxy``, ``confidence`` or ``class_id`` of either carrier as a list."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values).tolist()


def input_kinds(manifest: type, field: str) -> List[str]:
    """Read the kind names a manifest accepts for one input, in declared order."""
    schema = manifest.model_json_schema()["properties"][field]
    return [kind["name"] for kind in schema["kind"]]


def output_kinds(manifest: type, output: str) -> List[str]:
    """Read the kind names a manifest declares for one output, in declared order."""
    (definition,) = [o for o in manifest.describe_outputs() if o.name == output]
    return [kind.name for kind in definition.kind]


def both_manifests(path: str, name: str = "BlockManifest") -> tuple:
    """Import the manifest of a block file and of its tensor sibling."""
    package = f"roboflow_workflows.core_steps.{path}"
    return (
        getattr(importlib.import_module(package), name),
        getattr(importlib.import_module(f"{package}_tensor"), name),
    )


@contextmanager
def fixed_uuids() -> Iterator[None]:
    """Make every new detection id predictable while the context is open.

    Blocks mint ids with ``uuid.uuid4`` or with a ``uuid4`` name they imported.
    Both are replaced by a counter, so two runs inside two contexts produce the
    same ids and their outputs can be compared exactly.
    """
    counter = itertools.count(1)

    def numbered() -> uuid.UUID:
        return uuid.UUID(int=next(counter), version=4)

    real = uuid.uuid4
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(uuid, "uuid4", numbered))
        for name, module in list(sys.modules.items()):
            if name.startswith("roboflow_workflows.") and (
                getattr(module, "uuid4", None) is real
            ):
                stack.enter_context(mock.patch.object(module, "uuid4", numbered))
        yield


def assert_identical(first: Any, second: Any, path: str = "output") -> None:
    """Assert that two block outputs are equal in every value, dtype and device.

    Walks dicts, sequences, arrays, tensors, ``sv.Detections`` and the
    ``inference_models`` carriers. Nothing is compared with a tolerance.
    """
    assert type(first) is type(second), f"{path}: {type(first)} != {type(second)}"
    if isinstance(first, sv.Detections):
        for name in ("xyxy", "mask", "confidence", "class_id", "tracker_id"):
            assert_identical(
                getattr(first, name), getattr(second, name), f"{path}.{name}"
            )
        assert_identical(first.data, second.data, f"{path}.data")
        assert_identical(first.metadata, second.metadata, f"{path}.metadata")
    elif isinstance(first, dict):
        assert list(first) == list(second), f"{path}: keys differ"
        for key in first:
            assert_identical(first[key], second[key], f"{path}[{key!r}]")
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second), f"{path}: lengths differ"
        for index, (left, right) in enumerate(zip(first, second)):
            assert_identical(left, right, f"{path}[{index}]")
    elif isinstance(first, np.ndarray):
        assert first.dtype == second.dtype, f"{path}: {first.dtype} != {second.dtype}"
        assert first.shape == second.shape, f"{path}: shapes differ"
        if first.dtype == object:
            assert_identical(first.tolist(), second.tolist(), path)
        else:
            assert np.array_equal(
                first, second, equal_nan=first.dtype.kind == "f"
            ), f"{path}: {first} != {second}"
    elif hasattr(first, "detach"):
        assert first.dtype == second.dtype, f"{path}: {first.dtype} != {second.dtype}"
        assert first.device == second.device, f"{path}: devices differ"
        assert first.shape == second.shape, f"{path}: shapes differ"
        assert bool((first == second).all()), f"{path}: {first} != {second}"
    elif dataclasses.is_dataclass(first):
        for field in dataclasses.fields(first):
            assert_identical(
                getattr(first, field.name),
                getattr(second, field.name),
                f"{path}.{field.name}",
            )
    elif isinstance(first, sv.CompactMask):
        assert_identical(first.to_dense(), second.to_dense(), f"{path}.to_dense()")
    else:
        assert first == second, f"{path}: {first!r} != {second!r}"


class FixtureModelManager:
    """A model manager whose oriented model answers from a fixed list.

    The Oriented Object Detection Model block calls ``add_model`` and
    ``run_oriented_object_detection``; this is the seam the transport tests of
    oriented detections use. ``answer`` receives the size of one image and
    its position in the batch and returns the response rows for it.
    """

    def __init__(self, answer: Callable[[int, int, int], List[dict]]) -> None:
        self._answer = answer

    def add_model(self, **_: Any) -> None:
        pass

    def run_oriented_object_detection(self, images: list, **_: Any) -> list:
        responses = []
        for index, image in enumerate(images):
            height, width = image["value"].shape[:2]
            responses.append(
                response(self._answer(width, height, index), width=width, height=height)
            )
        return responses


def run_workflow(
    definition: dict,
    runtime_parameters: dict,
    model_manager: Optional[FixtureModelManager] = None,
) -> list:
    """Compile a workflow, run it through the Execution Engine and serialize."""
    engine = ExecutionEngine.init(
        workflow_definition=definition,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        max_concurrent_steps=1,
    )
    try:
        return engine.run(runtime_parameters=runtime_parameters, serialize_results=True)
    finally:
        engine.close()
