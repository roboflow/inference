"""Inputs and helpers shared by the tests of block versions that accept oriented detections.

The tests run in both data representations. ``block_module`` picks the NumPy
or the tensor sibling of a block, and the builders below return the carrier of
the active representation: ``sv.Detections`` in NumPy mode, ``inference_models``
``Detections`` in tensor mode.

The oriented fixture is one box of 120 x 40 px turned by 30 degrees around
(200, 150) on a 400 x 300 image. Its corners, by hand:

    corner 0  (158.04, 102.68)      corner 1  (261.96, 162.68)
    corner 3  (138.04, 137.32)      corner 2  (241.96, 197.32)

so its upright bounds are (138.04, 102.68, 261.96, 197.32): 11,728 px², against
4,800 px² for the box itself.
"""

import importlib
import inspect
import math
from dataclasses import replace
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple, Type, Union
from unittest import mock

import numpy as np
import pycocotools.mask as mask_utils
import supervision as sv
from pydantic_core import PydanticUndefined
from roboflow_workflows.core_steps.common.oriented import (
    native_obb_from_inference,
    native_obb_to_tensor,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.constants import RLE_MASK_KEY_IN_SV_DETECTIONS
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    IMAGE_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)
from roboflow_workflows.prototypes.block import (
    WorkflowBlock,
    WorkflowBlockManifest,
)

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

TENSOR = ENABLE_TENSOR_DATA_REPRESENTATION
HEIGHT, WIDTH = 300, 400
TRUE_AREA = 120 * 40
# Pixels of the rasterised tilted box, outline included. By Pick's theorem a
# lattice polygon covers area + boundary / 2 + 1 lattice points, and the
# boundary holds at most as many points as the perimeter is long (320 px).
TILTED_FOOTPRINT = (TRUE_AREA, TRUE_AREA + 320 // 2 + 1)

# (centre x, centre y, width, height, degrees, confidence, class id, heading,
#  detection id, class name)
TILTED = (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, 0, True, "forklift-0", "forklift")
SECOND = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-1", "pallet")
THIRD = (300.0, 220.0, 50.0, 20.0, 10.0, 0.7, 0, True, "forklift-2", "forklift")
# The "Tracker Id" text of the label blocks. Each entry: the tracker id of
# each row (`None`: the row has none), the labels when every row keeps its own
# tracker id, and the labels of a carrier that states tracker ids in every row
# or in none. Only a tensor carrier can hold a tracker id in some rows: its
# rows are separate dicts. A NumPy carrier and Workflow JSON read as input
# state tracker ids in every row or in none.
TRACKER_ID_LABELS = [
    ([42, None], ["42", "No Tracker ID"], ["No Tracker ID", "No Tracker ID"]),
    ([None, 42], ["No Tracker ID", "42"], ["No Tracker ID", "No Tracker ID"]),
    # 0 is an id.
    ([0, None], ["0", "No Tracker ID"], ["No Tracker ID", "No Tracker ID"]),
    ([None, 0], ["No Tracker ID", "0"], ["No Tracker ID", "No Tracker ID"]),
    ([42, 43], ["42", "43"], ["42", "43"]),
    ([0, 0], ["0", "0"], ["0", "0"]),
    ([None, None], ["No Tracker ID", "No Tracker ID"], ["No Tracker ID"] * 2),
    ([42], ["42"], ["42"]),
    ([None], ["No Tracker ID"], ["No Tracker ID"]),
    ([1, None, 3], ["1", "No Tracker ID", "3"], ["No Tracker ID"] * 3),
    ([None, 2, None], ["No Tracker ID", "2", "No Tracker ID"], ["No Tracker ID"] * 3),
]
# (x, y) points inside the tilted box, at least 8 px from its outline.
INSIDE = [(200, 150), (250, 165), (150, 135)]
# (x, y) points inside the upright bounds of the tilted box but at least 14 px
# outside the box itself: a block that uses the bounds changes them.
OUTSIDE_IN_BOUNDS = [(140, 104), (260, 195), (145, 190), (255, 108)]
# A convex quadrilateral that is not a rectangle, as a perspective correction
# leaves it. Shoelace area: 5,500 px². The edge corner 0 -> corner 1 is 100 px
# long and the edge corner 0 -> corner 3 is 50 px long.
QUADRILATERAL = [[100.0, 100.0], [200.0, 100.0], [220.0, 150.0], [100.0, 150.0]]
QUADRILATERAL_AREA = 5500
# As above; the perimeter is 100 + 53.9 + 120 + 50 = 323.9 px.
QUADRILATERAL_FOOTPRINT = (QUADRILATERAL_AREA, QUADRILATERAL_AREA + 324 // 2 + 1)

ALL_KINDS = [
    OBJECT_DETECTION_PREDICTION_KIND.name,
    INSTANCE_SEGMENTATION_PREDICTION_KIND.name,
    KEYPOINT_DETECTION_PREDICTION_KIND.name,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND.name,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND.name,
]


def block_module(path: str) -> ModuleType:
    """Import a block module by its NumPy path, or its tensor sibling in tensor mode."""
    name = f"roboflow_workflows.core_steps.{path}" + ("_tensor" if TENSOR else "")
    return importlib.import_module(name)


def both_siblings(path: str) -> list:
    """Import the NumPy module and its tensor sibling."""
    name = f"roboflow_workflows.core_steps.{path}"
    return [importlib.import_module(name), importlib.import_module(name + "_tensor")]


def make_block(module: ModuleType, **init_parameters: Any) -> WorkflowBlock:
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


def run_block(block: WorkflowBlock, **overrides: Any) -> dict:
    """Call ``run`` with the manifest defaults for everything not overridden."""
    fields = block.get_manifest().model_fields
    arguments = {}
    for name in inspect.signature(block.run).parameters:
        if name in overrides:
            arguments[name] = overrides[name]
        elif name in fields and fields[name].default is not PydanticUndefined:
            arguments[name] = fields[name].default
        elif name in fields and fields[name].default_factory is not None:
            arguments[name] = fields[name].default_factory()
        else:
            raise AssertionError(f"the test gives no value for `{name}`")
    unknown = set(overrides) - set(arguments)
    assert not unknown, f"`run` does not take {sorted(unknown)}"
    return block.run(**arguments)


def noise(seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).integers(
        0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8
    )


def grey(value: int = 100) -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), value, dtype=np.uint8)


def workflow_image(pixels: np.ndarray) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=pixels.copy(),
    )


def oriented_payload(*rows: tuple) -> dict:
    """Build the JSON a workflow receives for oriented detections."""
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": WIDTH, "height": HEIGHT},
        # The classes of the fixtures, and those the rows name.
        "class_heading": {
            "forklift": True,
            "pallet": False,
            **{row[9]: row[7] for row in rows},
        },
        "predictions": [
            {
                "obb": [cx, cy, w, h, math.radians(degrees)],
                "confidence": confidence,
                "class_id": class_id,
                "heading": heading,
                "detection_id": detection_id,
                "class": name,
            }
            for (
                cx,
                cy,
                w,
                h,
                degrees,
                confidence,
                class_id,
                heading,
                detection_id,
                name,
            ) in rows
        ],
    }


def quadrilateral_payload() -> dict:
    payload = oriented_payload()
    payload["predictions"] = [
        {
            "geometry_type": "quadrilateral",
            "corners": QUADRILATERAL,
            "confidence": 0.9,
            "class_id": 0,
            "heading": True,
            "detection_id": "forklift-0",
            "class": "forklift",
        }
    ]
    return payload


def _carrier(payload: dict) -> Union[sv.Detections, TensorNativeDetections]:
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(payload), workflow_image(grey())
    )
    return native_obb_to_tensor(detections) if TENSOR else detections


def oriented(*rows: tuple) -> Union[sv.Detections, TensorNativeDetections]:
    """Build the carrier the Oriented Object Detection Model block emits.

    Without arguments: the one tilted box. ``oriented(TILTED, SECOND)`` adds a
    box of a class without a front.
    """
    return _carrier(oriented_payload(*(rows or (TILTED,))))


def empty_oriented() -> Union[sv.Detections, TensorNativeDetections]:
    return _carrier(oriented_payload())


def quadrilateral() -> Union[sv.Detections, TensorNativeDetections]:
    return _carrier(quadrilateral_payload())


def with_tracker_ids(
    predictions: Union[sv.Detections, TensorNativeDetections], tracker_ids: List[int]
) -> Union[sv.Detections, TensorNativeDetections]:
    """Return oriented predictions that carry tracker ids."""
    if isinstance(predictions, sv.Detections):
        predictions.tracker_id = np.asarray(tracker_ids)
        return predictions
    return replace(
        predictions,
        bboxes_metadata=[
            dict(entry, tracker_id=tracker_id)
            for entry, tracker_id in zip(predictions.bboxes_metadata, tracker_ids)
        ],
    )


def tracked_payload(tracker_ids: List[Optional[int]]) -> dict:
    """Oriented detections JSON; a row without a tracker id states none."""
    payload = oriented_payload(*(TILTED, SECOND, THIRD)[: len(tracker_ids)])
    for row, tracker_id in zip(payload["predictions"], tracker_ids):
        if tracker_id is not None:
            row["tracker_id"] = tracker_id
    return payload


def tracked(
    tracker_ids: List[Optional[int]],
) -> Union[sv.Detections, TensorNativeDetections]:
    """Build oriented detections of the active representation with tracker ids.

    In tensor mode each row with a tracker id gets its `tracker_id` entry, as
    a block that writes tracker ids leaves it; the other rows get none. In
    NumPy mode the carrier is read from JSON, so it has tracker ids only when
    every row states one.
    """
    if not TENSOR:
        return _carrier(tracked_payload(tracker_ids))
    carrier = oriented(*(TILTED, SECOND, THIRD)[: len(tracker_ids)])
    return replace(
        carrier,
        bboxes_metadata=[
            dict(entry) if tracker_id is None else dict(entry, tracker_id=tracker_id)
            for entry, tracker_id in zip(carrier.bboxes_metadata, tracker_ids)
        ],
    )


def partly_tracked_upright(tracker_ids: List[Optional[int]]) -> TensorNativeDetections:
    """Build ordinary tensor detections with a tracker id in some rows only."""
    assert TENSOR, "only a tensor carrier holds a tracker id in some rows"
    carrier = upright()
    entries = []
    for entry, tracker_id in zip(carrier.bboxes_metadata, tracker_ids):
        entry = {key: value for key, value in entry.items() if key != "tracker_id"}
        if tracker_id is not None:
            entry["tracker_id"] = tracker_id
        entries.append(entry)
    assert len(entries) == len(carrier.bboxes_metadata)
    return replace(carrier, bboxes_metadata=entries)


class DrawnTexts:
    """Record the labels the `annotate` of an annotator class gets, and still draw."""

    def __init__(
        self, annotator_class: Type[Union[sv.LabelAnnotator, sv.RichLabelAnnotator]]
    ) -> None:
        self._annotator_class = annotator_class
        self.calls: List[List[str]] = []

    def __enter__(self) -> "DrawnTexts":
        annotate, calls = self._annotator_class.annotate, self.calls

        def spy(annotator: Any, *args: Any, **kwargs: Any) -> np.ndarray:
            calls.append([str(label) for label in kwargs["labels"]])
            return annotate(annotator, *args, **kwargs)

        self._patch = mock.patch.object(self._annotator_class, "annotate", spy)
        self._patch.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._patch.stop()


def _upright_sv(kind: str) -> sv.Detections:
    count = 3
    data = {
        "class_name": np.array(["cat", "dog", "cat"]),
        "detection_id": np.array(["a", "b", "c"]),
        "parent_id": np.array(["image"] * count),
        "image_dimensions": np.array([[HEIGHT, WIDTH]] * count),
        "prediction_type": np.array(
            [
                {
                    "keypoints": "keypoint-detection",
                    "instance_segmentation": "instance-segmentation",
                    "rle_instance_segmentation": "instance-segmentation",
                }.get(kind, "object-detection")
            ]
            * count
        ),
    }
    if kind == "keypoints":
        data["keypoints_xy"] = np.array(
            [[[30.0, 40.0], [60.0, 80.0]]] * count, dtype=np.float64
        )
        data["keypoints_confidence"] = np.array([[0.9, 0.8]] * count)
        data["keypoints_class_id"] = np.array([[0, 1]] * count)
        data["keypoints_class_name"] = np.array([["nose", "tail"]] * count)
    mask = None
    if kind in ("instance_segmentation", "rle_instance_segmentation"):
        mask = np.zeros((count, HEIGHT, WIDTH), dtype=bool)
        mask[0, 50:100, 30:90] = True
        mask[1, 120:260, 150:330] = True
        mask[2, 150:200, 210:260] = True
        # A part of the third mask reaches past its box.
        mask[2, 170:180, 255:290] = True
    if kind == "rle_instance_segmentation":
        # Masks travel run-length encoded in a data column; `mask` stays empty.
        data[RLE_MASK_KEY_IN_SV_DETECTIONS] = np.array(
            [mask_utils.encode(np.asfortranarray(one)) for one in mask], dtype=object
        )
        mask = None
    return sv.Detections(
        xyxy=np.array(
            [
                [20.5, 40.0, 120.0, 110.7],
                [150.0, 120.0, 330.0, 260.0],
                [200.0, 140.0, 260.0, 210.0],
            ],
            dtype=np.float64,
        ),
        mask=mask,
        confidence=np.array([0.9, 0.8, 0.7]),
        class_id=np.array([0, 1, 0]),
        tracker_id=np.array([5, 6, 7]),
        data=data,
    )


def upright(
    kind: str = "object_detection", first_row: int = 0
) -> Union[sv.Detections, TensorNativePrediction]:
    """Build ordinary detections: three overlapping boxes of two classes.

    ``kind`` is one of ``UPRIGHT_KINDS``: the four kinds of prediction the
    earlier block versions accept, and ``empty``. ``first_row`` drops the rows
    before it.
    """
    detections = _upright_sv(kind)[first_row:]
    if kind == "empty":
        detections = detections[:0]
    if not TENSOR:
        return detections
    from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
        sv_detections_to_native,
        sv_detections_to_native_key_point_prediction,
    )

    if kind == "keypoints":
        return sv_detections_to_native_key_point_prediction(detections)
    return sv_detections_to_native(detections)


UPRIGHT_KINDS = [
    "object_detection",
    "instance_segmentation",
    "rle_instance_segmentation",
    "keypoints",
    "empty",
]


def pixels_of(result: dict) -> np.ndarray:
    return result["image"].numpy_image


def changed(output: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Return a boolean ``(height, width)`` array: where the output differs."""
    return (output != source).any(axis=2)


def count_within(count: Union[int, np.integer], limits: Tuple[int, int]) -> bool:
    """Tell whether a pixel count lies within ``(low, high)``, both included."""
    low, high = limits
    return low <= int(count) <= high


def at(array: np.ndarray, points: List[Tuple[int, int]]) -> list:
    """Read ``array`` at ``(x, y)`` points."""
    return [array[y, x].tolist() for x, y in points]


class UntouchedInput:
    """Check that a block leaves its oriented input as it got it."""

    def __init__(
        self, predictions: Union[sv.Detections, TensorNativeDetections]
    ) -> None:
        self._predictions = predictions
        self._before = serialise_native_obb(predictions)
        assert_native_invariants(predictions)

    def check(self) -> None:
        assert_native_invariants(self._predictions)
        assert serialise_native_obb(self._predictions) == self._before
        if isinstance(self._predictions, sv.Detections):
            assert self._predictions.mask is None


def run_workflow(
    step: Dict[str, Any],
    predictions_inputs: Dict[str, dict],
    pixels: np.ndarray,
    init_parameters: Optional[dict] = None,
) -> np.ndarray:
    """Compile and run a one-step workflow whose predictions are workflow inputs.

    Args:
        step: The step definition; ``name`` is added here. It refers to the
            image as ``$inputs.image`` and to predictions as ``$inputs.<name>``.
        predictions_inputs: Oriented detections JSON per input name.
        pixels: The image.
        init_parameters: Init parameters for the Execution Engine.

    Returns:
        The pixels of the ``image`` output of the step.
    """
    definition = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}]
        + [
            {
                "type": "WorkflowBatchInput",
                "name": name,
                "kind": [ORIENTED_OBJECT_DETECTION_PREDICTION_KIND.name],
            }
            for name in predictions_inputs
        ],
        "steps": [dict(step, name="step")],
        "outputs": [
            {"type": "JsonField", "name": "image", "selector": "$steps.step.image"}
        ],
    }
    engine = ExecutionEngine.init(
        workflow_definition=definition, init_parameters=init_parameters or {}
    )
    try:
        [result] = engine.run(
            runtime_parameters={
                "image": pixels.copy(),
                **{name: [value] for name, value in predictions_inputs.items()},
            }
        )
    finally:
        engine.close()
    return result["image"].numpy_image


def input_kinds(
    manifest: Type[WorkflowBlockManifest], field: str = "predictions"
) -> List[str]:
    """Read the kinds a manifest field accepts, from the block's JSON schema."""
    return [
        kind["name"]
        for kind in manifest.model_json_schema()["properties"][field]["kind"]
    ]


def assert_image_output(manifest: Type[WorkflowBlockManifest]) -> None:
    assert manifest.describe_outputs() == [
        OutputDefinition(name="image", kind=[IMAGE_KIND])
    ]


def assert_siblings_declare_the_same_block(
    path: str, field: str = "predictions"
) -> None:
    """Check that the NumPy and the tensor manifest describe one block."""
    numpy_manifest, tensor_manifest = (
        make_block(module).get_manifest() for module in both_siblings(path)
    )
    assert list(numpy_manifest.model_fields) == list(tensor_manifest.model_fields)
    assert (
        numpy_manifest.model_fields["type"].annotation
        == tensor_manifest.model_fields["type"].annotation
    )
    assert input_kinds(numpy_manifest, field) == input_kinds(tensor_manifest, field)
    numpy_schema = numpy_manifest.model_json_schema()
    tensor_schema = tensor_manifest.model_json_schema()
    for name, description in numpy_schema["properties"].items():
        if "kind" not in description:
            assert tensor_schema["properties"][name] == description, name
    for key in ("name", "version", "short_description", "long_description"):
        assert numpy_schema[key] == tensor_schema[key], key
    assert [o.name for o in numpy_manifest.describe_outputs()] == [
        o.name for o in tensor_manifest.describe_outputs()
    ]
