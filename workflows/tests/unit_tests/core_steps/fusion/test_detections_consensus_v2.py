"""Detections Consensus v2: v1 for ordinary detections, plus oriented detections.

Every test runs with the NumPy and with the tensor data representation: the
block module and the fixtures follow ``ENABLE_TENSOR_DATA_REPRESENTATION``.

* The manifest (type, kinds, outputs) and the registration.
* Ordinary (upright) input gives exactly the output of v1.
* Oriented input, with expected values computed by hand for one 120x40 box
  turned by 30 degrees, and for empty predictions.
* Oriented and ordinary sources together.
* The block compiles and runs in a workflow through the Execution Engine.

Hand-computed geometry used below. The box: centre (200, 150), 120 wide,
40 high, turned by 30 degrees (cos = 0.8660254, sin = 0.5).

* corner k = centre + (x * cos - y * sin, x * sin + y * cos) for the local
  points (-60, -20), (60, -20), (60, 20), (-60, 20):
  (158.03848, 102.67949), (261.96152, 162.67949), (241.96152, 197.32051),
  (138.03848, 137.32051);
* upright bounds: (138.03848, 102.67949, 261.96152, 197.32051), an area of
  123.92304 * 94.64102 = 11728.203;
* the same box moved by 1 px along x: in the box's own axes the move is
  0.8660254 along the width and 0.5 along the height, so the shared area is
  (120 - 0.8660254) * (40 - 0.5) = 4705.792 and the overlap is
  4705.792 / (9600 - 4705.792) = 0.96151;
* the same box turned by -30 degrees (it crosses the first one at 60 degrees):
  two strips 40 wide crossing at 60 degrees share a rhombus of
  40 * 40 / sin(60 deg) = 1847.521, so the overlap is
  1847.521 / (9600 - 1847.521) = 0.23831. Their upright bounds are equal;
* the box against its own upright bounds: the box lies inside them, so the
  overlap is 4800 / 11728.203 = 0.40927.
"""

import importlib
import math
import random
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError
from roboflow_workflows.core_steps import loader
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import (
    is_native_obb,
    native_corners,
    native_obb_from_inference,
    native_obb_to_sv,
    native_obb_to_tensor,
    replace_native_corners,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.oriented_geometry import oriented_iou
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAMES_KEY,
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
    INFERENCE_ID_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    PREDICTION_TYPE_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_ID_KEY,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    OriginCoordinatesSystem,
    VideoMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.introspection.blocks_loader import (
    describe_available_blocks,
)

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

TENSOR = ENABLE_TENSOR_DATA_REPRESENTATION
_SUFFIX = "_tensor" if TENSOR else ""
v1 = importlib.import_module(
    f"roboflow_workflows.core_steps.fusion.detections_consensus.v1{_SUFFIX}"
)
v2 = importlib.import_module(
    f"roboflow_workflows.core_steps.fusion.detections_consensus.v2{_SUFFIX}"
)

HEIGHT, WIDTH = 300, 400
ORIENTED_PREDICTION_TYPE = "oriented-object-detection"

# (centre x, centre y, width, height, degrees, confidence, class id, heading,
#  detection id, class name)
TILTED = (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, 0, True, "forklift-a", "forklift")
SHIFTED = (201.0, 150.0, 120.0, 40.0, 30.0, 0.7, 0, True, "forklift-b", "forklift")
CROSSING = (200.0, 150.0, 120.0, 40.0, -30.0, 0.7, 0, True, "forklift-c", "forklift")
TILTED_CORNERS = [
    [158.03848, 102.67949],
    [261.96152, 162.67949],
    [241.96152, 197.32051],
    [138.03848, 137.32051],
]
TILTED_BOUNDS = [138.03848, 102.67949, 261.96152, 197.32051]
CLASS_HEADING = {"forklift": True, "pallet": False}


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def _image() -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
    )


def _response(
    rows: Sequence[tuple], class_heading: Optional[dict] = None, **extras: Any
) -> dict:
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": WIDTH, "height": HEIGHT},
        "class_heading": dict(class_heading or CLASS_HEADING),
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
        **extras,
    }


def _oriented(*rows: tuple, class_heading: Optional[dict] = None, **extras: Any) -> Any:
    """Build what the Oriented Object Detection Model block emits for the rows."""
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(_response(rows, class_heading, **extras)), _image()
    )
    return native_obb_to_tensor(detections) if TENSOR else detections


def _upright(
    *rows: tuple,
    masks: Optional[np.ndarray] = None,
    image_hw: Tuple[int, int] = (HEIGHT, WIDTH),
) -> Any:
    """Build ordinary detections, as an Object Detection Model block emits them.

    A row is (x_min, y_min, x_max, y_max, confidence, class id, detection id,
    class name). ``masks`` (N, H, W) makes them instance segmentation.
    """
    count = len(rows)
    xyxy = np.array([row[:4] for row in rows], dtype=np.float64).reshape(count, 4)
    confidence = [row[4] for row in rows]
    class_id = [row[5] for row in rows]
    detection_ids = [row[6] for row in rows]
    class_names = [row[7] for row in rows]
    height, width = image_hw
    if TENSOR:
        import torch

        from inference_models.models.base.instance_segmentation import (
            InstanceDetections,
        )
        from inference_models.models.base.object_detection import Detections

        fields = dict(
            xyxy=torch.tensor(xyxy, dtype=torch.float32),
            class_id=torch.tensor(class_id, dtype=torch.long),
            confidence=torch.tensor(confidence, dtype=torch.float32),
            image_metadata={
                CLASS_NAMES_KEY: dict(zip(class_id, class_names)),
                PARENT_ID_KEY: "image",
                PARENT_COORDINATES_KEY: [0, 0],
                PARENT_DIMENSIONS_KEY: [height, width],
                ROOT_PARENT_ID_KEY: "image",
                ROOT_PARENT_COORDINATES_KEY: [0, 0],
                ROOT_PARENT_DIMENSIONS_KEY: [height, width],
                IMAGE_DIMENSIONS_KEY: [height, width],
                PREDICTION_TYPE_KEY: "object-detection",
            },
            bboxes_metadata=[{DETECTION_ID_KEY: value} for value in detection_ids],
        )
        if masks is None:
            return Detections(**fields)
        return InstanceDetections(mask=torch.tensor(masks, dtype=torch.bool), **fields)
    return sv.Detections(
        xyxy=xyxy,
        confidence=np.array(confidence, dtype=np.float64),
        class_id=np.array(class_id, dtype=int),
        mask=masks,
        data={
            "class_name": np.array(class_names, dtype=str),
            DETECTION_ID_KEY: np.array(detection_ids, dtype=str),
            PARENT_ID_KEY: np.array(["image"] * count, dtype=str),
            PREDICTION_TYPE_KEY: np.array(["object-detection"] * count, dtype=str),
            PARENT_COORDINATES_KEY: np.array([[0, 0]] * count).reshape(count, 2),
            PARENT_DIMENSIONS_KEY: np.array([[height, width]] * count).reshape(
                count, 2
            ),
            ROOT_PARENT_ID_KEY: np.array(["image"] * count, dtype=str),
            ROOT_PARENT_COORDINATES_KEY: np.array([[0, 0]] * count).reshape(count, 2),
            ROOT_PARENT_DIMENSIONS_KEY: np.array([[height, width]] * count).reshape(
                count, 2
            ),
            IMAGE_DIMENSIONS_KEY: np.array([[height, width]] * count).reshape(count, 2),
        },
    )


def _run(module: Any, sources: List[Any], **overrides: Any) -> dict:
    """Run one image through a consensus block; unset parameters take defaults."""
    block_class = getattr(module, "DetectionsConsensusBlockV1", None) or getattr(
        module, "DetectionsConsensusBlockV2"
    )
    parameters = dict(
        required_votes=2,
        class_aware=True,
        iou_threshold=0.3,
        confidence=0.0,
        classes_to_consider=None,
        required_objects=None,
        presence_confidence_aggregation=module.AggregationMode.MAX,
        detections_merge_confidence_aggregation=module.AggregationMode.AVERAGE,
        detections_merge_coordinates_aggregation=module.AggregationMode.AVERAGE,
        detections_merge_mask_aggregation=module.MaskAggregationMode.UNION,
    )
    parameters.update(overrides)
    [result] = block_class().run(
        predictions_batches=[[source] for source in sources], **parameters
    )
    return result


def _host(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if hasattr(value, "detach") else value


def _rows(detections: Any) -> List[dict]:
    """Read an oriented result as one dict per row, the same in both modes."""
    assert_native_invariants(detections)
    source = native_obb_to_sv(detections)
    return [
        {
            "corners": source.data["xyxyxyxy"][index].tolist(),
            "xyxy": _host(detections.xyxy)[index].tolist(),
            "confidence": float(source.confidence[index]),
            "class_id": int(source.class_id[index]),
            "class_name": str(source.data["class_name"][index]),
            "heading": bool(source.data["heading"][index]),
            "detection_id": str(source.data[DETECTION_ID_KEY][index]),
        }
        for index in range(len(source))
    ]


def _header(detections: Any) -> dict:
    return detections.image_metadata if TENSOR else detections.metadata


# --------------------------------------------------------------------------
# Manifest and registration
# --------------------------------------------------------------------------


def _manifest_definition(type_name: str) -> dict:
    return {
        "type": type_name,
        "name": "consensus",
        "predictions_batches": ["$steps.a.predictions", "$steps.b.predictions"],
        "required_votes": 2,
    }


def test_manifest_parses_the_v2_type_with_the_defaults_of_v1() -> None:
    result = v2.BlockManifest.model_validate(
        _manifest_definition("roboflow_core/detections_consensus@v2")
    )
    expected = v1.BlockManifest.model_validate(
        _manifest_definition("roboflow_core/detections_consensus@v1")
    )

    assert result.type == "roboflow_core/detections_consensus@v2"
    assert result.model_dump(mode="json", exclude={"type"}) == expected.model_dump(
        mode="json", exclude={"type"}
    )
    assert set(v2.BlockManifest.model_fields) == set(v1.BlockManifest.model_fields)


@pytest.mark.parametrize(
    "type_name", ["roboflow_core/detections_consensus@v1", "DetectionsConsensus"]
)
def test_manifest_leaves_the_identifiers_of_v1_to_v1(type_name: str) -> None:
    with pytest.raises(ValidationError):
        v2.BlockManifest.model_validate(_manifest_definition(type_name))

    assert v1.BlockManifest.model_validate(_manifest_definition(type_name))


def _input_kinds(manifest: type) -> List[str]:
    schema = manifest.model_json_schema()
    return [
        kind["name"]
        for kind in schema["properties"]["predictions_batches"]["items"]["kind"]
    ]


def test_manifest_accepts_and_returns_oriented_detections() -> None:
    oriented = "oriented_object_detection_prediction"

    assert _input_kinds(v2.BlockManifest) == _input_kinds(v1.BlockManifest) + [oriented]
    outputs = {
        output.name: [kind.name for kind in output.kind]
        for output in v2.BlockManifest.describe_outputs()
    }
    previous_outputs = {
        output.name: [kind.name for kind in output.kind]
        for output in v1.BlockManifest.describe_outputs()
    }
    assert outputs == {
        "predictions": [
            "object_detection_prediction",
            "instance_segmentation_prediction",
            oriented,
        ],
        "object_present": ["boolean", "dictionary"],
        "presence_confidence": ["float_zero_to_one", "dictionary"],
    }
    assert outputs == {
        **previous_outputs,
        "predictions": previous_outputs["predictions"] + [oriented],
    }
    assert v2.BlockManifest.get_parameters_accepting_batches() == [
        "predictions_batches"
    ]
    assert (
        v2.BlockManifest.get_execution_engine_compatibility()
        == v1.BlockManifest.get_execution_engine_compatibility()
    )
    assert v2.BlockManifest.model_json_schema()["version"] == "v2"


def test_both_versions_are_registered() -> None:
    blocks = loader.load_blocks()

    assert v1.DetectionsConsensusBlockV1 in blocks
    assert v2.DetectionsConsensusBlockV2 in blocks
    assert v2.DetectionsConsensusBlockV2.get_manifest() is v2.BlockManifest


def test_describe_available_blocks_lists_both_versions() -> None:
    described = {
        block.manifest_type_identifier: block
        for block in describe_available_blocks(dynamic_blocks=[]).blocks
        if "detections_consensus" in block.manifest_type_identifier
    }

    assert sorted(described) == [
        "roboflow_core/detections_consensus@v1",
        "roboflow_core/detections_consensus@v2",
    ]
    current = described["roboflow_core/detections_consensus@v2"]
    previous = described["roboflow_core/detections_consensus@v1"]
    assert current.block_class is v2.DetectionsConsensusBlockV2
    assert current.manifest_type_identifier_aliases == []
    assert previous.manifest_type_identifier_aliases == ["DetectionsConsensus"]
    assert current.human_friendly_block_name == previous.human_friendly_block_name
    assert [
        (output.name, [kind.name for kind in output.kind])
        for output in current.outputs_manifest
    ] == [
        (
            "predictions",
            [
                "object_detection_prediction",
                "instance_segmentation_prediction",
                "oriented_object_detection_prediction",
            ],
        ),
        ("object_present", ["boolean", "dictionary"]),
        ("presence_confidence", ["float_zero_to_one", "dictionary"]),
    ]


# --------------------------------------------------------------------------
# Ordinary input gives exactly the output of v1
# --------------------------------------------------------------------------


def _comparable(value: Any) -> Any:
    """Turn a result into plain values that compare exactly, dtype included."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return ("array", str(value.dtype), value.shape, value.tolist())
    if isinstance(value, np.generic):
        return ("scalar", str(value.dtype), value.item())
    if isinstance(value, dict):
        return {str(key): _comparable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_comparable(item) for item in value]
    if isinstance(value, sv.Detections):
        return {
            "type": "sv.Detections",
            "xyxy": _comparable(value.xyxy),
            "mask": _comparable(value.mask),
            "confidence": _comparable(value.confidence),
            "class_id": _comparable(value.class_id),
            "tracker_id": _comparable(value.tracker_id),
            "data": _comparable(dict(value.data)),
            "metadata": _comparable(dict(value.metadata)),
        }
    if hasattr(value, "bboxes_metadata"):
        return {
            "type": type(value).__name__,
            "xyxy": _comparable(value.xyxy),
            "mask": _comparable(getattr(value, "mask", None)),
            "confidence": _comparable(value.confidence),
            "class_id": _comparable(value.class_id),
            "image_metadata": _comparable(value.image_metadata),
            "bboxes_metadata": _comparable(value.bboxes_metadata),
        }
    return value


def _outcome(
    module: Any, build_sources: Callable[[], List[Any]], **parameters: Any
) -> Any:
    """The comparable result of one run, or the error it raises.

    ``uuid4`` gives the same ids in both versions, so the ids of the merged
    detections are part of the comparison.
    """
    counter = iter(range(1_000_000))
    with mock.patch.object(module, "uuid4", side_effect=lambda: f"id-{next(counter)}"):
        try:
            return _comparable(_run(module, build_sources(), **parameters))
        except Exception as error:  # the error is part of the behaviour
            return f"raises {type(error).__name__}: {error}"


def _both_versions(
    build_sources: Callable[[], List[Any]], **parameters: Any
) -> Tuple[Any, Any]:
    def for_module(module: Any) -> dict:
        return {
            name: (
                getattr(module, type(value).__name__)(value.value)
                if type(value).__name__ in ("AggregationMode", "MaskAggregationMode")
                else value
            )
            for name, value in parameters.items()
        }

    return (
        _outcome(v1, build_sources, **for_module(v1)),
        _outcome(v2, build_sources, **for_module(v2)),
    )


def _box_mask(box: Sequence[float], image_hw: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(image_hw, dtype=bool)
    x_min, y_min, x_max, y_max = (int(value) for value in box)
    mask[y_min:y_max, x_min:x_max] = True
    return mask


def test_v2_matches_v1_for_upright_input_when_two_sources_agree() -> None:
    def build_sources() -> List[Any]:
        return [
            _upright(
                (10, 20, 110, 80, 0.9, 0, "a-0", "car"),
                (200, 100, 260, 160, 0.6, 1, "a-1", "truck"),
            ),
            _upright(
                (12, 22, 112, 84, 0.7, 0, "b-0", "car"),
                (300, 200, 340, 240, 0.8, 1, "b-1", "truck"),
            ),
        ]

    previous, current = _both_versions(build_sources)

    assert current == previous
    assert not isinstance(previous, str)
    # One merged detection: the two cars. The trucks do not overlap.
    assert previous["predictions"]["xyxy"][2] == (1, 4)
    assert previous["object_present"] is True


@pytest.mark.parametrize("confidence_mode", ["average", "max", "min"])
@pytest.mark.parametrize("coordinates_mode", ["average", "max", "min"])
@pytest.mark.parametrize("mask_mode", ["union", "intersection", "max", "min"])
def test_v2_matches_v1_for_upright_input_in_every_aggregation_mode(
    confidence_mode: str, coordinates_mode: str, mask_mode: str
) -> None:
    boxes = [(10, 20, 110, 80), (14, 26, 100, 90), (8, 18, 120, 84)]
    confidences = [0.9, 0.5, 0.7]

    def build_sources() -> List[Any]:
        return [
            _upright(
                (*box, confidence, 0, f"s{index}-0", "car"),
                masks=np.stack([_box_mask(box, (HEIGHT, WIDTH))]),
            )
            for index, (box, confidence) in enumerate(zip(boxes, confidences))
        ] + [_upright((16, 22, 108, 82, 0.8, 0, "plain-0", "car"))]

    previous, current = _both_versions(
        build_sources,
        required_votes=3,
        detections_merge_confidence_aggregation=v1.AggregationMode(confidence_mode),
        detections_merge_coordinates_aggregation=v1.AggregationMode(coordinates_mode),
        detections_merge_mask_aggregation=v1.MaskAggregationMode(mask_mode),
    )

    assert current == previous
    assert not isinstance(previous, str)
    assert previous["predictions"]["xyxy"][2] == (1, 4)


def test_v2_matches_v1_for_upright_input_when_every_source_is_empty() -> None:
    previous, current = _both_versions(lambda: [_upright(), _upright()])

    assert current == previous
    assert previous["object_present"] is False
    assert previous["presence_confidence"] == {}
    assert previous["predictions"]["xyxy"][2] == (0, 4)
    assert not is_native_obb(_run(v2, [_upright(), _upright()])["predictions"])


def test_v2_matches_v1_for_upright_input_with_different_parent_ids() -> None:
    def build_sources() -> List[Any]:
        first = _upright((10, 20, 110, 80, 0.9, 0, "a-0", "car"))
        second = _upright((12, 22, 112, 84, 0.7, 0, "b-0", "car"))
        if TENSOR:
            second.image_metadata[PARENT_ID_KEY] = "other"
        else:
            second.data[PARENT_ID_KEY] = np.array(["other"])
        return [first, second]

    previous, current = _both_versions(build_sources)

    assert current == previous
    assert previous.startswith("raises ValueError: Missmatch in predictions")


_CLASS_POOL = ["car", "truck", "bus"]


def _random_box(rng: random.Random) -> List[float]:
    x_min = rng.uniform(0, WIDTH - 40)
    y_min = rng.uniform(0, HEIGHT - 40)
    return [
        x_min,
        y_min,
        x_min + rng.uniform(8, WIDTH - x_min),
        y_min + rng.uniform(8, HEIGHT - y_min),
    ]


def _random_scenario(index: int) -> Tuple[List[dict], Dict[str, Any]]:
    """Random sources as plain data, built again for each version."""
    rng = random.Random(20261230 + index * 7919)
    classes = rng.randint(1, 3)
    anchors = [_random_box(rng) for _ in range(rng.randint(1, 4))]
    # Masks on every source, on none, or on some of them.
    masks_policy = rng.choice(["all", "none", "none", "mixed"])
    sources = []
    for source_index in range(rng.randint(1, 4)):
        rows = []
        for row_index in range(rng.choice([0, 1, 1, 2, 3, 4])):
            if rng.random() < 0.65:
                # Near a shared anchor, or exactly on it (equal overlaps tie).
                jitter = rng.choice([0.0, 3.0])
                box = [
                    value + rng.uniform(-jitter, jitter)
                    for value in rng.choice(anchors)
                ]
                box[2], box[3] = max(box[2], box[0] + 2), max(box[3], box[1] + 2)
            else:
                box = _random_box(rng)
            class_id = rng.randrange(classes)
            rows.append(
                (
                    *box,
                    round(rng.uniform(0.05, 0.99), 4),
                    class_id,
                    f"s{source_index}-d{row_index}",
                    _CLASS_POOL[class_id],
                )
            )
        with_masks = masks_policy == "all" or (
            masks_policy == "mixed" and rng.random() < 0.5
        )
        sources.append({"rows": rows, "with_masks": with_masks})
    parameters = {
        "required_votes": rng.randint(1, 3),
        "class_aware": rng.random() < 0.5,
        "iou_threshold": rng.choice([0.0, 0.2, 0.3, 0.5, 0.7]),
        "confidence": rng.choice([0.0, 0.0, 0.3, 0.6]),
        "classes_to_consider": rng.choice(
            [None, None, ["car"], _CLASS_POOL[:classes], ["missing"]]
        ),
        "required_objects": rng.choice([None, 1, 2, {"car": 1}, {"car": 1, "bus": 1}]),
        "presence_confidence_aggregation": rng.choice(list(v1.AggregationMode)),
        "detections_merge_confidence_aggregation": rng.choice(list(v1.AggregationMode)),
        "detections_merge_coordinates_aggregation": rng.choice(
            list(v1.AggregationMode)
        ),
        "detections_merge_mask_aggregation": rng.choice(list(v1.MaskAggregationMode)),
    }
    return sources, parameters


def _materialise(sources: List[dict]) -> list:
    return [
        _upright(
            *source["rows"],
            masks=(
                np.stack(
                    [_box_mask(row[:4], (HEIGHT, WIDTH)) for row in source["rows"]]
                    or [np.zeros((0, HEIGHT, WIDTH), dtype=bool)]
                ).reshape(len(source["rows"]), HEIGHT, WIDTH)
                if source["with_masks"]
                else None
            ),
        )
        for source in sources
    ]


def test_v2_matches_v1_for_upright_input_in_random_scenarios() -> None:
    results = 0
    for index in range(250):
        sources, parameters = _random_scenario(index)

        previous, current = _both_versions(lambda: _materialise(sources), **parameters)

        assert current == previous, f"scenario {index}: {parameters}"
        if not isinstance(previous, str) and previous["predictions"]["xyxy"][2][0]:
            results += 1
    # The scenarios are not all empty or failing: many produce merged detections.
    assert results > 50


# --------------------------------------------------------------------------
# Oriented input
# --------------------------------------------------------------------------


def test_hand_computed_overlaps_of_the_fixtures() -> None:
    tilted = native_corners(_oriented(TILTED))
    shifted = native_corners(_oriented(SHIFTED))
    crossing = native_corners(_oriented(CROSSING))
    x_min, y_min, x_max, y_max = TILTED_BOUNDS
    bounds = [[[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]]

    np.testing.assert_allclose(tilted[0], TILTED_CORNERS, atol=1e-4)
    assert oriented_iou(tilted, shifted)[0, 0] == pytest.approx(0.96151, abs=1e-5)
    assert oriented_iou(tilted, crossing)[0, 0] == pytest.approx(0.23831, abs=1e-5)
    assert oriented_iou(tilted, bounds)[0, 0] == pytest.approx(0.40927, abs=1e-5)


def test_two_oriented_sources_agree_on_the_tilted_box() -> None:
    result = _run(v2, [_oriented(TILTED), _oriented(SHIFTED)])

    [row] = _rows(result["predictions"])
    # The most confident of the two boxes, unchanged; the mean confidence.
    np.testing.assert_allclose(row["corners"], TILTED_CORNERS, atol=1e-4)
    np.testing.assert_allclose(row["xyxy"], TILTED_BOUNDS, atol=1e-4)
    assert row["confidence"] == pytest.approx(0.8)
    assert row["class_name"] == "forklift"
    assert row["class_id"] == 0
    assert row["heading"] is True
    assert row["detection_id"] == "forklift-a"
    assert result["object_present"] is True
    assert result["presence_confidence"] == {"forklift": pytest.approx(0.8)}
    serialized = serialise_native_obb(result["predictions"])
    assert serialized["image"] == {"height": HEIGHT, "width": WIDTH}
    assert serialized["class_heading"] == CLASS_HEADING
    [prediction] = serialized["predictions"]
    assert prediction["obb"] == pytest.approx([200, 150, 120, 40, math.radians(30)])
    assert prediction["parent_id"] == "image"


def test_oriented_result_states_its_type_and_inference_id() -> None:
    first = _oriented(TILTED, inference_id="inference-a")
    second = _oriented(SHIFTED, inference_id="inference-b")

    predictions = _run(v2, [first, second])["predictions"]

    assert_native_invariants(predictions)
    source = native_obb_to_sv(predictions)
    assert source.data[PREDICTION_TYPE_KEY].tolist() == [ORIENTED_PREDICTION_TYPE]
    assert source.data[INFERENCE_ID_KEY].tolist() == ["inference-a"]
    if TENSOR:
        assert predictions.image_metadata[PREDICTION_TYPE_KEY] == (
            ORIENTED_PREDICTION_TYPE
        )
        assert predictions.image_metadata[INFERENCE_ID_KEY] == "inference-a"
        assert predictions.image_metadata[CLASS_NAMES_KEY] == {0: "forklift"}
    else:
        assert PREDICTION_TYPE_KEY not in predictions.metadata
        assert INFERENCE_ID_KEY not in predictions.metadata


@pytest.mark.parametrize("required_votes, expected_confidences", [(2, []), (1, [0.9])])
def test_tilted_box_against_an_empty_oriented_prediction(
    required_votes: int, expected_confidences: List[float]
) -> None:
    result = _run(v2, [_oriented(TILTED), _oriented()], required_votes=required_votes)

    rows = _rows(result["predictions"])
    assert [row["confidence"] for row in rows] == pytest.approx(expected_confidences)
    for row in rows:
        np.testing.assert_allclose(row["corners"], TILTED_CORNERS, atol=1e-4)
        np.testing.assert_allclose(row["xyxy"], TILTED_BOUNDS, atol=1e-4)
        assert row["detection_id"] == "forklift-a"
    assert result["object_present"] is bool(expected_confidences)
    assert is_native_obb(result["predictions"])
    assert _header(result["predictions"])["class_heading"] == CLASS_HEADING


@pytest.mark.parametrize("empty_first", [True, False])
def test_an_empty_oriented_source_in_either_position(empty_first: bool) -> None:
    sources = [_oriented(), _oriented(TILTED), _oriented(SHIFTED)]
    if not empty_first:
        sources = sources[1:] + sources[:1]

    result = _run(v2, sources)

    [row] = _rows(result["predictions"])
    np.testing.assert_allclose(row["corners"], TILTED_CORNERS, atol=1e-4)
    assert row["confidence"] == pytest.approx(0.8)


def test_every_oriented_source_is_empty() -> None:
    result = _run(v2, [_oriented(), _oriented()])

    assert _rows(result["predictions"]) == []
    assert is_native_obb(result["predictions"])
    assert _header(result["predictions"])["class_heading"] == CLASS_HEADING
    assert _header(result["predictions"])["image_dimensions"] == [HEIGHT, WIDTH]
    assert result["object_present"] is False
    assert result["presence_confidence"] == {}
    assert serialise_native_obb(result["predictions"]) == {
        "predictions": [],
        "image": {"height": HEIGHT, "width": WIDTH},
        "task_type": "oriented-object-detection",
        "class_heading": CLASS_HEADING,
    }


def test_warped_quadrilaterals_are_matched_and_returned_unchanged() -> None:
    # After a perspective warp a box is a quadrilateral, not a rectangle.
    # Nothing is refitted: the footprint is the four corners as they are.
    quadrilateral = [[100.0, 100.0], [220.0, 110.0], [210.0, 150.0], [110.0, 140.0]]
    moved = [[x + 2.0, y] for x, y in quadrilateral]
    first = replace_native_corners(_oriented(TILTED), [quadrilateral])
    second = replace_native_corners(_oriented(SHIFTED), [moved])

    result = _run(v2, [first, second], iou_threshold=0.9)

    [row] = _rows(result["predictions"])
    assert row["corners"] == quadrilateral
    assert row["xyxy"] == [100.0, 100.0, 220.0, 150.0]
    assert row["confidence"] == pytest.approx(0.8)
    [prediction] = serialise_native_obb(result["predictions"])["predictions"]
    assert prediction["geometry_type"] == "quadrilateral"
    assert prediction["corners"] == quadrilateral
    # Shoelace area of the first: 4400. The larger of two is selected by "max".
    larger = [[100.0, 100.0], [224.0, 110.0], [214.0, 150.0], [110.0, 140.0]]
    third = replace_native_corners(_oriented(SHIFTED), [larger])
    result = _run(
        v2,
        [first, third],
        detections_merge_coordinates_aggregation=v2.AggregationMode.MAX,
    )
    assert _rows(result["predictions"])[0]["corners"] == larger


def test_class_filter_can_leave_no_oriented_detection() -> None:
    result = _run(
        v2, [_oriented(TILTED), _oriented(SHIFTED)], classes_to_consider=["pallet"]
    )

    assert _rows(result["predictions"]) == []
    assert _header(result["predictions"])["class_heading"] == CLASS_HEADING
    assert result["object_present"] is False


def test_class_filter_keeps_the_oriented_detections_of_the_class() -> None:
    pallet_a = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-a", "pallet")
    pallet_b = (91.0, 60.0, 60.0, 30.0, -20.0, 0.6, 1, False, "pallet-b", "pallet")

    result = _run(
        v2,
        [_oriented(TILTED, pallet_a), _oriented(SHIFTED, pallet_b)],
        classes_to_consider=["pallet"],
        required_objects={"pallet": 1},
    )

    [row] = _rows(result["predictions"])
    assert row["detection_id"] == "pallet-a"
    assert row["class_name"] == "pallet"
    assert row["heading"] is False
    assert row["confidence"] == pytest.approx(0.7)
    assert result["object_present"] is True
    assert result["presence_confidence"] == {"pallet": pytest.approx(0.7)}


@pytest.mark.parametrize("iou_threshold, expected", [(0.2, 1), (0.3, 0), (0.5, 0)])
def test_crossing_boxes_with_equal_bounds_match_by_polygon_overlap(
    iou_threshold: float, expected: int
) -> None:
    # Overlap of the polygons: 0.23831. Overlap of the upright bounds: 1.0, so
    # v1 matches the two at every threshold.
    result = _run(
        v2, [_oriented(TILTED), _oriented(CROSSING)], iou_threshold=iou_threshold
    )

    assert len(_rows(result["predictions"])) == expected


@pytest.mark.parametrize("confidence, expected", [(0.8, 1), (0.81, 0)])
def test_confidence_threshold_applies_to_the_merged_confidence(
    confidence: float, expected: int
) -> None:
    result = _run(v2, [_oriented(TILTED), _oriented(SHIFTED)], confidence=confidence)

    assert len(_rows(result["predictions"])) == expected


@pytest.mark.parametrize(
    "coordinates_mode, expected_id, expected_size",
    [
        ("average", "medium", (120, 40)),
        ("max", "large", (130, 44)),
        ("min", "small", (110, 38)),
    ],
)
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_coordinates_aggregation_selects_one_oriented_member(
    coordinates_mode: str,
    expected_id: str,
    expected_size: Tuple[int, int],
    order: Tuple[int, int, int],
) -> None:
    # Areas 4800, 5720 and 4180. The medium box is the most confident one.
    boxes = [
        (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, 0, True, "medium", "forklift"),
        (200.0, 150.0, 130.0, 44.0, 30.0, 0.7, 0, True, "large", "forklift"),
        (200.0, 150.0, 110.0, 38.0, 30.0, 0.6, 0, True, "small", "forklift"),
    ]

    result = _run(
        v2,
        [_oriented(boxes[index]) for index in order],
        required_votes=3,
        detections_merge_coordinates_aggregation=v2.AggregationMode(coordinates_mode),
    )

    [row] = _rows(result["predictions"])
    assert row["detection_id"] == expected_id
    assert row["confidence"] == pytest.approx((0.9 + 0.7 + 0.6) / 3)
    [prediction] = serialise_native_obb(result["predictions"])["predictions"]
    assert prediction["obb"] == pytest.approx(
        [200, 150, *expected_size, math.radians(30)]
    )


@pytest.mark.parametrize(
    "confidence_mode, expected_confidence",
    [("average", 0.8), ("max", 0.9), ("min", 0.7)],
)
def test_confidence_aggregation_over_oriented_members(
    confidence_mode: str, expected_confidence: float
) -> None:
    result = _run(
        v2,
        [_oriented(TILTED), _oriented(SHIFTED)],
        detections_merge_confidence_aggregation=v2.AggregationMode(confidence_mode),
    )

    [row] = _rows(result["predictions"])
    assert row["confidence"] == pytest.approx(expected_confidence)
    assert row["detection_id"] == "forklift-a"


@pytest.mark.parametrize(
    "confidence_mode, expected_id, expected_confidence",
    [("average", "third", 0.65), ("min", "third", 0.35), ("max", "first", 0.9)],
)
def test_class_agnostic_voting_keeps_the_best_box_of_the_selected_class(
    confidence_mode: str, expected_id: str, expected_confidence: float
) -> None:
    # The class is selected as in v1: by majority ("average"), or the class of
    # the most / least confident detection. The returned box is the most
    # confident oriented detection of that class.
    first = _oriented(
        (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, 0, True, "first", "other"),
        class_heading={"other": True},
    )
    second = _oriented(
        (200.0, 150.0, 120.0, 40.0, 30.0, 0.35, 0, False, "second", "object"),
        class_heading={"object": False},
    )
    third = _oriented(
        (200.0, 150.0, 120.0, 40.0, 210.0, 0.7, 0, False, "third", "object"),
        class_heading={"object": False},
    )

    result = _run(
        v2,
        [first, second, third],
        class_aware=False,
        detections_merge_confidence_aggregation=v2.AggregationMode(confidence_mode),
        required_objects=2,
    )

    [row] = _rows(result["predictions"])
    assert row["detection_id"] == expected_id
    assert row["class_name"] == ("other" if expected_id == "first" else "object")
    assert row["heading"] is (expected_id == "first")
    assert row["confidence"] == pytest.approx(expected_confidence)
    # Several oriented sources: class ids follow the sorted class names.
    assert row["class_id"] == ["object", "other"].index(row["class_name"])
    assert _header(result["predictions"])["class_heading"] == {
        "object": False,
        "other": True,
    }
    assert result["object_present"] is False


def test_class_aware_voting_does_not_match_different_classes() -> None:
    other = (200.0, 150.0, 120.0, 40.0, 30.0, 0.7, 1, False, "pallet-0", "pallet")

    assert _rows(_run(v2, [_oriented(TILTED), _oriented(other)])["predictions"]) == []
    [row] = _rows(
        _run(v2, [_oriented(TILTED), _oriented(other)], class_aware=False)[
            "predictions"
        ]
    )
    assert (row["class_name"], row["heading"]) == ("forklift", True)


def test_class_ids_follow_sorted_class_names_for_several_oriented_sources() -> None:
    # Both models use class id 0, for different classes.
    zebra_a = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 0, False, "zebra-a", "zebra")
    zebra_b = (91.0, 60.0, 60.0, 30.0, -20.0, 0.6, 0, False, "zebra-b", "zebra")
    ant_a = (300.0, 200.0, 60.0, 30.0, 10.0, 0.8, 1, True, "ant-a", "ant")
    ant_b = (301.0, 200.0, 60.0, 30.0, 10.0, 0.6, 5, True, "ant-b", "ant")
    heading = {"zebra": False, "ant": True}

    result = _run(
        v2,
        [
            _oriented(zebra_a, ant_a, class_heading=heading),
            _oriented(zebra_b, ant_b, class_heading={**heading, "bee": True}),
        ],
    )

    rows = _rows(result["predictions"])
    assert [(row["class_name"], row["class_id"]) for row in rows] == [
        ("zebra", 2),
        ("ant", 0),
    ]
    if TENSOR:
        assert result["predictions"].image_metadata[CLASS_NAMES_KEY] == {
            2: "zebra",
            0: "ant",
        }


def test_class_ids_of_a_single_oriented_source_are_kept() -> None:
    ant = (300.0, 200.0, 60.0, 30.0, 10.0, 0.8, 7, True, "ant-a", "ant")

    result = _run(
        v2,
        [_oriented(ant, class_heading={"zebra": False, "ant": True})],
        required_votes=1,
    )

    [row] = _rows(result["predictions"])
    assert (row["class_name"], row["class_id"]) == ("ant", 7)


def test_only_colliding_detection_ids_are_replaced() -> None:
    # Three boxes far apart; two of them, from different sources, share an id.
    first = (60.0, 60.0, 60.0, 30.0, 10.0, 0.8, 0, True, "shared", "forklift")
    second = (200.0, 150.0, 60.0, 30.0, 10.0, 0.7, 0, True, "own", "forklift")
    third = (330.0, 240.0, 60.0, 30.0, 10.0, 0.6, 0, True, "shared", "forklift")

    result = _run(v2, [_oriented(first, second), _oriented(third)], required_votes=1)

    rows = _rows(result["predictions"])
    ids = [row["detection_id"] for row in rows]
    assert ids[1] == "own"
    assert "shared" not in ids
    assert len(set(ids)) == 3


def test_repeated_ids_across_sources_do_not_hide_detections() -> None:
    # A prediction and a copy of it (for example behind Detections Filter)
    # repeat the ids. Detections are told apart by position, not by id.
    first = (60.0, 60.0, 60.0, 30.0, 10.0, 0.8, 0, True, "id-0", "forklift")
    second = (200.0, 150.0, 60.0, 30.0, 10.0, 0.7, 0, True, "id-1", "forklift")

    result = _run(v2, [_oriented(first, second), _oriented(first, second)])

    rows = _rows(result["predictions"])
    assert [row["confidence"] for row in rows] == pytest.approx([0.8, 0.7])
    assert sorted(row["detection_id"] for row in rows) == ["id-0", "id-1"]


def test_sources_in_different_image_frames_raise_input_error() -> None:
    # The second prediction was made on the image moved by 4 px.
    moved = _oriented(SHIFTED)
    _header(moved)["perspective_transform"] = [1, 0, 4, 0, 1, 0, 0, 0, 1]

    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        _run(v2, [_oriented(TILTED), moved])
    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        _run(v2, [_oriented(), moved])


def test_conflicting_class_heading_raises_input_error_even_for_an_empty_source() -> (
    None
):
    conflicting = _oriented(class_heading={"forklift": False})

    with pytest.raises(
        RuntimeInputError, match="Conflicting native class heading semantics"
    ):
        _run(v2, [_oriented(TILTED), conflicting])


def test_oriented_sources_with_different_parent_ids_raise_as_in_v1() -> None:
    first, second = _oriented(TILTED), _oriented(SHIFTED)
    if TENSOR:
        second = replace(
            second, image_metadata={**second.image_metadata, PARENT_ID_KEY: "other"}
        )
    else:
        second.metadata[PARENT_ID_KEY] = "other"
        second.data[PARENT_ID_KEY] = np.array(["other"])

    with pytest.raises(ValueError, match="Missmatch in predictions"):
        _run(v2, [first, second])


def _without_type_and_inference_id(detections: Any) -> Any:
    """Oriented detections as a custom block built them before these two values."""
    if TENSOR:
        return replace(
            detections,
            image_metadata={
                key: value
                for key, value in detections.image_metadata.items()
                if key not in (PREDICTION_TYPE_KEY, INFERENCE_ID_KEY)
            },
            bboxes_metadata=[
                {
                    key: value
                    for key, value in entry.items()
                    if key not in (PREDICTION_TYPE_KEY, INFERENCE_ID_KEY)
                }
                for entry in detections.bboxes_metadata
            ],
        )
    for key in (PREDICTION_TYPE_KEY, INFERENCE_ID_KEY):
        del detections.data[key]
    return detections


@pytest.mark.parametrize("hand_built_first", [True, False])
def test_source_without_prediction_type_and_inference_id_columns(
    hand_built_first: bool,
) -> None:
    # Two boxes: the hand-built source wins one, the model source the other, so
    # the result merges rows of both.
    far_a = (90.0, 60.0, 60.0, 30.0, -20.0, 0.5, 1, False, "pallet-a", "pallet")
    far_b = (91.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-b", "pallet")
    hand_built = _without_type_and_inference_id(_oriented(TILTED, far_a))
    from_model = _oriented(SHIFTED, far_b, inference_id="from-model")
    sources = [hand_built, from_model] if hand_built_first else [from_model, hand_built]

    predictions = _run(v2, sources)["predictions"]

    rows = _rows(predictions)
    assert sorted(row["detection_id"] for row in rows) == ["forklift-a", "pallet-b"]
    source = native_obb_to_sv(predictions)
    assert source.data[PREDICTION_TYPE_KEY].tolist() == [ORIENTED_PREDICTION_TYPE] * 2
    by_id = dict(zip(source.data[DETECTION_ID_KEY], source.data[INFERENCE_ID_KEY]))
    assert by_id["pallet-b"] == "from-model"
    assert by_id["forklift-a"] not in ("", "from-model")


def test_sources_with_different_extra_columns() -> None:
    first, second = _oriented(TILTED), _oriented(
        (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-a", "pallet")
    )
    if TENSOR:
        first = replace(
            first,
            bboxes_metadata=[{**entry, "extra": 1} for entry in first.bboxes_metadata],
        )
    else:
        first.data["extra"] = np.array([1])

    predictions = _run(v2, [first, second], required_votes=1)["predictions"]

    assert [row["detection_id"] for row in _rows(predictions)] == [
        "forklift-a",
        "pallet-a",
    ]
    assert "extra" not in native_obb_to_sv(predictions).data


def _tracker_ids(detections: Any) -> list:
    if TENSOR:
        return [
            entry["tracker_id"]
            for entry in detections.bboxes_metadata
            if "tracker_id" in entry
        ]
    return [] if detections.tracker_id is None else detections.tracker_id.tolist()


def _tracked_by_bytetrack(row: tuple, frames: int = 4) -> Any:
    """Run the row through ByteTrack v1 on consecutive video frames."""
    module = importlib.import_module(
        f"roboflow_workflows.core_steps.trackers.bytetrack.v1{_SUFFIX}"
    )
    block = module.ByteTrackBlockV1()
    for frame in range(frames):
        image = WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="image"),
            numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
            video_metadata=VideoMetadata(
                video_identifier="video",
                frame_number=frame,
                frame_timestamp=datetime.fromtimestamp(1_700_000_000 + frame),
                fps=30,
            ),
        )
        tracked = block.run(image=image, detections=_oriented(row))[
            "tracked_detections"
        ]
    return tracked


@pytest.mark.parametrize("tracked_first", [True, False])
def test_tracked_and_untracked_oriented_sources_keep_the_tracker_id_of_each_row(
    tracked_first: bool,
) -> None:
    tracked = _tracked_by_bytetrack(
        (100.0, 100.0, 40.0, 20.0, 0.0, 0.9, 0, True, "forklift-tracked", "forklift")
    )
    untracked = _oriented(
        (300.0, 100.0, 40.0, 20.0, 0.0, 0.9, 0, True, "forklift-other", "forklift")
    )
    assert is_native_obb(tracked) and len(_tracker_ids(tracked)) == 1
    sources = [tracked, untracked] if tracked_first else [untracked, tracked]

    predictions = _run(v2, sources, required_votes=1)["predictions"]

    rows = serialise_native_obb(predictions)["predictions"]
    assert {row["detection_id"]: row.get("tracker_id") for row in rows} == {
        "forklift-tracked": _tracker_ids(tracked)[0],
        "forklift-other": None,
    }
    assert ["tracker_id" in row for row in rows] == [
        row["detection_id"] == "forklift-tracked" for row in rows
    ]


def _stating(detections: Any, **values: Any) -> Any:
    """Give the one row of an oriented source optional values, as blocks add them."""
    if TENSOR:
        return replace(
            detections,
            bboxes_metadata=[{**detections.bboxes_metadata[0], **values}],
        )
    for key, value in values.items():
        if key == "tracker_id":
            detections.tracker_id = np.array([value])
        else:
            detections.data[key] = np.array([value])
    return detections


@pytest.mark.parametrize("plain_source_states_every_row_values", [False, True])
def test_rows_keep_the_optional_values_they_state(
    plain_source_states_every_row_values: bool,
) -> None:
    # Three sources, one row each, no two rows match: every row is selected.
    # A row keeps the optional values it states, as in Detections Combine; a
    # row without one has none. `nearest_target_distance` and `velocity` stay
    # only when every row states them (oriented JSON states them in every row
    # or in none). Both data representations give this JSON.
    every_row = {"nearest_target_distance": 1.0, "velocity": [0.0, 0.0]}
    first = _stating(
        _oriented((100.0, 100.0, 40.0, 20.0, 0.0, 0.9, 0, True, "row-a", "forklift")),
        tracker_id=5,
        area_px=12.0,
        nearest_target_distance=3.5,
        velocity=[1.0, 2.0],
        source_detection_id="before-a",
    )
    second = _oriented(
        (300.0, 100.0, 40.0, 20.0, 0.0, 0.8, 0, True, "row-b", "forklift")
    )
    if plain_source_states_every_row_values:
        second = _stating(second, **every_row)
    third = _stating(
        _oriented((200.0, 220.0, 40.0, 20.0, 0.0, 0.7, 0, True, "row-c", "forklift")),
        area_px=7.0,
        nearest_target_distance=None,
        velocity=[3.0, 4.0],
    )

    predictions = _run(v2, [first, second, third], required_votes=1)["predictions"]

    assert_native_invariants(predictions)
    keys = ["parent_id", "tracker_id", "area_px", "nearest_target_distance", "velocity"]
    rows = {
        row["detection_id"]: {key: row[key] for key in keys if key in row}
        for row in serialise_native_obb(predictions)["predictions"]
    }
    expected = {
        "row-a": {"parent_id": "before-a", "tracker_id": 5, "area_px": 12.0},
        "row-b": {"parent_id": "image"},
        "row-c": {"parent_id": "image", "area_px": 7.0},
    }
    if plain_source_states_every_row_values:
        expected["row-a"].update(nearest_target_distance=3.5, velocity=[1.0, 2.0])
        expected["row-b"].update(every_row)
        expected["row-c"].update(nearest_target_distance=None, velocity=[3.0, 4.0])
    assert rows == expected


def test_tracked_oriented_source_alone_keeps_its_tracker_id() -> None:
    tracked = _tracked_by_bytetrack(
        (100.0, 100.0, 40.0, 20.0, 0.0, 0.9, 0, True, "forklift-tracked", "forklift")
    )
    assert len(_tracker_ids(tracked)) == 1

    predictions = _run(v2, [tracked], required_votes=1)["predictions"]

    assert [row["detection_id"] for row in _rows(predictions)] == ["forklift-tracked"]
    assert _tracker_ids(predictions) == _tracker_ids(tracked)


def _with_grown_bounds(detections: Any, padding: float) -> Any:
    """Grow the upright bounds and leave the corners, as Detection Offset v1 does."""
    grown = _host(detections.xyxy) + np.array([-padding, -padding, padding, padding])
    if TENSOR:
        import torch

        return replace(
            detections, xyxy=torch.as_tensor(grown, dtype=detections.xyxy.dtype)
        )
    result = deepcopy(detections)
    result.xyxy = grown
    return result


@pytest.mark.parametrize("partner", ["oriented first", "oriented last", "none"])
def test_result_bounds_follow_the_corners_of_the_selected_detection(
    partner: str,
) -> None:
    # The selected detection comes from a source whose upright bounds are 10 px
    # larger than its corners say. The result is one of the matched detections
    # with its corners, so its bounds are those of the corners.
    stale = _with_grown_bounds(_oriented(TILTED), 10.0)
    with pytest.raises(AssertionError, match="`xyxy` differs"):
        assert_native_invariants(stale)
    sources = {
        "oriented first": [_oriented(SHIFTED), stale],
        "oriented last": [stale, _oriented(SHIFTED)],
        "none": [stale],
    }[partner]

    result = _run(v2, sources, required_votes=len(sources))

    [row] = _rows(result["predictions"])
    assert row["detection_id"] == "forklift-a"
    np.testing.assert_allclose(row["corners"], TILTED_CORNERS, atol=1e-4)
    np.testing.assert_allclose(row["xyxy"], TILTED_BOUNDS, atol=1e-4)


# --------------------------------------------------------------------------
# Oriented and ordinary sources together
# --------------------------------------------------------------------------

# The upright bounds of the tilted box, as an ordinary detection: an overlap of
# 0.40927 with the tilted box.
BOUNDS_ROW = (*TILTED_BOUNDS, 0.95, 3, "upright-0", "forklift")


@pytest.mark.parametrize("oriented_first", [True, False])
@pytest.mark.parametrize("coordinates_mode", ["average", "max", "min"])
def test_mixed_sources_return_the_oriented_member(
    oriented_first: bool, coordinates_mode: str
) -> None:
    sources = [_oriented(TILTED), _upright(BOUNDS_ROW)]
    if not oriented_first:
        sources.reverse()

    result = _run(
        v2,
        sources,
        detections_merge_coordinates_aggregation=v2.AggregationMode(coordinates_mode),
    )

    [row] = _rows(result["predictions"])
    # The only oriented member, although the ordinary one is more confident and
    # larger. The confidence is the mean of both members.
    np.testing.assert_allclose(row["corners"], TILTED_CORNERS, atol=1e-4)
    np.testing.assert_allclose(row["xyxy"], TILTED_BOUNDS, atol=1e-4)
    assert row["confidence"] == pytest.approx((0.9 + 0.95) / 2)
    assert row["detection_id"] == "forklift-a"
    assert (row["class_name"], row["class_id"], row["heading"]) == (
        "forklift",
        0,
        True,
    )
    assert result["object_present"] is True
    assert result["presence_confidence"] == {"forklift": pytest.approx(0.925)}


@pytest.mark.parametrize("iou_threshold, expected", [(0.4, 1), (0.41, 0)])
def test_mixed_sources_match_by_polygon_overlap(
    iou_threshold: float, expected: int
) -> None:
    result = _run(
        v2, [_oriented(TILTED), _upright(BOUNDS_ROW)], iou_threshold=iou_threshold
    )

    assert len(_rows(result["predictions"])) == expected


@pytest.mark.parametrize("oriented_position", [0, 1, 2])
def test_mixed_group_without_an_oriented_member_is_dropped(
    oriented_position: int,
) -> None:
    # Two ordinary sources agree on a box in a corner; the oriented source has
    # a box elsewhere, or nothing.
    upright = [
        _upright((10, 10, 70, 60, 0.9, 0, "a-0", "forklift")),
        _upright((12, 10, 72, 62, 0.8, 0, "b-0", "forklift")),
    ]
    for oriented in (_oriented(TILTED), _oriented()):
        sources = list(upright)
        sources.insert(oriented_position, oriented)

        result = _run(v2, sources)

        assert _rows(result["predictions"]) == []
        assert is_native_obb(result["predictions"])
        assert _header(result["predictions"])["class_heading"] == CLASS_HEADING
        assert result["object_present"] is False
        assert result["presence_confidence"] == {}


@pytest.mark.parametrize("required_votes, expected", [(1, 1), (2, 0)])
def test_mixed_sources_with_an_empty_ordinary_source(
    required_votes: int, expected: int
) -> None:
    for sources in ([_upright(), _oriented(TILTED)], [_oriented(TILTED), _upright()]):
        result = _run(v2, sources, required_votes=required_votes)

        rows = _rows(result["predictions"])
        assert [row["detection_id"] for row in rows] == ["forklift-a"] * expected


def test_mixed_sources_that_are_all_empty() -> None:
    result = _run(v2, [_upright(), _oriented()])

    assert _rows(result["predictions"]) == []
    assert is_native_obb(result["predictions"])
    assert result["object_present"] is False


def test_mixed_groups_keep_only_those_with_an_oriented_member() -> None:
    sources = [
        _upright(
            (10, 10, 70, 60, 0.9, 0, "a-0", "forklift"),
            (*TILTED_BOUNDS, 0.5, 0, "a-1", "forklift"),
        ),
        _upright((12, 10, 72, 62, 0.8, 0, "b-0", "forklift")),
        _oriented(TILTED),
    ]

    result = _run(v2, sources)

    [row] = _rows(result["predictions"])
    assert row["detection_id"] == "forklift-a"
    assert row["confidence"] == pytest.approx(0.7)


def test_dropped_group_leaves_its_members_available() -> None:
    # Three boxes of 100 x 40 px in one row, each 15 px to the right of the
    # one before: a-0 spans x 35 to 135, b-0 50 to 150, the oriented box 65 to
    # 165. Overlaps: a-0 with b-0 85 / 115 = 0.739, b-0 with the oriented box
    # 0.739, a-0 with the oriented box 70 / 130 = 0.538. With a threshold of
    # 0.6, the group of a-0 holds a-0 and b-0 only: no oriented member, so it
    # is dropped. Its members stay available: the group of b-0 then holds all
    # three detections.
    oriented = (115.0, 100.0, 100.0, 40.0, 0.0, 0.6, 0, True, "obb-0", "forklift")
    sources = [
        _upright((35, 80, 135, 120, 0.9, 0, "a-0", "forklift")),
        _upright((50, 80, 150, 120, 0.8, 0, "b-0", "forklift")),
        _oriented(oriented),
    ]

    result = _run(v2, sources, iou_threshold=0.6)

    [row] = _rows(result["predictions"])
    assert row["detection_id"] == "obb-0"
    assert row["confidence"] == pytest.approx((0.9 + 0.8 + 0.6) / 3)


@pytest.mark.parametrize(
    "confidence_mode, expected_confidence",
    [("average", 0.85), ("max", 0.95), ("min", 0.7)],
)
def test_mixed_class_agnostic_group_takes_the_class_of_an_oriented_member(
    confidence_mode: str, expected_confidence: float
) -> None:
    # The ordinary detections say "truck" (the majority and the most confident
    # one). No oriented detection is a truck, so the class of the oriented
    # member is returned: only an oriented class states whether it has a front.
    sources = [
        _upright((*TILTED_BOUNDS, 0.95, 3, "a-0", "truck")),
        _upright((*TILTED_BOUNDS, 0.9, 3, "b-0", "truck")),
        _oriented(SHIFTED),
    ]

    result = _run(
        v2,
        sources,
        class_aware=False,
        required_votes=3,
        detections_merge_confidence_aggregation=v2.AggregationMode(confidence_mode),
    )

    [row] = _rows(result["predictions"])
    assert (row["class_name"], row["class_id"], row["heading"]) == (
        "forklift",
        0,
        True,
    )
    assert row["detection_id"] == "forklift-b"
    assert row["confidence"] == pytest.approx(expected_confidence)
    assert _header(result["predictions"])["class_heading"] == CLASS_HEADING


def _same_box(confidence: float, *, as_oriented: bool) -> Any:
    """One 120x40 forklift at (200, 150), not turned, in either form."""
    if as_oriented:
        return _oriented(
            (200.0, 150.0, 120.0, 40.0, 0.0, confidence, 0, True, "obb-0", "forklift")
        )
    return _upright((140, 130, 260, 170, confidence, 0, "upright-0", "forklift"))


# The tensor carrier of ordinary detections stores confidences in float32:
# 0.9 is 0.89999998 and 0.58 is 0.57999998 there. An oriented carrier and a
# NumPy carrier hold 0.9 and 0.58.
# (confidence aggregation, oriented confidence, ordinary confidence,
#  threshold, kept)
_MIXED_THRESHOLD_CASES = [
    ("average", 0.6, 0.9, 0.74, True),
    ("average", 0.6, 0.9, 0.75, True),
    # The mean is compared as the tensor carrier holds it, 0.74999999, in both
    # modes. A threshold of 0.7500001 is more than the tolerance of 1e-7 above.
    ("average", 0.6, 0.9, 0.7500001, False),
    ("average", 0.6, 0.9, 0.7500003, False),
    ("average", 0.6, 0.9, 0.76, False),
    # float32(0.53999999) is one float32 step below float32(0.54): comparing
    # both sides in float32 would drop this group in tensor mode only.
    ("average", 0.5, 0.58, 0.54, True),
    ("max", 0.6, 0.9, 0.9, True),
    ("max", 0.6, 0.9, 0.91, False),
    ("min", 0.9, 0.7, 0.7, True),
    ("min", 0.9, 0.7, 0.71, False),
]


@pytest.mark.parametrize("oriented_first", [True, False])
@pytest.mark.parametrize(
    "confidence_mode, oriented_confidence, ordinary_confidence, threshold, kept",
    _MIXED_THRESHOLD_CASES,
)
def test_mixed_group_meets_a_threshold_equal_to_its_merged_confidence(
    confidence_mode: str,
    oriented_confidence: float,
    ordinary_confidence: float,
    threshold: float,
    kept: bool,
    oriented_first: bool,
) -> None:
    sources = [
        _same_box(oriented_confidence, as_oriented=True),
        _same_box(ordinary_confidence, as_oriented=False),
    ]
    if not oriented_first:
        sources.reverse()

    result = _run(
        v2,
        sources,
        confidence=threshold,
        detections_merge_confidence_aggregation=v2.AggregationMode(confidence_mode),
    )

    assert len(_rows(result["predictions"])) == int(kept)
    assert result["object_present"] is kept


@pytest.mark.parametrize("threshold, kept", [(0.74, 1), (0.75, 1), (0.76, 0)])
def test_mixed_group_at_the_threshold_decides_as_v1_for_ordinary_detections(
    threshold: float, kept: int
) -> None:
    mixed = _run(
        v2,
        [_same_box(0.6, as_oriented=True), _same_box(0.9, as_oriented=False)],
        confidence=threshold,
    )
    ordinary = _run(
        v1,
        [
            _upright((140, 130, 260, 170, 0.6, 0, "a-0", "forklift")),
            _upright((140, 130, 260, 170, 0.9, 0, "b-0", "forklift")),
        ],
        confidence=threshold,
    )

    assert len(ordinary["predictions"]) == kept
    assert len(_rows(mixed["predictions"])) == kept


def test_mixed_sources_ignore_masks_of_ordinary_members() -> None:
    masks = np.stack([_box_mask(TILTED_BOUNDS, (HEIGHT, WIDTH))])
    sources = [_upright(BOUNDS_ROW, masks=masks), _oriented(TILTED)]

    result = _run(v2, sources)

    [row] = _rows(result["predictions"])
    np.testing.assert_allclose(row["corners"], TILTED_CORNERS, atol=1e-4)
    if TENSOR:
        assert not hasattr(result["predictions"], "mask")
    else:
        assert result["predictions"].mask is None


def test_mixed_batch_routes_each_image_on_its_own() -> None:
    upright_a = _upright((10, 20, 110, 80, 0.9, 0, "a-0", "car"))
    upright_b = _upright((12, 22, 112, 84, 0.7, 0, "b-0", "car"))
    block = v2.DetectionsConsensusBlockV2()
    parameters = dict(
        required_votes=2,
        class_aware=True,
        iou_threshold=0.3,
        confidence=0.0,
        classes_to_consider=None,
        required_objects=None,
        presence_confidence_aggregation=v2.AggregationMode.MAX,
        detections_merge_confidence_aggregation=v2.AggregationMode.AVERAGE,
        detections_merge_coordinates_aggregation=v2.AggregationMode.AVERAGE,
        detections_merge_mask_aggregation=v2.MaskAggregationMode.UNION,
    )

    first, second = block.run(
        predictions_batches=[
            [upright_a, _oriented(TILTED)],
            [upright_b, _oriented(SHIFTED)],
        ],
        **parameters,
    )

    # Image 0: ordinary detections only, the v1 result. Image 1: oriented.
    assert not is_native_obb(first["predictions"])
    assert len(first["predictions"]) == 1
    assert _host(first["predictions"].xyxy).tolist() == [[11.0, 21.0, 111.0, 82.0]]
    [row] = _rows(second["predictions"])
    assert row["detection_id"] == "forklift-a"


# The image frame of an ordinary source against that of the oriented sources.
# An ordinary detection states offsets and sizes and never a transform: per row
# in NumPy mode, per image in tensor mode.
_ORDINARY_FRAME_KEYS = (
    IMAGE_DIMENSIONS_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
)


def _with_frame(detections: Any, **frame: Optional[List[int]]) -> Any:
    """Copy ordinary detections with other frame fields; ``None`` removes one."""
    if TENSOR:
        image_metadata = dict(detections.image_metadata)
        for key, value in frame.items():
            image_metadata.pop(key, None)
            if value is not None:
                image_metadata[key] = value
        return replace(detections, image_metadata=image_metadata)
    result = deepcopy(detections)
    for key, value in frame.items():
        result.data.pop(key, None)
        if value is not None:
            result.data[key] = np.array([value] * len(result)).reshape(len(result), 2)
    return result


def _oriented_on(image: WorkflowImageData, *rows: tuple) -> Any:
    """Build what the Oriented Object Detection Model block emits for an image."""
    height, width = image.get_height_and_width()
    response = _response(rows)
    response["image"] = {"width": width, "height": height}
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response), image
    )
    return native_obb_to_tensor(detections) if TENSOR else detections


def _ordinary_on(image: WorkflowImageData, *rows: tuple) -> Any:
    """Build ordinary detections with the frame a model block states for an image."""
    parent = image.parent_metadata.origin_coordinates
    root = image.workflow_root_ancestor_metadata.origin_coordinates
    return _with_frame(
        _upright(*rows, image_hw=image.get_height_and_width()),
        **{
            PARENT_COORDINATES_KEY: [parent.left_top_x, parent.left_top_y],
            PARENT_DIMENSIONS_KEY: [parent.origin_height, parent.origin_width],
            ROOT_PARENT_COORDINATES_KEY: [root.left_top_x, root.left_top_y],
            ROOT_PARENT_DIMENSIONS_KEY: [root.origin_height, root.origin_width],
        },
    )


@pytest.mark.parametrize("oriented_first", [True, False])
@pytest.mark.parametrize(
    "key, value",
    [
        (IMAGE_DIMENSIONS_KEY, [HEIGHT, WIDTH + 40]),
        (PARENT_COORDINATES_KEY, [40, 0]),
        (PARENT_DIMENSIONS_KEY, [HEIGHT, WIDTH + 40]),
        (ROOT_PARENT_COORDINATES_KEY, [40, 0]),
        (ROOT_PARENT_DIMENSIONS_KEY, [HEIGHT, WIDTH + 40]),
    ],
)
def test_mixed_sources_in_different_image_frames_raise_input_error(
    key: str, value: list, oriented_first: bool
) -> None:
    # The two boxes have equal local coordinates, but the ordinary detection
    # states another frame: a view moved by 40 px, or an image of another size.
    sources = [_oriented(TILTED), _with_frame(_upright(BOUNDS_ROW), **{key: value})]
    if not oriented_first:
        sources.reverse()

    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        _run(v2, sources)


def test_mixed_sources_with_an_ordinary_source_that_states_no_frame() -> None:
    # A source without frame fields reads as a top-level image, which is the
    # frame of the oriented source here.
    stateless = _with_frame(
        _upright(BOUNDS_ROW), **{key: None for key in _ORDINARY_FRAME_KEYS}
    )

    for sources in ([_oriented(TILTED), stateless], [stateless, _oriented(TILTED)]):
        [row] = _rows(_run(v2, sources)["predictions"])
        assert row["detection_id"] == "forklift-a"


def test_mixed_sources_with_an_ordinary_source_that_states_no_parent_id() -> None:
    # Motion Detection v1 states no frame in NumPy mode, not even a parent id:
    # its detections hold `class_name` only. On a crop they are in the frame of
    # the crop, so the frame of such a source is unknown, not a top-level image.
    origin = OriginCoordinatesSystem(
        left_top_x=40, left_top_y=0, origin_width=WIDTH + 80, origin_height=HEIGHT
    )
    crop = WorkflowImageData(
        parent_metadata=ImageParentMetadata(
            parent_id="crop", origin_coordinates=origin
        ),
        workflow_root_ancestor_metadata=ImageParentMetadata(
            parent_id="image", origin_coordinates=origin
        ),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
    )
    oriented = _oriented_on(crop, TILTED)
    assert _header(oriented)[PARENT_COORDINATES_KEY] == [40, 0]
    assert _header(oriented)[ROOT_PARENT_COORDINATES_KEY] == [40, 0]
    stateless = _upright(BOUNDS_ROW)
    if TENSOR:
        names = stateless.image_metadata[CLASS_NAMES_KEY]
        stateless = replace(stateless, image_metadata={CLASS_NAMES_KEY: names})
    else:
        stateless.data = {"class_name": stateless.data["class_name"]}

    for sources in ([oriented, stateless], [stateless, oriented]):
        [row] = _rows(_run(v2, sources)["predictions"])
        assert row["detection_id"] == "forklift-a"


def test_mixed_sources_with_an_ordinary_source_without_rows_in_another_frame() -> None:
    # An ordinary source states its frame per row in NumPy mode: without rows
    # it states nothing, and the tensor block follows.
    empty = _with_frame(_upright(), **{ROOT_PARENT_COORDINATES_KEY: [40, 0]})

    result = _run(v2, [_oriented(TILTED), empty], required_votes=1)

    [row] = _rows(result["predictions"])
    assert row["detection_id"] == "forklift-a"


@pytest.mark.parametrize("oriented_first", [True, False])
@pytest.mark.parametrize(
    "transform, scale",
    [
        ((-1.0, 0.0, WIDTH, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), 1),
        ((2.0, 0.0, 0.5, 0.0, 2.0, 0.5, 0.0, 0.0, 1.0), 2),
    ],
)
def test_mixed_sources_on_one_warped_image_are_matched(
    transform: tuple, scale: int, oriented_first: bool
) -> None:
    # One image, flipped or resized by Image Preprocessing (the same holds for
    # Perspective Correction): the block gives its output image a transform.
    # The oriented prediction made on it states that transform, and its root
    # fields describe the new canvas. The ordinary prediction made on the same
    # image states the root fields of the source image and has no transform to
    # state. The two differ in what they state, not in their frame.
    source = _image()
    # A block that ran on the source image has read its lineage, which fixes
    # the parent and root sizes to those of the source image.
    _ = (source.parent_metadata, source.workflow_root_ancestor_metadata)
    height, width = HEIGHT * scale, WIDTH * scale
    warped = WorkflowImageData.copy_and_replace(
        source,
        numpy_image=np.zeros((height, width, 3), dtype=np.uint8),
        perspective_transform=transform,
    )
    oriented, ordinary = _oriented_on(warped, TILTED), _ordinary_on(warped, BOUNDS_ROW)
    assert "perspective_transform" in _header(oriented)
    assert _header(oriented)[ROOT_PARENT_DIMENSIONS_KEY] == [height, width]
    sources = [oriented, ordinary] if oriented_first else [ordinary, oriented]

    [row] = _rows(_run(v2, sources)["predictions"])

    assert row["detection_id"] == "forklift-a"
    assert row["confidence"] == pytest.approx(0.925)


def test_mixed_sources_on_a_warped_image_with_different_parent_offsets() -> None:
    # No block rewrites the parent fields, so they are compared even when the
    # oriented source states a transform.
    warped = WorkflowImageData.copy_and_replace(
        _image(),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
        perspective_transform=(-1.0, 0.0, WIDTH, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    )
    moved = _with_frame(
        _ordinary_on(warped, BOUNDS_ROW), **{PARENT_COORDINATES_KEY: [40, 0]}
    )

    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        _run(v2, [_oriented_on(warped, TILTED), moved])


@pytest.mark.parametrize("oriented_first", [True, False])
def test_mixed_sources_on_a_warped_image_with_different_parent_sizes(
    oriented_first: bool,
) -> None:
    # The parent size of a warped image is the size of the source image or the
    # size of the new canvas, depending on which step read the image lineage
    # first. So with a transform in the oriented header, a different parent
    # size does not mean a different frame.
    warped = WorkflowImageData.copy_and_replace(
        _image(),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
        perspective_transform=(-1.0, 0.0, WIDTH, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    )
    oriented = _oriented_on(warped, TILTED)
    assert _header(oriented)[PARENT_DIMENSIONS_KEY] == [HEIGHT, WIDTH]
    ordinary = _with_frame(
        _ordinary_on(warped, BOUNDS_ROW),
        **{PARENT_DIMENSIONS_KEY: [2 * HEIGHT, 2 * WIDTH]},
    )
    sources = [oriented, ordinary] if oriented_first else [ordinary, oriented]

    [row] = _rows(_run(v2, sources)["predictions"])

    assert row["detection_id"] == "forklift-a"
    assert row["confidence"] == pytest.approx(0.925)


def test_mixed_sources_with_different_parent_ids_raise_as_in_v1() -> None:
    other = _upright(BOUNDS_ROW)
    if TENSOR:
        other = replace(
            other, image_metadata={**other.image_metadata, PARENT_ID_KEY: "other"}
        )
    else:
        other.data[PARENT_ID_KEY] = np.array(["other"])

    with pytest.raises(ValueError, match="Missmatch in predictions"):
        _run(v2, [_oriented(TILTED), other])


# --------------------------------------------------------------------------
# Inside a workflow, through the Execution Engine
# --------------------------------------------------------------------------


class _OrientedModels:
    """Stands in for the model manager: one fixed response per model id."""

    def __init__(self, responses: Dict[str, dict]) -> None:
        self._responses = responses

    def add_model(self, **_: Any) -> None:
        pass

    def run_oriented_object_detection(
        self, model_id: str, images: List[Dict[str, Any]], **_: Any
    ) -> List[dict]:
        return [deepcopy(self._responses[model_id]) for _ in images]


def _json_outputs(step: str = "consensus") -> List[dict]:
    return [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": f"$steps.{step}.predictions",
        },
        {
            "type": "JsonField",
            "name": "object_present",
            "selector": f"$steps.{step}.object_present",
        },
        {
            "type": "JsonField",
            "name": "presence_confidence",
            "selector": f"$steps.{step}.presence_confidence",
        },
    ]


def _run_workflow(
    workflow: dict,
    inputs: dict,
    init_parameters: Optional[Dict[str, Any]] = None,
    serialize_results: bool = True,
) -> dict:
    engine = ExecutionEngine.init(
        workflow_definition=workflow, init_parameters=init_parameters or {}
    )
    try:
        [result] = engine.run(
            runtime_parameters=inputs, serialize_results=serialize_results
        )
        return result
    finally:
        engine.close()


def test_workflow_with_two_oriented_models_a_filter_and_consensus_v2() -> None:
    pallet = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-0", "pallet")
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "left",
                "images": "$inputs.image",
                "model_id": "left/1",
            },
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "right",
                "images": "$inputs.image",
                "model_id": "right/1",
            },
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "filter",
                "predictions": "$steps.left.predictions",
                "operations": [],
            },
            {
                "type": "roboflow_core/detections_consensus@v2",
                "name": "consensus",
                "predictions_batches": [
                    "$steps.filter.predictions",
                    "$steps.right.predictions",
                ],
                "required_votes": 2,
            },
        ],
        "outputs": _json_outputs(),
    }
    models = _OrientedModels(
        {"left/1": _response([TILTED, pallet]), "right/1": _response([SHIFTED])}
    )

    result = _run_workflow(
        workflow,
        {"image": np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)},
        init_parameters={
            "workflows_core.model_manager": models,
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )

    assert result["object_present"] is True
    assert result["presence_confidence"] == {"forklift": pytest.approx(0.8)}
    predictions = result["predictions"]
    assert predictions["task_type"] == "oriented-object-detection"
    assert predictions["image"] == {"height": HEIGHT, "width": WIDTH}
    assert predictions["class_heading"] == CLASS_HEADING
    # The pallet has one vote only. The forklift of the left model is the more
    # confident one, so its box is returned.
    [prediction] = predictions["predictions"]
    assert prediction == {
        "class": "forklift",
        "class_id": 0,
        "confidence": pytest.approx(0.8),
        "heading": True,
        "detection_id": "forklift-a",
        "obb": pytest.approx([200, 150, 120, 40, math.radians(30)]),
        "parent_id": "image",
    }


@pytest.mark.parametrize("with_offset", [True, False])
def test_workflow_crop_of_a_consensus_detection_follows_its_corners(
    with_offset: bool,
) -> None:
    # Detection Offset v1 grows the upright bounds of an oriented detection by
    # 10 px and leaves its corners. It does not list the oriented kind, so the
    # prediction reaches it through Detections Filter. Consensus v2 returns
    # that detection with its corners, and Dynamic Crop v1 cuts the upright
    # bounds: the crop must be the one of the corners, as without the offset.
    offset_steps = [
        {
            "type": "roboflow_core/detection_offset@v1",
            "name": "pad",
            "predictions": "$steps.pre.predictions",
            "offset_width": 10,
            "offset_height": 10,
        }
    ]
    left = "$steps.pad.predictions" if with_offset else "$steps.pre.predictions"
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": name,
                "images": "$inputs.image",
                "model_id": f"{name}/1",
            }
            for name in ("left", "right")
        ]
        + [
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "pre",
                "predictions": "$steps.left.predictions",
                "operations": [],
            }
        ]
        + (offset_steps if with_offset else [])
        + [
            {
                "type": "roboflow_core/detections_consensus@v2",
                "name": "consensus",
                "predictions_batches": [left, "$steps.right.predictions"],
                "required_votes": 2,
            },
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "crop",
                "images": "$inputs.image",
                "predictions": "$steps.consensus.predictions",
            },
        ],
        "outputs": _json_outputs()
        + [{"type": "JsonField", "name": "crops", "selector": "$steps.crop.crops"}],
    }
    models = _OrientedModels(
        {"left/1": _response([TILTED]), "right/1": _response([SHIFTED])}
    )

    result = _run_workflow(
        workflow,
        {"image": np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)},
        init_parameters={
            "workflows_core.model_manager": models,
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        serialize_results=False,
    )

    # The detection of the left model (Detection Offset v1 gives it a new id).
    [row] = _rows(result["predictions"])
    np.testing.assert_allclose(row["corners"], TILTED_CORNERS, atol=1e-4)
    np.testing.assert_allclose(row["xyxy"], TILTED_BOUNDS, atol=1e-4)
    # The bounds are 123.92 px wide and 94.64 px high.
    [crop] = result["crops"]
    assert crop.get_height_and_width() == (94, 124)


def _consensus_on_inputs(version: str, kinds: Dict[str, str], **settings: Any) -> dict:
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowBatchInput", "name": name, "kind": [kind]}
            for name, kind in kinds.items()
        ],
        "steps": [
            {
                "type": f"roboflow_core/detections_consensus@{version}",
                "name": "consensus",
                "predictions_batches": [f"$inputs.{name}" for name in kinds],
                "required_votes": 2,
                **settings,
            }
        ],
        "outputs": _json_outputs(),
    }


def _oriented_payload(*rows: tuple) -> dict:
    payload = _response(rows)
    for prediction in payload["predictions"]:
        prediction["parent_id"] = "image"
    return payload


def _upright_payload(*rows: tuple) -> dict:
    origin = {"offset_x": 0, "offset_y": 0, "width": WIDTH, "height": HEIGHT}
    return {
        "image": {"width": WIDTH, "height": HEIGHT},
        "predictions": [
            {
                "x": (x_min + x_max) / 2,
                "y": (y_min + y_max) / 2,
                "width": x_max - x_min,
                "height": y_max - y_min,
                "confidence": confidence,
                "class_id": class_id,
                "class": name,
                "detection_id": detection_id,
                "parent_id": "image",
                "parent_origin": dict(origin),
                "root_parent_id": "image",
                "root_parent_origin": dict(origin),
            }
            for x_min, y_min, x_max, y_max, confidence, class_id, detection_id, name in rows
        ],
    }


@pytest.mark.parametrize(
    "confidence_mode, expected_confidence",
    [("average", 0.925), ("max", 0.95), ("min", 0.9)],
)
def test_workflow_with_oriented_and_ordinary_inputs_to_consensus_v2(
    confidence_mode: str, expected_confidence: float
) -> None:
    workflow = _consensus_on_inputs(
        "v2",
        {
            "ordinary": "object_detection_prediction",
            "oriented": "oriented_object_detection_prediction",
        },
        detections_merge_confidence_aggregation=confidence_mode,
        detections_merge_coordinates_aggregation="max",
    )

    result = _run_workflow(
        workflow,
        {
            "ordinary": [_upright_payload(BOUNDS_ROW)],
            "oriented": [_oriented_payload(TILTED)],
        },
    )

    assert result["object_present"] is True
    [prediction] = result["predictions"]["predictions"]
    assert prediction["detection_id"] == "forklift-a"
    assert prediction["confidence"] == pytest.approx(expected_confidence)
    assert prediction["obb"] == pytest.approx([200, 150, 120, 40, math.radians(30)])
    assert result["predictions"]["task_type"] == "oriented-object-detection"


@pytest.mark.parametrize(
    "threshold, expected_present", [(0.74, True), (0.75, True), (0.76, False)]
)
def test_workflow_confidence_threshold_equal_to_the_mean_of_mixed_inputs(
    threshold: float, expected_present: bool
) -> None:
    # An oriented forklift at 0.6 and the same box as an ordinary forklift at
    # 0.9: a mean of 0.75.
    workflow = _consensus_on_inputs(
        "v2",
        {
            "oriented": "oriented_object_detection_prediction",
            "ordinary": "object_detection_prediction",
        },
        confidence=threshold,
    )
    forklift = (200.0, 150.0, 120.0, 40.0, 0.0, 0.6, 0, True, "obb-0", "forklift")

    result = _run_workflow(
        workflow,
        {
            "oriented": [_oriented_payload(forklift)],
            "ordinary": [
                _upright_payload((140, 130, 260, 170, 0.9, 0, "upright-0", "forklift"))
            ],
        },
    )

    assert result["object_present"] is expected_present
    assert len(result["predictions"]["predictions"]) == int(expected_present)
    assert result["presence_confidence"] == (
        {"forklift": pytest.approx(0.75)} if expected_present else {}
    )


@pytest.mark.parametrize("oriented_first", [True, False])
@pytest.mark.parametrize(
    "threshold, expected_present", [(0.75, True), (0.7500001, False)]
)
def test_workflow_confidence_threshold_next_to_the_mean_of_mixed_inputs(
    threshold: float, expected_present: bool, oriented_first: bool
) -> None:
    # The same forklifts at 0.6 and 0.9. A threshold of 0.7500001 is above
    # their mean: both modes drop the object, as they did without a tolerance.
    kinds = {
        "oriented": "oriented_object_detection_prediction",
        "ordinary": "object_detection_prediction",
    }
    if not oriented_first:
        kinds = dict(reversed(list(kinds.items())))
    forklift = (200.0, 150.0, 120.0, 40.0, 0.0, 0.6, 0, True, "obb-0", "forklift")

    result = _run_workflow(
        _consensus_on_inputs("v2", kinds, confidence=threshold),
        {
            "oriented": [_oriented_payload(forklift)],
            "ordinary": [
                _upright_payload((140, 130, 260, 170, 0.9, 0, "upright-0", "forklift"))
            ],
        },
    )

    assert result["object_present"] is expected_present
    assert len(result["predictions"]["predictions"]) == int(expected_present)


def test_workflow_with_empty_oriented_inputs_to_consensus_v2() -> None:
    workflow = _consensus_on_inputs(
        "v2",
        {
            "first": "oriented_object_detection_prediction",
            "second": "oriented_object_detection_prediction",
        },
    )

    result = _run_workflow(
        workflow, {"first": [_oriented_payload()], "second": [_oriented_payload()]}
    )

    assert result["object_present"] is False
    assert result["presence_confidence"] == {}
    assert result["predictions"] == {
        "predictions": [],
        "image": {"height": HEIGHT, "width": WIDTH},
        "task_type": "oriented-object-detection",
        "class_heading": CLASS_HEADING,
    }


def test_workflow_with_oriented_inputs_in_different_image_frames() -> None:
    workflow = _consensus_on_inputs(
        "v2",
        {
            "first": "oriented_object_detection_prediction",
            "second": "oriented_object_detection_prediction",
        },
    )
    moved = _oriented_payload(SHIFTED)
    moved["perspective_transform"] = [1, 0, 4, 0, 1, 0, 0, 0, 1]

    with pytest.raises(RuntimeInputError, match="same image coordinate system"):
        _run_workflow(
            workflow, {"first": [_oriented_payload(TILTED)], "second": [moved]}
        )


def _oriented_payload_at(offset_x: int, *rows: tuple) -> dict:
    """An oriented input that states its frame as the ordinary input does."""
    payload = _oriented_payload(*rows)
    origin = {"offset_x": offset_x, "offset_y": 0, "width": WIDTH, "height": HEIGHT}
    for prediction in payload["predictions"]:
        prediction.update(
            parent_origin=dict(origin),
            root_parent_id="image",
            root_parent_origin=dict(origin),
        )
    return payload


@pytest.mark.parametrize("oriented_first", [True, False])
@pytest.mark.parametrize("offset_x, expected_present", [(0, True), (40, None)])
def test_workflow_with_oriented_and_ordinary_inputs_in_different_image_frames(
    offset_x: int, expected_present: Optional[bool], oriented_first: bool
) -> None:
    # Both inputs hold the same local box. The ordinary one states an offset of
    # 0 px in the image, the oriented one an offset of `offset_x` px.
    inputs = {
        "oriented": [_oriented_payload_at(offset_x, TILTED)],
        "ordinary": [_upright_payload(BOUNDS_ROW)],
    }
    kinds = {
        "oriented": "oriented_object_detection_prediction",
        "ordinary": "object_detection_prediction",
    }
    if not oriented_first:
        kinds = dict(reversed(list(kinds.items())))
    workflow = _consensus_on_inputs("v2", kinds)

    if expected_present is None:
        with pytest.raises(RuntimeInputError, match="same image coordinate system"):
            _run_workflow(workflow, inputs)
        return
    result = _run_workflow(workflow, inputs)

    assert result["object_present"] is expected_present
    [prediction] = result["predictions"]["predictions"]
    assert prediction["detection_id"] == "forklift-a"


def _payload_with_origin(payload: dict, origin: Optional[Tuple[int, int]]) -> dict:
    """State an origin (offset x, parent width) in every row, or no origin."""
    for prediction in payload["predictions"]:
        for key in ("parent_origin", "root_parent_origin"):
            prediction.pop(key, None)
            if origin is not None:
                prediction[key] = {
                    "offset_x": origin[0],
                    "offset_y": 0,
                    "width": origin[1],
                    "height": HEIGHT,
                }
        if origin is not None:
            prediction["root_parent_id"] = "image"
    return payload


# An input without an origin is a top-level image: an offset of 0 px, and for
# an ordinary input a parent of the size of the image. The tensor carrier of an
# ordinary input holds these values, the NumPy carrier holds no value.
# (origin of the oriented input, origin of the ordinary input, object present;
#  None for an input error)
_INPUT_ORIGIN_CASES = [
    (None, None, True),
    ((0, WIDTH), None, True),
    (None, (0, WIDTH), True),
    ((40, WIDTH), (40, WIDTH), True),
    # The oriented input states an offset of 40 px or a parent that is 140 px
    # wider than the image; the ordinary input states nothing.
    ((40, WIDTH), None, None),
    ((0, WIDTH + 140), None, None),
    # The ordinary input states an offset of 40 px; the oriented one nothing.
    (None, (40, WIDTH), None),
    # Equal offsets: the boxes coincide in the parent image. The parent size of
    # an oriented input without an origin is not known and is not compared.
    (None, (0, WIDTH + 140), True),
]


@pytest.mark.parametrize("oriented_first", [True, False])
@pytest.mark.parametrize(
    "oriented_origin, ordinary_origin, expected_present", _INPUT_ORIGIN_CASES
)
def test_workflow_with_inputs_that_state_no_origin(
    oriented_origin: Optional[Tuple[int, int]],
    ordinary_origin: Optional[Tuple[int, int]],
    expected_present: Optional[bool],
    oriented_first: bool,
) -> None:
    # Both inputs hold the same local box and the same parent id.
    inputs = {
        "oriented": [_payload_with_origin(_oriented_payload(TILTED), oriented_origin)],
        "ordinary": [
            _payload_with_origin(_upright_payload(BOUNDS_ROW), ordinary_origin)
        ],
    }
    kinds = {
        "oriented": "oriented_object_detection_prediction",
        "ordinary": "object_detection_prediction",
    }
    if not oriented_first:
        kinds = dict(reversed(list(kinds.items())))
    workflow = _consensus_on_inputs("v2", kinds)

    if expected_present is None:
        with pytest.raises(RuntimeInputError, match="same image coordinate system"):
            _run_workflow(workflow, inputs)
        return
    result = _run_workflow(workflow, inputs)

    assert result["object_present"] is expected_present
    [prediction] = result["predictions"]["predictions"]
    assert prediction["detection_id"] == "forklift-a"


def test_workflow_with_ordinary_inputs_gives_the_result_of_v1() -> None:
    kinds = {
        "first": "object_detection_prediction",
        "second": "object_detection_prediction",
    }
    inputs = {
        "first": [
            _upright_payload(
                (10, 20, 110, 80, 0.9, 0, "a-0", "car"),
                (200, 100, 260, 160, 0.6, 1, "a-1", "truck"),
            )
        ],
        "second": [_upright_payload((12, 22, 112, 84, 0.7, 0, "b-0", "car"))],
    }

    results = [
        _run_workflow(_consensus_on_inputs(version, kinds), deepcopy(inputs))
        for version in ("v1", "v2")
    ]

    # The id of a merged detection is a new random uuid4 in both versions.
    for result in results:
        [prediction] = result["predictions"]["predictions"]
        assert prediction.pop("detection_id")
        assert prediction["class"] == "car"
    assert results[1] == results[0]


# One image, two branches that end on the same warped canvas of 200 x 150 px:
# an oriented model runs on the warped image, and an ordinary model runs on the
# source image and has its detections warped by the same polygon.
WARPED_HEIGHT, WARPED_WIDTH = HEIGHT // 2, WIDTH // 2
# On the source image. On the canvas it covers about 80 to 120 px along x and
# 65 to 85 px along y: the footprint of `ON_CANVAS`.
ON_SOURCE = (160, 130, 240, 170, 0.9, 0, "source-0", "forklift")
ON_CANVAS = (100.0, 75.0, 40.0, 20.0, 0.0, 0.8, 0, True, "canvas-0", "forklift")


class _SameCanvasModels:
    """Stands in for the model manager: one ordinary and one oriented model."""

    def add_model(self, **_: Any) -> None:
        pass

    def get_class_names(self, *_: Any) -> List[str]:
        return ["forklift"]

    def run_object_detection(
        self, images: List[Dict[str, Any]], **_: Any
    ) -> List[dict]:
        x_min, y_min, x_max, y_max, confidence, class_id, detection_id, name = ON_SOURCE
        prediction = {
            "x": (x_min + x_max) / 2,
            "y": (y_min + y_max) / 2,
            "width": x_max - x_min,
            "height": y_max - y_min,
            "confidence": confidence,
            "class_id": class_id,
            "class": name,
            "detection_id": detection_id,
        }
        return [
            {
                "image": {"width": WIDTH, "height": HEIGHT},
                "predictions": [dict(prediction)],
            }
            for _ in images
        ]

    def run_tensor_native_inference(self, images: List[Any], **_: Any) -> List[Any]:
        # What a model returns: boxes, classes and confidences, no metadata.
        return [
            replace(_upright(ON_SOURCE), image_metadata=None, bboxes_metadata=None)
            for _ in images
        ]

    def run_oriented_object_detection(
        self, images: List[Dict[str, Any]], **_: Any
    ) -> List[dict]:
        response = _response([ON_CANVAS])
        response["image"] = {"width": WARPED_WIDTH, "height": WARPED_HEIGHT}
        return [deepcopy(response) for _ in images]


def _same_canvas_workflow(lineage_read_before_warp: bool) -> dict:
    """Both branches plus a gate that fixes which of them runs first.

    The gate makes one step wait for the predictions of another one, so the
    order does not depend on timing or on the hash seed of the process:

    * ``lineage_read_before_warp``: the warp waits for the ordinary model,
      which reads the lineage of the source image;
    * otherwise the ordinary model waits for the oriented model, which runs on
      the warped image.
    """
    waits_for, gated = "oriented", "ordinary"
    if lineage_read_before_warp:
        waits_for, gated = "ordinary", "warp"
    canvas = {
        "images": "$inputs.image",
        "perspective_polygons": [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]],
        "transformed_rect_width": WARPED_WIDTH,
        "transformed_rect_height": WARPED_HEIGHT,
    }
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/perspective_correction@v2",
                "name": "warp",
                "warp_image": True,
                **canvas,
            },
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "oriented",
                "images": "$steps.warp.warped_image",
                "model_id": "oriented/1",
            },
            {
                "type": "roboflow_core/roboflow_object_detection_model@v1",
                "name": "ordinary",
                "images": "$inputs.image",
                "model_id": "ordinary/1",
            },
            {
                "type": "roboflow_core/perspective_correction@v2",
                "name": "correct",
                "predictions": "$steps.ordinary.predictions",
                "warp_image": False,
                **canvas,
            },
            {
                "type": "roboflow_core/continue_if@v1",
                "name": "gate",
                "condition_statement": {
                    "type": "StatementGroup",
                    "statements": [
                        {
                            "type": "UnaryStatement",
                            "operand": {
                                "type": "DynamicOperand",
                                "operand_name": "predictions",
                            },
                            "operator": {"type": "Exists"},
                        }
                    ],
                },
                "evaluation_parameters": {
                    "predictions": f"$steps.{waits_for}.predictions"
                },
                "next_steps": [f"$steps.{gated}"],
            },
            {
                "type": "roboflow_core/detections_consensus@v2",
                "name": "consensus",
                "predictions_batches": [
                    "$steps.oriented.predictions",
                    "$steps.correct.corrected_coordinates",
                ],
                "required_votes": 2,
            },
        ],
        "outputs": _json_outputs()
        + [
            {
                "type": "JsonField",
                "name": "oriented",
                "selector": "$steps.oriented.predictions",
            }
        ],
    }


@pytest.mark.parametrize("lineage_read_before_warp", [True, False])
def test_workflow_with_both_branches_on_one_warped_canvas(
    lineage_read_before_warp: bool,
) -> None:
    result = _run_workflow(
        _same_canvas_workflow(lineage_read_before_warp),
        {"image": np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)},
        init_parameters={
            "workflows_core.model_manager": _SameCanvasModels(),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        serialize_results=False,
    )

    # The two orders give the oriented prediction two different parent sizes:
    # the parent size of the warped image is filled in on first read. This
    # shows that the two cases of this test are the two orders. The ordinary
    # prediction states the size of the source image in both.
    expected_parent_size = [WARPED_HEIGHT, WARPED_WIDTH]
    if lineage_read_before_warp:
        expected_parent_size = [HEIGHT, WIDTH]
    assert _header(result["oriented"])[PARENT_DIMENSIONS_KEY] == expected_parent_size
    assert result["object_present"] is True
    assert result["presence_confidence"] == {"forklift": pytest.approx(0.85)}
    header = _header(result["predictions"])
    assert header[IMAGE_DIMENSIONS_KEY] == [WARPED_HEIGHT, WARPED_WIDTH]
    assert header[PARENT_ID_KEY] == "image"
    assert "perspective_transform" in header
    [row] = _rows(result["predictions"])
    assert row["detection_id"] == "canvas-0"
    assert row["confidence"] == pytest.approx(0.85)
    assert row["corners"] == pytest.approx(
        np.array([[80, 65], [120, 65], [120, 85], [80, 85]])
    )


# --------------------------------------------------------------------------
# Oriented inputs in a workflow: combined sources, fronts, thresholds, sizes
# --------------------------------------------------------------------------

_TWO_ORIENTED_INPUTS = {
    "first": "oriented_object_detection_prediction",
    "second": "oriented_object_detection_prediction",
}


def _combine_then_consensus(**settings: Any) -> dict:
    """Two oriented inputs -> Detections Combine v1 -> Consensus v2, one source."""
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowBatchInput", "name": name, "kind": [kind]}
            for name, kind in _TWO_ORIENTED_INPUTS.items()
        ],
        "steps": [
            {
                "type": "roboflow_core/detections_combine@v1",
                "name": "combine",
                "prediction_one": "$inputs.first",
                "prediction_two": "$inputs.second",
            },
            {
                "type": "roboflow_core/detections_consensus@v2",
                "name": "consensus",
                "predictions_batches": ["$steps.combine.predictions"],
                "required_votes": 1,
                **settings,
            },
        ],
        "outputs": _json_outputs(),
    }


def test_workflow_presence_uses_the_class_names_of_combined_oriented_rows() -> None:
    # Detections Combine keeps the class ids of both inputs: here one class id
    # (0) stands for two classes in the single source of the consensus.
    car = (50.0, 50.0, 20.0, 10.0, 0.0, 0.9, 0, True, "car-0", "car")
    truck = (200.0, 150.0, 20.0, 10.0, 0.0, 0.8, 0, False, "truck-0", "truck")
    first, second = _oriented_payload(car), _oriented_payload(truck)
    first["class_heading"], second["class_heading"] = {"car": True}, {"truck": False}

    result = _run_workflow(
        _combine_then_consensus(class_aware=True, required_objects={"car": 1}),
        {"first": [first], "second": [second]},
    )

    assert [
        (prediction["class"], prediction["class_id"], prediction["confidence"])
        for prediction in result["predictions"]["predictions"]
    ] == [("car", 0, pytest.approx(0.9)), ("truck", 0, pytest.approx(0.8))]
    assert result["object_present"] is True
    assert result["presence_confidence"] == {
        "car": pytest.approx(0.9),
        "truck": pytest.approx(0.8),
    }


@pytest.mark.parametrize("empty_first", [True, False])
def test_workflow_with_an_empty_and_a_non_empty_oriented_input_combined(
    empty_first: bool,
) -> None:
    # Detections Combine keeps the header of its first input. The header of an
    # empty prediction has no parent id: only the row of the other input has.
    empty, tilted = _oriented_payload(), _oriented_payload(TILTED)
    first, second = (empty, tilted) if empty_first else (tilted, empty)
    inputs = {"first": [first], "second": [second]}

    result = _run_workflow(_combine_then_consensus(), inputs)
    raw = _run_workflow(_combine_then_consensus(), inputs, serialize_results=False)

    assert result["object_present"] is True
    assert result["presence_confidence"] == {"forklift": pytest.approx(0.9)}
    assert result["predictions"]["task_type"] == "oriented-object-detection"
    assert result["predictions"]["image"] == {"height": HEIGHT, "width": WIDTH}
    assert result["predictions"]["class_heading"] == CLASS_HEADING
    [prediction] = result["predictions"]["predictions"]
    assert prediction == {
        "class_id": 0,
        "class": "forklift",
        "confidence": pytest.approx(0.9),
        "heading": True,
        "detection_id": "forklift-a",
        "obb": pytest.approx([200, 150, 120, 40, math.radians(30)]),
        "parent_id": "image",
    }
    assert_native_invariants(raw["predictions"])
    [row] = _rows(raw["predictions"])
    assert row["corners"] == pytest.approx(np.array(TILTED_CORNERS), abs=1e-4)
    assert row["xyxy"] == pytest.approx(TILTED_BOUNDS, abs=1e-3)


@pytest.mark.parametrize("empty_first", [True, False])
def test_workflow_takes_the_image_frame_from_the_oriented_input_with_detections(
    empty_first: bool,
) -> None:
    # The two inputs are compatible and state different things. An input
    # without detections states no parent and no root: these fields come with
    # the detections. The other input states them, so they show which of the
    # two inputs gave the result its image frame.
    stated_frame = {
        PARENT_ID_KEY: "image",
        PARENT_COORDINATES_KEY: [0, 0],
        PARENT_DIMENSIONS_KEY: [HEIGHT, WIDTH],
        ROOT_PARENT_ID_KEY: "image",
        ROOT_PARENT_COORDINATES_KEY: [0, 0],
        ROOT_PARENT_DIMENSIONS_KEY: [HEIGHT, WIDTH],
    }
    empty, tilted = _oriented_payload(), _oriented_payload_at(0, TILTED)
    first, second = (empty, tilted) if empty_first else (tilted, empty)
    workflow = _consensus_on_inputs("v2", _TWO_ORIENTED_INPUTS, required_votes=1)
    inputs = {"first": [first], "second": [second]}

    result = _run_workflow(workflow, deepcopy(inputs))
    raw = _run_workflow(workflow, deepcopy(inputs), serialize_results=False)

    header = _header(raw["predictions"])
    assert {key: header.get(key) for key in stated_frame} == stated_frame
    assert header[IMAGE_DIMENSIONS_KEY] == [HEIGHT, WIDTH]
    assert header["class_heading"] == CLASS_HEADING
    [row] = _rows(raw["predictions"])
    assert row["detection_id"] == "forklift-a"
    assert row["class_name"] == "forklift"
    assert row["heading"] is True
    assert row["confidence"] == pytest.approx(0.9)
    assert row["corners"] == pytest.approx(np.array(TILTED_CORNERS), abs=1e-4)
    assert row["xyxy"] == pytest.approx(TILTED_BOUNDS, abs=1e-3)
    assert result["object_present"] is True
    assert result["predictions"]["image"] == {"height": HEIGHT, "width": WIDTH}
    [prediction] = result["predictions"]["predictions"]
    assert prediction["detection_id"] == "forklift-a"
    assert prediction["parent_id"] == "image"
    assert prediction["obb"] == pytest.approx([200, 150, 120, 40, math.radians(30)])


def _thin(
    angle: float, confidence: float, detection_id: str, x: float = 64.25
) -> tuple:
    return (
        x,
        64.5,
        50.5,
        4.25,
        math.degrees(angle),
        confidence,
        0,
        True,
        detection_id,
        "forklift",
    )


def test_workflow_opposing_fronts_vote_and_the_winner_keeps_its_front() -> None:
    # The same footprint with the front on opposite sides: full overlap.
    angle = -3 * math.pi / 4
    workflow = _consensus_on_inputs("v2", _TWO_ORIENTED_INPUTS, iou_threshold=0.5)

    result = _run_workflow(
        workflow,
        {
            "first": [_oriented_payload(_thin(math.pi / 4, 0.6, "first"))],
            "second": [_oriented_payload(_thin(angle, 1.0, "second"))],
        },
    )

    assert result["object_present"] is True
    [prediction] = result["predictions"]["predictions"]
    assert prediction == {
        "class": "forklift",
        "class_id": 0,
        "confidence": pytest.approx(0.8),
        "detection_id": "second",
        "heading": True,
        "obb": pytest.approx([64.25, 64.5, 50.5, 4.25, angle]),
        "parent_id": "image",
    }


@pytest.mark.parametrize(
    "iou_threshold, confidence, expected",
    [(0.3, 0.0, {"forklift": 0.8}), (0.4, 0.0, {}), (0.3, 0.85, {})],
)
def test_workflow_thresholds_control_presence_and_scores(
    iou_threshold: float, confidence: float, expected: dict
) -> None:
    # Half a box width apart along the box: an overlap of 1/3.
    workflow = _consensus_on_inputs(
        "v2", _TWO_ORIENTED_INPUTS, iou_threshold=iou_threshold, confidence=confidence
    )

    result = _run_workflow(
        workflow,
        {
            "first": [_oriented_payload(_thin(0.0, 0.7, "first"))],
            "second": [_oriented_payload(_thin(0.0, 0.9, "second", x=64.25 + 25.25))],
        },
    )

    assert result["presence_confidence"] == pytest.approx(expected)
    assert len(result["predictions"]["predictions"]) == len(expected)
    assert result["object_present"] is bool(expected)


def test_equal_boxes_do_not_exceed_a_threshold_of_one() -> None:
    sources = [_oriented(TILTED), _oriented(TILTED)]

    assert _rows(_run(v2, sources, iou_threshold=1.0)["predictions"]) == []
    assert len(_rows(_run(v2, sources, iou_threshold=0.999999)["predictions"])) == 1


@pytest.mark.parametrize("known_first", [False, True])
def test_workflow_keeps_the_known_original_size_in_either_order(
    known_first: bool,
) -> None:
    transform = [0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1]
    known = _oriented_payload(TILTED)
    known["perspective_transform"] = transform
    known["original_image"] = {"width": 800, "height": 600}
    unknown = _oriented_payload(SHIFTED)
    unknown["perspective_transform"] = transform
    first, second = (known, unknown) if known_first else (unknown, known)

    result = _run_workflow(
        _consensus_on_inputs("v2", _TWO_ORIENTED_INPUTS),
        {"first": [first], "second": [second]},
    )

    assert result["predictions"]["original_image"] == {"width": 800, "height": 600}
    assert result["predictions"]["perspective_transform"] == transform
    [prediction] = result["predictions"]["predictions"]
    assert prediction["detection_id"] == "forklift-a"


def test_workflow_rejects_conflicting_original_sizes() -> None:
    payloads = [_oriented_payload(TILTED), _oriented_payload(SHIFTED)]
    for payload, width in zip(payloads, (800, 900)):
        payload["perspective_transform"] = [0.5, 0, -0.25, 0, 0.5, -0.25, 0, 0, 1]
        payload["original_image"] = {"width": width, "height": 600}

    with pytest.raises(RuntimeInputError, match="same original image dimensions"):
        _run_workflow(
            _consensus_on_inputs("v2", _TWO_ORIENTED_INPUTS),
            {"first": [payloads[0]], "second": [payloads[1]]},
        )
