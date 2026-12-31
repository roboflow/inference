"""Baseline: what consumer blocks do TODAY when they receive oriented detections.

Each case feeds one tilted oriented box (120x40 px, turned by 30 degrees) to the
current latest version of a block that is about to get an OBB-aware version,
and pins the observed behaviour for the NumPy and the tensor representation.
Nothing here describes desired behaviour. The pinned versions stay registered
and unchanged when OBB-aware versions are added next to them, so these cases
keep passing. A change that edits a pinned version on purpose (the sinks that
start to reject oriented detections) updates its own cases: the cases of
Vision Events, Vision Event Bundle and Dataset Upload state the behaviour
after that change.

Outcome classes:

* ``UPRIGHT_BOUNDS``: the result equals the result for an ordinary detection
  whose box is the upright bounds of the oriented box;
* ``LOSES_HEADER``: the output is no longer a native oriented carrier;
* ``NO_EFFECT``: the block rewrote ``xyxy`` only, so the serialized oriented
  output is the same as the serialized input;
* ``FIELDS_CHANGED``, followed by field names: the block rewrote ``xyxy`` and
  kept the geometry (class, class id, heading, box), but other serialized
  fields differ from the serialized input. The names are sorted and carry no
  values, because ids are random. A field of a prediction row is written as
  ``predictions[].<field>``;
* ``KEEPS_OBB``: the output is a valid oriented carrier with the input geometry
  (the block selected rows or added columns);
* ``NOT_SERIALIZABLE``: the output still claims to be oriented but
  ``serialise_native_obb`` rejects it;
* a ``raises ...`` string: the block or the serializer raises.
"""

import importlib
import inspect
import json
import math
import tarfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Tuple, Union
from unittest import mock
from uuid import UUID

import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from pydantic_core import PydanticUndefined
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS,
    NATIVE_OBB,
    empty_native_like,
    is_native_obb,
    native_corners,
    native_obb_from_inference,
    native_obb_to_sv,
    native_obb_to_tensor,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    corners_to_xyxy,
    oriented_iou,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAME_KEY,
    INFERENCE_ID_KEY,
    PREDICTION_TYPE_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
    sv_detections_to_native,
)
from roboflow_workflows.prototypes.block import BlockResult

from inference_models.models.base.object_detection import Detections

TENSOR = ENABLE_TENSOR_DATA_REPRESENTATION
HEIGHT, WIDTH = 300, 400
ORIENTED_PREDICTION_TYPE = "oriented-object-detection"
UPRIGHT_PREDICTION_TYPE = "object-detection"

UPRIGHT_BOUNDS = "uses upright bounds"
LOSES_HEADER = "output loses the OBB header"
NO_EFFECT = "no effect on serialized output"
FIELDS_CHANGED = "geometry kept, `xyxy` rewritten; serialized fields changed"
KEEPS_OBB = "output keeps the oriented box"
NOT_SERIALIZABLE = "oriented output that no longer serializes"

# (centre x, centre y, width, height, degrees, confidence, class id, heading,
#  detection id, class name)
TILTED = (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, 0, True, "forklift-0", "forklift")
SECOND = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-1", "pallet")
TILTED_BOUNDS = [138.038, 102.679, 261.962, 197.321]
BOUNDS_AREA = 11728.203
TRUE_AREA = 4800.0


def _scene() -> np.ndarray:
    return np.random.default_rng(7).integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)


def _image(frame: int = 0, pixels: np.ndarray = None) -> WorkflowImageData:
    if pixels is None:
        pixels = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=pixels.copy(),
        video_metadata=VideoMetadata(
            video_identifier="video",
            frame_number=frame,
            frame_timestamp=datetime.fromtimestamp(1_700_000_000 + frame),
            fps=30,
        ),
    )


def _response(rows: list, width: int = WIDTH, height: int = HEIGHT) -> dict:
    return {
        "task_type": "oriented-object-detection",
        "image": {"width": width, "height": height},
        "class_heading": {"forklift": True, "pallet": False},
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


def _carrier(detections: sv.Detections) -> Union[sv.Detections, Detections]:
    return native_obb_to_tensor(detections) if TENSOR else detections


def _obb(
    *rows: tuple, frame: int = 0, inference_id: Optional[str] = None
) -> Union[sv.Detections, Detections]:
    """Build the carrier the Oriented Object Detection Model block emits.

    ``inference_id`` is the id the model response states; ``None`` is a
    response without one.
    """
    response = _response(list(rows or (TILTED,)))
    if inference_id is not None:
        response[INFERENCE_ID_KEY] = inference_id
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(response), _image(frame)
    )
    return _carrier(detections)


def _upright_twin(
    oriented: Union[sv.Detections, Detections],
) -> Union[sv.Detections, Detections]:
    """Build an ordinary detection whose box is the bounds of the oriented one.

    The twin is ordinary in every field: no corners, no heading, no native
    marker, and it states ``object-detection`` the way an Object Detection Model
    block states it (one value per row in NumPy mode, one value in the header
    in tensor mode).
    """
    source = native_obb_to_sv(oriented)
    data = {
        key: value
        for key, value in source.data.items()
        if key not in (CORNERS, "heading", NATIVE_OBB)
    }
    if TENSOR:
        # Ordinary tensor rows state no type and no inference id; the header does.
        del data[PREDICTION_TYPE_KEY], data[INFERENCE_ID_KEY]
    else:
        data[PREDICTION_TYPE_KEY] = np.array([UPRIGHT_PREDICTION_TYPE] * len(source))
    twin = sv.Detections(
        xyxy=source.xyxy.copy(),
        class_id=source.class_id.copy(),
        confidence=source.confidence.copy(),
        tracker_id=None if source.tracker_id is None else source.tracker_id.copy(),
        data=data,
        metadata={"image_dimensions": source.metadata["image_dimensions"]},
    )
    if not TENSOR:
        return twin

    header = {
        key: value
        for key, value in source.metadata.items()
        if key not in (NATIVE_OBB, "class_heading")
    }
    header["class_names"] = {
        int(class_id): str(name)
        for class_id, name in zip(twin.class_id, twin.data["class_name"])
    }
    header[PREDICTION_TYPE_KEY] = UPRIGHT_PREDICTION_TYPE
    return Detections(
        xyxy=torch.as_tensor(twin.xyxy),
        class_id=torch.as_tensor(twin.class_id),
        confidence=torch.as_tensor(twin.confidence),
        image_metadata=header,
        bboxes_metadata=[
            {key: value[i] for key, value in twin.data.items()}
            for i in range(len(twin))
        ],
    )


def _with_tracker_ids(
    detections: Union[sv.Detections, Detections], tracker_ids: list
) -> Union[sv.Detections, Detections]:
    if isinstance(detections, sv.Detections):
        detections = (
            native_obb_to_sv(detections) if is_native_obb(detections) else detections
        )
        detections.tracker_id = np.asarray(tracker_ids)
        return detections
    return replace(
        detections,
        bboxes_metadata=[
            dict(entry, tracker_id=tracker_id)
            for entry, tracker_id in zip(detections.bboxes_metadata, tracker_ids)
        ],
    )


def _module(path: str) -> Any:
    name = f"roboflow_workflows.core_steps.{path}" + ("_tensor" if TENSOR else "")
    return importlib.import_module(name)


def _block(module: Any, **init_parameters: Any) -> Any:
    classes = [
        value
        for name, value in vars(module).items()
        if inspect.isclass(value)
        and value.__module__ == module.__name__
        and callable(getattr(value, "run", None))
        and hasattr(value, "get_manifest")
    ]
    assert len(classes) == 1, classes
    return classes[0](**init_parameters)


def _run(block: Any, **overrides: Any) -> Any:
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
    return block.run(**arguments)


def _xyxy(detections: Union[sv.Detections, Detections]) -> list:
    xyxy = detections.xyxy
    if not isinstance(detections, sv.Detections):
        xyxy = xyxy.detach().cpu().numpy()
    return np.round(np.asarray(xyxy, dtype=float), 3).tolist()


def _geometry(serialized: dict) -> list:
    return [
        (
            row["class"],
            row["class_id"],
            row["heading"],
            np.round(row.get("obb", row.get("corners")), 6).tolist(),
        )
        for row in serialized["predictions"]
    ]


def _changed_fields(first: Any, second: Any, path: str = "") -> set:
    """Name the fields in which two serialized payloads differ.

    Floats are equal within 1e-6 absolute or 1e-9 relative; everything else,
    the value types included, is compared exactly. Rows of a list share one
    name (``predictions[].confidence``), so the names do not depend on the row.
    """
    if isinstance(first, dict) and isinstance(second, dict):
        changed = set()
        for key in set(first) | set(second):
            name = f"{path}.{key}" if path else str(key)
            if key not in first or key not in second:
                changed.add(name)
            else:
                changed |= _changed_fields(first[key], second[key], name)
        return changed
    if isinstance(first, list) and isinstance(second, list):
        if len(first) != len(second):
            return {path}
        rows = any(isinstance(value, dict) for value in first + second)
        changed = set()
        for left, right in zip(first, second):
            changed |= _changed_fields(left, right, f"{path}[]" if rows else path)
        return changed
    if type(first) is not type(second):
        return {path}
    if isinstance(first, float):
        equal = math.isclose(first, second, rel_tol=1e-9, abs_tol=1e-6)
        return set() if equal else {path}
    return set() if first == second else {path}


def _classify(
    output: Union[sv.Detections, Detections], source: Union[sv.Detections, Detections]
) -> str:
    """Compare an output carrier with the oriented carrier that went in."""
    if not is_native_obb(output):
        return LOSES_HEADER
    try:
        serialized = serialise_native_obb(output)
    except ValueError as error:
        return f"{NOT_SERIALIZABLE}: {error}"
    serialized_source = serialise_native_obb(source)
    if _geometry(serialized) != _geometry(serialized_source):
        return "serialized oriented output changed"
    bounds_kept = np.allclose(
        _xyxy(output), corners_to_xyxy(native_corners(output)), atol=1e-2
    )
    if bounds_kept:
        return KEEPS_OBB
    changed = _changed_fields(serialized, serialized_source)
    if not changed:
        return NO_EFFECT
    return f"{FIELDS_CHANGED}: {', '.join(sorted(changed))}"


def _detection_ids(detections: Union[sv.Detections, Detections]) -> list:
    if isinstance(detections, sv.Detections):
        return [str(value) for value in detections.data["detection_id"]]
    return [str(entry["detection_id"]) for entry in detections.bboxes_metadata or []]


def _stored(detections: Union[sv.Detections, Detections], key: str) -> Optional[list]:
    """Read one per-row text value as it is stored, not as it serializes.

    Returns ``None`` when no row holds the key.
    """
    if isinstance(detections, sv.Detections):
        column = detections.data.get(key)
        return None if column is None else [str(value) for value in column]
    entries = detections.bboxes_metadata or []
    if not any(key in entry for entry in entries):
        return None
    return [str(entry[key]) if key in entry else None for entry in entries]


def _numbers(values: Union[np.ndarray, torch.Tensor]) -> list:
    """Read ``confidence`` or ``class_id`` of either carrier as Python numbers."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return [round(value, 6) for value in np.asarray(values).tolist()]


def _overlaps_of(
    first: Union[sv.Detections, Detections], second: Union[sv.Detections, Detections]
) -> tuple:
    """Read (oriented IoU, IoU of the upright bounds) of two one-box carriers."""
    oriented = oriented_iou(native_corners(first), native_corners(second))[0, 0]
    bounds = sv.box_iou_batch(np.array(_xyxy(first)), np.array(_xyxy(second)))[0, 0]
    return float(oriented), float(bounds)


def _raises(function: Callable[[], Any]) -> str:
    try:
        function()
    except Exception as error:  # the type is the observation
        return f"raises {type(error).__name__}: {error}"
    return "does not raise"


# --------------------------------------------------------------------------
# PR B: Detections Consensus
# --------------------------------------------------------------------------


def _detections_consensus() -> dict:
    module = _module("fusion.detections_consensus.v1")
    other = (201.0, 150.0, 120.0, 40.0, 30.0, 0.7, 0, True, "forklift-b", "forklift")
    # The same thin box turned the other way: it crosses the first one.
    crossing = (
        200.0,
        150.0,
        120.0,
        40.0,
        -30.0,
        0.7,
        0,
        True,
        "forklift-b",
        "forklift",
    )

    def run(
        prepare: Callable[..., Union[sv.Detections, Detections]],
        second: tuple,
        iou_threshold: float,
    ) -> Union[sv.Detections, Detections]:
        return _run(
            _block(module),
            predictions_batches=[[prepare(_obb())], [prepare(_obb(second))]],
            required_votes=2,
            class_aware=True,
            iou_threshold=iou_threshold,
            confidence=0.0,
            classes_to_consider=None,
            required_objects=None,
        )[0]["predictions"]

    oriented = run(lambda value: value, other, 0.3)
    upright = run(_upright_twin, other, 0.3)
    assert len(oriented) == 1
    # The two overlap rules disagree only on the crossing pair: equal upright
    # bounds (IoU 1.0), oriented IoU about 0.24. A threshold of 0.5 separates
    # them, so the number of results tells which rule matched the boxes.
    oriented_overlap, bounds_overlap = _overlaps_of(_obb(), _obb(crossing))
    assert oriented_overlap < 0.3 and bounds_overlap > 0.99
    matched = run(lambda value: value, crossing, 0.5)
    return {
        "output": _classify(oriented, _obb()),
        "box": UPRIGHT_BOUNDS if _xyxy(oriented) == _xyxy(upright) else "differs",
        "two crossing boxes": {
            0: "not matched: uses oriented overlap",
            1: f"matched: {UPRIGHT_BOUNDS}",
        }[len(matched)],
    }


# --------------------------------------------------------------------------
# PR D: visualizations and Stability AI Inpainting
# --------------------------------------------------------------------------


def _drawn(path: str, **parameters: Any) -> str:
    module, scene = _module(path), _scene()

    def run(predictions: Union[sv.Detections, Detections]) -> np.ndarray:
        result = _run(
            _block(module),
            image=_image(pixels=scene),
            predictions=predictions,
            copy_image=True,
            **parameters,
        )
        return result["image"].numpy_image

    oriented, upright = run(_obb()), run(_upright_twin(_obb()))
    assert not np.array_equal(oriented, scene), "the block drew nothing"
    return UPRIGHT_BOUNDS if np.array_equal(oriented, upright) else "differs"


def _visualization(path: str) -> Callable[[], dict]:
    return lambda: {"image": _drawn(path)}


def _model_comparison() -> dict:
    module, scene = _module("visualizations.model_comparison.v1"), _scene()

    def run(prepare: Callable[..., Union[sv.Detections, Detections]]) -> np.ndarray:
        result = _run(
            _block(module),
            image=_image(pixels=scene),
            predictions_a=prepare(_obb()),
            predictions_b=prepare(_obb(SECOND)),
            copy_image=True,
        )
        return result["image"].numpy_image

    oriented, upright = run(lambda value: value), run(_upright_twin)
    assert not np.array_equal(oriented, scene), "the block drew nothing"
    return {"image": UPRIGHT_BOUNDS if np.array_equal(oriented, upright) else "differs"}


def _label(path: str) -> Callable[[], dict]:
    def case() -> dict:
        module, texts = _module(path), {}
        build = module.build_detection_labels
        for text in ("Dimensions", "Area"):
            recorded = []

            def spy(*args: Any, **kwargs: Any) -> Any:
                labels = build(*args, **kwargs)
                recorded.append([str(label) for label in labels])
                return labels

            with mock.patch.object(module, "build_detection_labels", spy):
                _drawn(path, text=text, text_position="CENTER")
            # The first call is the oriented run, the second its upright twin.
            assert len(recorded) == 2 and len(recorded[0]) == 1
            texts[text] = recorded[0][0]
        area = float(texts["Area"])
        return {
            "label at CENTER": _drawn(path, text="Class", text_position="CENTER"),
            "label at TOP_LEFT": _drawn(path, text="Class", text_position="TOP_LEFT"),
            "Dimensions text": texts["Dimensions"],
            "Area text": (
                "true area of the oriented box"
                if abs(area - TRUE_AREA) <= 1
                else (
                    "area of the upright bounds"
                    if abs(area - BOUNDS_AREA) <= 1
                    else texts["Area"]
                )
            ),
        }

    return case


def _stability_ai_inpainting() -> dict:
    module = _module("models.foundation.stability_ai.inpainting.v1")
    reply = mock.MagicMock(status_code=200)
    reply.content = cv2.imencode(".jpg", np.zeros((HEIGHT, WIDTH, 3), np.uint8))[
        1
    ].tobytes()
    # No unit test drives this block. `requests.post` is its only way out.
    with mock.patch.object(module.requests, "post", return_value=reply) as post:
        _run(
            _block(module),
            image=_image(pixels=_scene()),
            segmentation_mask=_obb(),
            prompt="a pallet",
            negative_prompt=None,
            api_key="key",
        )
    sent = cv2.imdecode(
        np.frombuffer(post.call_args.kwargs["files"]["mask"], np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )
    return {
        "mask sent to the API": (
            "empty: nothing is inpainted" if not sent.any() else "has pixels"
        )
    }


# --------------------------------------------------------------------------
# PR E: tracking
# --------------------------------------------------------------------------


def _moving(frame: int) -> Union[sv.Detections, Detections]:
    row = (200.0 + 3 * frame, 150.0, 120.0, 40.0, 30.0, 0.9, 0, True, "f-0", "forklift")
    return _obb(row, frame=frame)


TURN_FRAME, TURN_FRAMES = 4, 8


def _thin(
    frame: int, *, degrees: float, cx: float = 200.0
) -> Union[sv.Detections, Detections]:
    row = (cx, 150.0, 120.0, 10.0, degrees, 0.9, 0, True, "f-0", "forklift")
    return _obb(row, frame=frame)


def _turning(frame: int) -> Union[sv.Detections, Detections]:
    """A thin box that turns by 90 degrees in place at ``TURN_FRAME``.

    Its upright bounds stay the same (IoU 1.0). The box before and the box
    after the turn cross: their oriented IoU is 0.043, below the lowest default
    association threshold of the four trackers (0.1).
    """
    return _thin(frame, degrees=45.0 if frame < TURN_FRAME else -45.0)


def _jumping(frame: int) -> Union[sv.Detections, Detections]:
    """The same thin box, moved at ``TURN_FRAME`` to where its bounds do not overlap."""
    return _thin(frame, degrees=45.0, cx=200.0 if frame < TURN_FRAME else 330.0)


def _tracker_ids(detections: Union[sv.Detections, Detections]) -> list:
    if isinstance(detections, sv.Detections):
        return [] if detections.tracker_id is None else detections.tracker_id.tolist()
    return [entry["tracker_id"] for entry in detections.bboxes_metadata or []]


def _trace(outputs: list) -> list:
    """Read (tracker ids, xyxy) of every frame.

    The trackers number their tracks with one counter per process, so ids are
    renumbered in the order in which a run first shows them.
    """
    order, frames = {}, []
    for output in outputs:
        ids = [order.setdefault(value, len(order)) for value in _tracker_ids(output)]
        frames.append((ids, _xyxy(output)))
    return frames


def _tracker(path: str) -> Callable[[], dict]:
    def case() -> dict:
        module = _module(path)

        def run(
            prepare: Callable[[int], Union[sv.Detections, Detections]], frames: int
        ) -> list:
            block = _block(module)
            return [
                _run(block, image=_image(frame), detections=prepare(frame))[
                    "tracked_detections"
                ]
                for frame in range(frames)
            ]

        def twin(
            scenario: Callable[[int], Union[sv.Detections, Detections]],
        ) -> Callable[[int], Union[sv.Detections, Detections]]:
            return lambda frame: _upright_twin(scenario(frame))

        moving, turning = run(_moving, 4), run(_turning, TURN_FRAMES)
        jumping = run(_jumping, TURN_FRAMES)
        empty = run(
            lambda frame: (
                empty_native_like(_moving(frame)) if frame == 3 else _moving(frame)
            ),
            4,
        )[-1]
        assert len(moving[-1]) == 1 and len(empty) == 0

        # The turn separates the two association rules; the jump shows that
        # this tracker does give up an id when the boxes it compares are apart.
        before, after = _turning(TURN_FRAME - 1), _turning(TURN_FRAME)
        assert _xyxy(before) == _xyxy(after)
        assert oriented_iou(native_corners(before), native_corners(after))[0, 0] < 0.05
        ids_through_turn = [ids for ids, _ in _trace(turning)]
        ids_through_jump = [ids for ids, _ in _trace(jumping)]
        assert ids_through_turn[TURN_FRAME - 1] == [0]
        assert ids_through_jump[TURN_FRAME - 1] == [0]
        assert all(0 not in ids for ids in ids_through_jump[TURN_FRAME:])
        assert ids_through_jump[-1] == [1]

        same_as_upright = all(
            _trace(run(scenario, frames)) == _trace(run(twin(scenario), frames))
            for scenario, frames in ((_moving, 4), (_turning, TURN_FRAMES))
        )
        return {
            # Tracker ids and `xyxy` of every frame, against the upright twin.
            "association": UPRIGHT_BOUNDS if same_as_upright else "differs",
            "id after a 90 degree turn in place": (
                f"kept: {UPRIGHT_BOUNDS}"
                if all(ids == [0] for ids in ids_through_turn[TURN_FRAME:])
                else f"not kept: ids per frame {ids_through_turn}"
            ),
            "tracked frame": _classify(moving[-1], _moving(3)),
            "empty frame": (
                "keeps the OBB header" if is_native_obb(empty) else LOSES_HEADER
            ),
        }

    return case


STABILIZED_FRAMES = 4


def _moving_fast(frame: int) -> Union[sv.Detections, Detections]:
    row = (200.0 + 10 * frame, 150.0, 120.0, 40.0, 30.0, 0.9, 0, True, "f", "forklift")
    return _obb(row, frame=frame)


def _turning_last(frame: int) -> Union[sv.Detections, Detections]:
    """A thin box that stays at +45 degrees and is at -45 degrees in the last frame.

    The centre does not move, so its upright bounds are the same on every frame.
    """
    last = frame == STABILIZED_FRAMES - 1
    return _thin(frame, degrees=-45.0 if last else 45.0)


def _stabilize_detections() -> dict:
    module = _module("transformations.stabilize_detections.v2")

    def run(
        scenario: Callable[[int], Union[sv.Detections, Detections]],
        frames: int,
        prepare: Callable[..., Union[sv.Detections, Detections]] = lambda value: value,
    ) -> Union[sv.Detections, Detections]:
        block, result = _block(module), None
        for frame in range(frames):
            result = _run(
                block,
                image=_image(frame),
                detections=_with_tracker_ids(prepare(scenario(frame)), [7]),
            )
        return result["tracked_detections"]

    # A box that moves without turning. Smoothing its corners and smoothing its
    # bounds give the same bounds, so this scenario shows that the block smooths
    # and what it stores, not which of the two it smooths.
    last = _moving_fast(2)
    oriented, upright = run(_moving_fast, 3), run(_moving_fast, 3, _upright_twin)
    assert _xyxy(oriented) != _xyxy(last), "the block did not smooth the box"

    # A box that turns in place. Its bounds never change, so smoothed bounds
    # stay where they are, while a mean of the corners of the two poses is a
    # far smaller box. The output bounds tell the two apart.
    poses = [_turning_last(frame) for frame in range(STABILIZED_FRAMES)]
    constant_bounds = _xyxy(poses[0])
    assert all(_xyxy(pose) == constant_bounds for pose in poses)
    before, after = native_corners(poses[-2]), native_corners(poses[-1])
    assert not np.allclose(before, after, atol=1.0)
    mean_of_corners = corners_to_xyxy((before + after) / 2)
    assert np.abs(mean_of_corners - np.array(constant_bounds)).min() > 1.0
    turned = run(_turning_last, STABILIZED_FRAMES)
    turned_upright = run(_turning_last, STABILIZED_FRAMES, _upright_twin)
    if _xyxy(turned) == constant_bounds and _xyxy(turned) == _xyxy(turned_upright):
        turn_smoothing = UPRIGHT_BOUNDS
    else:
        turn_smoothing = f"differs: xyxy {_xyxy(turned)}"
    return {
        "smoothing": UPRIGHT_BOUNDS if _xyxy(oriented) == _xyxy(upright) else "differs",
        # Against the input as the block got it, with its tracker id: the
        # serialized output holds `tracker_id` since it is written to JSON.
        "output": _classify(oriented, _with_tracker_ids(last, [7])),
        "smoothing of a turn in place": turn_smoothing,
        "stored corners after a turn in place": (
            "those of the last input frame"
            if np.allclose(native_corners(turned), after, atol=1e-6)
            else "not those of the last input frame"
        ),
    }


def _track_class_lock() -> dict:
    module = _module("transformations.track_class_lock.v1")
    relabelled = (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, 1, False, "p-9", "pallet")
    block, result = _block(module), None
    # The track locks on "forklift" (has a front), then the detector says
    # "pallet" (no front) once. The block writes the locked class back.
    for frame, row in enumerate((TILTED, TILTED, relabelled)):
        result = _run(
            block,
            image=_image(frame),
            detections=_with_tracker_ids(_obb(row, frame=frame), [7]),
            min_votes=1,
            lead_margin=1,
        )["tracked_detections"]
    observed = {
        "output": _raises(lambda: serialise_native_obb(result)),
        # What the block stored, whatever the serializer reads.
        "stored class_name": _stored(result, "class_name"),
        "stored class id": _numbers(result.class_id),
    }
    if TENSOR:
        observed["stored per-row class override"] = _stored(result, CLASS_NAME_KEY)
    if observed["output"] == "does not raise":
        row = serialise_native_obb(result)["predictions"][0]
        observed["serialized row"] = (row["class"], row["class_id"], row["heading"])
    return observed


# --------------------------------------------------------------------------
# PR F: measurement
# --------------------------------------------------------------------------


def _size_measurement() -> dict:
    module = _module("classical_cv.size_measurement.v1")
    reference = (90.0, 60.0, 60.0, 30.0, 0.0, 0.8, 1, False, "pallet-1", "pallet")

    def run(prepare: Callable[..., Union[sv.Detections, Detections]]) -> list:
        return _run(
            _block(module),
            reference_predictions=prepare(_obb(reference)),
            object_predictions=prepare(_obb()),
            reference_dimensions=[60.0, 30.0],
        )["dimensions"]

    oriented, upright = run(lambda value: value), run(_upright_twin)
    assert oriented[0]["width"] == pytest.approx(123.923, abs=1e-3)
    assert oriented[0]["height"] == pytest.approx(94.641, abs=1e-3)
    return {"dimensions": UPRIGHT_BOUNDS if oriented == upright else "differs"}


def _mask_area_measurement() -> dict:
    module = _module("classical_cv.mask_area_measurement.v1")
    result = _run(_block(module), predictions=_obb())
    output = result["predictions"]
    if isinstance(output, sv.Detections):
        area = float(output.data["area_px"][0])
    else:
        area = float(output.bboxes_metadata[0]["area_px"])
    return {
        "area": (
            UPRIGHT_BOUNDS
            if area == pytest.approx(BOUNDS_AREA, abs=1e-2)
            else f"area is {area}"
        ),
        "output": _classify(output, _obb()),
    }


def _distance_measurement() -> dict:
    module = _module("classical_cv.distance_measurement.v1")

    def run(prepare: Callable[..., Union[sv.Detections, Detections]]) -> dict:
        result = _run(
            _block(module),
            predictions=prepare(_obb(TILTED, SECOND)),
            object_1_class_name="forklift",
            object_2_class_name="pallet",
            reference_axis="horizontal",
            calibration_method="reference object",
            reference_object_class_name="pallet",
            reference_width=6.0,
            reference_height=3.0,
            pixel_ratio=10.0,
        )
        return {key: float(value) for key, value in result.items()}

    oriented, upright = run(lambda value: value), run(_upright_twin)
    assert oriented["distance_pixel"] == 15
    return {"distance": UPRIGHT_BOUNDS if oriented == upright else "differs"}


def _overlap_analysis() -> dict:
    module = _module("fusion.overlap_analysis.v1")
    candidate = (240.0, 110.0, 30.0, 30.0, 0.0, 0.8, 1, False, "pallet-1", "pallet")

    def run(prepare: Callable[..., Union[sv.Detections, Detections]]) -> list:
        overlaps = _run(
            _block(module),
            reference_predictions=prepare(_obb()),
            candidate_predictions=prepare(_obb(candidate)),
            min_overlap=0.0,
        )["overlaps"]
        return [round(float(entry["overlap_ratio"]), 6) for entry in overlaps]

    oriented, upright = run(lambda value: value), run(_upright_twin)
    # The candidate lies inside the bounds but outside the tilted box itself.
    assert (
        oriented_iou(native_corners(_obb()), native_corners(_obb(candidate)))[0, 0] == 0
    )
    assert oriented and oriented[0] > 0
    return {"overlap": UPRIGHT_BOUNDS if oriented == upright else "differs"}


# --------------------------------------------------------------------------
# PR G: geometry writers
# --------------------------------------------------------------------------


def _detection_offset() -> dict:
    module = _module("transformations.detection_offset.v1")

    def run(
        predictions: Union[sv.Detections, Detections],
    ) -> Union[sv.Detections, Detections]:
        return _run(
            _block(module), predictions=[predictions], offset_width=20, offset_height=10
        )[0]["predictions"]

    oriented, upright = run(_obb()), run(_upright_twin(_obb()))
    assert _xyxy(oriented) != _xyxy(_obb()), "the block did not grow the box"
    return {
        "growth": UPRIGHT_BOUNDS if _xyxy(oriented) == _xyxy(upright) else "differs",
        "output": _classify(oriented, _obb()),
    }


def _detections_merge() -> dict:
    module = _module("transformations.detections_merge.v2")

    def run(
        predictions: Union[sv.Detections, Detections],
    ) -> Union[sv.Detections, Detections]:
        return _run(_block(module), predictions=predictions)["predictions"]

    oriented = run(_obb(TILTED, SECOND))
    upright = run(_upright_twin(_obb(TILTED, SECOND)))
    assert len(oriented) == 1
    return {
        "box": UPRIGHT_BOUNDS if _xyxy(oriented) == _xyxy(upright) else "differs",
        "output": _classify(oriented, _obb(TILTED, SECOND)),
    }


def _detections_list_rollup() -> dict:
    module = _module("fusion.detections_list_rollup.v1")
    parent = sv.Detections(
        xyxy=np.array([[100.0, 50.0, 300.0, 250.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0]),
    )
    parent.data["root_parent_dimensions"] = [(HEIGHT, WIDTH)]
    if TENSOR:
        parent = sv_detections_to_native(parent)
    # A box found in a 200x200 crop whose top-left corner is at (100, 50).
    child = _obb((100.0, 100.0, 120.0, 40.0, 30.0, 0.9, 0, True, "f-0", "forklift"))
    output = _run(_block(module), parent_detection=parent, child_detections=[child])[
        "rolled_up_detections"
    ]
    moved = np.round(native_corners(output) - native_corners(child), 3)
    # Where blocks read the type: the row column in NumPy mode, the header in
    # tensor mode.
    stated = _stated_prediction_types(output)
    return {
        "xyxy": (
            "moved by the crop origin"
            if _xyxy(output) == [TILTED_BOUNDS]
            else f"xyxy is {_xyxy(output)}"
        ),
        "corners": (
            "not moved" if not moved.any() else f"moved by {moved[0, 0].tolist()}"
        ),
        "stated prediction type": stated["header"] if TENSOR else stated["rows"],
        "output": _classify(output, child),
    }


def _detections_classes_replacement() -> dict:
    module = _module("fusion.detections_classes_replacement.v1")

    def run(classification_predictions: list) -> Union[sv.Detections, Detections]:
        return _run(
            _block(module),
            object_detection_predictions=_obb(),
            classification_predictions=classification_predictions,
        )["predictions"]

    # "pallet" has no front; the replaced row keeps `heading` True.
    source = _obb()
    replaced, unmatched = run(["pallet"]), run([])
    assert len(replaced) == 1
    new_ids = _detection_ids(replaced)
    observed = {
        "class replaced": _raises(lambda: serialise_native_obb(replaced)),
        "no classification": (
            "keeps the OBB header" if is_native_obb(unmatched) else LOSES_HEADER
        ),
        "rows without classification": len(unmatched),
        # What the block stored in the replaced row, whatever the serializer
        # reads. A block that returned its input would show the input values:
        # the id "forklift-0", a confidence of 0.9, the class name "forklift".
        "detection id": (
            "a new one"
            if new_ids != _detection_ids(source) and all(new_ids)
            else f"kept: {new_ids}"
        ),
        "stored confidence": _numbers(replaced.confidence),
        "stored class id": _numbers(replaced.class_id),
        "stored class_name": _stored(replaced, "class_name"),
    }
    assert _numbers(source.confidence) == [0.9]
    if TENSOR:
        observed["stored per-row class override"] = _stored(replaced, CLASS_NAME_KEY)
        observed["header class_names"] = dict(replaced.image_metadata["class_names"])
        assert _stored(source, CLASS_NAME_KEY) is None
        assert source.image_metadata["class_names"] == {0: "forklift"}
    if observed["class replaced"] == "does not raise":
        row = serialise_native_obb(replaced)["predictions"][0]
        observed["serialized row"] = (row["class"], row["heading"])
    return observed


def _detections_stitch() -> dict:
    module = _module("fusion.detections_stitch.v1")
    reference = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
    )

    def crop_prediction(offset_x: int, row: tuple) -> Union[sv.Detections, Detections]:
        crop = WorkflowImageData.create_crop(
            origin_image_data=reference,
            crop_identifier=f"crop-{offset_x}",
            cropped_image=np.zeros((200, 200, 3), dtype=np.uint8),
            offset_x=offset_x,
            offset_y=50,
        )
        return _carrier(
            attach_parents_coordinates_to_sv_detections(
                native_obb_from_inference(_response([row], width=200, height=200)),
                crop,
            )
        )

    crossing = (50.0, 100.0, 120.0, 40.0, -30.0, 0.8, 0, True, "b", "forklift")
    shifted = (52.0, 100.0, 120.0, 40.0, 30.0, 0.8, 0, True, "b", "forklift")

    def run(strategy: str, second: tuple) -> Union[sv.Detections, Detections]:
        predictions = [
            crop_prediction(
                100, (100.0, 100.0, 120.0, 40.0, 30.0, 0.9, 0, True, "a", "forklift")
            ),
            crop_prediction(150, second),
        ]
        return _run(
            _block(module),
            reference_image=reference,
            predictions=predictions,
            overlap_filtering_strategy=strategy,
            iou_threshold=0.5,
        )["predictions"]

    # Two thin boxes crossing at (200, 150) of the reference image: equal
    # upright bounds (IoU 1.0), oriented IoU about 0.24. The threshold of 0.5
    # lies between the two, so the two overlap rules give different results.
    plain, suppressed = run("none", crossing), run("nms", crossing)
    expected = native_corners(
        _obb(TILTED, (200.0, 150.0, 120.0, 40.0, -30.0, 0.8, 0, True, "b", "forklift"))
    )
    assert oriented_iou(expected[:1], expected[1:])[0, 0] < 0.3
    bounds = corners_to_xyxy(expected)
    assert sv.box_iou_batch(bounds[:1], bounds[1:])[0, 0] > 0.99
    # The same box found twice, 2 px apart: both overlap rules exceed the
    # threshold, so NMS must remove one row whichever rule it uses. This shows
    # that NMS runs at all; "both kept" above is then a statement about the
    # overlap rule and not about a switched-off filter.
    twice = run("none", shifted)
    assert len(twice) == 2
    found_twice = native_corners(twice)
    assert oriented_iou(found_twice[:1], found_twice[1:])[0, 0] > 0.9
    twice_bounds = corners_to_xyxy(found_twice)
    assert sv.box_iou_batch(twice_bounds[:1], twice_bounds[1:])[0, 0] > 0.9
    deduplicated = run("nms", shifted)
    merged = run("nmm", shifted)
    serialized = serialise_native_obb(plain)
    return {
        "corners": (
            "moved into the reference image"
            if np.allclose(native_corners(plain), expected, atol=1e-6)
            else "differs"
        ),
        "serialized image size": (
            serialized["image"]["width"],
            serialized["image"]["height"],
        ),
        "nms of two crossing boxes": {
            1: f"one kept: {UPRIGHT_BOUNDS}",
            # Only a filter that removes the box found twice says anything
            # about the overlap rule.
            2: (
                "both kept: uses oriented overlap"
                if len(deduplicated) == 1
                else "both kept: NMS removes nothing"
            ),
        }[len(suppressed)],
        "nms of one box found twice": (
            f"{len(deduplicated)} kept: {', '.join(_detection_ids(deduplicated))}"
        ),
        "nmm of one box found twice": (
            f"{len(merged)} box, " + _raises(lambda: serialise_native_obb(merged))
        ),
    }


# --------------------------------------------------------------------------
# PR H: sinks
# --------------------------------------------------------------------------


def _dataset_upload(version: str) -> Callable[[], dict]:
    def case() -> dict:
        module = _module(f"sinks.roboflow.dataset_upload.{version}")
        implementation = _module("sinks.roboflow.dataset_upload.v1")
        client_calls = []

        def register(
            predictions: Union[sv.Detections, Detections],
            max_image_size: Tuple[int, int] = (1920, 1080),
        ) -> mock.MagicMock:
            client = mock.MagicMock()
            client.get_roboflow_workspace.return_value = "workspace"
            client.register_image_at_roboflow.return_value = {"id": "image-1"}
            client.register_image_at_roboflow.side_effect = (
                lambda **_: client_calls.append("image") or {"id": "image-1"}
            )
            block = _block(
                module,
                cache=mock.MagicMock(**{"get.return_value": None}),
                api_key="key",
                background_tasks=None,
                thread_pool_executor=None,
                disable_sinks=False,
                platform_client=client,
            )
            with mock.patch.object(
                implementation, "use_credit_of_matching_strategy", return_value="quota"
            ), mock.patch.object(implementation, "return_strategy_credit"):
                result = _run(
                    block,
                    images=[_image()],
                    predictions=[predictions],
                    target_project="project",
                    usage_quota_name="quota",
                    fire_and_forget=False,
                    image_name=None,
                    max_image_size=max_image_size,
                )
            assert result == [
                {
                    "error_status": False,
                    "message": "Successfully registered image and annotation",
                }
            ]
            return client

        def registered_inference_id(client: mock.MagicMock) -> str:
            # The platform client puts this value in the URL parameter
            # `inference_id` of the image registration, unless it is None.
            value = client.register_image_at_roboflow.call_args.kwargs["inference_id"]
            if value == "inference-1":
                return "the id of the response"
            try:
                is_uuid4 = UUID(value).version == 4 and str(UUID(value)) == value
            except (AttributeError, TypeError, ValueError):
                is_uuid4 = False
            return "a new uuid4" if is_uuid4 else f"other: {value!r}"

        def downscaled() -> str:
            # The 400x300 px image is stored as 200x150 px.
            uploads_before = len(client_calls)
            try:
                client = register(_obb(), max_image_size=(WIDTH // 2, HEIGHT // 2))
            except RuntimeInputError as error:
                assert "oriented detections" in str(error)
                assert len(client_calls) == uploads_before
                return "raises RuntimeInputError before any upload"
            upload = client.annotate_image_at_roboflow.call_args.kwargs
            annotation = json.loads(upload["annotation_content"])
            [row] = annotation["predictions"]
            scaled = (
                annotation["image"] == {"width": WIDTH // 2, "height": HEIGHT // 2}
                and np.allclose(row["obb"], [100.0, 75.0, 60.0, 20.0, math.radians(30)])
                and row["heading"] is True
            )
            return (
                "oriented JSON with the box scaled with the image"
                if scaled
                else f"other: {json.dumps(annotation, sort_keys=True)}"
            )

        client = register(_obb())
        generated = registered_inference_id(client)
        stated = registered_inference_id(register(_obb(inference_id="inference-1")))
        upload = client.annotate_image_at_roboflow.call_args.kwargs
        annotation = json.loads(upload["annotation_content"])
        source = _response([TILTED])
        expected, uploaded = source["predictions"][0], annotation["predictions"]
        # All five numbers of the box (the angle included), the front flag, the
        # class and the identity must be those of the source fixture.
        true_box = (
            annotation.get("task_type") == "oriented-object-detection"
            and len(uploaded) == 1
            and len(uploaded[0].get("obb", ())) == 5
            and np.allclose(
                uploaded[0]["obb"], [200.0, 150.0, 120.0, 40.0, math.radians(30)]
            )
            and np.allclose(uploaded[0]["obb"], expected["obb"])
            and all(
                uploaded[0].get(key) == expected[key]
                and type(uploaded[0].get(key)) is type(expected[key])
                for key in ("heading", "class", "class_id", "detection_id")
            )
            and annotation.get("class_heading") == source["class_heading"]
        )
        return {
            "annotation": (
                "oriented JSON with the true box"
                if true_box
                else f"other: {json.dumps(annotation, sort_keys=True)}"
            ),
            "annotation file type": upload["annotation_file_type"],
            # Maintainer decision D3b gave oriented detections an inference id.
            # On main these blocks registered the image without one.
            "registered inference id, response with an id": stated,
            "registered inference id, response without an id": generated,
            "image larger than max_image_size": downscaled(),
        }

    return case


_SINK_REJECTS = "raises RuntimeInputError naming oriented detections"


def _rejected(function: Callable[[], Any]) -> str:
    try:
        function()
    except RuntimeInputError as error:
        assert "does not support oriented detections" in str(error)
        return _SINK_REJECTS
    return "does not raise"


def _vision_events() -> dict:
    module = _module("sinks.roboflow.vision_events.v1")

    def run(disable_sink: bool) -> BlockResult:
        block = _block(
            module,
            api_key="key",
            background_tasks=None,
            thread_pool_executor=None,
            disable_sinks=False,
        )
        return block.run(
            input_image=_image(),
            output_image=None,
            predictions=_obb(),
            event_type="quality_check",
            solution="solution",
            custom_metadata={},
            fire_and_forget=False,
            disable_sink=disable_sink,
            cooldown_seconds=0,
            qc_result="pass",
        )

    with mock.patch.object(module.requests, "post") as post:
        observed = {
            "event": _rejected(lambda: run(disable_sink=False)),
            "disabled sink": _rejected(lambda: run(disable_sink=True)),
        }
    assert post.call_count == 0
    return observed


def _vision_events_bundle(tmp_path: Path) -> dict:
    module = _module("sinks.roboflow.vision_events_bundle.v1")

    def run(predictions: Union[sv.Detections, Detections], directory: Path) -> list:
        directory.mkdir()
        block = _block(
            module,
            background_tasks=None,
            thread_pool_executor=None,
            allow_access_to_file_system=True,
            allowed_write_directory=None,
            disable_sinks=False,
        )
        result = block.run(
            target_directory=str(directory),
            input_image=_image(),
            output_image=None,
            predictions=predictions,
            event_type="quality_check",
            custom_metadata={},
            fire_and_forget=False,
            disable_sink=False,
            solution=None,
            cooldown_seconds=0,
            qc_result="pass",
        )
        assert result["error_status"] is False, result
        with tarfile.open(result["bundle_path"], mode="r:gz") as bundle:
            payload = json.loads(bundle.extractfile("payload.json").read())
        return payload["images"][0]["objectDetections"]

    observed = _rejected(lambda: run(_obb(), tmp_path / "oriented"))
    assert list((tmp_path / "oriented").iterdir()) == []
    upright = run(_upright_twin(_obb()), tmp_path / "upright")
    assert upright[0]["width"] == pytest.approx(123.923, abs=1e-3)
    return {"bundle": observed}


_HEADING_CONFLICT = "raises ValueError: Conflicting native class heading semantics"
_VISUALIZATION = {"image": UPRIGHT_BOUNDS}
_LABEL = {
    "label at CENTER": UPRIGHT_BOUNDS,
    "label at TOP_LEFT": "differs",
    "Dimensions text": "200, 150 123x94",
    "Area text": "true area of the oriented box",
}
_TRACKER = {
    "numpy": {
        "association": UPRIGHT_BOUNDS,
        "id after a 90 degree turn in place": f"kept: {UPRIGHT_BOUNDS}",
        "tracked frame": KEEPS_OBB,
        "empty frame": LOSES_HEADER,
    },
    "tensor": {
        "association": UPRIGHT_BOUNDS,
        "id after a 90 degree turn in place": f"kept: {UPRIGHT_BOUNDS}",
        "tracked frame": KEEPS_OBB,
        "empty frame": "keeps the OBB header",
    },
}
_UPLOAD_KEPT = {
    "annotation": "oriented JSON with the true box",
    "annotation file type": "json",
    "registered inference id, response with an id": "the id of the response",
    "registered inference id, response without an id": "a new uuid4",
}
# The tensor block downscales the image and not the oriented boxes, so it
# rejects that one case instead of uploading a misplaced annotation.
_UPLOAD = {
    "numpy": {
        **_UPLOAD_KEPT,
        "image larger than max_image_size": (
            "oriented JSON with the box scaled with the image"
        ),
    },
    "tensor": {
        **_UPLOAD_KEPT,
        "image larger than max_image_size": (
            "raises RuntimeInputError before any upload"
        ),
    },
}

# name -> (case, expectation). An expectation is one dict for both
# representations, or {"numpy": ..., "tensor": ...} where they differ.
CASES = {
    # PR B
    "detections_consensus@v1": (
        _detections_consensus,
        {
            "output": LOSES_HEADER,
            "box": UPRIGHT_BOUNDS,
            "two crossing boxes": f"matched: {UPRIGHT_BOUNDS}",
        },
    ),
    # PR D
    "bounding_box_visualization@v1": (
        _visualization("visualizations.bounding_box.v1"),
        _VISUALIZATION,
    ),
    "color_visualization@v1": (
        _visualization("visualizations.color.v1"),
        _VISUALIZATION,
    ),
    "corner_visualization@v1": (
        _visualization("visualizations.corner.v1"),
        _VISUALIZATION,
    ),
    "blur_visualization@v1": (
        _visualization("visualizations.blur.v1"),
        _VISUALIZATION,
    ),
    "pixelate_visualization@v1": (
        _visualization("visualizations.pixelate.v1"),
        _VISUALIZATION,
    ),
    "background_color_visualization@v1": (
        _visualization("visualizations.background_color.v1"),
        _VISUALIZATION,
    ),
    "model_comparison_visualization@v1": (_model_comparison, _VISUALIZATION),
    "label_visualization@v2": (_label("visualizations.label.v2"), _LABEL),
    "rich_label_visualization@v1": (_label("visualizations.rich_label.v1"), _LABEL),
    "stability_ai_inpainting@v1": (
        _stability_ai_inpainting,
        {"mask sent to the API": "empty: nothing is inpainted"},
    ),
    # PR E
    "trackers_bytetrack@v1": (_tracker("trackers.bytetrack.v1"), _TRACKER),
    "trackers_sort@v1": (_tracker("trackers.sort.v1"), _TRACKER),
    "trackers_ocsort@v1": (_tracker("trackers.ocsort.v1"), _TRACKER),
    "trackers_botsort@v1": (_tracker("trackers.botsort.v1"), _TRACKER),
    "stabilize_detections@v2": (
        _stabilize_detections,
        {
            "smoothing": UPRIGHT_BOUNDS,
            "output": NO_EFFECT,
            # Bounds that never change come out unchanged, in both modes: the
            # block smooths `xyxy` and never reads the corners.
            "smoothing of a turn in place": UPRIGHT_BOUNDS,
            "stored corners after a turn in place": "those of the last input frame",
        },
    ),
    "track_class_lock@v1": (
        _track_class_lock,
        {
            # The detector said "pallet" with class id 1; the block wrote the
            # locked class "forklift" with class id 0.
            "numpy": {
                "output": _HEADING_CONFLICT,
                "stored class_name": ["forklift"],
                "stored class id": [0],
            },
            "tensor": {
                "output": "does not raise",
                # The locked class goes into the per-row `class` override; the
                # per-row `class_name`, which the serializer reads, stays.
                "stored class_name": ["pallet"],
                "stored class id": [0],
                "stored per-row class override": ["forklift"],
                # The class id of "forklift" with the name and flag of "pallet".
                "serialized row": ("pallet", 0, False),
            },
        },
    ),
    # PR F
    "size_measurement@v1": (_size_measurement, {"dimensions": UPRIGHT_BOUNDS}),
    "mask_area_measurement@v1": (
        _mask_area_measurement,
        {"area": UPRIGHT_BOUNDS, "output": KEEPS_OBB},
    ),
    "distance_measurement@v1": (_distance_measurement, {"distance": UPRIGHT_BOUNDS}),
    "overlap_analysis@v1": (_overlap_analysis, {"overlap": UPRIGHT_BOUNDS}),
    # PR G
    "detection_offset@v1": (
        _detection_offset,
        {
            "growth": UPRIGHT_BOUNDS,
            # The block gives every row a new `detection_id`; the oriented box,
            # the class and the confidence serialize as they came in.
            "output": f"{FIELDS_CHANGED}: predictions[].detection_id",
        },
    ),
    "detections_merge@v2": (
        _detections_merge,
        {"box": UPRIGHT_BOUNDS, "output": LOSES_HEADER},
    ),
    "detections_list_rollup@v1": (
        _detections_list_rollup,
        {
            "xyxy": "moved by the crop origin",
            "corners": "not moved",
            # A known effect of decision D3b (2026-12-30), named in the
            # CHANGELOG. The oriented child now states a prediction type, and
            # Roll-Up v1 writes `instance-segmentation` for every child that
            # states one (an `object-detection` child as well). Before, the
            # output stated no type. Its one row, or its header in tensor mode:
            "stated prediction type": (
                "instance-segmentation" if TENSOR else ["instance-segmentation"]
            ),
            "output": f"{NOT_SERIALIZABLE}: Native OBB frozen class_heading "
            "metadata is required",
        },
    ),
    "detections_classes_replacement@v1": (
        _detections_classes_replacement,
        {
            "numpy": {
                "class replaced": _HEADING_CONFLICT,
                "no classification": LOSES_HEADER,
                "rows without classification": 0,
                "detection id": "a new one",
                "stored confidence": [1.0],
                "stored class id": [0],
                "stored class_name": ["pallet"],
            },
            "tensor": {
                "class replaced": "does not raise",
                "no classification": "keeps the OBB header",
                "rows without classification": 0,
                "detection id": "a new one",
                "stored confidence": [1.0],
                "stored class id": [0],
                # The new class goes into the per-row `class` override and into
                # the header map; the per-row `class_name`, which the
                # serializer reads, stays.
                "stored class_name": ["forklift"],
                "stored per-row class override": ["pallet"],
                "header class_names": {0: "pallet"},
                "serialized row": ("forklift", True),
            },
        },
    ),
    "detections_stitch@v1": (
        _detections_stitch,
        {
            "numpy": {
                "corners": "moved into the reference image",
                "serialized image size": (200, 200),
                "nms of two crossing boxes": "both kept: uses oriented overlap",
                "nms of one box found twice": "1 kept: a",
                "nmm of one box found twice": "1 box, does not raise",
            },
            "tensor": {
                "corners": "moved into the reference image",
                "serialized image size": (WIDTH, HEIGHT),
                "nms of two crossing boxes": f"one kept: {UPRIGHT_BOUNDS}",
                "nms of one box found twice": "1 kept: a",
                "nmm of one box found twice": "1 box, raises ValueError: Native "
                "OBB corners and heading are required",
            },
        },
    ),
    # PR H
    "roboflow_dataset_upload@v1": (_dataset_upload("v1"), _UPLOAD),
    "roboflow_dataset_upload@v2": (_dataset_upload("v2"), _UPLOAD),
    "roboflow_vision_events@v1": (
        _vision_events,
        {"event": _SINK_REJECTS, "disabled sink": _SINK_REJECTS},
    ),
    "vision_event_bundle_sink@v1": (
        _vision_events_bundle,
        {"bundle": _SINK_REJECTS},
    ),
}


def _stated_prediction_types(detections: Union[sv.Detections, Detections]) -> dict:
    """Read every place where a carrier states its prediction type."""
    if isinstance(detections, sv.Detections):
        rows = detections.data.get(PREDICTION_TYPE_KEY)
        return {
            "header": detections.metadata.get(PREDICTION_TYPE_KEY),
            "rows": None if rows is None else [str(value) for value in rows],
        }
    rows = [
        str(entry[PREDICTION_TYPE_KEY])
        for entry in detections.bboxes_metadata or []
        if PREDICTION_TYPE_KEY in entry
    ]
    return {
        "header": (detections.image_metadata or {}).get(PREDICTION_TYPE_KEY),
        "rows": rows or None,
    }


def _field_names(detections: Union[sv.Detections, Detections]) -> set:
    """Read every header key and every per-row key of a carrier."""
    if isinstance(detections, sv.Detections):
        return set(detections.metadata) | set(detections.data)
    names = set(detections.image_metadata or {})
    for entry in detections.bboxes_metadata or []:
        names |= set(entry)
    return names


@pytest.mark.parametrize("rows", [(TILTED,), (TILTED, SECOND)])
def test_the_tilted_box_fixture(rows: tuple) -> None:
    oriented = _obb(*rows)
    twin = _upright_twin(oriented)

    assert is_native_obb(oriented)
    assert _xyxy(oriented)[0] == TILTED_BOUNDS
    assert _xyxy(twin) == _xyxy(oriented)
    assert not is_native_obb(twin)
    assert not is_native_obb(twin, include_wire_format=True)
    # The control is an ordinary detection in every field: it states
    # `object-detection` where an Object Detection Model block states it, and
    # nothing in its rows or its header says "oriented".
    assert _stated_prediction_types(twin) == (
        {"header": UPRIGHT_PREDICTION_TYPE, "rows": None}
        if TENSOR
        else {"header": None, "rows": [UPRIGHT_PREDICTION_TYPE] * len(rows)}
    )
    assert not {CORNERS, "heading", NATIVE_OBB, "class_heading"} & _field_names(twin)
    assert ORIENTED_PREDICTION_TYPE not in json.dumps(
        [_stated_prediction_types(twin), sorted(_field_names(twin))]
    )
    # The oriented input states its own type: per row, and in tensor mode also
    # in the header (decision D3b).
    assert _stated_prediction_types(oriented) == {
        "header": ORIENTED_PREDICTION_TYPE if TENSOR else None,
        "rows": [ORIENTED_PREDICTION_TYPE] * len(rows),
    }


def _with_rewritten_bounds(
    source: Union[sv.Detections, Detections], **changes: Any
) -> Union[sv.Detections, Detections]:
    """Copy a carrier, grow its ``xyxy`` and replace the named fields."""
    if isinstance(source, sv.Detections):
        output = native_obb_to_sv(source)
        output.xyxy = output.xyxy + np.array([-10, -5, 10, 5], dtype=output.xyxy.dtype)
        for name, value in changes.items():
            if name in ("confidence", "class_id"):
                setattr(output, name, np.asarray(value))
            elif name == "image_dimensions":
                output.metadata[name] = value
            else:
                output.data[name] = np.asarray(value)
        return output

    grown = source.xyxy + torch.tensor([-10, -5, 10, 5], dtype=source.xyxy.dtype)
    fields = {"xyxy": grown}
    rows = [dict(entry) for entry in source.bboxes_metadata]
    header = dict(source.image_metadata)
    for name, value in changes.items():
        if name == "confidence":
            fields[name] = torch.as_tensor(value, dtype=source.confidence.dtype)
        elif name == "image_dimensions":
            header[name] = value
        else:
            for row, row_value in zip(rows, value):
                row[name] = row_value
    return replace(source, bboxes_metadata=rows, image_metadata=header, **fields)


def test_classify_reports_no_effect_only_for_an_equal_serialized_payload() -> None:
    source = _obb()

    assert _classify(_with_rewritten_bounds(source), source) == NO_EFFECT
    assert _classify(source, source) == KEEPS_OBB


@pytest.mark.parametrize(
    "changes, fields",
    [
        ({"confidence": [0.1]}, "predictions[].confidence"),
        ({"detection_id": ["another"]}, "predictions[].detection_id"),
        # A frame of another size than its source: the serializer then also
        # states the source image and the mapping to it.
        (
            {"image_dimensions": [HEIGHT, WIDTH + 1]},
            "image.width, original_image, perspective_transform",
        ),
        (
            {"detection_id": ["another"], "confidence": [0.1]},
            "predictions[].confidence, predictions[].detection_id",
        ),
    ],
)
def test_classify_names_the_serialized_fields_a_block_changed(
    changes: dict, fields: str
) -> None:
    source = _obb()

    outcome = _classify(_with_rewritten_bounds(source, **changes), source)

    assert outcome == f"{FIELDS_CHANGED}: {fields}"


def test_changed_fields_compares_floats_with_a_tolerance_and_the_rest_exactly() -> None:
    payload = {
        "predictions": [{"obb": [1.0, 2.0], "class_id": 0, "heading": True}],
        "image": {"height": 300, "width": 400},
    }
    close = {
        "predictions": [{"obb": [1.0 + 1e-9, 2.0], "class_id": 0, "heading": True}],
        "image": {"height": 300, "width": 400},
    }
    other = {
        "predictions": [{"obb": [1.001, 2.0], "class_id": 0.0, "heading": 1}],
        "image": {"height": 300},
        "original_image": {"height": 300, "width": 400},
    }

    assert _changed_fields(payload, payload) == set()
    assert _changed_fields(payload, close) == set()
    assert _changed_fields(payload, other) == {
        "predictions[].obb",
        "predictions[].class_id",
        "predictions[].heading",
        "image.width",
        "original_image",
    }
    assert _changed_fields(payload, dict(payload, predictions=[])) == {"predictions"}


@pytest.mark.parametrize("block", sorted(CASES))
def test_current_version_with_tilted_obb(block: str, tmp_path: Path) -> None:
    case, expected = CASES[block]
    if set(expected) == {"numpy", "tensor"}:
        expected = expected["tensor" if TENSOR else "numpy"]

    if "tmp_path" in inspect.signature(case).parameters:
        observed = case(tmp_path)
    else:
        observed = case()

    assert observed == expected
