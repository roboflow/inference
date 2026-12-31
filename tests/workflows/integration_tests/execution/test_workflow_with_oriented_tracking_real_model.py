"""The real oriented model through the tracking blocks that accept oriented detections.

The image is still: the same picture is fed as consecutive frames, as the
Execution Engine tests of these blocks feed their frames (a plain image per
run, so every frame has the same video identifier). This checks tracker id
assignment and pass-through, not motion.

Part 1: the model -> each tracker v2 (ByteTrack, SORT, OC-SORT, BoT-SORT), and
ByteTrack v2 -> Stabilize Detections v3 -> Track Class Lock v2.
Part 2: the model's own Workflow JSON as a Workflow input -> ByteTrack v2 ->
Track Class Lock v2, with one frame on which the forklift is reported as a
scissor lift (a class without a front).
"""

import math
import os
from copy import deepcopy
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
import requests
import supervision as sv
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference.core.env import USE_INFERENCE_MODELS, WORKFLOWS_MAX_CONCURRENT_STEPS
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from tests.workflows.integration_tests.execution._oriented_invariants import (
    assert_native_invariants,
)

# Copied from test_workflow_with_oriented_object_detection.py.
# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts; letterbox 1024). Forklifts have a front,
# scissor lifts do not; the project's empty "obb-v1" class is part of its frozen class heading policy.
MODEL_ID = "paul-guerrie-tang1/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1"
IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]
# The model's workspace has its own key (CI: LOAD_TEST_PRODUCTION_API_KEY, the hosted platform tests' one).
OBB_API_KEY = os.environ.get("OBB_API_KEY")

# Tolerances of the reference test for one model answer.
BOX_TOLERANCE_PX = 2.0
CONFIDENCE_TOLERANCE = 0.01
ANGLE_TOLERANCE_RAD = 0.01
# A block that passes a box through may round it to float32 (tensor mode):
# 1920 px * 2**-24 = 1.1e-4 px, far below these bounds. The angle comes from
# the corners: 1.1e-4 px over the shortest side (192.93 - 2 px) is 6e-7 rad.
PASS_THROUGH_PX = 0.01
PASS_THROUGH_RAD = 0.001
# float32 holds a confidence in [0, 1] to 2**-24 = 6e-8.
PASS_THROUGH_CONFIDENCE = 1e-6

TRACKERS = ["bytetrack", "sort", "ocsort", "botsort"]
# Set on every tracker step. The manifests describe it as the number of
# consecutive frames before a track is emitted as confirmed. A track seen on
# every frame is therefore reported from frame 2 on at the latest.
MINIMUM_CONSECUTIVE_FRAMES = 2
CONFIRMED_FROM = MINIMUM_CONSECUTIVE_FRAMES
# Track Class Lock v2 locks a class with `min_votes` votes and a lead of
# `lead_margin` votes over the runner-up. Every confirmed frame votes for the
# detected class: the lowest confidence, 0.9845 - 0.01 = 0.9745, is above the
# default `vote_confidence` 0.8, and a track has a single class, so the
# runner-up has 0 votes. With votes on frames 2 and 3 at the latest, the lock
# holds from frame CONFIRMED_FROM + MIN_VOTES - 1 = 3 on. `switch_after` keeps
# its default 15: one contrary frame cannot move the lock.
MIN_VOTES = 2
LEAD_MARGIN = 1
LOCKED_FROM = CONFIRMED_FROM + MIN_VOTES - 1
# Five frames: frames 2 to 5 (at least four) have both tracks confirmed.
FRAMES = 5
# Part 2: frames 1-4 as the model answered, frame 5 with the forklift row
# relabelled, frame 6 as the model answered.
RELABELLED_FRAME = 5
assert LOCKED_FROM <= 4 < RELABELLED_FRAME

LOCK_PARAMETERS = {"min_votes": MIN_VOTES, "lead_margin": LEAD_MARGIN}

TRACKING_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "model_id", "default_value": MODEL_ID},
        {"type": "WorkflowParameter", "name": "confidence", "default_value": 0.5},
    ],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$inputs.image",
            "model_id": "$inputs.model_id",
            "confidence": "$inputs.confidence",
        },
    ]
    + [
        {
            "type": f"roboflow_core/trackers_{tracker}@v2",
            "name": tracker,
            "image": "$inputs.image",
            "detections": "$steps.model.predictions",
            "minimum_consecutive_frames": MINIMUM_CONSECUTIVE_FRAMES,
        }
        for tracker in TRACKERS
    ]
    + [
        {
            "type": "roboflow_core/stabilize_detections@v3",
            "name": "stabilizer",
            "image": "$inputs.image",
            "detections": "$steps.bytetrack.tracked_detections",
        },
        {
            "type": "roboflow_core/track_class_lock@v2",
            "name": "lock",
            "image": "$inputs.image",
            "detections": "$steps.stabilizer.tracked_detections",
            **LOCK_PARAMETERS,
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "model", "selector": "$steps.model.predictions"}
    ]
    + [
        {
            "type": "JsonField",
            "name": tracker,
            "selector": f"$steps.{tracker}.tracked_detections",
        }
        for tracker in TRACKERS
    ]
    + [
        {
            "type": "JsonField",
            "name": "stabilizer",
            "selector": "$steps.stabilizer.tracked_detections",
        },
        {
            "type": "JsonField",
            "name": "lock",
            "selector": "$steps.lock.tracked_detections",
        },
    ],
}

MODEL_WORKFLOW = {
    "version": "1.0",
    "inputs": TRACKING_WORKFLOW["inputs"],
    "steps": TRACKING_WORKFLOW["steps"][:1],
    "outputs": TRACKING_WORKFLOW["outputs"][:1],
}

CLASS_FLICKER_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {
            "type": "WorkflowBatchInput",
            "name": "predictions",
            "kind": ["oriented_object_detection_prediction"],
        },
    ],
    "steps": [
        {
            "type": "roboflow_core/trackers_bytetrack@v2",
            "name": "tracker",
            "image": "$inputs.image",
            "detections": "$inputs.predictions",
            "minimum_consecutive_frames": MINIMUM_CONSECUTIVE_FRAMES,
        },
        {
            "type": "roboflow_core/track_class_lock@v2",
            "name": "lock",
            "image": "$inputs.image",
            "detections": "$steps.tracker.tracked_detections",
            **LOCK_PARAMETERS,
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "tracker",
            "selector": "$steps.tracker.tracked_detections",
        },
        {
            "type": "JsonField",
            "name": "lock",
            "selector": "$steps.lock.tracked_detections",
        },
    ],
}


@pytest.fixture(scope="module")
def forklift_and_scissor_lift_image() -> np.ndarray:
    response = requests.get(IMAGE_URL, timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode test image"
    return image


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _model_engine(
    workflow: dict, model_manager: ModelManagerModelsProvider
) -> ExecutionEngine:
    return ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": OBB_API_KEY,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )


def _class_locked(carrier: Any) -> List[bool]:
    """Read `class_locked` per row; the Workflow JSON of oriented rows omits it."""
    if isinstance(carrier, sv.Detections):
        return [bool(value) for value in carrier.data["class_locked"]]
    return [bool(entry["class_locked"]) for entry in carrier.bboxes_metadata or []]


def _serialised(carrier: Any, label: str) -> dict:
    """Check the carrier and return its Workflow JSON."""
    assert_native_invariants(carrier)
    result = serialise_native_obb(carrier)
    assert result["task_type"] == "oriented-object-detection", label
    assert result["image"] == {"width": 1920, "height": 1200}, label
    return result


def _assert_box(row: dict, obb: List[float], label: str) -> None:
    # A still image gives a rectangle on every frame. Stabilize Detections v3
    # reports a quadrilateral only when it blends boxes that differ in angle or
    # proportions, which a model answering the same image the same way does not
    # produce.
    assert "obb" in row, f"{label}: not a rectangle: {row}"
    assert row["obb"][:4] == pytest.approx(obb[:4], abs=BOX_TOLERANCE_PX), label
    assert abs(_wrapped(row["obb"][4] - obb[4])) < ANGLE_TOLERANCE_RAD, label


def _assert_same_box(row: dict, other: dict, label: str) -> None:
    assert row["obb"][:4] == pytest.approx(
        other["obb"][:4], abs=PASS_THROUGH_PX
    ), label
    assert abs(_wrapped(row["obb"][4] - other["obb"][4])) < PASS_THROUGH_RAD, label


def _assert_model_row(row: dict, label: str) -> None:
    """Check the row against EXPECTED, within the reference tolerances."""
    expected = {
        name: (heading, confidence, obb)
        for name, heading, confidence, obb in EXPECTED
    }
    assert row["class"] in expected, f"{label}: unexpected class {row['class']!r}"
    heading, confidence, obb = expected[row["class"]]
    assert row["heading"] is heading, label
    assert row["confidence"] == pytest.approx(
        confidence, abs=CONFIDENCE_TOLERANCE
    ), label
    _assert_box(row, obb, label)


def _by_class(result: dict, label: str) -> Dict[str, dict]:
    rows = {row["class"]: row for row in result["predictions"]}
    assert len(rows) == len(result["predictions"]), f"{label}: a class twice"
    return rows


def _tracker_id(row: dict, label: str) -> int:
    assert type(row.get("tracker_id")) is int, f"{label}: no int tracker_id: {row}"
    assert row["tracker_id"] >= 0, f"{label}: unassigned tracker_id: {row}"
    return row["tracker_id"]


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_oriented_tracking_blocks_on_a_still_image(
    model_manager: ModelManagerModelsProvider,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # given
    engine = _model_engine(TRACKING_WORKFLOW, model_manager)

    # when: one engine, one model call per frame
    frames = []
    try:
        for _ in range(FRAMES):
            result = engine.run(
                runtime_parameters={"image": forklift_and_scissor_lift_image}
            )
            assert len(result) == 1, "Single image provided - single output expected"
            frames.append(result[0])
    finally:
        engine.close()

    # then
    expected_classes = {name for name, _, _, _ in EXPECTED}
    track_ids: Dict[str, Dict[str, set]] = {
        name: {class_name: set() for class_name in expected_classes}
        for name in TRACKERS + ["stabilizer", "lock"]
    }
    centers: Dict[str, list] = {class_name: [] for class_name in expected_classes}
    for number, outputs in enumerate(frames, start=1):
        label = f"model, frame {number}"
        model = _by_class(_serialised(outputs["model"], label), label)
        assert set(model) == expected_classes, f"{label}: {sorted(model)}"
        for row in model.values():
            _assert_model_row(row, label)
        serialised = {}
        for name in TRACKERS + ["stabilizer", "lock"]:
            label = f"{name}, frame {number}"
            result = _serialised(outputs[name], label)
            assert result["class_heading"] == CLASS_HEADING, label
            rows = _by_class(result, label)
            serialised[name] = rows
            if number >= CONFIRMED_FROM:
                assert set(rows) == expected_classes, f"{label}: {sorted(rows)}"
            for class_name, row in rows.items():
                # The model's row goes through: box, class, heading, confidence
                # and detection id; the tracker adds an integer id.
                _assert_model_row(row, label)
                if name in TRACKERS:
                    _assert_same_box(row, model[class_name], label)
                    assert row["confidence"] == pytest.approx(
                        model[class_name]["confidence"], abs=PASS_THROUGH_CONFIDENCE
                    ), label
                assert row["class_id"] == model[class_name]["class_id"], label
                detection_id = model[class_name]["detection_id"]
                assert row["detection_id"] == detection_id, label
                track_ids[name][class_name].add(_tracker_id(row, label))
        # Stabilize Detections v3 keeps the rows and ids ByteTrack gave it. It
        # blends each corner with the previous frame's, so a box never leaves
        # the range of the boxes ByteTrack reported for its track so far: the
        # center stays within their centers. The model sees the same image on
        # every frame, so on a still image that range is the box itself; the
        # box (checked above against EXPECTED) and its center do not move.
        assert set(serialised["stabilizer"]) == set(serialised["bytetrack"])
        for class_name, row in serialised["stabilizer"].items():
            label = f"stabilizer, {class_name}, frame {number}"
            tracked = serialised["bytetrack"][class_name]
            assert row["tracker_id"] == tracked["tracker_id"], label
            assert row["detection_id"] == tracked["detection_id"], label
            centers[class_name].append(tracked["obb"][:2])
            seen = np.asarray(centers[class_name])
            low = seen.min(axis=0) - PASS_THROUGH_PX
            high = seen.max(axis=0) + PASS_THROUGH_PX
            center = np.asarray(row["obb"][:2])
            assert np.all((low <= center) & (center <= high)), (
                f"{label}: center {center} outside the tracked centers {seen}"
            )
        # Track Class Lock v2 keeps the stabilized rows and locks each track on
        # the class the model gives it on every frame.
        assert set(serialised["lock"]) == set(serialised["stabilizer"])
        # Rows keep their order in the JSON, and each class appears once.
        locked = dict(zip(serialised["lock"], _class_locked(outputs["lock"])))
        for class_name, row in serialised["lock"].items():
            label = f"lock, {class_name}, frame {number}"
            stabilized = serialised["stabilizer"][class_name]
            _assert_same_box(row, stabilized, label)
            assert row["tracker_id"] == stabilized["tracker_id"], label
            if number >= LOCKED_FROM:
                assert locked[class_name] is True, f"{label}: the track is not locked"
    for name, ids in track_ids.items():
        # Each object keeps one id on every frame; the two objects differ.
        assert all(len(values) == 1 for values in ids.values()), f"{name}: {ids}"
        assert ids["forklift"] != ids["scissor-lift"], f"{name}: {ids}"
    assert track_ids["stabilizer"] == track_ids["bytetrack"]
    assert track_ids["lock"] == track_ids["bytetrack"]


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_track_class_lock_keeps_a_relabelled_row_without_a_front(
    model_manager: ModelManagerModelsProvider,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # given: the model's own Workflow JSON (one model call)
    model_engine = _model_engine(MODEL_WORKFLOW, model_manager)
    try:
        result = model_engine.run(
            runtime_parameters={"image": forklift_and_scissor_lift_image}
        )
    finally:
        model_engine.close()
    answer = _serialised(result[0]["model"], "model")
    assert answer["class_heading"] == CLASS_HEADING
    model = _by_class(answer, "model")
    assert set(model) == {name for name, _, _, _ in EXPECTED}
    for row in model.values():
        _assert_model_row(row, "model")
    forklift_id = model["forklift"]["detection_id"]
    scissor_lift_id = model["scissor-lift"]["detection_id"]
    # The class flicker: the forklift row reported as a scissor lift, with the
    # class id and the front (none) that the class table gives scissor lifts.
    relabelled = deepcopy(answer)
    for row in relabelled["predictions"]:
        if row["detection_id"] == forklift_id:
            row["class"] = "scissor-lift"
            row["class_id"] = model["scissor-lift"]["class_id"]
            row["heading"] = CLASS_HEADING["scissor-lift"]
    payloads = [answer] * (RELABELLED_FRAME - 1) + [relabelled, answer]
    engine = ExecutionEngine.init(
        workflow_definition=CLASS_FLICKER_WORKFLOW,
        init_parameters={},
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    frames = []
    try:
        for payload in payloads:
            frames.append(
                engine.run(
                    runtime_parameters={
                        "image": forklift_and_scissor_lift_image,
                        "predictions": [deepcopy(payload)],
                    }
                )[0]
            )
    finally:
        engine.close()

    # then
    rows, locked = [], []
    for number, outputs in enumerate(frames, start=1):
        label = f"lock, frame {number}"
        result = _serialised(outputs["lock"], label)
        # No row was renamed, so no class left the class table.
        assert result["class_heading"] == CLASS_HEADING, label
        rows.append({row["detection_id"]: row for row in result["predictions"]})
        assert len(rows[-1]) == len(result["predictions"]), f"{label}: a row twice"
        locked.append(dict(zip(rows[-1], _class_locked(outputs["lock"]))))
        _serialised(outputs["tracker"], f"tracker, frame {number}")
    # Frames 1 to 4: both tracks are locked on the class the model gives them.
    for number in range(LOCKED_FROM, RELABELLED_FRAME):
        label = f"frame {number}"
        frame = rows[number - 1]
        assert set(frame) == {forklift_id, scissor_lift_id}, label
        assert frame[forklift_id]["class"] == "forklift", label
        assert frame[scissor_lift_id]["class"] == "scissor-lift", label
        assert locked[number - 1] == {forklift_id: True, scissor_lift_id: True}, label
    before = rows[RELABELLED_FRAME - 2]
    forklift_track = _tracker_id(before[forklift_id], "frame 4")
    scissor_lift_track = _tracker_id(before[scissor_lift_id], "frame 4")
    assert forklift_track != scissor_lift_track
    tracks = {forklift_id: forklift_track, scissor_lift_id: scissor_lift_track}
    for number, frame in enumerate(rows, start=1):
        for detection_id, row in frame.items():
            label = f"frame {number}, {row['class']}"
            assert _tracker_id(row, label) == tracks[detection_id], label
    # Frame 5: the workflow did not fail. The forklift track's row leaves with
    # its detected class and no front; it is not renamed to forklift.
    frame = rows[RELABELLED_FRAME - 1]
    assert set(frame) == {forklift_id, scissor_lift_id}
    row = frame[forklift_id]
    assert row["tracker_id"] == forklift_track
    assert (row["class"], row["class_id"], row["heading"]) == (
        "scissor-lift",
        model["scissor-lift"]["class_id"],
        False,
    )
    assert locked[RELABELLED_FRAME - 1][forklift_id] is False
    assert row["confidence"] == pytest.approx(
        model["forklift"]["confidence"], abs=PASS_THROUGH_CONFIDENCE
    )
    _assert_same_box(row, model["forklift"], "relabelled forklift row")
    _assert_box(row, EXPECTED[1][3], "relabelled forklift row")
    # The scissor lift row is untouched and stays locked on its class.
    row = frame[scissor_lift_id]
    assert row["tracker_id"] == scissor_lift_track
    assert (row["class"], row["class_id"], row["heading"]) == (
        "scissor-lift",
        model["scissor-lift"]["class_id"],
        False,
    )
    assert locked[RELABELLED_FRAME - 1][scissor_lift_id] is True
    assert row["confidence"] == pytest.approx(
        model["scissor-lift"]["confidence"], abs=PASS_THROUGH_CONFIDENCE
    )
    _assert_same_box(row, model["scissor-lift"], "scissor lift row")
    # Frame 6: the model reports forklift again; the track is still locked on it.
    frame = rows[RELABELLED_FRAME]
    row = frame[forklift_id]
    assert row["tracker_id"] == forklift_track
    assert (row["class"], row["class_id"], row["heading"]) == (
        "forklift",
        model["forklift"]["class_id"],
        True,
    )
    assert locked[RELABELLED_FRAME][forklift_id] is True
    assert frame[scissor_lift_id]["tracker_id"] == scissor_lift_track
    assert locked[RELABELLED_FRAME][scissor_lift_id] is True
