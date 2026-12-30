"""Track Class Lock v2: the locked class is written into oriented detections.

Every test runs in the representation of the test process: NumPy mode loads
``v2.py``, tensor mode loads ``v2_tensor.py``.
"""

import typing
from copy import deepcopy

import numpy as np
import pytest
from roboflow_workflows.core_steps import loader
from roboflow_workflows.core_steps.common.oriented import (
    assert_native_invariants,
    is_native_obb,
    native_corners,
    serialise_native_obb,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.unit_tests.core_steps._oriented_tracking_helpers import (
    CLASS_HEADING,
    ORIENTED_WORKFLOW_INPUTS,
    TILTED_BOUNDS,
    TILTED_CORNERS,
    block,
    boxes_part,
    differences,
    header_of,
    image,
    input_kind_names,
    kind_names,
    numbers_of,
    oriented,
    oriented_response,
    oriented_row,
    rows_of,
    run,
    run_workflow,
    serialized_tracker_ids,
    tracker_ids_of,
    tracker_ids_step,
    upright,
    xyxy_of,
)

PREVIOUS, CURRENT = (
    "transformations.track_class_lock.v1",
    "transformations.track_class_lock.v2",
)
OUTPUT = "tracked_detections"
QUICK_LOCK = {"min_votes": 2, "lead_margin": 1, "vote_confidence": 0.5}
TRUCK = dict(class_id=2, class_name="truck", detection_id="truck-0")
PALLET = dict(class_id=1, class_name="pallet", detection_id="pallet-0")


def _lock(path: str, frames: list, **parameters) -> list:
    instance = block(path)
    return [
        run(
            instance, image=image(frame), detections=deepcopy(detections), **parameters
        )[OUTPUT]
        for frame, detections in enumerate(frames)
    ]


def _names(output) -> list:
    """Read the class name of every row.

    An ordinary tensor prediction holds the locked name in the per-row ``class``
    value; every other carrier holds it in ``class_name``.
    """
    output = boxes_part(output)
    if hasattr(output, "image_metadata") and not is_native_obb(output):
        return [str(entry["class"]) for entry in output.bboxes_metadata or []]
    return [str(value) for value in rows_of(output, "class_name")]


def _locked(output) -> list:
    return [bool(value) for value in rows_of(output, "class_locked")]


def _upright_frames(kind: str) -> list:
    """Twelve frames with class flicker, a challenger streak and an id switch.

    Track 1 locks on "forklift", flickers to "pallet" once, and is then
    challenged by "pallet" for good. Track 2 comes late with weak votes. After
    frame 8 track 1 is gone and track 5 appears in its place.
    """
    first = ["forklift"] * 3 + ["pallet", "forklift"] + ["pallet"] * 4
    frames = []
    for frame in range(12):
        boxes, names, confidence, ids = [], [], [], []
        if frame < 9:
            boxes.append([10.0 + frame, 10.0, 60.0 + frame, 50.0])
            names.append(first[frame])
            confidence.append(0.9 - 0.02 * frame)
            ids.append(1)
        if frame == 6:
            boxes, names, confidence, ids = [], [], [], []
        if frame >= 2 and frame != 6:
            boxes.append([200.0, 100.0, 260.0, 150.0])
            names.append("truck" if frame % 3 else "pallet")
            confidence.append(0.45 if frame == 4 else 0.7)
            ids.append(2)
        if frame >= 10:
            boxes.append([20.0, 10.0, 70.0, 50.0])
            names.append("truck")
            confidence.append(0.8)
            ids.append(5)
        frames.append(
            upright(
                boxes,
                class_names=names,
                confidence=confidence,
                tracker_ids=ids,
                kind=kind,
            )
        )
    return frames


@pytest.mark.parametrize(
    "kind", ["object_detection", "instance_segmentation", "keypoint_detection"]
)
@pytest.mark.parametrize(
    "parameters",
    [{}, dict(QUICK_LOCK, switch_after=3), dict(QUICK_LOCK, reattach_window=0)],
)
def test_class_lock_v2_matches_v1_for_upright_input(
    kind: str, parameters: dict
) -> None:
    frames = _upright_frames(kind)

    previous = _lock(PREVIOUS, frames, **parameters)
    current = _lock(CURRENT, frames, **parameters)

    if parameters.get("switch_after") == 3:
        # The scenario locks, holds the lock through a flicker, switches the
        # lock and hands it to a new tracker id.
        assert _names(current[3]) == ["forklift", "pallet"]
        assert _names(current[8])[0] == "pallet"
        assert _names(current[10])[1] == "pallet"
        assert _locked(current[10]) == [True, True]
    assert differences(previous, current) == []


def test_class_lock_v2_matches_v1_for_an_untracked_empty_upright_input() -> None:
    frames = [upright([])]

    assert differences(_lock(PREVIOUS, frames), _lock(CURRENT, frames)) == []


def test_class_lock_v2_writes_the_locked_class_into_the_tilted_box() -> None:
    # 120x40 box at 30 degrees, track 7. "forklift" at 0.9 and 0.7 locks the
    # class (two votes, lead of one). Then the detector says "truck" at 0.6.
    instance = block(CURRENT)
    frames = [
        oriented(oriented_row(confidence=0.9), tracker_ids=[7]),
        oriented(oriented_row(confidence=0.7), tracker_ids=[7]),
        oriented(oriented_row(confidence=0.6, **TRUCK), tracker_ids=[7]),
    ]
    outputs = []
    for frame, detections in enumerate(frames):
        untouched = deepcopy(detections)
        outputs.append(
            run(instance, image=image(frame), detections=detections, **QUICK_LOCK)[
                OUTPUT
            ]
        )
        # The block does not write into its input.
        assert differences(detections, untouched) == []
        assert_native_invariants(outputs[-1])

    # Frame 0: one vote, no lock. The row is the input row.
    assert (_names(outputs[0]), _locked(outputs[0])) == (["forklift"], [False])
    assert numbers_of(outputs[0], "confidence") == pytest.approx([0.9])
    # Frame 2: the locked class with its class id; the confidence is the mean
    # of the two counted votes, (0.9 + 0.7) / 2.
    locked = outputs[2]
    assert (_names(locked), _locked(locked)) == (["forklift"], [True])
    assert numbers_of(locked, "class_id") == [0]
    assert numbers_of(locked, "confidence") == pytest.approx([0.8])
    # The box, its front and its identity are those of the detection.
    np.testing.assert_allclose(native_corners(locked), [TILTED_CORNERS], atol=1e-6)
    np.testing.assert_allclose(xyxy_of(locked), [TILTED_BOUNDS], atol=1e-5)
    assert [bool(value) for value in rows_of(locked, "heading")] == [True]
    assert [str(value) for value in rows_of(locked, "detection_id")] == ["truck-0"]
    assert tracker_ids_of(locked) == [7]
    # The class table: the row was renamed away from "truck", so that entry is
    # gone; "forklift" and the untouched "pallet" stay.
    assert header_of(locked)["class_heading"] == {"forklift": True, "pallet": False}
    row = serialise_native_obb(locked)["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert row["confidence"] == pytest.approx(0.8)
    if hasattr(locked, "image_metadata"):
        # Tensor mode: the header map follows, no per-row class override is
        # left behind, and the row holds no stale host mirror.
        assert locked.image_metadata["class_names"] == {0: "forklift"}
        assert set(locked.bboxes_metadata[0]) == set(frames[2].bboxes_metadata[0]) | {
            "class_locked"
        }


def test_class_lock_v2_raises_when_the_locked_class_and_the_row_disagree_on_a_front() -> (
    None
):
    # "forklift" has a front, "pallet" has none. A row detected as "pallet"
    # keeps its own flag (no front), so it cannot be named "forklift".
    instance = block(CURRENT)
    forklift = oriented(oriented_row(), tracker_ids=[7])
    for frame in range(2):
        run(instance, image=image(frame), detections=forklift, **QUICK_LOCK)

    with pytest.raises(RuntimeInputError, match="Cannot assign class 'forklift'"):
        run(
            instance,
            image=image(2),
            detections=oriented(oriented_row(**PALLET), tracker_ids=[7]),
            **QUICK_LOCK,
        )

    # The lock is still in place on the next frame.
    output = run(instance, image=image(3), detections=forklift, **QUICK_LOCK)[OUTPUT]
    assert_native_invariants(output)
    assert (_names(output), _locked(output)) == (["forklift"], [True])


def test_class_lock_v2_switches_the_lock_of_an_oriented_track() -> None:
    frames = [oriented(oriented_row(), tracker_ids=[7])] * 2 + [
        oriented(oriented_row(confidence=0.6, **TRUCK), tracker_ids=[7]),
        oriented(oriented_row(confidence=0.8, **TRUCK), tracker_ids=[7]),
    ]

    outputs = _lock(CURRENT, frames, switch_after=2, **QUICK_LOCK)

    for output in outputs:
        assert_native_invariants(output)
    assert [_names(output) for output in outputs] == [
        ["forklift"],
        ["forklift"],
        ["forklift"],
        ["truck"],
    ]
    switched = outputs[3]
    assert numbers_of(switched, "class_id") == [2]
    # The mean of the two votes of the streak, (0.6 + 0.8) / 2.
    assert numbers_of(switched, "confidence") == pytest.approx([0.7])
    assert header_of(switched)["class_heading"] == CLASS_HEADING


def test_class_lock_v2_hands_the_lock_to_a_new_id_on_the_same_upright_bounds() -> None:
    # Track 7 locks on "forklift" and disappears. Track 9 appears as a "truck"
    # with the same box: it inherits the lock.
    frames = [oriented(oriented_row(), tracker_ids=[7])] * 2 + [
        oriented(),
        oriented(oriented_row(**TRUCK), tracker_ids=[9]),
    ]

    outputs = _lock(CURRENT, frames, **QUICK_LOCK)

    for output in outputs:
        assert_native_invariants(output)
    assert len(outputs[2]) == 0 and is_native_obb(outputs[2])
    assert (_names(outputs[3]), _locked(outputs[3])) == (["forklift"], [True])
    assert tracker_ids_of(outputs[3]) == [9]


def test_class_lock_v2_leaves_unlocked_oriented_rows_as_they_are() -> None:
    # The default settings need ten votes, so nothing locks here.
    detections = oriented(
        oriented_row(),
        oriented_row(cx=90.0, cy=60.0, width=60.0, height=30.0, **PALLET),
        tracker_ids=[1, 2],
    )

    output = _lock(CURRENT, [detections, detections])[-1]

    assert_native_invariants(output)
    assert (_names(output), _locked(output)) == (["forklift", "pallet"], [False, False])
    assert numbers_of(output, "class_id") == [0, 1]
    assert numbers_of(output, "confidence") == pytest.approx([0.9, 0.9])
    assert [bool(value) for value in rows_of(output, "heading")] == [True, False]
    np.testing.assert_allclose(
        native_corners(output), native_corners(detections), atol=1e-9
    )
    assert header_of(output)["class_heading"] == CLASS_HEADING
    assert tracker_ids_of(output) == [1, 2]


def test_class_lock_v2_keeps_the_header_of_an_empty_oriented_prediction() -> None:
    output = run(block(CURRENT), image=image(), detections=oriented())[OUTPUT]

    assert len(output) == 0
    assert is_native_obb(output)
    assert_native_invariants(output)
    assert native_corners(output).shape == (0, 4, 2)
    assert header_of(output)["class_heading"] == CLASS_HEADING
    assert header_of(output)["image_dimensions"] == [300, 400]


def test_class_lock_v2_requires_tracker_ids_on_oriented_detections() -> None:
    with pytest.raises(ValueError, match="tracker_id not initialized"):
        run(block(CURRENT), image=image(), detections=oriented(oriented_row()))


def test_class_lock_v2_manifest() -> None:
    instance = block(CURRENT)
    manifest = instance.get_manifest()
    previous = block(PREVIOUS).get_manifest()
    upright_kinds = [
        "object_detection_prediction",
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
        "rle_instance_segmentation_prediction",
    ]
    oriented_kind = "oriented_object_detection_prediction"

    assert typing.get_args(manifest.model_fields["type"].annotation) == (
        "roboflow_core/track_class_lock@v2",
    )
    assert typing.get_args(previous.model_fields["type"].annotation) == (
        "roboflow_core/track_class_lock@v1",
    )
    assert manifest.model_config["json_schema_extra"]["version"] == "v2"
    assert input_kind_names(manifest) == upright_kinds + [oriented_kind]
    assert input_kind_names(previous) == upright_kinds
    outputs = manifest.describe_outputs()
    assert [output.name for output in outputs] == [OUTPUT]
    assert kind_names(outputs[0].kind) == upright_kinds + [oriented_kind]
    assert kind_names(previous.describe_outputs()[0].kind) == upright_kinds
    # Apart from the type and the accepted kinds, the inputs are those of v1.
    properties = manifest.model_json_schema()["properties"]
    previous_properties = previous.model_json_schema()["properties"]
    assert list(properties) == list(previous_properties)
    for name in properties:
        if name not in ("type", "detections"):
            assert properties[name] == previous_properties[name]
    assert (
        manifest.get_execution_engine_compatibility()
        == previous.get_execution_engine_compatibility()
    )
    assert manifest.get_restrictions() == previous.get_restrictions()
    with pytest.raises(ValueError, match="must not exceed `state_ttl`"):
        manifest(
            type="roboflow_core/track_class_lock@v2",
            name="lock",
            image="$inputs.image",
            detections="$steps.tracker.tracked_detections",
            state_ttl=5,
            reattach_window=6,
        )
    assert type(instance) in loader.load_blocks()
    assert type(block(PREVIOUS)) in loader.load_blocks()


def test_class_lock_v2_in_a_workflow_with_oriented_input() -> None:
    workflow = {
        "version": "1.0",
        "inputs": ORIENTED_WORKFLOW_INPUTS,
        "steps": [
            {
                "type": "roboflow_core/trackers_bytetrack@v2",
                "name": "tracker",
                "image": "$inputs.image",
                "detections": "$inputs.predictions",
            },
            {
                "type": "roboflow_core/track_class_lock@v2",
                "name": "lock",
                "image": "$inputs.image",
                "detections": "$steps.tracker.tracked_detections",
                **QUICK_LOCK,
            },
            tracker_ids_step("ids", "$steps.lock.tracked_detections"),
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.lock.tracked_detections",
            },
            {"type": "JsonField", "name": "ids", "selector": "$steps.ids.output"},
        ],
    }
    # Three frames of "forklift" lock the class; then the detector says "truck"
    # once, and one frame has no detections.
    payloads = [oriented_response(oriented_row())] * 3 + [
        oriented_response(oriented_row(confidence=0.6, **TRUCK)),
        oriented_response(),
    ]

    serialized_frames, carrier_frames = [], []
    for serialize, results in ((True, serialized_frames), (False, carrier_frames)):
        engine = ExecutionEngine.init(workflow_definition=workflow)
        try:
            for payload in payloads:
                results.append(run_workflow(engine, payload, serialize=serialize))
        finally:
            engine.close()
    serialized = [frame["result"] for frame in serialized_frames]
    carriers = [frame["result"] for frame in carrier_frames]

    for frame in carrier_frames:
        assert_native_invariants(frame["result"])
        # The id step reports the tracker ids the output holds.
        assert frame["ids"] == tracker_ids_of(frame["result"])
    # The Workflow JSON states the tracker id of every row: the id that the
    # blocks inside the same run see.
    for frame in serialized_frames:
        assert serialized_tracker_ids(frame["result"]) == frame["ids"]
    assert len(serialized_frames[3]["ids"]) == 1
    assert (_names(carriers[3]), _locked(carriers[3])) == (["forklift"], [True])
    assert len(tracker_ids_of(carriers[3])) == 1
    for result in serialized:
        assert result["task_type"] == "oriented-object-detection"
        assert result["image"] == {"height": 300, "width": 400}
    row = serialized[3]["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert row["detection_id"] == "truck-0"
    assert serialized[3]["class_heading"] == {"forklift": True, "pallet": False}
    assert serialized[4]["predictions"] == []
    assert serialized[4]["class_heading"] == CLASS_HEADING
