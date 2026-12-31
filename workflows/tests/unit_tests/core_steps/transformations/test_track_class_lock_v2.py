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
    is_native_obb,
    native_corners,
    serialise_native_obb,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants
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
FORKLIFT = dict(class_id=0, class_name="forklift", detection_id="forklift-0")
TRUCK = dict(class_id=2, class_name="truck", detection_id="truck-0")
PALLET = dict(class_id=1, class_name="pallet", detection_id="pallet-0")
# "forklift" and "truck" have a front, "pallet" has none (see CLASS_HEADING).
SECOND_BOX = dict(cx=90.0, cy=60.0, width=60.0, height=30.0)
# A rename in an earlier step: "forklift" becomes "vehicle" and "pallet"
# becomes "load". A renamed row keeps its class id, its front and its
# detection id. The class table of a renamed frame has no entry for the old
# name of its rows, and none for a new name that no row of the frame holds.
VEHICLE_FRAME = {"pallet": False, "truck": True, "vehicle": True}
LOAD_FRAME = {"forklift": True, "truck": True, "load": False}
TRACKER_AND_LOCK_WORKFLOW = {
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
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.lock.tracked_detections",
        }
    ],
}


def _lock(path: str, frames: list, **parameters: typing.Any) -> list:
    instance = block(path)
    return [
        run(
            instance, image=image(frame), detections=deepcopy(detections), **parameters
        )[OUTPUT]
        for frame, detections in enumerate(frames)
    ]


def _names(output: typing.Any) -> list:
    """Read the class name of every row.

    An ordinary tensor prediction holds the locked name in the per-row ``class``
    value; every other carrier holds it in ``class_name``.
    """
    output = boxes_part(output)
    if hasattr(output, "image_metadata") and not is_native_obb(output):
        return [str(entry["class"]) for entry in output.bboxes_metadata or []]
    return [str(value) for value in rows_of(output, "class_name")]


def _locked(output: typing.Any) -> list:
    return [bool(value) for value in rows_of(output, "class_locked")]


def _votes(instance: typing.Any) -> dict:
    """Read the voting state of every track of the video.

    Left out: the last box, and the front of the locked class (see
    ``_lock_heading``) and of the classes voted for, which only oriented rows
    state.
    """
    return {
        tracker_id: {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in state.items()
            if key not in ("last_xyxy", "locked_heading", "vote_headings")
        }
        for tracker_id, state in instance._per_video_state["video"]["tracks"].items()
    }


def _lock_heading(instance: typing.Any, tracker_id: int) -> typing.Optional[bool]:
    """Read whether the locked class of a track had a front when it was locked."""
    return instance._per_video_state["video"]["tracks"][tracker_id]["locked_heading"]


def _vehicle(**changes: typing.Union[float, int, str]) -> dict:
    """A "forklift" row (a front) after the rename to "vehicle"."""
    return dict(oriented_row(**dict(FORKLIFT, **changes)), **{"class": "vehicle"})


def _load(**changes: typing.Union[float, int, str]) -> dict:
    """A "pallet" row (no front) after the rename to "load"."""
    return dict(oriented_row(**dict(PALLET, **changes)), **{"class": "load"})


def _workflow_results(payloads: list) -> tuple:
    """Run the tracker and the lock over the frames: (Workflow JSON, carriers)."""
    serialized, carriers = [], []
    for serialize, results in ((True, serialized), (False, carriers)):
        engine = ExecutionEngine.init(workflow_definition=TRACKER_AND_LOCK_WORKFLOW)
        try:
            for payload in payloads:
                results.append(
                    run_workflow(engine, payload, serialize=serialize)["result"]
                )
        finally:
            engine.close()
    return serialized, carriers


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


@pytest.mark.parametrize(
    "locked_row, detected_row", [(FORKLIFT, PALLET), (PALLET, FORKLIFT)]
)
def test_class_lock_v2_keeps_the_detected_row_when_the_locked_class_and_the_row_disagree_on_a_front(
    locked_row: dict, detected_row: dict
) -> None:
    # Track 7 is locked on a class by two votes at 0.9. Then the detector names
    # the other class at 0.6: one of the two classes has a front, the other has
    # none, and the row keeps its own flag.
    locked_name, detected_name = locked_row["class_name"], detected_row["class_name"]
    instance = block(CURRENT)
    locking = oriented(oriented_row(**locked_row), tracker_ids=[7])
    detected = oriented(oriented_row(confidence=0.6, **detected_row), tracker_ids=[7])
    for frame in range(2):
        run(instance, image=image(frame), detections=locking, **QUICK_LOCK)
    untouched = deepcopy(detected)

    output = run(instance, image=image(2), detections=detected, **QUICK_LOCK)[OUTPUT]

    assert differences(detected, untouched) == []
    assert_native_invariants(output)
    # The row is the row of the detector, not marked as locked.
    assert (_names(output), _locked(output)) == ([detected_name], [False])
    assert numbers_of(output, "class_id") == [detected_row["class_id"]]
    assert numbers_of(output, "confidence") == pytest.approx([0.6])
    assert [bool(value) for value in rows_of(output, "heading")] == [
        CLASS_HEADING[detected_name]
    ]
    assert [str(value) for value in rows_of(output, "detection_id")] == [
        detected_row["detection_id"]
    ]
    np.testing.assert_allclose(native_corners(output), [TILTED_CORNERS], atol=1e-6)
    assert tracker_ids_of(output) == [7]
    assert header_of(output)["class_heading"] == CLASS_HEADING
    # It is, value for value, what a block without a lock returns for the frame.
    unlocked = run(block(CURRENT), image=image(2), detections=detected, **QUICK_LOCK)
    assert differences(output, unlocked[OUTPUT]) == []
    # The votes are those of any frame that contradicts the lock: the lock
    # holds, and the detected class starts a streak of one frame at 0.6.
    state = _votes(instance)[7]
    assert state["locked"] == locked_name
    assert (state["votes"], state["conf_sum"]) == (
        {locked_name: 2},
        {locked_name: pytest.approx(1.8)},
    )
    assert (state["challenger"], state["streak"]) == (detected_name, 1)
    assert state["streak_conf"] == pytest.approx(0.6)
    assert state["class_ids"] == {
        locked_name: locked_row["class_id"],
        detected_name: detected_row["class_id"],
    }

    # The lock is still in force on the next frame.
    output = run(instance, image=image(3), detections=locking, **QUICK_LOCK)[OUTPUT]
    assert_native_invariants(output)
    assert (_names(output), _locked(output)) == ([locked_name], [True])
    assert numbers_of(output, "class_id") == [locked_row["class_id"]]
    assert numbers_of(output, "confidence") == pytest.approx([0.9])


def test_class_lock_v2_renames_the_other_rows_of_a_frame_with_a_kept_row() -> None:
    # Tracks 7 and 8 are locked on "forklift". Then track 7 is detected as
    # "pallet" (no front) and track 8 as "truck" (a front, as "forklift").
    instance = block(CURRENT)
    locking = oriented(
        oriented_row(),
        oriented_row(**SECOND_BOX, **dict(FORKLIFT, detection_id="forklift-1")),
        tracker_ids=[7, 8],
    )
    for frame in range(2):
        run(instance, image=image(frame), detections=locking, **QUICK_LOCK)
    detected = oriented(
        oriented_row(confidence=0.6, **PALLET),
        oriented_row(confidence=0.7, **SECOND_BOX, **TRUCK),
        tracker_ids=[7, 8],
    )

    output = run(instance, image=image(2), detections=detected, **QUICK_LOCK)[OUTPUT]

    assert_native_invariants(output)
    # Row 0 is the row of the detector. Row 1 gets the locked class, its class
    # id and the mean of the two counted votes.
    assert (_names(output), _locked(output)) == (["pallet", "forklift"], [False, True])
    assert numbers_of(output, "class_id") == [1, 0]
    assert numbers_of(output, "confidence") == pytest.approx([0.6, 0.9])
    assert [bool(value) for value in rows_of(output, "heading")] == [False, True]
    assert [str(value) for value in rows_of(output, "detection_id")] == [
        "pallet-0",
        "truck-0",
    ]
    np.testing.assert_allclose(
        native_corners(output), native_corners(detected), atol=1e-9
    )
    assert tracker_ids_of(output) == [7, 8]
    # Only row 1 was renamed, away from "truck": that entry is gone.
    assert header_of(output)["class_heading"] == {"forklift": True, "pallet": False}
    assert {key: state["locked"] for key, state in _votes(instance).items()} == {
        7: "forklift",
        8: "forklift",
    }


def test_class_lock_v2_follows_the_class_table_when_another_row_leaves_the_locked_class() -> (
    None
):
    # Track 7 is locked on "truck", track 8 on "forklift". Then track 7 is
    # detected as "forklift" and track 8 as "pallet" (no front).
    instance = block(CURRENT)
    locking = oriented(
        oriented_row(**TRUCK),
        oriented_row(**SECOND_BOX, **dict(FORKLIFT, detection_id="forklift-1")),
        tracker_ids=[7, 8],
    )
    for frame in range(2):
        run(instance, image=image(frame), detections=locking, **QUICK_LOCK)
    detected = oriented(
        oriented_row(confidence=0.6),
        oriented_row(confidence=0.7, **SECOND_BOX, **PALLET),
        tracker_ids=[7, 8],
    )

    output = run(instance, image=image(2), detections=detected, **QUICK_LOCK)[OUTPUT]

    assert_native_invariants(output)
    # Row 0 becomes a "truck", so no row is a "forklift" any more. The class
    # table of the frame still says that "forklift" has a front: row 1 has
    # none and keeps its detected class.
    assert (_names(output), _locked(output)) == (["truck", "pallet"], [True, False])
    assert numbers_of(output, "class_id") == [2, 1]
    assert numbers_of(output, "confidence") == pytest.approx([0.9, 0.7])
    assert [bool(value) for value in rows_of(output, "heading")] == [True, False]
    assert header_of(output)["class_heading"] == {"pallet": False, "truck": True}


def test_class_lock_v2_takes_the_front_of_a_class_outside_the_class_table_from_the_lock() -> (
    None
):
    # Tracks 7 and 8 are locked on "forklift", which has a front on the frames
    # that lock it. The class table of the next frame does not list
    # "forklift"; track 7 is detected as "pallet" (no front) and track 8 as
    # "truck" (a front).
    instance = block(CURRENT)
    locking = oriented(
        oriented_row(),
        oriented_row(**SECOND_BOX, **dict(FORKLIFT, detection_id="forklift-1")),
        tracker_ids=[7, 8],
    )
    for frame in range(2):
        run(instance, image=image(frame), detections=locking, **QUICK_LOCK)
    assert (_lock_heading(instance, 7), _lock_heading(instance, 8)) == (True, True)
    detected = oriented(
        oriented_row(confidence=0.6, **PALLET),
        oriented_row(confidence=0.7, **SECOND_BOX, **TRUCK),
        tracker_ids=[7, 8],
        class_heading={"pallet": False, "truck": True},
    )

    output = run(instance, image=image(2), detections=detected, **QUICK_LOCK)[OUTPUT]

    assert_native_invariants(output)
    # Row 0 has no front, so it keeps its detected class. Row 1 has a front:
    # it is renamed and "forklift" enters the class table with a front.
    assert (_names(output), _locked(output)) == (["pallet", "forklift"], [False, True])
    assert numbers_of(output, "class_id") == [1, 0]
    assert numbers_of(output, "confidence") == pytest.approx([0.6, 0.9])
    assert [bool(value) for value in rows_of(output, "heading")] == [False, True]
    assert header_of(output)["class_heading"] == {"pallet": False, "forklift": True}


@pytest.mark.parametrize(
    "locked_row, locked_frame, detected_row, detected_frame",
    [
        (_vehicle(), VEHICLE_FRAME, _load(confidence=0.6), LOAD_FRAME),
        (_load(), LOAD_FRAME, _vehicle(confidence=0.6), VEHICLE_FRAME),
    ],
)
def test_class_lock_v2_keeps_the_detected_row_when_the_locked_class_left_the_class_table(
    locked_row: dict, locked_frame: dict, detected_row: dict, detected_frame: dict
) -> None:
    # Track 7 is locked on a renamed class by two votes at 0.9. Then the
    # detector sees the other class at 0.6. One of the two classes has a front,
    # the other has none, and the class table of that frame does not list the
    # locked class at all.
    locked_name, detected_name = locked_row["class"], detected_row["class"]
    instance = block(CURRENT)
    locking = oriented(locked_row, tracker_ids=[7], class_heading=locked_frame)
    detected = oriented(detected_row, tracker_ids=[7], class_heading=detected_frame)
    for frame in range(2):
        run(instance, image=image(frame), detections=locking, **QUICK_LOCK)
    assert _lock_heading(instance, 7) is locked_row["heading"]
    untouched = deepcopy(detected)

    output = run(instance, image=image(2), detections=detected, **QUICK_LOCK)[OUTPUT]

    assert differences(detected, untouched) == []
    assert_native_invariants(output)
    # The row is the row of the detector, not marked as locked. The locked
    # class does not enter the class table with the front of this row.
    assert (_names(output), _locked(output)) == ([detected_name], [False])
    assert numbers_of(output, "class_id") == [detected_row["class_id"]]
    assert numbers_of(output, "confidence") == pytest.approx([0.6])
    assert [bool(value) for value in rows_of(output, "heading")] == [
        detected_row["heading"]
    ]
    assert [str(value) for value in rows_of(output, "detection_id")] == [
        detected_row["detection_id"]
    ]
    np.testing.assert_allclose(native_corners(output), [TILTED_CORNERS], atol=1e-6)
    assert tracker_ids_of(output) == [7]
    assert header_of(output)["class_heading"] == detected_frame
    # It is, value for value, what a block without a lock returns for the frame.
    unlocked = run(block(CURRENT), image=image(2), detections=detected, **QUICK_LOCK)
    assert differences(output, unlocked[OUTPUT]) == []
    # The votes are those of any frame that contradicts the lock.
    state = _votes(instance)[7]
    assert state["locked"] == locked_name
    assert state["votes"] == {locked_name: 2}
    assert (state["challenger"], state["streak"]) == (detected_name, 1)
    assert _lock_heading(instance, 7) is locked_row["heading"]

    # The lock is still in force on the next frame.
    output = run(instance, image=image(3), detections=locking, **QUICK_LOCK)[OUTPUT]
    assert_native_invariants(output)
    assert (_names(output), _locked(output)) == ([locked_name], [True])
    assert numbers_of(output, "confidence") == pytest.approx([0.9])
    assert header_of(output)["class_heading"] == locked_frame


def test_class_lock_v2_keeps_a_row_of_the_locked_class_that_changed_its_front() -> None:
    # Track 7 is locked on "vehicle" while "vehicle" has a front. Then a rename
    # gives the name "vehicle" to a row without a front, at 0.6.
    instance = block(CURRENT)
    locking = oriented(_vehicle(), tracker_ids=[7], class_heading=VEHICLE_FRAME)
    for frame in range(2):
        run(instance, image=image(frame), detections=locking, **QUICK_LOCK)
    detected = oriented(
        dict(_load(confidence=0.6), **{"class": "vehicle"}),
        tracker_ids=[7],
        class_heading={"forklift": True, "truck": True, "vehicle": False},
    )

    output = run(instance, image=image(2), detections=detected, **QUICK_LOCK)[OUTPUT]

    assert_native_invariants(output)
    # The row is returned as it came in: its own class id and confidence, not
    # marked as locked.
    assert (_names(output), _locked(output)) == (["vehicle"], [False])
    assert numbers_of(output, "class_id") == [1]
    assert numbers_of(output, "confidence") == pytest.approx([0.6])
    assert [bool(value) for value in rows_of(output, "heading")] == [False]
    unlocked = run(block(CURRENT), image=image(2), detections=detected, **QUICK_LOCK)
    assert differences(output, unlocked[OUTPUT]) == []
    # The name is the locked one, so the frame is no challenge to the lock.
    state = _votes(instance)[7]
    assert (state["locked"], state["challenger"], state["streak"]) == (
        "vehicle",
        None,
        0,
    )


def test_class_lock_v2_hands_the_front_of_the_locked_class_to_a_new_id() -> None:
    # Track 7 locks on "vehicle" (a front) and disappears. Track 9 appears on
    # the same box as a "load" (no front), in a frame whose class table does
    # not list "vehicle": it inherits the lock, and the front that "vehicle"
    # had when track 7 was locked.
    instance = block(CURRENT)
    locking = oriented(_vehicle(), tracker_ids=[7], class_heading=VEHICLE_FRAME)
    for frame in range(2):
        run(instance, image=image(frame), detections=locking, **QUICK_LOCK)
    run(
        instance,
        image=image(2),
        detections=oriented(class_heading=VEHICLE_FRAME),
        **QUICK_LOCK,
    )
    detected = oriented(
        _load(confidence=0.6), tracker_ids=[9], class_heading=LOAD_FRAME
    )

    output = run(instance, image=image(3), detections=detected, **QUICK_LOCK)[OUTPUT]

    assert_native_invariants(output)
    assert (_names(output), _locked(output)) == (["load"], [False])
    assert numbers_of(output, "confidence") == pytest.approx([0.6])
    assert header_of(output)["class_heading"] == LOAD_FRAME
    assert _votes(instance)[9]["locked"] == "vehicle"
    assert _lock_heading(instance, 9) is True
    # Track 9 as a "vehicle" with a front gets the inherited lock.
    locking = oriented(_vehicle(), tracker_ids=[9], class_heading=VEHICLE_FRAME)
    output = run(instance, image=image(4), detections=locking, **QUICK_LOCK)[OUTPUT]
    assert (_names(output), _locked(output)) == (["vehicle"], [True])


def test_class_lock_v2_counts_votes_for_kept_rows_as_for_upright_rows() -> None:
    # One track, the same classes and confidences as an oriented and as an
    # upright prediction. "forklift" locks after two frames; "pallet" then
    # holds for three frames and takes the lock (switch_after=3); the last
    # frame says "forklift" again. The oriented rows of frames 2, 3 and 5
    # disagree with the locked class on a front.
    names = ["forklift"] * 2 + ["pallet"] * 3 + ["forklift"]
    confidences = [0.75, 0.875, 0.625, 0.75, 0.5, 0.875]
    rows = {"forklift": FORKLIFT, "pallet": PALLET}
    parameters = dict(QUICK_LOCK, switch_after=3)
    instance, twin = block(CURRENT), block(CURRENT)

    outputs = []
    for frame, (name, confidence) in enumerate(zip(names, confidences)):
        outputs.append(
            run(
                instance,
                image=image(frame),
                detections=oriented(
                    oriented_row(confidence=confidence, **rows[name]),
                    tracker_ids=[7],
                ),
                **parameters,
            )[OUTPUT]
        )
        run(
            twin,
            image=image(frame),
            detections=upright(
                [TILTED_BOUNDS.tolist()],
                class_names=[name],
                confidence=[confidence],
                tracker_ids=[7],
            ),
            **parameters,
        )
        assert_native_invariants(outputs[-1])
        assert _votes(instance) == _votes(twin)

    assert [_names(output)[0] for output in outputs] == names
    assert [_locked(output)[0] for output in outputs] == [
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    # Frame 4: the lock moved to "pallet"; the confidence is the mean of the
    # three votes of the streak, (0.625 + 0.75 + 0.5) / 3.
    assert numbers_of(outputs[4], "confidence") == pytest.approx([0.625])
    assert _votes(instance)[7]["locked"] == "pallet"
    # The lock holds the front of the class it moved to; the upright twin
    # holds none.
    assert _lock_heading(instance, 7) is False
    assert _lock_heading(twin, 7) is None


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


def test_class_lock_v2_in_a_workflow_keeps_a_row_that_disagrees_with_the_lock_on_a_front() -> (
    None
):
    # Three frames of "forklift" (a front) lock the class; then the detector
    # says "pallet" (no front) once at 0.6, and "forklift" again.
    payloads = (
        [oriented_response(oriented_row())] * 3
        + [oriented_response(oriented_row(confidence=0.6, **PALLET))]
        + [oriented_response(oriented_row())]
    )

    serialized, carriers = _workflow_results(payloads)

    for carrier in carriers:
        assert_native_invariants(carrier)
    # Frame 3: the row of the detector, on the track that holds the lock.
    assert (_names(carriers[3]), _locked(carriers[3])) == (["pallet"], [False])
    assert tracker_ids_of(carriers[3]) == tracker_ids_of(carriers[2])
    row = serialized[3]["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("pallet", 1, False)
    assert row["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert row["confidence"] == pytest.approx(0.6)
    assert row["detection_id"] == "pallet-0"
    assert serialized[3]["class_heading"] == CLASS_HEADING
    # Frame 4: the lock is in force.
    assert (_names(carriers[4]), _locked(carriers[4])) == (["forklift"], [True])
    assert tracker_ids_of(carriers[4]) == tracker_ids_of(carriers[2])
    row = serialized[4]["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["confidence"] == pytest.approx(0.9)


def test_class_lock_v2_in_a_workflow_keeps_a_row_when_the_locked_class_left_the_class_table() -> (
    None
):
    # The frames are those of a rename in an earlier step: four frames of
    # "vehicle" (a front), then one "load" (no front) in the same place, whose
    # class table does not list "vehicle", then "vehicle" again.
    payloads = (
        [oriented_response(_vehicle(), class_heading=VEHICLE_FRAME)] * 4
        + [oriented_response(_load(confidence=0.6), class_heading=LOAD_FRAME)]
        + [oriented_response(_vehicle(), class_heading=VEHICLE_FRAME)]
    )

    serialized, carriers = _workflow_results(payloads)

    for carrier in carriers:
        assert_native_invariants(carrier)
    # Frame 3: the lock is in force.
    assert (_names(carriers[3]), _locked(carriers[3])) == (["vehicle"], [True])
    assert len(tracker_ids_of(carriers[3])) == 1
    # Frame 4: the row of the detector, on the track that holds the lock.
    assert (_names(carriers[4]), _locked(carriers[4])) == (["load"], [False])
    assert tracker_ids_of(carriers[4]) == tracker_ids_of(carriers[3])
    row = serialized[4]["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("load", 1, False)
    assert row["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert row["confidence"] == pytest.approx(0.6)
    assert row["detection_id"] == "pallet-0"
    assert serialized[4]["class_heading"] == LOAD_FRAME
    assert serialized_tracker_ids(serialized[4]) == serialized_tracker_ids(
        serialized[3]
    )
    # Frame 5: the lock is in force again.
    assert (_names(carriers[5]), _locked(carriers[5])) == (["vehicle"], [True])
    row = serialized[5]["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("vehicle", 0, True)
    assert row["confidence"] == pytest.approx(0.9)
    assert serialized[5]["class_heading"] == VEHICLE_FRAME


def test_class_lock_v2_in_a_workflow_keeps_a_row_when_the_frame_that_locks_does_not_hold_the_locked_class() -> (
    None
):
    # `min_votes` is a Workflow input. Four frames of "vehicle" (a front) come
    # with `min_votes` 10, so nothing is locked: the tracker reports the box
    # from the second frame on, which gives "vehicle" three votes. Then one
    # "load" (no front) comes in the same place with `min_votes` 2: that frame
    # locks the track on "vehicle", and neither its row nor its class table
    # holds "vehicle". The last frame is "vehicle" again, with `min_votes` 10.
    workflow = deepcopy(TRACKER_AND_LOCK_WORKFLOW)
    workflow["inputs"] = ORIENTED_WORKFLOW_INPUTS + [
        {"type": "WorkflowParameter", "name": "limit", "kind": ["integer"]}
    ]
    workflow["steps"][1]["min_votes"] = "$inputs.limit"
    payloads = (
        [oriented_response(_vehicle(), class_heading=VEHICLE_FRAME)] * 4
        + [oriented_response(_load(confidence=0.6), class_heading=LOAD_FRAME)]
        + [oriented_response(_vehicle(), class_heading=VEHICLE_FRAME)]
    )
    limits = [10] * 4 + [2, 10]

    serialized, carriers = [], []
    for serialize, results in ((True, serialized), (False, carriers)):
        engine = ExecutionEngine.init(workflow_definition=workflow)
        try:
            for payload, limit in zip(payloads, limits):
                results.append(
                    engine.run(
                        runtime_parameters={
                            "image": np.zeros((300, 400, 3), dtype=np.uint8),
                            "predictions": [payload],
                            "limit": limit,
                        },
                        serialize_results=serialize,
                    )[0]["result"]
                )
        finally:
            engine.close()

    for carrier in carriers:
        assert_native_invariants(carrier)
    # Frame 3: no lock yet.
    assert (_names(carriers[3]), _locked(carriers[3])) == (["vehicle"], [False])
    assert len(tracker_ids_of(carriers[3])) == 1
    # Frame 4: the row of the detector. "vehicle" had a front on the frames
    # that voted for it, so the row without a front is not renamed.
    assert (_names(carriers[4]), _locked(carriers[4])) == (["load"], [False])
    assert tracker_ids_of(carriers[4]) == tracker_ids_of(carriers[3])
    row = serialized[4]["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("load", 1, False)
    assert row["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert row["confidence"] == pytest.approx(0.6)
    assert row["detection_id"] == "pallet-0"
    assert serialized[4]["class_heading"] == LOAD_FRAME
    assert serialized_tracker_ids(serialized[4]) == serialized_tracker_ids(
        serialized[3]
    )
    # Frame 5: four votes are fewer than `min_votes` 10, so the lock that is in
    # force here is the one that frame 4 set.
    assert (_names(carriers[5]), _locked(carriers[5])) == (["vehicle"], [True])
    row = serialized[5]["predictions"][0]
    assert (row["class"], row["class_id"], row["heading"]) == ("vehicle", 0, True)
    assert row["confidence"] == pytest.approx(0.9)
    assert serialized[5]["class_heading"] == VEHICLE_FRAME
