"""Trackers v2 (ByteTrack, SORT, OC-SORT, BoT-SORT): oriented detections.

Every test runs in the representation of the test process: NumPy mode loads
``vN.py``, tensor mode loads ``vN_tensor.py``.
"""

import typing
from copy import deepcopy

import numpy as np
import pytest
from roboflow_workflows.core_steps import loader
from roboflow_workflows.core_steps.common.oriented import (
    is_native_obb,
    native_corners,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants
from tests.unit_tests.core_steps._oriented_tracking_helpers import (
    CLASS_HEADING,
    ORIENTED_WORKFLOW_INPUTS,
    TILTED_BOUNDS,
    TILTED_CORNERS,
    block,
    differences,
    header_of,
    image,
    input_kind_names,
    kind_names,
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
    with_renumbered_tracker_ids,
    xyxy_of,
)

TRACKERS = ["bytetrack", "sort", "ocsort", "botsort"]
OUTPUTS = ["tracked_detections", "new_instances", "already_seen_instances"]
UPRIGHT_KINDS = [
    "object_detection_prediction",
    "instance_segmentation_prediction",
    "keypoint_detection_prediction",
    "rle_instance_segmentation_prediction",
]
ORIENTED_KIND = "oriented_object_detection_prediction"
# Every tracker confirms a track that is seen on this many consecutive frames
# with its default settings (SORT needs three, the others two).
CONFIRMATION_FRAMES = 3


def _upright_frames(kind: str) -> list:
    """Eight frames: three objects move, one is hidden twice, one frame is empty."""
    frames = []
    for frame in range(8):
        boxes = [[10.0 + 3 * frame, 10.0, 60.0 + 3 * frame, 50.0]]
        names = ["forklift"]
        if frame not in (4, 5):
            boxes.append([200.0, 100.0 + 2 * frame, 260.0, 150.0 + 2 * frame])
            names.append("pallet")
        if frame >= 2:
            boxes.append([300.0 - 4 * frame, 200.0, 360.0 - 4 * frame, 260.0])
            names.append("truck")
        if frame == 6:
            boxes, names = [], []
        frames.append(upright(boxes, class_names=names, kind=kind))
    return frames


def _track(path: str, frames: list) -> list:
    instance = block(path)
    return [
        run(instance, image=image(frame), detections=deepcopy(detections))
        for frame, detections in enumerate(frames)
    ]


@pytest.mark.parametrize("tracker", TRACKERS)
@pytest.mark.parametrize(
    "kind", ["object_detection", "instance_segmentation", "keypoint_detection"]
)
def test_tracker_v2_matches_v1_for_upright_input(tracker: str, kind: str) -> None:
    frames = _upright_frames(kind)

    previous = _track(f"trackers.{tracker}.v1", frames)
    current = _track(f"trackers.{tracker}.v2", frames)

    # Tracker ids come from one counter per process, so they are renumbered in
    # order of appearance. Everything else is compared exactly.
    previous = with_renumbered_tracker_ids(previous)
    current = with_renumbered_tracker_ids(current)
    assert any(
        len(tracker_ids_of(frame["tracked_detections"])) == 3 for frame in current
    )
    assert differences(previous, current) == []


@pytest.mark.parametrize("tracker", TRACKERS)
def test_tracker_v2_keeps_the_oriented_box_and_gives_it_a_tracker_id(
    tracker: str,
) -> None:
    instance = block(f"trackers.{tracker}.v2")
    frames = []
    for frame in range(CONFIRMATION_FRAMES + 1):
        detections = oriented(oriented_row())
        untouched = deepcopy(detections)
        frames.append(run(instance, image=image(frame), detections=detections))
        # The block does not write into its input.
        assert differences(detections, untouched) == []

    for outputs in frames:
        assert list(outputs) == OUTPUTS
        for name in OUTPUTS:
            assert_native_invariants(outputs[name])
    confirmed = [f for f in frames if len(tracker_ids_of(f["tracked_detections"]))]
    assert len(confirmed) >= 2
    first, last = confirmed[0], confirmed[-1]
    tracked = last["tracked_detections"]
    # The 120x40 box at 30 degrees comes out as it went in, with one tracker id.
    np.testing.assert_allclose(native_corners(tracked), [TILTED_CORNERS], atol=1e-6)
    np.testing.assert_allclose(xyxy_of(tracked), [TILTED_BOUNDS], atol=1e-5)
    assert [bool(value) for value in rows_of(tracked, "heading")] == [True]
    assert [str(value) for value in rows_of(tracked, "class_name")] == ["forklift"]
    assert [str(value) for value in rows_of(tracked, "detection_id")] == ["forklift-0"]
    assert header_of(tracked)["class_heading"] == CLASS_HEADING
    assert header_of(tracked)["image_dimensions"] == [300, 400]
    tracker_id = tracker_ids_of(tracked)
    assert len(tracker_id) == 1 and tracker_id[0] >= 0
    # The same id on every confirmed frame: new once, then already seen.
    assert all(tracker_ids_of(f["tracked_detections"]) == tracker_id for f in confirmed)
    assert tracker_ids_of(first["new_instances"]) == tracker_id
    assert tracker_ids_of(first["already_seen_instances"]) == []
    assert tracker_ids_of(last["new_instances"]) == []
    assert tracker_ids_of(last["already_seen_instances"]) == tracker_id
    np.testing.assert_allclose(
        native_corners(last["already_seen_instances"]), [TILTED_CORNERS], atol=1e-6
    )


@pytest.mark.parametrize("tracker", TRACKERS)
@pytest.mark.parametrize("empty_frame", [0, CONFIRMATION_FRAMES])
def test_tracker_v2_keeps_the_header_of_an_empty_oriented_prediction(
    tracker: str, empty_frame: int
) -> None:
    # The empty prediction arrives before any track exists (frame 0) or while a
    # confirmed track is alive.
    instance = block(f"trackers.{tracker}.v2")
    outputs = None
    for frame in range(empty_frame + 1):
        detections = oriented() if frame == empty_frame else oriented(oriented_row())
        outputs = run(instance, image=image(frame), detections=detections)

    assert list(outputs) == OUTPUTS
    for name in OUTPUTS:
        output = outputs[name]
        assert len(output) == 0
        assert is_native_obb(output)
        assert_native_invariants(output)
        assert native_corners(output).shape == (0, 4, 2)
        assert tracker_ids_of(output) == []
        assert header_of(output)["class_heading"] == CLASS_HEADING
        assert header_of(output)["image_dimensions"] == [300, 400]
    if not hasattr(outputs["tracked_detections"], "image_metadata"):
        # NumPy mode: an empty tracked output states its (zero) tracker ids, as
        # the tracker library's own empty output does, and the three outputs
        # are separate objects.
        assert outputs["tracked_detections"].tracker_id.shape == (0,)
        assert outputs["tracked_detections"] is not outputs["new_instances"]
    # The tracker keeps working after the empty frame.
    after = run(
        instance, image=image(empty_frame + 1), detections=oriented(oriented_row())
    )
    for name in OUTPUTS:
        assert_native_invariants(after[name])


@pytest.mark.parametrize(
    "tracker, confidence", [("bytetrack", 0.65), ("ocsort", 0.5), ("botsort", 0.05)]
)
def test_tracker_v2_keeps_the_header_when_it_tracks_no_oriented_row(
    tracker: str, confidence: float
) -> None:
    # The row is below the confidence the tracker needs to start a track with
    # its default settings, so the tracker library returns no rows at all.
    instance = block(f"trackers.{tracker}.v2")
    for frame in range(2):
        outputs = run(
            instance,
            image=image(frame),
            detections=oriented(oriented_row(confidence=confidence)),
        )

        assert list(outputs) == OUTPUTS
        for name in OUTPUTS:
            output = outputs[name]
            assert len(output) == 0
            assert is_native_obb(output)
            assert_native_invariants(output)
            assert tracker_ids_of(output) == []
            assert header_of(output)["class_heading"] == CLASS_HEADING
            assert header_of(output)["image_dimensions"] == [300, 400]


@pytest.mark.parametrize("tracker", TRACKERS)
def test_tracker_v2_tracks_every_oriented_row_with_its_own_box(tracker: str) -> None:
    rows = [
        oriented_row(),
        oriented_row(
            cx=90.0,
            cy=60.0,
            width=60.0,
            height=30.0,
            degrees=-20.0,
            confidence=0.8,
            class_id=1,
            class_name="pallet",
            detection_id="pallet-1",
        ),
    ]
    source = oriented(*rows)
    instance = block(f"trackers.{tracker}.v2")
    outputs = None
    for frame in range(CONFIRMATION_FRAMES):
        outputs = run(instance, image=image(frame), detections=oriented(*rows))

    tracked = outputs["tracked_detections"]
    assert_native_invariants(tracked)
    assert sorted(str(v) for v in rows_of(tracked, "detection_id")) == [
        "forklift-0",
        "pallet-1",
    ]
    assert len(set(tracker_ids_of(tracked))) == 2
    order = [
        [str(v) for v in rows_of(source, "detection_id")].index(str(detection_id))
        for detection_id in rows_of(tracked, "detection_id")
    ]
    np.testing.assert_allclose(
        native_corners(tracked), native_corners(source)[order], atol=1e-9
    )
    assert [bool(v) for v in rows_of(tracked, "heading")] == [
        [True, False][index] for index in order
    ]


@pytest.mark.parametrize("tracker", TRACKERS)
def test_tracker_v2_associates_oriented_boxes_on_their_upright_bounds(
    tracker: str,
) -> None:
    # A thin box turns by 90 degrees in place. Its upright bounds do not change
    # (the two boxes themselves barely overlap), so the track keeps its id.
    def thin(degrees: float) -> typing.Any:
        return oriented(oriented_row(width=120.0, height=10.0, degrees=degrees))

    np.testing.assert_allclose(xyxy_of(thin(45.0)), xyxy_of(thin(-45.0)), atol=1e-9)
    instance = block(f"trackers.{tracker}.v2")
    ids = []
    for frame in range(2 * CONFIRMATION_FRAMES):
        detections = thin(45.0 if frame < CONFIRMATION_FRAMES else -45.0)
        outputs = run(instance, image=image(frame), detections=detections)
        assert_native_invariants(outputs["tracked_detections"])
        ids.append(tracker_ids_of(outputs["tracked_detections"]))

    assert len(ids[CONFIRMATION_FRAMES - 1]) == 1
    assert all(frame_ids == ids[CONFIRMATION_FRAMES - 1] for frame_ids in ids[2:])
    # The row that comes out after the turn is the turned box.
    np.testing.assert_allclose(
        native_corners(outputs["tracked_detections"]),
        native_corners(thin(-45.0)),
        atol=1e-9,
    )


@pytest.mark.parametrize("tracker", TRACKERS)
def test_tracker_v2_manifest(tracker: str) -> None:
    instance = block(f"trackers.{tracker}.v2")
    manifest = instance.get_manifest()
    previous = block(f"trackers.{tracker}.v1").get_manifest()

    assert typing.get_args(manifest.model_fields["type"].annotation) == (
        f"roboflow_core/trackers_{tracker}@v2",
    )
    assert typing.get_args(previous.model_fields["type"].annotation) == (
        f"roboflow_core/trackers_{tracker}@v1",
    )
    assert manifest.model_config["json_schema_extra"]["version"] == "v2"
    assert input_kind_names(manifest) == UPRIGHT_KINDS + [ORIENTED_KIND]
    # The previous version still accepts and declares what it did.
    assert input_kind_names(previous) == UPRIGHT_KINDS
    outputs = manifest.describe_outputs()
    assert [output.name for output in outputs] == OUTPUTS
    for output in outputs:
        assert kind_names(output.kind) == UPRIGHT_KINDS + [ORIENTED_KIND]
    for output in previous.describe_outputs():
        assert kind_names(output.kind) == UPRIGHT_KINDS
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
    assert type(instance) in loader.load_blocks()
    assert type(block(f"trackers.{tracker}.v1")) in loader.load_blocks()


@pytest.mark.parametrize("tracker", TRACKERS)
def test_tracker_v2_in_a_workflow_with_oriented_input(tracker: str) -> None:
    workflow = {
        "version": "1.0",
        "inputs": ORIENTED_WORKFLOW_INPUTS,
        "steps": [
            {
                "type": f"roboflow_core/trackers_{tracker}@v2",
                "name": "tracker",
                "image": "$inputs.image",
                "detections": "$inputs.predictions",
            }
        ]
        + [
            tracker_ids_step(f"{name}_ids", f"$steps.tracker.{name}")
            for name in OUTPUTS
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": name,
                "selector": f"$steps.tracker.{name}",
            }
            for name in OUTPUTS
        ]
        + [
            {
                "type": "JsonField",
                "name": f"{name}_ids",
                "selector": f"$steps.{name}_ids.output",
            }
            for name in OUTPUTS
        ],
    }
    payload = oriented_response(oriented_row())

    serialized, carriers = [], []
    for serialize, results in ((True, serialized), (False, carriers)):
        engine = ExecutionEngine.init(workflow_definition=workflow)
        try:
            for frame in range(CONFIRMATION_FRAMES + 2):
                predictions = payload
                if frame == CONFIRMATION_FRAMES:
                    predictions = oriented_response()
                results.append(run_workflow(engine, predictions, serialize=serialize))
        finally:
            engine.close()

    # Inside the workflow the tracked row carries its tracker id.
    tracked = carriers[CONFIRMATION_FRAMES - 1]["tracked_detections"]
    assert_native_invariants(tracked)
    assert len(tracker_ids_of(tracked)) == 1
    np.testing.assert_allclose(native_corners(tracked), [TILTED_CORNERS], atol=1e-6)
    for frame in carriers:
        for name in OUTPUTS:
            assert_native_invariants(frame[name])
            # The id step reports the tracker ids the output holds.
            assert frame[f"{name}_ids"] == tracker_ids_of(frame[name])
    # The Workflow JSON states the tracker id of every row: the id that the
    # blocks inside the same run see.
    for frame in serialized:
        for name in OUTPUTS:
            assert serialized_tracker_ids(frame[name]) == frame[f"{name}_ids"]
    first = next(frame for frame in serialized if frame["tracked_detections_ids"])
    assert len(first["tracked_detections_ids"]) == 1
    assert first["new_instances_ids"] == first["tracked_detections_ids"]
    assert any(
        frame["already_seen_instances_ids"] == first["new_instances_ids"]
        for frame in serialized
    )
    # Apart from the tracker id, the serialized output is the oriented
    # prediction that went in.
    result = serialized[CONFIRMATION_FRAMES - 1]["tracked_detections"]
    assert result["task_type"] == "oriented-object-detection"
    assert result["image"] == {"height": 300, "width": 400}
    assert result["class_heading"] == CLASS_HEADING
    assert len(result["predictions"]) == 1
    row = result["predictions"][0]
    assert row["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["detection_id"] == "forklift-0"
    assert row["confidence"] == pytest.approx(0.9)
    # The frame without detections serializes as an empty oriented prediction.
    for name in OUTPUTS:
        empty = serialized[CONFIRMATION_FRAMES][name]
        assert empty["task_type"] == "oriented-object-detection"
        assert empty["predictions"] == []
        assert empty["class_heading"] == CLASS_HEADING
        assert empty["image"] == {"height": 300, "width": 400}


@pytest.mark.parametrize("tracker", TRACKERS)
def test_oriented_tracking_chain_in_a_workflow(tracker: str) -> None:
    # Oriented detections -> Detections Filter -> tracker v2 -> Detections
    # Stabilizer v3 -> Track Class Lock v2 -> Workflow JSON.
    workflow = {
        "version": "1.0",
        "inputs": ORIENTED_WORKFLOW_INPUTS,
        "steps": [
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "filter",
                "predictions": "$inputs.predictions",
                "operations": [
                    {
                        "type": "DetectionsFilter",
                        "filter_operation": {
                            "type": "StatementGroup",
                            "operator": "and",
                            "statements": [
                                {
                                    "type": "BinaryStatement",
                                    "negate": False,
                                    "left_operand": {
                                        "type": "DynamicOperand",
                                        "operand_name": "_",
                                        "operations": [
                                            {
                                                "type": "ExtractDetectionProperty",
                                                "property_name": "confidence",
                                            }
                                        ],
                                    },
                                    "comparator": {"type": "(Number) >="},
                                    "right_operand": {
                                        "type": "StaticOperand",
                                        "value": 0.5,
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
            {
                "type": f"roboflow_core/trackers_{tracker}@v2",
                "name": "tracker",
                "image": "$inputs.image",
                "detections": "$steps.filter.predictions",
            },
            {
                "type": "roboflow_core/stabilize_detections@v3",
                "name": "stabilizer",
                "image": "$inputs.image",
                "detections": "$steps.tracker.tracked_detections",
            },
            {
                "type": "roboflow_core/track_class_lock@v2",
                "name": "lock",
                "image": "$inputs.image",
                "detections": "$steps.stabilizer.tracked_detections",
                "min_votes": 2,
                "lead_margin": 1,
                "vote_confidence": 0.5,
            },
            tracker_ids_step("tracker_ids", "$steps.tracker.tracked_detections"),
            tracker_ids_step("stabilizer_ids", "$steps.stabilizer.tracked_detections"),
            tracker_ids_step("lock_ids", "$steps.lock.tracked_detections"),
        ],
        "outputs": [
            {"type": "JsonField", "name": name, "selector": selector}
            for name, selector in [
                ("tracked", "$steps.tracker.tracked_detections"),
                ("stabilized", "$steps.stabilizer.tracked_detections"),
                ("result", "$steps.lock.tracked_detections"),
                ("tracker_ids", "$steps.tracker_ids.output"),
                ("stabilizer_ids", "$steps.stabilizer_ids.output"),
                ("lock_ids", "$steps.lock_ids.output"),
            ]
        ],
    }
    id_outputs = [
        ("tracked", "tracker_ids"),
        ("stabilized", "stabilizer_ids"),
        ("result", "lock_ids"),
    ]
    weak_pallet = oriented_row(
        cx=90.0,
        cy=60.0,
        width=60.0,
        height=30.0,
        confidence=0.3,
        class_id=1,
        class_name="pallet",
        detection_id="pallet-1",
    )
    # The forklift stands still for four frames, so every tracker confirms it
    # and the class locks. Then the detector calls it a "truck", 10 px to the
    # right, and then finds nothing. The weak pallet is filtered out on every
    # frame.
    payloads = [oriented_response(oriented_row(), weak_pallet)] * 4 + [
        oriented_response(
            oriented_row(
                cx=210.0,
                confidence=0.6,
                class_id=2,
                class_name="truck",
                detection_id="truck-0",
            ),
            weak_pallet,
        ),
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
        for output, ids in id_outputs:
            assert_native_invariants(frame[output])
            # The id step reports the tracker ids the output holds.
            assert frame[ids] == tracker_ids_of(frame[output])
    # After the tracker, the stabilizer and the class lock, the Workflow JSON
    # states the tracker id of every row: the id that the blocks inside the
    # same run see.
    for frame in serialized_frames:
        for output, ids in id_outputs:
            assert serialized_tracker_ids(frame[output]) == frame[ids]
    for _, ids in id_outputs:
        assert len(serialized_frames[4][ids]) == 1
        assert serialized_frames[4][ids] == serialized_frames[3][ids]
    for result in serialized:
        assert result["task_type"] == "oriented-object-detection"
        assert result["image"] == {"height": 300, "width": 400}
    assert [len(result["predictions"]) for result in serialized[2:]] == [1, 1, 1, 1]
    # Frame 4: the box is smoothed (0.2 * 210 + 0.8 * 200) and carries the
    # locked class; it keeps its size, its angle and its front.
    row = serialized[4]["predictions"][0]
    assert row["obb"] == pytest.approx([202.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["detection_id"] == "truck-0"
    # Frame 5: the stabilizer restores the missing box; the lock still holds.
    restored = serialized[5]["predictions"][0]
    assert restored["obb"][1:] == pytest.approx([150.0, 120.0, 40.0, np.pi / 6])
    assert (restored["class"], restored["heading"]) == ("forklift", True)
    assert len(tracker_ids_of(carriers[5])) == 1
    assert tracker_ids_of(carriers[5]) == tracker_ids_of(carriers[4])
    # The restored box keeps the tracker id in the Workflow JSON; the tracker
    # itself has no row on that frame.
    assert serialized_frames[5]["tracker_ids"] == []
    assert restored["tracker_id"] == row["tracker_id"]
