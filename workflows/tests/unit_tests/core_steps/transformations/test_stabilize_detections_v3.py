"""Detections Stabilizer v3: oriented detections are stabilized on their corners.

Every test runs in the representation of the test process: NumPy mode loads
``v3.py``, tensor mode loads ``v3_tensor.py``.
"""

import typing
from copy import deepcopy

import numpy as np
import pytest
from roboflow_workflows.core_steps import loader
from roboflow_workflows.core_steps.common.oriented import (
    is_native_obb,
    native_corners,
    native_obb_from_inference,
    serialise_native_obb,
)
from roboflow_workflows.core_steps.common.oriented_geometry import corners_to_xyxy
from roboflow_workflows.errors import StepExecutionError
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants
from tests.unit_tests.core_steps._oriented_tracking_helpers import (
    CLASS_HEADING,
    ORIENTED_WORKFLOW_INPUTS,
    TENSOR,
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
    quadrilateral_row,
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
    "transformations.stabilize_detections.v2",
    "transformations.stabilize_detections.v3",
)
OUTPUT = "tracked_detections"
PALLET = dict(
    cx=90.0,
    cy=60.0,
    width=60.0,
    height=30.0,
    degrees=-20.0,
    confidence=0.8,
    class_id=1,
    class_name="pallet",
    detection_id="pallet-1",
)
# A rename in an earlier step gives a row a new class name; the row keeps its
# front. The class table of a renamed frame has no entry for the old name of
# its rows, and none for a new name that no row of the frame holds.
VEHICLE_HAS_A_FRONT = {"pallet": False, "truck": True, "vehicle": True}
VEHICLE_HAS_NO_FRONT = {"forklift": True, "truck": True, "vehicle": False}
STABILIZER_WORKFLOW = {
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
            "type": "roboflow_core/stabilize_detections@v3",
            "name": "stabilizer",
            "image": "$inputs.image",
            "detections": "$steps.tracker.tracked_detections",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "result",
            "selector": "$steps.stabilizer.tracked_detections",
        }
    ],
}


def _renamed(name: str, **changes: typing.Union[float, int, str]) -> dict:
    """An oriented row after a rename to ``name``; it keeps its front."""
    return dict(oriented_row(**changes), **{"class": name})


def _stabilize(path: str, frames: list, **parameters: typing.Any) -> list:
    instance = block(path)
    return [
        run(
            instance, image=image(frame), detections=deepcopy(detections), **parameters
        )[OUTPUT]
        for frame, detections in enumerate(frames)
    ]


def _upright_frames(kind: str) -> list:
    """Nine frames: track 2 is hidden twice, track 3 comes late, one frame is empty."""
    frames = []
    for frame in range(9):
        boxes, names, ids = [[10.0 + 7 * frame, 10.0, 60.0 + 7 * frame, 50.0]], [], [1]
        names.append("forklift")
        if frame not in (3, 4) and frame < 7:
            boxes.append([200.0, 100.0 + 5 * frame, 260.0 + frame, 150.0 + 5 * frame])
            names.append("pallet")
            ids.append(2)
        if 2 <= frame < 7:
            boxes.append([300.0 - 4 * frame, 200.0, 360.0 - 4 * frame, 260.0])
            names.append("truck")
            ids.append(3)
        if frame == 6:
            boxes, names, ids = [], [], []
        frames.append(upright(boxes, class_names=names, tracker_ids=ids, kind=kind))
    return frames


@pytest.mark.parametrize("kind", ["object_detection", "instance_segmentation"])
@pytest.mark.parametrize("parameters", [{}, {"bbox_smoothing_coefficient": 0.6}])
def test_stabilizer_v3_matches_v2_for_upright_input(
    kind: str, parameters: dict
) -> None:
    frames = _upright_frames(kind)

    previous = _stabilize(PREVIOUS, frames, **parameters)
    current = _stabilize(CURRENT, frames, **parameters)

    # The scenario restores hidden tracks (frames 3, 4, 6, 7 and 8) and drops
    # track 2 once it stays hidden (frame 7).
    counts = [len(tracker_ids_of(output)) for output in current]
    assert counts == [2, 2, 3, 3, 3, 3, 3, 2, 2]
    assert differences(previous, current) == []


def test_stabilizer_v3_matches_v2_for_an_untracked_empty_upright_input() -> None:
    frames = [upright([]), upright([[10.0, 10.0, 60.0, 50.0]], tracker_ids=[1])]

    previous = _stabilize(PREVIOUS, frames)
    current = _stabilize(CURRENT, frames)

    assert differences(previous, current) == []


def test_stabilizer_v3_keeps_oriented_state_apart_from_upright_state() -> None:
    upright_frames = _upright_frames("object_detection")[:4]
    # The oriented frames use the tracker ids of the upright ones, on the same
    # video. The upright results must not notice them.
    oriented_frame = oriented(oriented_row(), tracker_ids=[1])
    mixed = [oriented_frame, upright_frames[0], oriented_frame] + upright_frames[1:]

    alone = _stabilize(PREVIOUS, upright_frames)
    instance = block(CURRENT)
    with_oriented = [
        run(instance, image=image(0), detections=deepcopy(detections))[OUTPUT]
        for detections in mixed
    ]

    assert differences(alone, [with_oriented[1]] + with_oriented[3:]) == []
    assert_native_invariants(with_oriented[0])
    assert_native_invariants(with_oriented[2])


def test_stabilizer_v3_smooths_and_restores_the_tilted_box_on_its_corners() -> None:
    # 120x40 box at 30 degrees: seen at x = 200, seen at x = 210, then missing
    # twice. alpha is 0.2 (the default).
    instance = block(CURRENT)
    frames = [
        oriented(oriented_row(), tracker_ids=[7]),
        oriented(oriented_row(cx=210.0), tracker_ids=[7]),
        oriented(),
        oriented(),
    ]
    outputs = []
    for frame, detections in enumerate(frames):
        untouched = deepcopy(detections)
        outputs.append(run(instance, image=image(frame), detections=detections)[OUTPUT])
        # The block does not write into its input.
        assert differences(detections, untouched) == []
        assert_native_invariants(outputs[-1])

    # Frame 0: first sight, the box comes out as it went in.
    np.testing.assert_allclose(native_corners(outputs[0]), [TILTED_CORNERS], atol=1e-6)
    np.testing.assert_allclose(xyxy_of(outputs[0]), [TILTED_BOUNDS], atol=1e-5)
    # Frame 1: every corner is 0.2 * current + 0.8 * previous, 2 px to the right.
    np.testing.assert_allclose(
        native_corners(outputs[1]), [TILTED_CORNERS + [2.0, 0.0]], atol=1e-6
    )
    np.testing.assert_allclose(
        xyxy_of(outputs[1]), [TILTED_BOUNDS + [2.0, 0.0, 2.0, 0.0]], atol=1e-5
    )
    # Frame 2: missing. The measured motion is 10 px per frame; the box is the
    # last seen one (at +10) moved by 0.2 * 10, so +12. Size and angle are kept.
    np.testing.assert_allclose(
        native_corners(outputs[2]), [TILTED_CORNERS + [12.0, 0.0]], atol=1e-6
    )
    np.testing.assert_allclose(
        xyxy_of(outputs[2]), [TILTED_BOUNDS + [12.0, 0.0, 12.0, 0.0]], atol=1e-5
    )
    restored = serialise_native_obb(outputs[2])["predictions"][0]
    assert restored["obb"] == pytest.approx([212.0, 150.0, 120.0, 40.0, np.pi / 6])
    for output in outputs[:3]:
        assert tracker_ids_of(output) == [7]
        assert [bool(value) for value in rows_of(output, "heading")] == [True]
        assert [str(value) for value in rows_of(output, "class_name")] == ["forklift"]
        assert [str(v) for v in rows_of(output, "detection_id")] == ["forklift-0"]
        assert header_of(output)["class_heading"] == CLASS_HEADING
    # Frame 3: one measurement keeps a missing track for one frame only. The
    # empty output is still an oriented prediction.
    assert len(outputs[3]) == 0
    assert is_native_obb(outputs[3])
    assert tracker_ids_of(outputs[3]) == []
    assert header_of(outputs[3])["class_heading"] == CLASS_HEADING
    assert header_of(outputs[3])["image_dimensions"] == [300, 400]


def test_stabilizer_v3_keeps_the_header_of_an_empty_oriented_prediction() -> None:
    # An empty prediction on the first frame: no state, no tracker ids.
    output = run(block(CURRENT), image=image(), detections=oriented())[OUTPUT]

    assert len(output) == 0
    assert is_native_obb(output)
    assert_native_invariants(output)
    assert native_corners(output).shape == (0, 4, 2)
    assert header_of(output)["class_heading"] == CLASS_HEADING
    assert header_of(output)["image_dimensions"] == [300, 400]


def test_stabilizer_v3_bounds_match_v2_bounds_for_a_box_that_does_not_turn() -> None:
    # For a box that only moves, blending its corners and blending its upright
    # bounds give the same bounds. v2 on the bounds is the reference.
    def positions(frame: int) -> dict:
        return oriented_row(cx=200.0 + 9 * frame, cy=150.0 - 4 * frame)

    oriented_frames, upright_frames = [], []
    for frame in range(8):
        seen = frame not in (3, 4, 7)
        tilted = oriented(positions(frame), tracker_ids=[7]) if seen else oriented()
        oriented_frames.append(tilted)
        bounds = xyxy_of(oriented(positions(frame))).tolist()
        upright_frames.append(
            upright(bounds, tracker_ids=[7]) if seen else upright([], tracker_ids=[])
        )

    current = _stabilize(CURRENT, oriented_frames)
    reference = _stabilize(PREVIOUS, upright_frames)

    assert [len(output) for output in current] == [1, 1, 1, 1, 1, 1, 1, 1]
    for output, expected in zip(current, reference):
        assert_native_invariants(output)
        assert tracker_ids_of(output) == tracker_ids_of(expected)
        np.testing.assert_allclose(xyxy_of(output), xyxy_of(expected), atol=1e-3)


def test_stabilizer_v3_blends_a_turn_corner_by_corner() -> None:
    # 120x40 at (200, 150): upright, then turned by 90 degrees. alpha = 0.5
    # gives the midpoints of matching corners:
    #   (140,130)+(220, 90) -> (180,110)    (260,130)+(220,210) -> (240,170)
    #   (260,170)+(180,210) -> (220,190)    (140,170)+(180, 90) -> (160,130)
    # That is a rectangle at 45 degrees with sides 60*sqrt(2) and 20*sqrt(2).
    frames = [
        oriented(oriented_row(degrees=0.0), tracker_ids=[7]),
        oriented(oriented_row(degrees=90.0), tracker_ids=[7]),
    ]

    output = _stabilize(CURRENT, frames, bbox_smoothing_coefficient=0.5)[-1]

    assert_native_invariants(output)
    np.testing.assert_allclose(
        native_corners(output),
        [[[180.0, 110.0], [240.0, 170.0], [220.0, 190.0], [160.0, 130.0]]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        xyxy_of(output), [[160.0, 110.0, 240.0, 190.0]], atol=1e-5
    )
    row = serialise_native_obb(output)["predictions"][0]
    assert row["obb"] == pytest.approx(
        [200.0, 150.0, 60 * np.sqrt(2), 20 * np.sqrt(2), np.pi / 4]
    )


def test_stabilizer_v3_keeps_the_current_box_when_the_blend_is_not_a_box() -> None:
    # 120x40 at (200, 150), four times at 0 degrees and then turned by half a
    # turn: every corner moves to the opposite corner. alpha = 0.5 gives the
    # midpoint of opposite corners, (200, 150), four times. That is a point,
    # not a box, so the box of the current frame comes out.
    frames = [oriented(oriented_row(degrees=0.0), tracker_ids=[7])] * 4
    frames.append(oriented(oriented_row(degrees=180.0), tracker_ids=[7]))

    output = _stabilize(CURRENT, frames, bbox_smoothing_coefficient=0.5)[-1]

    assert_native_invariants(output)
    np.testing.assert_array_equal(native_corners(output), native_corners(frames[-1]))
    np.testing.assert_allclose(
        native_corners(output),
        [[[260.0, 170.0], [140.0, 170.0], [140.0, 130.0], [260.0, 130.0]]],
        atol=1e-9,
    )
    assert tracker_ids_of(output) == [7]
    row = serialise_native_obb(output)["predictions"][0]
    assert row["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.pi])


def test_stabilizer_v3_reports_a_parallelogram_as_a_quadrilateral() -> None:
    # The same footprint, reported as 120x40 at 0 degrees and then as 40x120 at
    # 90 degrees: the corner order shifts by one. alpha = 0.5 gives the
    # midpoints of the four sides, a diamond. It is not a rectangle, so it
    # serializes as a quadrilateral.
    frames = [
        oriented(oriented_row(degrees=0.0), tracker_ids=[7]),
        oriented(oriented_row(width=40.0, height=120.0, degrees=90.0), tracker_ids=[7]),
    ]
    np.testing.assert_allclose(
        native_corners(frames[1]),
        [[[260.0, 130.0], [260.0, 170.0], [140.0, 170.0], [140.0, 130.0]]],
        atol=1e-9,
    )

    output = _stabilize(CURRENT, frames, bbox_smoothing_coefficient=0.5)[-1]

    assert_native_invariants(output)
    diamond = [[200.0, 130.0], [260.0, 150.0], [200.0, 170.0], [140.0, 150.0]]
    np.testing.assert_allclose(native_corners(output), [diamond], atol=1e-6)
    np.testing.assert_allclose(
        xyxy_of(output), [[140.0, 130.0, 260.0, 170.0]], atol=1e-5
    )
    row = serialise_native_obb(output)["predictions"][0]
    assert row["geometry_type"] == "quadrilateral"
    np.testing.assert_allclose(row["corners"], diamond, atol=1e-6)


def test_stabilizer_v3_blends_and_moves_a_quadrilateral_corner_by_corner() -> None:
    # A box that is not a rectangle (after a perspective warp), moved by
    # (10, 5) and then missing. alpha is 0.2.
    quadrilateral = np.array(
        [[100.0, 80.0], [220.0, 90.0], [230.0, 150.0], [90.0, 140.0]]
    )
    frames = [
        oriented(quadrilateral_row(quadrilateral.tolist()), tracker_ids=[7]),
        oriented(
            quadrilateral_row((quadrilateral + [10.0, 5.0]).tolist()), tracker_ids=[7]
        ),
        oriented(),
    ]

    outputs = _stabilize(CURRENT, frames)

    for output, shift in zip(outputs, ([0.0, 0.0], [2.0, 1.0], [12.0, 6.0])):
        assert_native_invariants(output)
        np.testing.assert_allclose(
            native_corners(output), [quadrilateral + shift], atol=1e-6
        )
        np.testing.assert_allclose(
            xyxy_of(output), corners_to_xyxy(native_corners(output)), atol=1e-5
        )
        row = serialise_native_obb(output)["predictions"][0]
        assert row["geometry_type"] == "quadrilateral"


def test_stabilizer_v3_puts_a_restored_row_into_the_frame_of_the_current_prediction() -> (
    None
):
    # Two tracks; the pallet is missing on frame 2, where the prediction's class
    # table names the forklift only. The restored pallet row comes after the
    # rows of the current frame and brings its class into the class table.
    frames = [
        oriented(oriented_row(), oriented_row(**PALLET), tracker_ids=[1, 2]),
        oriented(
            oriented_row(cx=203.0),
            oriented_row(**dict(PALLET, cx=95.0)),
            tracker_ids=[1, 2],
        ),
        oriented(
            oriented_row(cx=206.0), tracker_ids=[1], class_heading={"forklift": True}
        ),
    ]
    pallet_corners = native_corners(oriented(oriented_row(**PALLET)))[0]

    outputs = _stabilize(CURRENT, frames)

    output = outputs[-1]
    assert_native_invariants(output)
    assert tracker_ids_of(output) == [1, 2]
    assert [str(v) for v in rows_of(output, "class_name")] == ["forklift", "pallet"]
    assert [bool(v) for v in rows_of(output, "heading")] == [True, False]
    assert [str(v) for v in rows_of(output, "detection_id")] == [
        "forklift-0",
        "pallet-1",
    ]
    assert header_of(output)["class_heading"] == {"forklift": True, "pallet": False}
    # Forklift: 0.2 * (+6) + 0.8 * (+3). Pallet: last seen at +5, moved by 0.2 * 5.
    np.testing.assert_allclose(
        native_corners(output),
        [TILTED_CORNERS + [3.6, 0.0], pallet_corners + [6.0, 0.0]],
        atol=1e-6,
    )
    if hasattr(output, "image_metadata"):
        assert output.image_metadata["class_names"] == {0: "forklift", 1: "pallet"}


def test_stabilizer_v3_omits_a_restored_row_that_contradicts_the_class_table_of_the_frame() -> (
    None
):
    # Track 7 is a "vehicle" with a front, seen at x = 200 and x = 210. Then it
    # is missing, and the class table of that frame says that "vehicle" has no
    # front: once with no detections, once with such a "vehicle" on track 8.
    seen = [
        oriented(
            _renamed("vehicle", cx=cx),
            tracker_ids=[7],
            class_heading=VEHICLE_HAS_A_FRONT,
        )
        for cx in (200.0, 210.0)
    ]
    other = _renamed("vehicle", **dict(PALLET, cx=300.0))
    for missing, tracker_ids in (
        (oriented(class_heading=VEHICLE_HAS_NO_FRONT), []),
        (oriented(other, tracker_ids=[8], class_heading=VEHICLE_HAS_NO_FRONT), [8]),
    ):
        untouched = deepcopy(missing)

        output = _stabilize(CURRENT, seen + [missing])[-1]

        # The output is the current frame: the "vehicle" with a front is not
        # restored into it.
        assert_native_invariants(output)
        assert is_native_obb(output)
        assert tracker_ids_of(output) == tracker_ids
        assert header_of(output)["class_heading"] == VEHICLE_HAS_NO_FRONT
        np.testing.assert_allclose(
            native_corners(output), native_corners(untouched), atol=1e-9
        )
        serialized = serialise_native_obb(output)
        assert [row["detection_id"] for row in serialized["predictions"]] == [
            "pallet-1"
        ] * len(tracker_ids)

    # The same missing frame with a class table that does not contradict the
    # row: the row is restored and brings its class into the class table.
    output = _stabilize(CURRENT, seen + [oriented(class_heading={"load": False})])[-1]
    assert_native_invariants(output)
    assert tracker_ids_of(output) == [7]
    assert header_of(output)["class_heading"] == {"load": False, "vehicle": True}


def test_stabilizer_v3_moves_an_omitted_row_on_as_a_restored_one() -> None:
    # Track 7 moves 10 px per frame for four frames and is then missing twice.
    # On the first missing frame the class table says that "vehicle" has no
    # front (the row is omitted) or does not say it (the row is restored).
    seen = [
        oriented(
            _renamed("vehicle", cx=200.0 + 10.0 * frame),
            tracker_ids=[7],
            class_heading=VEHICLE_HAS_A_FRONT,
        )
        for frame in range(4)
    ]
    last = oriented(class_heading=VEHICLE_HAS_A_FRONT)

    omitted = _stabilize(
        CURRENT, seen + [oriented(class_heading=VEHICLE_HAS_NO_FRONT), last]
    )
    restored = _stabilize(
        CURRENT, seen + [oriented(class_heading={"truck": True}), last]
    )

    assert len(omitted[4]) == 0 and tracker_ids_of(restored[4]) == [7]
    # On the second missing frame the row is restored in the same place.
    assert tracker_ids_of(omitted[5]) == [7]
    assert_native_invariants(omitted[5])
    assert differences(omitted[5], restored[5]) == []
    restored_x = [
        serialise_native_obb(o)["predictions"][0]["obb"][0] for o in restored[4:]
    ]
    assert 230.0 < restored_x[0] < restored_x[1]


def test_stabilizer_v3_omits_the_later_of_two_restored_rows_that_contradict_each_other() -> (
    None
):
    # Track 1 is a "vehicle" with a front for four frames. Then it is missing,
    # and track 2 is a "vehicle" without a front for two frames. On the last
    # frame both are missing and the class table does not list "vehicle".
    frames = [
        oriented(
            _renamed("vehicle", cx=200.0 + 3.0 * frame),
            tracker_ids=[1],
            class_heading=VEHICLE_HAS_A_FRONT,
        )
        for frame in range(4)
    ] + [
        oriented(
            _renamed("vehicle", **dict(PALLET, cx=90.0 + 3.0 * frame)),
            tracker_ids=[2],
            class_heading=VEHICLE_HAS_NO_FRONT,
        )
        for frame in range(2)
    ]
    frames.append(oriented(class_heading={"truck": True}))

    outputs = _stabilize(CURRENT, frames)

    for output in outputs:
        assert_native_invariants(output)
    # Frames 4 and 5: track 1 would contradict the class table of track 2.
    assert [tracker_ids_of(output) for output in outputs[4:6]] == [[2], [2]]
    # Frame 6: track 1 is restored first and states the front of "vehicle";
    # track 2 contradicts it.
    assert tracker_ids_of(outputs[6]) == [1]
    assert [bool(v) for v in rows_of(outputs[6], "heading")] == [True]
    assert header_of(outputs[6])["class_heading"] == {"truck": True, "vehicle": True}


def test_stabilizer_v3_requires_tracker_ids_on_oriented_detections() -> None:
    with pytest.raises(ValueError, match="tracker_id not initialized"):
        run(block(CURRENT), image=image(), detections=oriented(oriented_row()))


def _tracked_row(
    tracker_id: typing.Optional[int], **changes: typing.Union[float, int, str]
) -> dict:
    """An oriented row as the Workflow JSON states it; ``None`` is a row without an id."""
    row = oriented_row(**changes)
    return row if tracker_id is None else dict(row, tracker_id=tracker_id)


def _partly_tracked_rows(tracker_ids: tuple, shift: float = 0.0) -> list:
    """Upright 60x40, 90x40, 120x40 px boxes at x = 50, 175, 300 (plus ``shift``)."""
    return [
        _tracked_row(
            tracker_id,
            cx=50.0 + 125.0 * index + shift,
            width=60.0 + 30.0 * index,
            degrees=0.0,
            detection_id=f"forklift-{index}",
        )
        for index, tracker_id in enumerate(tracker_ids)
    ]


@pytest.mark.parametrize("tracker_ids", [(1, None), (None, 2), (1, None, None)])
def test_stabilizer_v3_rejects_oriented_detections_with_a_missing_tracker_id(
    tracker_ids: tuple,
) -> None:
    detections = oriented(*_partly_tracked_rows(tracker_ids))

    with pytest.raises(ValueError, match="tracker_id not initialized"):
        run(block(CURRENT), image=image(), detections=detections)


def test_stabilizer_v3_keeps_its_state_when_it_rejects_an_oriented_frame() -> None:
    # Fully tracked, fully tracked and moved by 10 px, empty, fully tracked.
    valid = [
        oriented(*_partly_tracked_rows((1, 2, 3))),
        oriented(*_partly_tracked_rows((1, 2, 3), shift=10.0)),
        oriented(),
        oriented(*_partly_tracked_rows((1, 2, 3), shift=30.0)),
    ]
    # Tracks 2 and 3 lose their ids and all boxes jump by 40 px.
    invalid = oriented(*_partly_tracked_rows((1, None, None), shift=40.0))

    alone = _stabilize(CURRENT, valid)
    instance = block(CURRENT)
    with_rejected = []
    for frame, detections in enumerate(valid):
        with pytest.raises(ValueError, match="tracker_id not initialized"):
            run(instance, image=image(frame), detections=deepcopy(invalid))
        with_rejected.append(
            run(instance, image=image(frame), detections=deepcopy(detections))[OUTPUT]
        )

    assert differences(alone, with_rejected) == []
    assert [tracker_ids_of(output) for output in alone] == [[1, 2, 3]] * 4
    # Frame 1: 0.2 * 10 px; the three boxes keep their widths.
    assert [row["obb"] for row in serialise_native_obb(alone[1])["predictions"]] == [
        pytest.approx([52.0, 150.0, 60.0, 40.0, 0.0]),
        pytest.approx([177.0, 150.0, 90.0, 40.0, 0.0]),
        pytest.approx([302.0, 150.0, 120.0, 40.0, 0.0]),
    ]


# Optional values of a row, under their keys in the Workflow JSON. A row keeps
# such a value when other rows of the output have none. The source detection of
# a row is its `parent_id`; a row without one states the parent of the image
# frame there.
OPTIONAL_VALUES_OF_A_ROW = [
    ("area_px", 3600.0),
    ("area_converted", 36.0),
    ("time_in_zone", 1.5),
    ("path_deviation", 2.5),
    ("data", "code"),
    ("speed", 2.0),
    ("smoothed_speed", 2.0),
    ("parent_id", "source"),
]
# Values that the Workflow JSON states in every row or in none. The `None` of
# `nearest_target_distance` is a value: "no target".
VALUES_OF_EVERY_ROW_OR_NONE = [
    ("velocity", [2.0, 0.0]),
    ("smoothed_velocity", [2.0, 0.0]),
    ("nearest_target_distance", 10.0),
    ("nearest_target_distance", None),
]
ABSENT = "the row does not state the value"
STABILIZER_ALONE_WORKFLOW = {
    "version": "1.0",
    "inputs": ORIENTED_WORKFLOW_INPUTS,
    "steps": [
        {
            "type": "roboflow_core/stabilize_detections@v3",
            "name": "stabilizer",
            "image": "$inputs.image",
            "detections": "$inputs.predictions",
        }
    ],
    "outputs": STABILIZER_WORKFLOW["outputs"],
}


def _stated(track: int, *, states: typing.Optional[tuple]) -> dict:
    """The optional ``(key, value)`` as a row of ``track`` states it."""
    if states is None:
        return {}

    key, value = states
    # Every row has its own source detection.
    stated = {key: f"{value}-{track}" if key == "parent_id" else value}

    return stated


def _track_row(track: int, *, frame: int, **stated: typing.Any) -> dict:
    """Track 1, 2 or 3 on a frame, as the Workflow JSON states it.

    Upright 60x40, 90x40 and 120x40 px boxes at x = 50, 175 and 300 that move
    2 px per frame.
    """
    row = _tracked_row(
        track,
        cx=-75.0 + 125.0 * track + 2.0 * frame,
        width=30.0 + 30.0 * track,
        degrees=0.0,
        detection_id=f"forklift-{track}",
    )
    row.update(stated)

    return row


def _tracks(
    tracks: tuple, *, frame: int, states: typing.Optional[tuple] = None
) -> typing.Any:
    """The given tracks on a frame; every row states ``states``, a ``(key, value)``."""
    rows = [
        _track_row(track, frame=frame, **_stated(track, states=states))
        for track in tracks
    ]
    detections = oriented(*rows)

    return detections


def _values(serialized: dict, *, key: str) -> list:
    """Read ``key`` of every serialized row; ``ABSENT`` when a row has no such key."""
    values = [row.get(key, ABSENT) for row in serialized["predictions"]]

    return values


@pytest.mark.parametrize("stated_by", ["the restored row", "the current rows"])
@pytest.mark.parametrize(
    "key, value", OPTIONAL_VALUES_OF_A_ROW + VALUES_OF_EVERY_ROW_OR_NONE
)
def test_stabilizer_v3_restores_a_row_whose_optional_values_differ_from_the_current_rows(
    key: str, value: typing.Any, stated_by: str
) -> None:
    # Tracks 1, 2 and 3 move 2 px per frame for four frames. From frame 4 on
    # track 3 is missing and gets restored. The rows of frame 4 state the
    # optional value and the rows of the other frames do not, or the reverse.
    # `uniform` is the same run with a frame 4 that is like the other frames.
    other_frames = (key, value) if stated_by == "the restored row" else None
    frame_4 = None if stated_by == "the restored row" else (key, value)
    seen = [_tracks((1, 2, 3), frame=frame, states=other_frames) for frame in range(4)]
    frame_5 = _tracks((1, 2), frame=5, states=other_frames)

    mixed = _stabilize(
        CURRENT, seen + [_tracks((1, 2), frame=4, states=frame_4), frame_5]
    )
    uniform = _stabilize(
        CURRENT, seen + [_tracks((1, 2), frame=4, states=other_frames), frame_5]
    )

    output = mixed[4]
    # The output can leave the workflow and come back (rule 5 of the check).
    assert_native_invariants(output)
    assert tracker_ids_of(output) == [1, 2, 3]
    # Smoothing and gap filling do not depend on the optional values.
    np.testing.assert_array_equal(native_corners(output), native_corners(uniform[4]))
    np.testing.assert_array_equal(xyxy_of(output), xyxy_of(uniform[4]))
    serialized = serialise_native_obb(output)
    assert [row["detection_id"] for row in serialized["predictions"]] == [
        "forklift-1",
        "forklift-2",
        "forklift-3",
    ]
    assert serialized_tracker_ids(serialized) == [1, 2, 3]
    stating = (3,) if stated_by == "the restored row" else (1, 2)
    if (key, value) in VALUES_OF_EVERY_ROW_OR_NONE:
        # Not every row has the value, so no row states it.
        expected = [ABSENT, ABSENT, ABSENT]
    elif key == "parent_id":
        expected = [
            f"{value}-{track}" if track in stating else "image" for track in (1, 2, 3)
        ]
        assert serialized["frame_parent_id"] == "image"
    else:
        expected = [value if track in stating else ABSENT for track in (1, 2, 3)]
    assert _values(serialized, key=key) == expected
    replayed = serialise_native_obb(native_obb_from_inference(serialized))
    assert _values(replayed, key=key) == expected
    assert serialized_tracker_ids(replayed) == [1, 2, 3]
    # Frame 5 is like the frames before frame 4, and track 3 is restored from
    # the same cached row: the output is that of the run without the frame
    # that differs. The cached row kept its values.
    assert tracker_ids_of(mixed[5]) == [1, 2, 3]
    assert differences(mixed[5], uniform[5]) == []


@pytest.mark.parametrize(
    "key, value", OPTIONAL_VALUES_OF_A_ROW + VALUES_OF_EVERY_ROW_OR_NONE
)
def test_stabilizer_v3_keeps_the_optional_values_that_every_row_states(
    key: str, value: typing.Any
) -> None:
    # The current rows and the restored row state the same optional value.
    states = (key, value)
    frames = [_tracks((1, 2, 3), frame=frame, states=states) for frame in range(4)]
    frames.append(_tracks((1, 2), frame=4, states=states))

    output = _stabilize(CURRENT, frames)[-1]

    assert_native_invariants(output)
    assert tracker_ids_of(output) == [1, 2, 3]
    expected = [_stated(track, states=states)[key] for track in (1, 2, 3)]
    assert _values(serialise_native_obb(output), key=key) == expected


@pytest.mark.parametrize("current_tracks", [(1,), ()])
def test_stabilizer_v3_restores_several_rows_whose_optional_values_differ(
    current_tracks: tuple,
) -> None:
    # Frames 0 to 3: tracks 1, 2 and 3 state an area. Frame 4: tracks 1 and 3
    # state a time in zone; track 2 is restored. Frame 5: tracks 2 and 3 are
    # restored from rows of two different frames; track 1 is seen without
    # optional values, or is restored as well. Every row that was seen before
    # frame 5 states a velocity.
    velocity = {"velocity": [2.0, 0.0]}
    frames = [
        oriented(
            *[
                _track_row(track, frame=frame, area_px=3600.0, **velocity)
                for track in (1, 2, 3)
            ]
        )
        for frame in range(4)
    ]
    frames.append(
        oriented(
            *[
                _track_row(track, frame=4, time_in_zone=1.5, **velocity)
                for track in (1, 3)
            ]
        )
    )
    frames.append(_tracks(current_tracks, frame=5))

    outputs = _stabilize(CURRENT, frames)

    for output in outputs:
        assert_native_invariants(output)
    serialized = serialise_native_obb(outputs[4])
    assert serialized_tracker_ids(serialized) == [1, 3, 2]
    assert _values(serialized, key="area_px") == [ABSENT, ABSENT, 3600.0]
    assert _values(serialized, key="time_in_zone") == [1.5, 1.5, ABSENT]
    assert _values(serialized, key="velocity") == [[2.0, 0.0]] * 3
    serialized = serialise_native_obb(outputs[5])
    assert serialized_tracker_ids(serialized) == [1, 2, 3]
    assert [row["detection_id"] for row in serialized["predictions"]] == [
        "forklift-1",
        "forklift-2",
        "forklift-3",
    ]
    assert _values(serialized, key="area_px") == [ABSENT, 3600.0, ABSENT]
    if current_tracks:
        # The row of the current frame states no velocity, so no row does.
        assert _values(serialized, key="time_in_zone") == [ABSENT, ABSENT, 1.5]
        assert _values(serialized, key="velocity") == [ABSENT, ABSENT, ABSENT]
    else:
        # All three rows are restored and all of them state a velocity.
        assert _values(serialized, key="time_in_zone") == [1.5, ABSENT, 1.5]
        assert _values(serialized, key="velocity") == [[2.0, 0.0]] * 3
    replayed = serialise_native_obb(native_obb_from_inference(serialized))
    for key in ("area_px", "time_in_zone", "velocity", "tracker_id"):
        assert _values(replayed, key=key) == _values(serialized, key=key)


def test_stabilizer_v3_does_not_change_its_input_or_its_cached_rows_when_optional_values_differ() -> (
    None
):
    # Tracks 1 and 2 state an area, a velocity and a source detection for four
    # frames. On frame 4 track 1 states none of them and track 2 is restored.
    instance = block(CURRENT)
    for frame in range(4):
        rows = [
            _track_row(
                track,
                frame=frame,
                area_px=3600.0,
                velocity=[2.0, 0.0],
                parent_id=f"source-{track}",
            )
            for track in (1, 2)
        ]
        run(instance, image=image(frame), detections=oriented(*rows))
    cached = instance._batch_of_last_known_oriented["video"]
    cached_row = cached[2][0]
    cached_row_before = deepcopy(cached_row)
    detections = _tracks((1,), frame=4)
    untouched = deepcopy(detections)

    output = run(instance, image=image(4), detections=detections)[OUTPUT]

    serialized = serialise_native_obb(output)
    assert serialized_tracker_ids(serialized) == [1, 2]
    assert _values(serialized, key="area_px") == [ABSENT, 3600.0]
    assert _values(serialized, key="velocity") == [ABSENT, ABSENT]
    assert _values(serialized, key="parent_id") == ["image", "source-2"]
    assert differences(detections, untouched) == []
    # The restored row is still the cached one, with every value it had.
    assert cached[2][0] is cached_row
    assert differences(cached_row, cached_row_before) == []
    row = serialise_native_obb(cached_row)["predictions"][0]
    assert (row["area_px"], row["velocity"]) == (3600.0, [2.0, 0.0])
    # The row of the current frame is cached as it came in.
    row = serialise_native_obb(cached[1][0])["predictions"][0]
    assert "area_px" not in row and "velocity" not in row


@pytest.mark.skipif(
    not TENSOR, reason="a NumPy column states a velocity in every row or in none"
)
def test_stabilizer_v3_states_a_velocity_in_no_row_when_a_row_of_the_frame_has_none() -> (
    None
):
    # Tensor rows hold their optional values one by one, so one frame can state
    # a velocity in some rows only (the tensor Detections Combine v1 emits such
    # a frame). The Workflow JSON of such a frame could not be read again.
    detections = _tracks((1, 2), frame=0)
    detections.bboxes_metadata[0]["velocity"] = [2.0, 0.0]
    detections.bboxes_metadata[0]["area_px"] = 3600.0
    untouched = deepcopy(detections)

    output = run(block(CURRENT), image=image(), detections=detections)[OUTPUT]

    assert_native_invariants(output)
    serialized = serialise_native_obb(output)
    assert _values(serialized, key="velocity") == [ABSENT, ABSENT]
    assert _values(serialized, key="area_px") == [3600.0, ABSENT]
    assert differences(detections, untouched) == []


def test_stabilizer_v3_rejects_a_missing_tracker_id_between_frames_whose_optional_values_differ() -> (
    None
):
    # Four frames with an area and a velocity, then two frames where track 2
    # is restored beside a row without them.
    valid = [
        oriented(
            *[
                _track_row(track, frame=frame, area_px=3600.0, velocity=[2.0, 0.0])
                for track in (1, 2)
            ]
        )
        for frame in range(4)
    ] + [_tracks((1,), frame=4), _tracks((1,), frame=5)]
    # Track 2 comes back without its id, with another optional value.
    invalid = oriented(
        _track_row(1, frame=6, speed=2.0),
        _track_row(2, frame=6, speed=2.0, tracker_id=None),
    )

    alone = _stabilize(CURRENT, valid)
    instance = block(CURRENT)
    with_rejected = []
    for frame, detections in enumerate(valid):
        with pytest.raises(ValueError, match="tracker_id not initialized"):
            run(instance, image=image(frame), detections=deepcopy(invalid))
        with_rejected.append(
            run(instance, image=image(frame), detections=deepcopy(detections))[OUTPUT]
        )

    assert differences(alone, with_rejected) == []
    assert [tracker_ids_of(output) for output in alone] == [[1, 2]] * 6


def test_stabilizer_v3_manifest() -> None:
    instance = block(CURRENT)
    manifest = instance.get_manifest()
    previous = block(PREVIOUS).get_manifest()
    upright_kinds = ["object_detection_prediction", "instance_segmentation_prediction"]
    oriented_kind = "oriented_object_detection_prediction"

    assert typing.get_args(manifest.model_fields["type"].annotation) == (
        "roboflow_core/stabilize_detections@v3",
    )
    assert typing.get_args(previous.model_fields["type"].annotation) == (
        "roboflow_core/stabilize_detections@v2",
    )
    assert manifest.model_config["json_schema_extra"]["version"] == "v3"
    assert input_kind_names(manifest) == upright_kinds + [oriented_kind]
    assert input_kind_names(previous) == upright_kinds
    outputs = manifest.describe_outputs()
    assert [output.name for output in outputs] == [OUTPUT]
    assert kind_names(outputs[0].kind) == upright_kinds + [oriented_kind]
    assert kind_names(previous.describe_outputs()[0].kind) == upright_kinds
    # Apart from the type and the accepted kinds, the inputs are those of v2.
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
    assert type(instance) in loader.load_blocks()
    assert type(block(PREVIOUS)) in loader.load_blocks()


def test_stabilizer_v3_in_a_workflow_with_oriented_input() -> None:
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
                "type": "roboflow_core/stabilize_detections@v3",
                "name": "stabilizer",
                "image": "$inputs.image",
                "detections": "$steps.tracker.tracked_detections",
            },
            tracker_ids_step("ids", "$steps.stabilizer.tracked_detections"),
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.stabilizer.tracked_detections",
            },
            {"type": "JsonField", "name": "ids", "selector": "$steps.ids.output"},
        ],
    }
    # The box stands still for three frames, moves 10 px to the right, and is
    # then missing for one frame.
    payloads = [oriented_response(oriented_row())] * 3 + [
        oriented_response(oriented_row(cx=210.0)),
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
    assert len(tracker_ids_of(carriers[3])) == 1
    assert tracker_ids_of(carriers[4]) == tracker_ids_of(carriers[3])
    np.testing.assert_allclose(
        native_corners(carriers[3]), [TILTED_CORNERS + [2.0, 0.0]], atol=1e-6
    )
    for result in serialized:
        assert result["task_type"] == "oriented-object-detection"
        assert result["image"] == {"height": 300, "width": 400}
        assert result["class_heading"] == CLASS_HEADING
    # Frame 3: 0.2 * 210 + 0.8 * 200 = 202; size and angle unchanged.
    row = serialized[3]["predictions"][0]
    assert row["obb"] == pytest.approx([202.0, 150.0, 120.0, 40.0, np.pi / 6])
    assert (row["class"], row["class_id"], row["heading"]) == ("forklift", 0, True)
    assert row["detection_id"] == "forklift-0"
    # Frame 4: the tracker emits an empty oriented prediction; the stabilizer
    # restores the missing box with its size and angle.
    assert len(serialized[4]["predictions"]) == 1
    restored = serialized[4]["predictions"][0]
    assert restored["obb"][1:] == pytest.approx([150.0, 120.0, 40.0, np.pi / 6])
    assert restored["obb"][0] > 210.0
    assert (restored["class"], restored["heading"]) == ("forklift", True)


@pytest.mark.parametrize("new_name, restored", [("vehicle", False), ("load", True)])
def test_stabilizer_v3_in_a_workflow_omits_a_restored_row_that_contradicts_the_class_table(
    new_name: str, restored: bool
) -> None:
    # The frames are those of a rename in an earlier step. Four frames of a
    # "vehicle" with a front at x = 100. Then a box without a front at x = 300,
    # named "vehicle" or "load": the tracker does not report it yet, and the
    # stabilizer finds the first box missing.
    last_frame = {"forklift": True, "truck": True, new_name: False}
    payloads = [
        oriented_response(
            _renamed("vehicle", cx=100.0), class_heading=VEHICLE_HAS_A_FRONT
        )
    ] * 4 + [
        oriented_response(
            _renamed(new_name, **dict(PALLET, cx=300.0)), class_heading=last_frame
        )
    ]

    serialized, carriers = [], []
    for serialize, results in ((True, serialized), (False, carriers)):
        engine = ExecutionEngine.init(workflow_definition=STABILIZER_WORKFLOW)
        try:
            for payload in payloads:
                results.append(
                    run_workflow(engine, payload, serialize=serialize)["result"]
                )
        finally:
            engine.close()

    for carrier in carriers:
        assert_native_invariants(carrier)
    assert len(serialized[3]["predictions"]) == 1
    assert serialized[4]["task_type"] == "oriented-object-detection"
    if not restored:
        # "vehicle" has no front on this frame: the box with a front is left out.
        assert serialized[4]["predictions"] == []
        assert serialized[4]["class_heading"] == last_frame
        assert tracker_ids_of(carriers[4]) == []
        return
    # "vehicle" is not in the class table of this frame: the box is restored.
    assert serialized_tracker_ids(serialized[4]) == serialized_tracker_ids(
        serialized[3]
    )
    row = serialized[4]["predictions"][0]
    assert (row["class"], row["heading"]) == ("vehicle", True)
    assert row["detection_id"] == "forklift-0"
    assert serialized[4]["class_heading"] == dict(last_frame, vehicle=True)


def test_stabilizer_v3_in_a_workflow_rejects_a_missing_tracker_id_and_keeps_its_state() -> (
    None
):
    # The rows state their tracker ids in the Workflow JSON, as the output of a
    # fusion step whose sources are not all tracked does.
    workflow = {
        "version": "1.0",
        "inputs": ORIENTED_WORKFLOW_INPUTS,
        "steps": [
            {
                "type": "roboflow_core/stabilize_detections@v3",
                "name": "stabilizer",
                "image": "$inputs.image",
                "detections": "$inputs.predictions",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.stabilizer.tracked_detections",
            }
        ],
    }
    valid = [
        oriented_response(*_partly_tracked_rows((1, 2, 3))),
        oriented_response(*_partly_tracked_rows((1, 2, 3), shift=10.0)),
        oriented_response(),
    ]
    invalid = oriented_response(*_partly_tracked_rows((1, None, None), shift=40.0))

    alone, with_rejected = [], []
    for results, reject in ((alone, False), (with_rejected, True)):
        engine = ExecutionEngine.init(workflow_definition=workflow)
        try:
            for payload in valid:
                if reject:
                    with pytest.raises(
                        StepExecutionError, match="tracker_id not initialized"
                    ):
                        run_workflow(engine, invalid, serialize=True)
                results.append(run_workflow(engine, payload, serialize=True)["result"])
        finally:
            engine.close()

    assert with_rejected == alone
    for result in alone:
        assert serialized_tracker_ids(result) == [1, 2, 3]
        assert [row["detection_id"] for row in result["predictions"]] == [
            "forklift-0",
            "forklift-1",
            "forklift-2",
        ]
    assert [row["obb"] for row in alone[1]["predictions"]] == [
        pytest.approx([52.0, 150.0, 60.0, 40.0, 0.0]),
        pytest.approx([177.0, 150.0, 90.0, 40.0, 0.0]),
        pytest.approx([302.0, 150.0, 120.0, 40.0, 0.0]),
    ]


@pytest.mark.parametrize("stated_by", ["the restored row", "the current row"])
@pytest.mark.parametrize(
    "key, value, kept",
    [
        ("area_px", 3600.0, True),
        ("parent_id", "source", True),
        ("velocity", [2.0, 0.0], False),
        ("smoothed_velocity", [2.0, 0.0], False),
        ("nearest_target_distance", 10.0, False),
    ],
)
def test_stabilizer_v3_in_a_workflow_restores_a_row_whose_optional_values_differ(
    key: str, value: typing.Any, kept: bool, stated_by: str
) -> None:
    # Two forklifts move 2 px per frame for five frames; on frame 5 only the
    # first is seen and the stabilizer restores the second. The rows of frame 5
    # state the optional value and the rows of the other frames do not, or the
    # reverse. The tracker gives the ids.
    def payload(frame: int) -> dict:
        tracks = (1, 2) if frame < 5 else (1,)
        states = (frame < 5) == (stated_by == "the restored row")
        rows = []
        for track in tracks:
            row = _track_row(track, frame=frame, parent_id="image")
            del row["tracker_id"]
            if states:
                row.update(_stated(track, states=(key, value)))
            rows.append(row)
        response = oriented_response(*rows)
        if key == "parent_id" and states:
            response["frame_parent_id"] = "image"

        return response

    serialized, carriers = [], []
    for serialize, results in ((True, serialized), (False, carriers)):
        engine = ExecutionEngine.init(workflow_definition=STABILIZER_WORKFLOW)
        try:
            for frame in range(6):
                results.append(
                    run_workflow(engine, payload(frame), serialize=serialize)["result"]
                )
        finally:
            engine.close()

    for carrier in carriers:
        assert_native_invariants(carrier)
    result = serialized[5]
    tracker_ids = serialized_tracker_ids(serialized[4])
    assert len(tracker_ids) == 2
    assert serialized_tracker_ids(result) == tracker_ids
    assert [row["detection_id"] for row in result["predictions"]] == [
        "forklift-1",
        "forklift-2",
    ]
    stating = (2,) if stated_by == "the restored row" else (1,)
    if not kept:
        expected = [ABSENT, ABSENT]
    elif key == "parent_id":
        expected = [
            f"{value}-{track}" if track in stating else "image" for track in (1, 2)
        ]
        assert result["frame_parent_id"] == "image"
    else:
        expected = [value if track in stating else ABSENT for track in (1, 2)]
    assert _values(result, key=key) == expected
    # The Workflow JSON of the frame is a valid workflow input.
    engine = ExecutionEngine.init(workflow_definition=STABILIZER_ALONE_WORKFLOW)
    try:
        replayed = run_workflow(engine, result, serialize=True)["result"]
    finally:
        engine.close()
    assert serialized_tracker_ids(replayed) == tracker_ids
    assert _values(replayed, key=key) == expected
    assert [row["obb"] for row in replayed["predictions"]] == [
        pytest.approx(row["obb"]) for row in result["predictions"]
    ]
