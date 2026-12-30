import math
import warnings

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS,
    native_corners,
    native_obb_from_inference,
)
from roboflow_workflows.core_steps.common.oriented_geometry import (
    corners_to_masks,
    corners_to_xyxy,
    grow_obb,
    min_area_obb,
    obb_anchor_points,
    obb_angle,
    obb_side_lengths,
    oriented_iou,
    quad_area,
    translate_obb,
)
from roboflow_workflows.core_steps.visualizations.common.annotators.background_color import (
    BackgroundColorAnnotator,
)
from roboflow_workflows.core_steps.visualizations.common.annotators.blur import (
    MaskAwareBlurAnnotator,
)
from roboflow_workflows.core_steps.visualizations.common.annotators.model_comparison import (
    ModelComparisonAnnotator,
)
from shapely.geometry import Polygon

BOX_POSITIONS = [
    position for position in sv.Position if position is not sv.Position.CENTER_OF_MASS
]
EMPTY = np.empty((0, 4, 2))
# One point, one line, NaN and inf: the boxes no function may choke on.
POINT = [[3.0, 3.0]] * 4
LINE = [[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 0.0]]
WITH_NAN = [[np.nan, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
WITH_INF = [[np.inf, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
# A trapezoid: what a rectangle can become after a perspective warp.
TRAPEZOID = [[0.0, 0.0], [10.0, 0.0], [8.0, 4.0], [2.0, 4.0]]


def box(cx: float, cy: float, width: float, height: float, degrees: float) -> list:
    """Corners in native order: corner0 -> corner1 runs along the width."""
    angle = math.radians(degrees)
    front = np.array([math.cos(angle), math.sin(angle)])
    side = np.array([-math.sin(angle), math.cos(angle)])
    center = np.array([cx, cy])
    return [
        (center - front * width / 2 - side * height / 2).tolist(),
        (center + front * width / 2 - side * height / 2).tolist(),
        (center + front * width / 2 + side * height / 2).tolist(),
        (center - front * width / 2 + side * height / 2).tolist(),
    ]


def random_boxes(count: int, seed: int, span: float = 600.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array(
        [
            box(
                rng.uniform(-50, span),
                rng.uniform(-50, span),
                rng.uniform(1, 300),
                rng.uniform(1, 300),
                rng.uniform(-180, 180),
            )
            for _ in range(count)
        ]
    )


TILTED = np.array([box(200, 150, 120, 40, 30)])


def test_measurements_of_a_120_by_40_box_at_30_degrees() -> None:
    assert quad_area(TILTED) == pytest.approx([4800.0])
    assert obb_side_lengths(TILTED) == pytest.approx(np.array([[120.0, 40.0]]))
    assert obb_angle(TILTED) == pytest.approx([math.radians(30)])
    # width*cos + height*sin = 123.92, width*sin + height*cos = 94.64
    assert corners_to_xyxy(TILTED) == pytest.approx(
        np.array([[138.0385, 102.6795, 261.9615, 197.3205]]), abs=1e-4
    )


def test_measurements_of_a_trapezoid() -> None:
    trapezoid = np.array([TRAPEZOID])

    assert quad_area(trapezoid) == pytest.approx([32.0])  # (10 + 6) / 2 * 4
    assert obb_side_lengths(trapezoid) == pytest.approx(
        np.array([[10.0, math.hypot(2, 4)]])
    )
    assert obb_angle(trapezoid) == pytest.approx([0.0])
    assert corners_to_xyxy(trapezoid).tolist() == [[0.0, 0.0, 10.0, 4.0]]


def test_quad_area_ignores_winding_order() -> None:
    assert quad_area(TILTED[:, ::-1]) == pytest.approx([4800.0])


@pytest.mark.parametrize("degrees", [0, 90, 180, -90, -150])
def test_obb_angle_follows_the_front_edge(degrees: float) -> None:
    angle = obb_angle(np.array([box(50, 50, 30, 10, degrees)]))[0]

    assert math.cos(angle) == pytest.approx(math.cos(math.radians(degrees)), abs=1e-9)
    assert math.sin(angle) == pytest.approx(math.sin(math.radians(degrees)), abs=1e-9)


def test_obb_angle_stays_in_its_interval_for_negative_zero() -> None:
    # corner0 -> corner1 points left; the y difference is a negative zero.
    leftward = [[1.0, 0.0], [0.0, -0.0], [0.0, 1.0], [1.0, 1.0]]
    # A collapsed front edge whose differences are negative zeros.
    collapsed = [[0.0, 0.0], [-0.0, -0.0], [0.0, 1.0], [1.0, 1.0]]

    angles = obb_angle(np.array([leftward, collapsed]))

    assert angles[0] == math.pi
    assert angles[1] == 0.0 and not np.signbit(angles[1])
    assert obb_angle(np.array([box(50, 50, 30, 10, 180)]))[0] == pytest.approx(math.pi)
    assert ((-math.pi < angles) & (angles <= math.pi)).all()


def test_obb_angle_never_returns_minus_pi_for_a_tiny_negative_y() -> None:
    # corner0 -> corner1 points left and ends 1e-20 px above its start:
    # arctan2(-1e-20, -1.0) rounds to exactly -pi.
    leftward = [[1.0, 0.0], [0.0, -1e-20], [0.0, 1.0], [1.0, 1.0]]
    assert math.atan2(-1e-20, -1.0) == -math.pi

    assert obb_angle(np.array([leftward]))[0] == math.pi


@pytest.mark.parametrize("angle", [-math.pi, math.pi])
def test_obb_angle_of_native_corners_at_both_ends_of_the_interval(
    angle: float,
) -> None:
    # Corners as the native rotation formula builds them from an `obb` tuple.
    detections = native_obb_from_inference(
        {
            "task_type": "oriented-object-detection",
            "image": {"width": 400, "height": 300},
            "class_heading": {"forklift": True},
            "predictions": [
                {
                    "obb": [0.0, 0.0, 120.0, 40.0, angle],
                    "confidence": 0.9,
                    "class_id": 0,
                    "heading": True,
                    "detection_id": "forklift-0",
                    "class": "forklift",
                }
            ],
        }
    )

    assert obb_angle(native_corners(detections))[0] == math.pi


def test_obb_angle_results_lie_in_the_documented_interval() -> None:
    rng = np.random.default_rng(11)
    tiny = [-1e-20, -1e-300, -5e-324, -0.0, 0.0, 5e-324, 1e-20]
    # Front edges that point left, with every tiny y difference, and edges at
    # exact multiples of 45 degrees, where rounding lands on the interval ends.
    leftward = [
        [[length, 0.0], [0.0, y], [0.0, 1.0], [length, 1.0]]
        for length in (1e-3, 1.0, 120.0, 1e6)
        for y in tiny
    ]
    stepped = [box(0, 0, 120, 40, degrees) for degrees in range(-720, 721, 45)]
    boxes = np.concatenate(
        (random_boxes(2000, seed=5), np.array(leftward), np.array(stepped))
    )
    boxes = np.concatenate((boxes, boxes + rng.uniform(-1e6, 1e6, (len(boxes), 1, 2))))

    angles = obb_angle(boxes)

    assert ((-math.pi < angles) & (angles <= math.pi)).all()
    assert (angles != -math.pi).all()
    assert angles[2000 : 2000 + len(leftward)].tolist() == [math.pi] * len(leftward)


@pytest.mark.parametrize("origin", [1e4, 1e6, 1e8, -1e8, 1e12, -1e12])
def test_quad_area_does_not_depend_on_the_origin(origin: float) -> None:
    unit_square = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    wide = np.array([[[0.0, 0.0], [120.0, 0.0], [120.0, 40.0], [0.0, 40.0]]])

    # Every shifted coordinate is an exact float, so the area must be exact.
    assert quad_area(unit_square + origin).tolist() == [1.0]
    assert quad_area(unit_square[:, ::-1] + origin).tolist() == [1.0]
    assert quad_area(wide + [origin, -origin]).tolist() == [4800.0]


def test_quad_area_of_a_tilted_box_far_from_the_origin() -> None:
    for origin in (4_000.0, 1e5, -1e5):
        moved = translate_obb(TILTED, origin, origin)

        assert quad_area(moved) == pytest.approx([4800.0], rel=1e-9)


def test_inputs_may_be_lists_or_tensors_and_are_not_modified() -> None:
    original = TILTED.copy()

    from_list = corners_to_xyxy(TILTED.tolist())
    from_tensor = corners_to_xyxy(torch.tensor(TILTED))
    grow_obb(TILTED, 10, 10)
    translate_obb(TILTED, 5, 5)

    assert isinstance(from_tensor, np.ndarray) and from_tensor.dtype == np.float64
    assert np.array_equal(from_list, corners_to_xyxy(TILTED))
    assert np.array_equal(from_tensor, corners_to_xyxy(TILTED))
    assert np.array_equal(TILTED, original)


@pytest.mark.parametrize("shape", [(4, 2), (1, 3, 2), (2, 4, 3), (8,)])
def test_wrong_shapes_are_rejected(shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"\(N, 4, 2\)"):
        corners_to_xyxy(np.zeros(shape))


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int64]
)
def test_tensors_of_any_real_dtype_are_accepted(dtype: torch.dtype) -> None:
    # Coordinates that every one of these dtypes holds exactly.
    upright = [[[2.0, 1.0], [6.0, 1.0], [6.0, 3.0], [2.0, 3.0]]]
    corners = torch.tensor(upright, dtype=dtype)
    shift = torch.tensor([4.0], dtype=dtype)

    assert corners_to_xyxy(corners).tolist() == [[2.0, 1.0, 6.0, 3.0]]
    assert obb_side_lengths(corners).tolist() == [[4.0, 2.0]]
    assert quad_area(corners).tolist() == [8.0]
    assert oriented_iou(corners, corners)[0, 0] == pytest.approx(1.0)
    assert translate_obb(corners, shift, shift)[0, 0].tolist() == [6.0, 5.0]
    assert grow_obb(corners, shift, shift)[0, 0].tolist() == [0.0, -1.0]
    assert min_area_obb(corners).tolist() == upright[0]
    assert corners_to_masks(corners, (6, 10)).area.tolist() == [15]
    for result in (corners_to_xyxy(corners), min_area_obb(corners)):
        assert isinstance(result, np.ndarray) and result.dtype == np.float64


def test_tensors_that_require_gradients_are_accepted() -> None:
    corners = torch.tensor(TILTED, requires_grad=True)
    shift = torch.tensor([5.0], requires_grad=True)

    assert corners_to_xyxy(corners) == pytest.approx(corners_to_xyxy(TILTED))
    assert translate_obb(corners, shift, shift) == pytest.approx(TILTED + 5.0)
    assert min_area_obb(corners) == pytest.approx(min_area_obb(TILTED))
    assert corners.requires_grad and shift.requires_grad


def test_empty_input_gives_empty_results() -> None:
    for empty in (EMPTY, [], np.empty((0,)), torch.empty((0, 4, 2))):
        assert corners_to_xyxy(empty).shape == (0, 4)
        assert obb_side_lengths(empty).shape == (0, 2)
        assert obb_angle(empty).shape == (0,)
        assert quad_area(empty).shape == (0,)
        assert obb_anchor_points(empty, sv.Position.CENTER).shape == (0, 2)
        assert grow_obb(empty, 3, 4).shape == (0, 4, 2)
        assert translate_obb(empty, 3, 4).shape == (0, 4, 2)
        assert oriented_iou(empty, empty).shape == (0, 0)
        assert oriented_iou(empty, TILTED).shape == (0, 1)
        assert oriented_iou(TILTED, empty).shape == (1, 0)
        masks = corners_to_masks(empty, (20, 30))
        assert isinstance(masks, sv.CompactMask)
        assert masks.shape == (0, 20, 30)


def test_degenerate_boxes() -> None:
    degenerate = np.array([POINT, LINE])

    assert corners_to_xyxy(degenerate).tolist() == [[3, 3, 3, 3], [0, 0, 10, 0]]
    assert obb_side_lengths(degenerate).tolist() == [[0.0, 0.0], [10.0, 0.0]]
    assert obb_angle(degenerate).tolist() == [0.0, 0.0]
    assert quad_area(degenerate).tolist() == [0.0, 0.0]
    assert obb_anchor_points(degenerate, "TOP_LEFT").tolist() == [[3, 3], [0, 0]]
    assert oriented_iou(degenerate, degenerate).tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert np.array_equal(grow_obb(degenerate, 5, 5), degenerate)
    assert translate_obb(degenerate, 1, 2)[0].tolist() == [[4.0, 5.0]] * 4


def test_bounds_of_a_line_are_empty_only_when_it_is_upright() -> None:
    diagonal = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    vertical = [[5.0, 0.0], [5.0, 10.0], [5.0, 10.0], [5.0, 0.0]]
    lines = np.array([diagonal, LINE, vertical, POINT])

    bounds = corners_to_xyxy(lines)
    width, height = bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1]

    assert bounds.tolist() == [
        [0.0, 0.0, 3.0, 3.0],
        [0.0, 0.0, 10.0, 0.0],
        [5.0, 0.0, 5.0, 10.0],
        [3.0, 3.0, 3.0, 3.0],
    ]
    # A slanted line has bounds of 3 x 3 px; only `quad_area` shows it is empty.
    assert (width.tolist(), height.tolist()) == (
        [3.0, 10.0, 0.0, 0.0],
        [3.0, 0.0, 10.0, 0.0],
    )
    assert quad_area(lines).tolist() == [0.0, 0.0, 0.0, 0.0]


def test_non_finite_boxes() -> None:
    broken = np.array([WITH_NAN, WITH_INF])

    assert np.isnan(corners_to_xyxy(broken)[0]).any()
    assert np.isnan(quad_area(broken)[0])
    assert oriented_iou(broken, np.array([box(0.5, 0.5, 1, 1, 0)])).tolist() == [
        [0.0],
        [0.0],
    ]
    assert np.array_equal(grow_obb(broken, 5, 5), broken, equal_nan=True)
    assert corners_to_masks(broken, (10, 10)).area.tolist() == [0, 0]


def test_non_finite_boxes_raise_no_warning() -> None:
    broken = np.array([WITH_NAN, WITH_INF])
    good = np.array([box(0.5, 0.5, 1, 1, 0)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        areas = quad_area(broken)
        oriented_iou(broken, good)
        grow_obb(broken, 5, 5)

    assert np.isnan(areas).all()


# ---------------------------------------------------------------- anchors


@pytest.mark.parametrize("position", BOX_POSITIONS)
def test_anchor_points_equal_supervision_on_random_boxes(
    position: sv.Position,
) -> None:
    corners = random_boxes(2_000, seed=11)
    detections = sv.Detections(xyxy=corners_to_xyxy(corners), data={CORNERS: corners})

    assert np.array_equal(
        obb_anchor_points(corners, position),
        detections.get_anchors_coordinates(position),
    )
    assert np.array_equal(
        obb_anchor_points(corners, position.value),
        detections.get_anchors_coordinates(position),
    )


@pytest.mark.parametrize("position", BOX_POSITIONS)
def test_anchor_points_equal_supervision_on_ties_and_quadrilaterals(
    position: sv.Position,
) -> None:
    rng = np.random.default_rng(5)
    special = [box(50, 50, 20, 20, degrees) for degrees in (0, 45, 90, 135, -45)]
    special += [box(50, 50, 30, 10, degrees) for degrees in (0, 90, 180, -90)]
    special += [TRAPEZOID, POINT, LINE]
    quadrilaterals = random_boxes(200, seed=3) + rng.uniform(-8, 8, (200, 4, 2))
    corners = np.concatenate((np.array(special), quadrilaterals))
    detections = sv.Detections(xyxy=corners_to_xyxy(corners), data={CORNERS: corners})

    assert np.array_equal(
        obb_anchor_points(corners, position),
        detections.get_anchors_coordinates(position),
    )


def test_anchor_points_are_image_relative() -> None:
    # Turned by 180 degrees: corner 0 is at the bottom right of the screen.
    upside_down = np.array([box(50, 50, 30, 10, 180)])

    assert obb_anchor_points(upside_down, "TOP_LEFT") == pytest.approx(
        np.array([[35.0, 45.0]])
    )
    assert obb_anchor_points(upside_down, "BOTTOM_CENTER") == pytest.approx(
        np.array([[50.0, 55.0]])
    )
    assert obb_anchor_points(TILTED, "CENTER") == pytest.approx(
        np.array([[200.0, 150.0]])
    )


def test_anchor_points_reject_center_of_mass_and_unknown_positions() -> None:
    with pytest.raises(ValueError, match="not supported"):
        obb_anchor_points(TILTED, sv.Position.CENTER_OF_MASS)
    with pytest.raises(ValueError):
        obb_anchor_points(TILTED, "MIDDLE")


# ---------------------------------------------------------------- overlap


def shapely_iou(first: np.ndarray, second: np.ndarray) -> float:
    polygon_a, polygon_b = Polygon(first), Polygon(second)
    union = polygon_a.union(polygon_b).area
    return polygon_a.intersection(polygon_b).area / union if union > 0 else 0.0


def test_oriented_iou_equals_box_iou_for_upright_boxes() -> None:
    rng = np.random.default_rng(2)
    first = np.sort(rng.uniform(0, 500, (60, 2, 2)), axis=1).reshape(60, 4)
    second = np.sort(rng.uniform(0, 500, (80, 2, 2)), axis=1).reshape(80, 4)

    def as_corners(xyxy: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = xyxy.T
        return np.stack(
            [
                np.stack([x1, y1], 1),
                np.stack([x2, y1], 1),
                np.stack([x2, y2], 1),
                np.stack([x1, y2], 1),
            ],
            axis=1,
        )

    result = oriented_iou(as_corners(first), as_corners(second))

    assert result.shape == (60, 80)
    assert result == pytest.approx(sv.box_iou_batch(first, second), abs=1e-6)


def test_oriented_iou_stays_close_to_shapely_on_random_rotated_pairs() -> None:
    count = 20_000
    first, second = random_boxes(count, seed=17), random_boxes(count, seed=23)
    # Move half of the second set next to the first so that most pairs overlap.
    rng, half = np.random.default_rng(29), count // 2
    second[:half] += (first[:half].mean(axis=1) - second[:half].mean(axis=1))[
        :, None, :
    ] + rng.uniform(-20, 20, (half, 1, 2))

    result = np.array(
        [oriented_iou(first[i : i + 1], second[i : i + 1])[0, 0] for i in range(count)]
    )
    reference = np.array([shapely_iou(a, b) for a, b in zip(first, second)])

    assert (reference > 0.05).sum() > 6_000, "the pairs must overlap"
    assert np.abs(result - reference).max() <= 1e-4


def thin_long_pairs(count: int, seed: int) -> tuple:
    """Pairs of nearly identical boxes: 300 to 4000 px long, 0.5 to 5 px thin."""
    rng = np.random.default_rng(seed)
    first, second = [], []
    for _ in range(count):
        cx, cy = rng.uniform(0, 4000, 2)
        long_side, short_side = rng.uniform(300, 4000), rng.uniform(0.5, 5)
        degrees = rng.uniform(-180, 180)
        first.append(box(cx, cy, long_side, short_side, degrees))
        # Moved by a fraction of the short side and turned by a fraction of the
        # angle at which the two ends would stop overlapping.
        turn = math.degrees(short_side / long_side) * rng.uniform(-1, 1)
        second.append(
            box(
                cx + rng.uniform(-1, 1) * short_side,
                cy + rng.uniform(-1, 1) * short_side,
                long_side * rng.uniform(0.8, 1.2),
                short_side * rng.uniform(0.8, 1.2),
                degrees + turn,
            )
        )
    return np.array(first), np.array(second)


def test_oriented_iou_on_thin_long_boxes_is_less_exact() -> None:
    """Outside the 1 to 300 px range ``supervision`` loses precision.

    Measured on supervision 0.30.9: largest difference to shapely 2.9e-4 and a
    box against itself as low as 0.9996. The bound below is what callers may
    rely on. It is 10 times looser than for ordinary boxes.
    """
    count = 6_000
    first, second = thin_long_pairs(count, seed=43)

    result = np.array(
        [oriented_iou(first[i : i + 1], second[i : i + 1])[0, 0] for i in range(count)]
    )
    against_itself = np.array(
        [
            oriented_iou(first[i : i + 1], first[i : i + 1].copy())[0, 0]
            for i in range(count)
        ]
    )
    reference = np.array([shapely_iou(a, b) for a, b in zip(first, second)])

    assert (reference > 0.05).sum() > 5_000, "the pairs must overlap"
    assert np.abs(result - reference).max() <= 1e-3
    assert np.abs(against_itself - 1.0).max() <= 1e-3
    assert ((0.0 <= result) & (result <= 1.0)).all()
    assert (against_itself <= 1.0).all()


def test_oriented_iou_matrix_matches_pairwise_calls() -> None:
    first, second = random_boxes(40, seed=31, span=200), random_boxes(30, 37, 200)

    matrix = oriented_iou(first, second)
    reference = np.array([[shapely_iou(a, b) for b in second] for a in first])

    assert matrix.shape == (40, 30)
    assert np.abs(matrix - reference).max() <= 1e-4
    # Passing one object twice takes the shortcut of supervision: one direction
    # is computed and mirrored. On these random boxes both directions agree.
    # For nearly identical boxes they can differ; see the argument-order tests.
    assert oriented_iou(first, first) == pytest.approx(
        oriented_iou(first, first.copy()), abs=1e-6
    )


@pytest.mark.parametrize(
    "name,first,second",
    [
        ("identical", box(200, 150, 120, 40, 30), box(200, 150, 120, 40, 30)),
        (
            "angle differs by 1e-6 degrees",
            box(200, 150, 120, 40, 30),
            box(200, 150, 120, 40, 30 + 1e-6),
        ),
        (
            "angle differs by 1e-4 degrees",
            box(200, 150, 120, 40, 30),
            box(200, 150, 120, 40, 30 + 1e-4),
        ),
        (
            "angle differs by 1e-6 radians",
            box(200, 150, 120, 40, 30),
            box(200, 150, 120, 40, 30 + math.degrees(1e-6)),
        ),
        (
            "angle differs by 1e-4 radians",
            box(200, 150, 120, 40, 30),
            box(200, 150, 120, 40, 30 + math.degrees(1e-4)),
        ),
        (
            "shifted by 0.01 px",
            box(200, 150, 120, 40, 30),
            box(200.01, 150, 120, 40, 30),
        ),
        ("touching edges", box(100, 100, 50, 50, 0), box(150, 100, 50, 50, 0)),
        (
            "touching edges, rotated",
            box(100, 100, 50, 20, 30),
            box(
                100 + 50 * math.cos(math.radians(30)),
                100 + 50 * math.sin(math.radians(30)),
                50,
                20,
                30,
            ),
        ),
        ("touching corners", box(100, 100, 50, 50, 0), box(150, 150, 50, 50, 0)),
        ("containment", box(200, 150, 120, 40, 30), box(200, 150, 60, 20, 30)),
        (
            "containment, other angle",
            box(200, 150, 120, 80, 30),
            box(200, 150, 30, 30, 75),
        ),
        ("far apart", box(0, 0, 10, 10, 10), box(500, 500, 10, 10, 50)),
    ],
)
def test_oriented_iou_on_nearly_collinear_cases(name: str, first, second) -> None:
    first, second = np.array([first]), np.array([second])

    result = oriented_iou(first, second)[0, 0]

    assert result == pytest.approx(shapely_iou(first[0], second[0]), abs=1e-4), name
    assert 0.0 <= result <= 1.0


def float32_rounding(corners: list) -> list:
    return np.array(corners, dtype=np.float32).astype(np.float64).tolist()


@pytest.mark.xfail(
    strict=False,
    reason=(
        "supervision 0.30.9: sv.oriented_box_iou_batch scores two nearly "
        "identical boxes far too low (it intersects them in float32 with "
        "cv2.intersectConvexConvex). Decision 2 of the OBB consumer blocks plan "
        "binds oriented_iou to that function, so the defect is recorded here "
        "and not worked around. These cases pass once the function is fixed "
        "upstream or decision 2 changes."
    ),
)
@pytest.mark.parametrize(
    "name,first,second",
    [
        (
            # Measured: 0.70154 against 0.99998 from shapely.
            "120x4 px at 113 degrees, turned by 1e-6 radians",
            box(200, 150, 120, 4, 113),
            box(200, 150, 120, 4, 113 + math.degrees(1e-6)),
        ),
        (
            # Measured: 0.47337 against 1.00000 from shapely.
            "300x40 px at 1 degree, against its float32 rounding",
            box(150, 300, 300, 40, 1),
            float32_rounding(box(150, 300, 300, 40, 1)),
        ),
        (
            # Measured: 0.0 against 1.00000 from shapely.
            "20x20 px at 36 degrees, moved by 1e-6 px along both axes",
            box(200, 150, 20, 20, 36),
            box(200 + 1e-6, 150 + 1e-6, 20, 20, 36),
        ),
    ],
)
def test_oriented_iou_of_nearly_identical_boxes(name: str, first, second) -> None:
    """Known defect: see the accuracy part of the ``oriented_iou`` docstring.

    The assertion states the correct value. Do not use ``oriented_iou`` to
    decide that two boxes are the same box while these cases fail.
    """
    first, second = np.array([first]), np.array([second])
    assert not np.array_equal(first, second)
    assert np.abs(first - second).max() < 2e-4

    result = oriented_iou(first, second)[0, 0]

    assert result == pytest.approx(shapely_iou(first[0], second[0]), abs=1e-4), name


def test_oriented_iou_of_bit_for_bit_equal_boxes_is_not_affected() -> None:
    # The three boxes of the cases above, each against an equal copy of itself.
    for corners in (
        box(200, 150, 120, 4, 113),
        box(150, 300, 300, 40, 1),
        box(200, 150, 20, 20, 36),
    ):
        first = np.array([corners])

        assert oriented_iou(first, first.copy())[0, 0] == pytest.approx(1.0, abs=1e-4)


ARGUMENT_ORDER_DEFECT = pytest.mark.xfail(
    strict=False,
    reason=(
        "supervision 0.30.9: for two nearly identical boxes "
        "sv.oriented_box_iou_batch gives different scores for the two argument "
        "orders (0.99998 and 0.64497 for the pair below), and its "
        "self-comparison shortcut mirrors one of them. Decision 2 of the OBB "
        "consumer blocks plan binds oriented_iou to that function, so the "
        "defect is recorded here and not worked around. These cases pass once "
        "the function is fixed upstream or decision 2 changes."
    ),
)


def order_dependent_pair() -> tuple:
    """A 120x4 px box at 128 degrees and the same box turned by 1e-6 rad."""
    first = np.array([box(200, 150, 120, 4, 128)])
    second = np.array([box(200, 150, 120, 4, 128 + math.degrees(1e-6))])
    assert not np.array_equal(first, second)
    assert np.abs(first - second).max() < 2e-4
    return first, second


@ARGUMENT_ORDER_DEFECT
def test_oriented_iou_of_a_nearly_identical_pair_is_exact_in_both_orders() -> None:
    """Known defect: see "argument order" in the ``oriented_iou`` docstring."""
    first, second = order_dependent_pair()
    reference = shapely_iou(first[0], second[0])
    assert reference == pytest.approx(0.99998498, abs=1e-7)

    forward = oriented_iou(first, second)[0, 0]
    backward = oriented_iou(second, first)[0, 0]

    # Measured: 0.99998423 and 0.64497003.
    assert forward == pytest.approx(reference, abs=1e-4)
    assert backward == pytest.approx(reference, abs=1e-4)


@ARGUMENT_ORDER_DEFECT
def test_oriented_iou_does_not_depend_on_the_argument_order() -> None:
    first, second = order_dependent_pair()

    forward, backward = oriented_iou(first, second), oriented_iou(second, first)

    assert forward.shape == backward.T.shape == (1, 1)
    assert forward == pytest.approx(backward.T, abs=1e-4)


@ARGUMENT_ORDER_DEFECT
def test_oriented_iou_of_one_object_equals_oriented_iou_of_its_copy() -> None:
    both = np.concatenate(order_dependent_pair())

    same_object, copied = oriented_iou(both, both), oriented_iou(both, both.copy())

    # Measured at [1, 0]: 0.99998423 (mirrored from [0, 1]) and 0.64497003.
    assert same_object.shape == copied.shape == (2, 2)
    assert same_object == pytest.approx(copied, abs=1e-4)


@ARGUMENT_ORDER_DEFECT
def test_oriented_iou_does_not_depend_on_the_row_order() -> None:
    first, second = order_dependent_pair()
    rows = np.concatenate((first, second))
    reversed_rows = np.concatenate((second, first))

    matrix = oriented_iou(rows, rows)
    reversed_matrix = oriented_iou(reversed_rows, reversed_rows)

    # Measured off the diagonal: 0.99998423 and 0.64497003.
    assert matrix.shape == reversed_matrix.shape == (2, 2)
    assert matrix == pytest.approx(reversed_matrix[::-1, ::-1], abs=1e-4)


def test_oriented_iou_of_random_pairs_does_not_depend_on_the_argument_order() -> None:
    """Random pairs are not affected. Largest difference measured: 2.5e-7."""
    count = 3_000
    first, second = random_boxes(count, seed=53), random_boxes(count, seed=59)
    # Move half of the second set next to the first so that many pairs overlap.
    rng, half = np.random.default_rng(61), count // 2
    second[:half] += (first[:half].mean(axis=1) - second[:half].mean(axis=1))[
        :, None, :
    ] + rng.uniform(-20, 20, (half, 1, 2))

    forward = np.array(
        [oriented_iou(first[i : i + 1], second[i : i + 1])[0, 0] for i in range(count)]
    )
    backward = np.array(
        [oriented_iou(second[i : i + 1], first[i : i + 1])[0, 0] for i in range(count)]
    )

    assert (forward > 0.05).sum() > 1_000, "the pairs must overlap"
    assert np.abs(forward - backward).max() <= 1e-4


def test_oriented_iou_known_values() -> None:
    tilted = TILTED
    half = np.array([box(200, 150, 60, 20, 30)])
    crossing = np.array([box(200, 150, 120, 40, -30)])

    assert oriented_iou(tilted, tilted)[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert oriented_iou(tilted, half)[0, 0] == pytest.approx(0.25, abs=1e-6)
    # Two 40 px wide strips crossing at 60 degrees share a 40/sin(60) rhombus.
    shared = 40 * 40 / math.sin(math.radians(60))
    assert oriented_iou(tilted, crossing)[0, 0] == pytest.approx(
        shared / (9600 - shared), abs=1e-5
    )


# ---------------------------------------------------------------- masks


def test_masks_equal_full_frame_polygon_to_mask() -> None:
    height, width = 240, 320
    corners = random_boxes(150, seed=41, span=320)
    corners = np.concatenate((corners, np.array([TRAPEZOID, POINT, LINE])))

    masks = corners_to_masks(corners, (height, width))

    assert isinstance(masks, sv.CompactMask)
    assert masks.shape == (len(corners), height, width)
    for index, polygon in enumerate(corners):
        expected = sv.polygon_to_mask(polygon, resolution_wh=(width, height))
        assert np.array_equal(masks[index], expected.astype(bool)), index


def test_mask_of_a_hand_computed_box() -> None:
    upright = np.array([[[2.0, 1.0], [6.0, 1.0], [6.0, 3.0], [2.0, 3.0]]])

    masks = corners_to_masks(upright, (6, 10))

    expected = np.zeros((6, 10), dtype=bool)
    expected[1:4, 2:7] = True  # outline pixels are part of the mask
    assert np.array_equal(masks[0], expected)
    assert masks.area.tolist() == [15]
    assert masks.offsets.tolist() == [[2, 1]]
    assert masks.crop(0).shape == (3, 5)


def test_mask_of_a_box_partly_or_fully_outside_the_image() -> None:
    corners = np.array(
        [
            [[-3.0, -2.0], [2.0, -2.0], [2.0, 1.0], [-3.0, 1.0]],
            [[8.0, 4.0], [14.0, 4.0], [14.0, 9.0], [8.0, 9.0]],
            [[20.0, 20.0], [25.0, 20.0], [25.0, 25.0], [20.0, 25.0]],
            [[-9.0, -9.0], [-5.0, -9.0], [-5.0, -5.0], [-9.0, -5.0]],
        ]
    )

    masks = corners_to_masks(corners, (6, 10))

    assert masks.area.tolist() == [6, 4, 0, 0]
    assert np.array_equal(np.argwhere(masks[0]).max(axis=0), [1, 2])
    assert np.array_equal(np.argwhere(masks[1]).min(axis=0), [4, 8])
    assert not masks[2].any() and not masks[3].any()


def test_masks_store_only_the_box_region() -> None:
    height, width = 2_000, 3_000
    corners = np.array(
        [box(100 + 20 * i, 100 + 10 * i, 30, 12, 7 * i) for i in range(50)]
    )

    masks = corners_to_masks(corners, (height, width))

    # 50 full frames would be 300 MB; the stored crops cover a few thousand pixels.
    stored_pixels = sum(masks.crop(i).size for i in range(len(masks)))
    assert stored_pixels < 50 * 40 * 40
    assert masks.shape == (50, height, width)
    assert masks.area.sum() == sum(int(masks.crop(i).sum()) for i in range(50))


def test_masks_work_as_detections_mask_for_the_repo_annotators() -> None:
    height, width = 120, 160
    corners = np.array([box(80, 60, 70, 24, 30), box(40, 30, 30, 12, -20)])
    scene = np.random.default_rng(3).integers(0, 255, (height, width, 3), np.uint8)
    masks = corners_to_masks(corners, (height, width))
    detections = sv.Detections(
        xyxy=corners_to_xyxy(corners),
        class_id=np.array([0, 1]),
        mask=masks,
        data={CORNERS: corners},
    )
    inside = masks[0] | masks[1]
    bounds = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in corners_to_xyxy(corners).astype(int):
        bounds[y1:y2, x1:x2] = True
    assert (bounds & ~inside).sum() > 500  # the bounds are far larger than the boxes

    blurred = MaskAwareBlurAnnotator(kernel_size=9).annotate(scene.copy(), detections)
    background = BackgroundColorAnnotator(color=sv.Color.BLACK, opacity=1.0).annotate(
        scene.copy(), detections
    )
    compared = ModelComparisonAnnotator(opacity=1.0).annotate(
        scene.copy(), detections[:1], detections[1:]
    )
    colored = sv.MaskAnnotator(opacity=1.0).annotate(scene.copy(), detections)

    # Each annotator touched pixels of the oriented boxes only.
    assert np.array_equal(blurred[~inside], scene[~inside])
    assert not np.array_equal(blurred[inside], scene[inside])
    assert np.array_equal(background[inside], scene[inside])
    assert not background[~inside].any()
    assert np.array_equal(colored[~inside], scene[~inside])
    assert not np.array_equal(colored[inside], scene[inside])
    changed = (compared != scene).any(axis=2)
    assert changed[inside].all()
    assert len(detections[np.array([1])].mask) == 1  # filtering keeps the masks


@pytest.mark.parametrize(
    "image_hw",
    [
        (0, 10),
        (0, 5),
        (10, -1),
        (1.9, 2.1),
        (math.nan, 2),
        (2, math.inf),
        (300.0, 400.0),
        (np.float64(300.0), 400),
        (True, 5),
        (300,),
        (300, 400, 3),
    ],
)
@pytest.mark.parametrize("corners", [TILTED, EMPTY, []])
def test_masks_reject_an_image_size_that_is_not_two_positive_integers(
    image_hw, corners
) -> None:
    # A fractional size used to be truncated: (1.9, 2.1) gave a 1x2 mask.
    with pytest.raises(ValueError, match="pair of positive integers"):
        corners_to_masks(corners, image_hw)


@pytest.mark.parametrize("image_hw", [300, None, 300.0, np.int64(300)])
@pytest.mark.parametrize("corners", [[], EMPTY, TILTED])
def test_masks_reject_an_image_size_that_is_not_a_sequence(image_hw, corners) -> None:
    # `tuple(300)` used to raise TypeError before the documented check ran.
    with pytest.raises(ValueError, match="pair of positive integers") as error:
        corners_to_masks(corners, image_hw)

    assert str(error.value).endswith(f"got {image_hw}.")


@pytest.mark.parametrize(
    "image_hw",
    [(300, 400), [300, 400], (np.int64(300), np.int32(400)), np.array([300, 400])],
)
def test_masks_accept_python_and_numpy_integers(image_hw) -> None:
    masks = corners_to_masks(TILTED, image_hw)

    assert masks.shape == (1, 300, 400)
    assert corners_to_masks(EMPTY, image_hw).shape == (0, 300, 400)


# ---------------------------------------------------------------- grow, move


def test_grow_obb_keeps_centre_angle_and_corner_order() -> None:
    grown = grow_obb(TILTED, 20, 10)

    assert grown == pytest.approx(np.array([box(200, 150, 140, 50, 30)]), abs=1e-9)
    assert corners_to_xyxy(
        grow_obb(np.array([box(50, 40, 20, 10, 0)]), 4, 6)
    ).tolist() == [[38.0, 32.0, 62.0, 48.0]]


def test_grow_obb_accepts_one_value_per_box_and_negative_values() -> None:
    boxes = np.array([box(200, 150, 120, 40, 30), box(60, 60, 30, 10, -45)])

    grown = grow_obb(boxes, [20, -10], [0, 4])

    assert grown == pytest.approx(
        np.array([box(200, 150, 140, 40, 30), box(60, 60, 20, 14, -45)]), abs=1e-9
    )
    with pytest.raises(ValueError, match="one number per box"):
        grow_obb(boxes, [1, 2, 3], 0)


def test_grow_obb_never_turns_a_box_inside_out() -> None:
    collapsed = grow_obb(TILTED, -500, 0)

    width, height = obb_side_lengths(collapsed)[0]
    assert width == 0.0  # exactly: the two front corners are one point
    assert height == pytest.approx(40.0, abs=1e-9)
    assert collapsed.mean(axis=1) == pytest.approx(np.array([[200.0, 150.0]]))


@pytest.mark.parametrize("degrees", [0, 30, 113, 200])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("axis", ["width", "height", "both"])
@pytest.mark.parametrize("beyond", [0.0, 1.0, 500.0])
def test_grow_obb_collapses_a_clamped_side_exactly(
    degrees: float, reverse: bool, axis: str, beyond: float
) -> None:
    """Each corner is rebuilt on its own: without care a turned box keeps a
    front edge of about 3e-14 px and a positive area."""
    corners = np.array(box(200, 150, 120, 40, degrees))
    if reverse:
        corners = corners[::-1]  # the other winding order; sides stay 120 and 40
    dw = -(120.0 + beyond) if axis in ("width", "both") else 0.0
    dh = -(40.0 + beyond) if axis in ("height", "both") else 0.0

    grown = grow_obb(corners[None], dw, dh)[0]

    if axis == "width":
        assert grown[0].tolist() == grown[1].tolist()
        assert grown[3].tolist() == grown[2].tolist()
        assert np.linalg.norm(grown[3] - grown[0]) == pytest.approx(40.0, abs=1e-9)
    elif axis == "height":
        assert grown[0].tolist() == grown[3].tolist()
        assert grown[1].tolist() == grown[2].tolist()
        assert np.linalg.norm(grown[1] - grown[0]) == pytest.approx(120.0, abs=1e-9)
    else:
        assert grown.tolist() == [corners.mean(axis=0).tolist()] * 4
    assert quad_area(grown[None]).tolist() == [0.0]
    assert grown.mean(axis=0) == pytest.approx(np.array([200.0, 150.0]), abs=1e-9)
    # The direction of the side that is left is the one the box had.
    if axis == "width":
        assert grown[3] - grown[0] == pytest.approx(corners[3] - corners[0], abs=1e-9)
    elif axis == "height":
        assert grown[1] - grown[0] == pytest.approx(corners[1] - corners[0], abs=1e-9)


def test_grow_obb_collapses_a_side_shrunk_by_its_own_length_at_every_angle() -> None:
    # The measured width of a turned 120 px box can be 120.00000000000003.
    boxes = np.array([box(200, 150, 120, 40, degrees) for degrees in range(360)])

    narrow, flat = grow_obb(boxes, -120, 0), grow_obb(boxes, 0, -40)

    assert np.array_equal(narrow[:, 0], narrow[:, 1])
    assert np.array_equal(narrow[:, 3], narrow[:, 2])
    assert np.array_equal(flat[:, 0], flat[:, 3])
    assert np.array_equal(flat[:, 1], flat[:, 2])
    assert quad_area(narrow).tolist() == [0.0] * 360
    assert quad_area(flat).tolist() == [0.0] * 360


def test_grow_obb_collapses_a_quadrilateral_exactly() -> None:
    # TRAPEZOID: width 8 and height 4 between the midpoints of opposite edges,
    # centroid (5, 2). Each collapsed pair becomes the mean of its two corners.
    trapezoid = np.array([TRAPEZOID])

    narrow = grow_obb(trapezoid, -8, 0)
    flat = grow_obb(trapezoid, 0, -4)
    point = grow_obb(trapezoid, -9, -5)

    assert narrow.tolist() == [[[5.0, 0.0], [5.0, 0.0], [5.0, 4.0], [5.0, 4.0]]]
    assert flat.tolist() == [[[1.0, 2.0], [9.0, 2.0], [9.0, 2.0], [1.0, 2.0]]]
    assert point.tolist() == [[[5.0, 2.0]] * 4]
    for collapsed in (narrow, flat, point):
        assert quad_area(collapsed).tolist() == [0.0]


def test_grow_obb_keeps_a_side_that_does_not_reach_zero() -> None:
    for degrees in (0, 30, 113, 200):
        # One millionth of a pixel is left of the width: not a collapsed box.
        grown = grow_obb(np.array([box(200, 150, 120, 40, degrees)]), -(120 - 1e-6), 0)

        assert grown == pytest.approx(
            np.array([box(200, 150, 1e-6, 40, degrees)]), abs=1e-9
        )
        assert not np.array_equal(grown[0, 0], grown[0, 1])
        assert quad_area(grown)[0] == pytest.approx(4e-5, rel=1e-6)
    # A collapsing box in the same call does not change the other rows.
    boxes = np.array(
        [box(200, 150, 120, 40, 30), box(60, 60, 30, 10, -45), box(10, 20, 50, 20, 113)]
    )
    together = grow_obb(boxes, [-121, -10, 5], [0, 4, -3])
    assert together[1:].tolist() == grow_obb(boxes[1:], [-10, 5], [4, -3]).tolist()
    assert together[1:] == pytest.approx(
        np.array([box(60, 60, 20, 14, -45), box(10, 20, 55, 17, 113)]), abs=1e-9
    )
    assert quad_area(together).tolist() == [
        0.0,
        pytest.approx(280.0),
        pytest.approx(935.0),
    ]


def _native_box(cx: float, cy: float, width: float, height: float, degrees: float):
    """Corners as the response parser builds them from a native OBB tuple."""
    [row] = native_corners(
        native_obb_from_inference(
            {
                "task_type": "oriented-object-detection",
                "image": {"width": 64000, "height": 64000},
                "class_heading": {"plane": True},
                "predictions": [
                    {
                        "class": "plane",
                        "class_id": 0,
                        "confidence": 0.9,
                        "heading": True,
                        "detection_id": "a",
                        "obb": [cx, cy, width, height, math.radians(degrees)],
                    }
                ],
            }
        )
    )
    return row


@pytest.mark.parametrize(
    "centre, width, degrees", [(8000.0, 0.5, 32.0), (4000.0, 0.1, 26.0)]
)
def test_grow_obb_collapses_a_thin_box_far_from_the_origin(
    centre: float, width: float, degrees: float
) -> None:
    """The measured side is off by rounding that grows with the coordinates.

    A tolerance relative to the side alone left these boxes about 1e-12 px wide,
    with a positive area, so they serialized as quadrilaterals.
    """
    corners = _native_box(centre, centre, width, 40.0, degrees)

    grown = grow_obb(corners[None], -width, 0)[0]

    assert grown[0].tolist() == grown[1].tolist()
    assert grown[3].tolist() == grown[2].tolist()
    assert quad_area(grown[None]).tolist() == [0.0]
    assert np.linalg.norm(grown[3] - grown[0]) == pytest.approx(40.0, abs=1e-9)
    assert grown.mean(axis=0) == pytest.approx(np.array([centre, centre]), abs=1e-9)


@pytest.mark.parametrize("centre", [0.0, 4000.0, 8000.0, 20000.0, -8000.0])
@pytest.mark.parametrize("thin", [0.01, 0.1, 0.5, 40.0])
@pytest.mark.parametrize("axis", ["width", "height", "both"])
def test_grow_obb_collapses_a_side_shrunk_by_its_own_length_anywhere(
    centre: float, thin: float, axis: str
) -> None:
    turns = [0.0, 13.0, 26.0, 32.0, 45.0, 90.0, 113.0, 169.0, 200.0, 301.0]
    other = 0.3 if axis == "both" else 40.0
    width, height = (other, thin) if axis == "height" else (thin, other)
    boxes = np.array(
        [box(centre, centre, width, height, degrees) for degrees in turns]
        + [_native_box(centre, centre, width, height, degrees) for degrees in turns]
    )
    dw = -width if axis in ("width", "both") else 0.0
    dh = -height if axis in ("height", "both") else 0.0

    grown = grow_obb(boxes, dw, dh)

    # Bit-for-bit: the paired corners are one point.
    if axis in ("width", "both"):
        assert np.array_equal(grown[:, 0], grown[:, 1])
        assert np.array_equal(grown[:, 3], grown[:, 2])
    if axis in ("height", "both"):
        assert np.array_equal(grown[:, 0], grown[:, 3])
        assert np.array_equal(grown[:, 1], grown[:, 2])
    assert quad_area(grown).tolist() == [0.0] * len(boxes)
    kept = obb_side_lengths(grown)
    if axis == "width":
        assert kept[:, 1] == pytest.approx(np.full(len(boxes), 40.0), abs=1e-9)
    elif axis == "height":
        assert kept[:, 0] == pytest.approx(np.full(len(boxes), 40.0), abs=1e-9)
    assert grown.mean(axis=1) == pytest.approx(
        np.full((len(boxes), 2), centre), abs=1e-9
    )


@pytest.mark.parametrize("degrees", [0.0, 32.0, 113.0, 200.0])
@pytest.mark.parametrize("axis", ["width", "height"])
def test_grow_obb_keeps_a_millionth_of_a_pixel_far_from_the_origin(
    degrees: float, axis: str
) -> None:
    # The allowance at coordinate 8,000 is about 1.4e-11 px; 1e-6 px is a side.
    width, height = (0.5, 40.0) if axis == "width" else (40.0, 0.5)
    corners = np.array([box(8000, 8000, width, height, degrees)])
    left = 1e-6
    dw, dh = (-(0.5 - left), 0.0) if axis == "width" else (0.0, -(0.5 - left))

    grown = grow_obb(corners, dw, dh)

    sides = obb_side_lengths(grown)[0]
    thin, long = (sides[0], sides[1]) if axis == "width" else (sides[1], sides[0])
    assert thin == pytest.approx(left, rel=1e-4)
    assert long == pytest.approx(40.0, abs=1e-9)
    assert not np.array_equal(grown[0, 0], grown[0, 1])
    assert not np.array_equal(grown[0, 0], grown[0, 3])
    assert quad_area(grown)[0] == pytest.approx(40.0 * left, rel=1e-4)


@pytest.mark.parametrize("repeated", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_grow_obb_leaves_a_box_with_a_repeated_corner_unchanged(
    repeated: int, reverse: bool
) -> None:
    # Corner `repeated` coincides with the next one: that edge has zero length.
    # The two mean axes still have a length, so only the edges tell.
    corners = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]])
    corners[(repeated + 1) % 4] = corners[repeated]
    boxes = np.array([corners[::-1] if reverse else corners, box(50, 40, 20, 10, 0)])

    grown = grow_obb(boxes, 1, 1)

    assert grown[0].tolist() == boxes[0].tolist()
    # The healthy box in the same call still grows.
    assert corners_to_xyxy(grown[1:]).tolist() == [[39.5, 34.5, 60.5, 45.5]]


def test_grow_obb_scales_a_quadrilateral_about_its_centroid() -> None:
    # Between the midpoints of opposite edges: width 8 along x, height 4 along y.
    # The centroid is (5, 2). Doubling a size doubles the offsets along its axis.
    wider = grow_obb(np.array([TRAPEZOID]), 8, 0)
    taller = grow_obb(np.array([TRAPEZOID]), 0, 4)

    assert wider.tolist() == [[[-5.0, 0.0], [15.0, 0.0], [11.0, 4.0], [-1.0, 4.0]]]
    assert taller == pytest.approx(
        np.array([[[0.0, -2.0], [10.0, -2.0], [8.0, 6.0], [2.0, 6.0]]])
    )


def test_grow_obb_adds_exact_lengths_to_a_parallelogram() -> None:
    parallelogram = np.array([[[0.0, 0.0], [10.0, 0.0], [13.0, 4.0], [3.0, 4.0]]])

    grown = grow_obb(parallelogram, 4, 5)

    assert obb_side_lengths(grown) == pytest.approx(np.array([[14.0, 10.0]]))
    assert grown.mean(axis=1) == pytest.approx(parallelogram.mean(axis=1))
    assert obb_angle(grown) == pytest.approx(obb_angle(parallelogram))


def test_translate_obb() -> None:
    boxes = np.array([box(200, 150, 120, 40, 30), TRAPEZOID])

    moved = translate_obb(boxes, 5, -3)
    moved_per_box = translate_obb(boxes, [1, 2], [10, 20])

    assert moved == pytest.approx(boxes + np.array([5.0, -3.0]))
    assert moved_per_box[1].tolist() == [[2, 20], [12, 20], [10, 24], [4, 24]]
    assert obb_side_lengths(moved) == pytest.approx(obb_side_lengths(boxes))


# ---------------------------------------------------------------- min area


def assert_corner_order(rectangle: np.ndarray) -> None:
    width, height = obb_side_lengths(rectangle[None])[0]
    angle = obb_angle(rectangle[None])[0]
    assert width >= height - 1e-6
    assert -math.pi / 2 < angle <= math.pi / 2 + 1e-12
    # corner1 -> corner2 is the front direction turned clockwise on screen
    front, side = rectangle[1] - rectangle[0], rectangle[2] - rectangle[1]
    assert front[0] * side[1] - front[1] * side[0] >= 0
    assert rectangle[0] + rectangle[2] == pytest.approx(rectangle[1] + rectangle[3])
    assert abs(front @ side) <= 1e-6 * max(width * height, 1.0)


def test_min_area_obb_of_one_box_is_that_box() -> None:
    rectangle = min_area_obb(TILTED)

    assert rectangle.shape == (4, 2)
    assert rectangle == pytest.approx(TILTED[0], abs=1e-4)
    assert_corner_order(rectangle)


def test_min_area_obb_around_two_boxes_in_a_row() -> None:
    step = np.array([math.cos(math.radians(30)), math.sin(math.radians(30))]) * 100
    members = np.array(
        [box(100, 100, 40, 20, 30), box(100 + step[0], 100 + step[1], 40, 20, 30)]
    )

    rectangle = min_area_obb(members)

    # 100 px between the centres, plus half a box at each end.
    assert rectangle == pytest.approx(
        np.array(box(100 + step[0] / 2, 100 + step[1] / 2, 140, 20, 30)), abs=1e-3
    )
    assert_corner_order(rectangle)


@pytest.mark.parametrize(
    "members,expected",
    [
        # the longer side becomes the width, pointing right
        ([box(50, 50, 10, 40, 30)], box(50, 50, 40, 10, -60)),
        ([box(50, 50, 40, 10, 150)], box(50, 50, 40, 10, -30)),
        ([box(50, 50, 40, 10, -170)], box(50, 50, 40, 10, 10)),
        # a vertical box points straight down
        ([box(50, 50, 10, 40, 0)], box(50, 50, 40, 10, 90)),
        ([box(50, 50, 40, 10, -90)], box(50, 50, 40, 10, 90)),
        # a square takes the direction closer to the x axis
        ([box(50, 50, 20, 20, 100)], box(50, 50, 20, 20, 10)),
        ([box(50, 50, 20, 20, 0)], box(50, 50, 20, 20, 0)),
        # a square at 45 degrees points down-right
        ([box(50, 50, 20, 20, 45)], box(50, 50, 20, 20, 45)),
        ([box(50, 50, 20, 20, -45)], box(50, 50, 20, 20, 45)),
    ],
)
def test_min_area_obb_corner_order_is_fixed(members, expected) -> None:
    rectangle = min_area_obb(np.array(members))

    assert rectangle == pytest.approx(np.array(expected), abs=1e-3)
    assert_corner_order(rectangle)


def test_min_area_obb_contains_every_member_and_is_not_larger_than_needed() -> None:
    for seed in range(40):
        members = random_boxes(5, seed=100 + seed, span=300)

        rectangle = min_area_obb(members)

        assert_corner_order(rectangle)
        hull = Polygon(members.reshape(-1, 2)).convex_hull
        fitted = Polygon(rectangle)
        assert fitted.buffer(1e-6).contains(hull)
        reference = hull.minimum_rotated_rectangle.area
        assert fitted.area == pytest.approx(reference, rel=1e-4)


def test_min_area_obb_accepts_points_and_tensors() -> None:
    points = TILTED.reshape(-1, 2)

    assert min_area_obb(points) == pytest.approx(min_area_obb(TILTED))
    assert min_area_obb(torch.tensor(TILTED)) == pytest.approx(min_area_obb(TILTED))


def test_min_area_obb_of_a_point_and_of_a_line() -> None:
    point = min_area_obb(np.array([POINT]))
    line = min_area_obb(np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]]))

    assert point.tolist() == [[3.0, 3.0]] * 4
    assert quad_area(line[None])[0] == 0.0
    assert obb_side_lengths(line[None])[0] == pytest.approx(
        [math.hypot(10, 10), 0.0], abs=1e-6
    )
    assert obb_angle(line[None])[0] == pytest.approx(math.radians(45), abs=1e-6)


@pytest.mark.parametrize(
    "points,start,end",
    [
        # a slope that is not 0, 45 or 90 degrees
        ([[0, 0], [1000, 300], [2000, 600]], [0, 0], [2000, 600]),
        ([[1000, 300], [2000, 600], [0, 0]], [0, 0], [2000, 600]),
        ([[2000, 600], [1000, 300], [0, 0]], [0, 0], [2000, 600]),
        ([[0, 0], [700, -100], [2100, -300]], [0, 0], [2100, -300]),
        # large spans and far origins
        ([[0, 0], [3e6, 7e6], [6e6, 14e6]], [0, 0], [6e6, 14e6]),
        (
            [[1e8, 1e8], [1e8 + 3, 1e8 + 7], [1e8 + 9, 1e8 + 21]],
            [1e8, 1e8],
            [1e8 + 9, 1e8 + 21],
        ),
        # horizontal points right, vertical points straight down
        ([[9, 4], [1, 4], [5, 4]], [1, 4], [9, 4]),
        ([[5, 9], [5, 1], [5, 3]], [5, 1], [5, 9]),
        # repeated points
        ([[0, 0], [0, 0], [10, 3], [10, 3], [5, 1.5]], [0, 0], [10, 3]),
        ([[7, 7], [1, 2]], [1, 2], [7, 7]),
    ],
)
def test_min_area_obb_of_collinear_points_has_exactly_zero_area(
    points, start, end
) -> None:
    rectangle = min_area_obb(np.array(points, dtype=np.float64))

    # Built from the two extreme points themselves: a -> b, b, a.
    assert rectangle.tolist() == [start, end, end, start]
    assert quad_area(rectangle[None])[0] == 0.0
    assert obb_side_lengths(rectangle[None])[0, 1] == 0.0
    angle = obb_angle(rectangle[None])[0]
    assert -math.pi / 2 < angle <= math.pi / 2


def test_min_area_obb_of_collinear_box_corners() -> None:
    # Two collapsed boxes on one line at a slope of 0.3.
    members = np.array(
        [
            [[0, 0], [100, 30], [100, 30], [0, 0]],
            [[200, 60], [300, 90], [300, 90], [200, 60]],
        ],
        dtype=np.float64,
    )

    rectangle = min_area_obb(members)

    assert rectangle.tolist() == [[0, 0], [300, 90], [300, 90], [0, 0]]
    assert quad_area(rectangle[None])[0] == 0.0


def test_min_area_obb_keeps_the_area_of_a_thin_box() -> None:
    # 2000 x 0.01 px: thin, but 5,000 times thicker than the collinear tolerance.
    thin = np.array([box(1000, 300, 2000, 0.01, 16.7)])

    rectangle = min_area_obb(thin)

    assert quad_area(rectangle[None])[0] > 0.0
    assert obb_side_lengths(rectangle[None])[0, 1] >= 0.01 - 1e-9
    assert_corner_order(rectangle)


def assert_points_inside(rectangle: np.ndarray, points: np.ndarray) -> None:
    """Every point lies inside the rectangle, to within 1e-8 px."""
    width, height = obb_side_lengths(rectangle[None])[0]
    front = (rectangle[1] - rectangle[0]) / width
    side = (rectangle[3] - rectangle[0]) / height
    offsets = points.reshape(-1, 2) - rectangle[0]
    along_front, along_side = offsets @ front, offsets @ side
    assert along_front.min() >= -1e-8 and along_front.max() <= width + 1e-8
    assert along_side.min() >= -1e-8 and along_side.max() <= height + 1e-8


@pytest.mark.parametrize("copies", [1, 2])
def test_min_area_obb_of_a_thin_long_rectangle_is_not_wider_than_it(
    copies: int,
) -> None:
    """The float32 angle of ``cv2.minAreaRect`` gave this box an area of 4002.13."""
    members = np.array([box(2100, 500, 4000, 1, 169)] * copies)

    rectangle = min_area_obb(members)

    assert quad_area(rectangle[None])[0] == pytest.approx(4000.0, rel=1e-9)
    assert obb_side_lengths(rectangle[None])[0] == pytest.approx(
        np.array([4000.0, 1.0]), rel=1e-9
    )
    assert_corner_order(rectangle)
    assert_points_inside(rectangle, members)


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize(
    "width, height",
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (40.0, 1.0),
        (400.0, 1.0),
        (4000.0, 1.0),
        (1.0, 4000.0),
        (2000.0, 0.5),
        (120.0, 40.0),
    ],
)
@pytest.mark.parametrize("degrees", [0.0, 30.0, 45.0, 90.0, 113.0, 169.0, -60.0])
def test_min_area_obb_of_one_rectangle_has_the_area_of_that_rectangle(
    copies: int, width: float, height: float, degrees: float
) -> None:
    for cx, cy in ((2100.0, 500.0), (0.0, 0.0), (-3000.0, 7000.0)):
        members = np.array([box(cx, cy, width, height, degrees)] * copies)

        rectangle = min_area_obb(members)

        assert quad_area(rectangle[None])[0] == pytest.approx(width * height, rel=1e-9)
        assert sorted(obb_side_lengths(rectangle[None])[0]) == pytest.approx(
            sorted([width, height]), rel=1e-9
        )
        assert_corner_order(rectangle)
        assert_points_inside(rectangle, members)


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("width, height", [(4000.0, 0.4), (500.0, 0.05)])
@pytest.mark.parametrize("degrees", [0.0, 45.0, 113.0, 122.0, 169.0])
def test_min_area_obb_keeps_the_area_at_the_thinnest_documented_ratio(
    copies: int, width: float, height: float, degrees: float
) -> None:
    """The 1e-9 bound is documented down to a short side of 1e-4 of the long one.

    Below that ratio the bound is not promised. At 3e-8 and below the hull
    points, which are picked in ``float32``, can merge: a 4000 x 0.00003 px
    rectangle at 122 degrees, centre (2100, 500), gets twice its area. The
    docstring of ``min_area_obb`` states this; no test pins the doubled area.
    """
    for cx, cy in ((2100.0, 500.0), (-3000.0, 7000.0)):
        members = np.array([box(cx, cy, width, height, degrees)] * copies)

        rectangle = min_area_obb(members)

        assert quad_area(rectangle[None])[0] == pytest.approx(width * height, rel=1e-9)
        assert_corner_order(rectangle)
        assert_points_inside(rectangle, members)


def test_min_area_obb_of_a_group_contains_every_member_point() -> None:
    generator = np.random.default_rng(29)
    for _ in range(300):
        members = np.array(
            [
                box(
                    generator.uniform(-4000, 4000),
                    generator.uniform(-4000, 4000),
                    generator.uniform(0.5, 3000),
                    generator.uniform(0.5, 60),
                    generator.uniform(-180, 180),
                )
                for _ in range(generator.integers(1, 6))
            ]
        )

        rectangle = min_area_obb(members)

        assert_corner_order(rectangle)
        assert_points_inside(rectangle, members)


@pytest.mark.parametrize(
    "broken",
    [
        EMPTY,
        [],
        np.array([WITH_NAN]),
        np.array([WITH_INF]),
        np.zeros((3, 5, 2)),
        np.zeros((4, 3)),
    ],
)
def test_min_area_obb_rejects_no_points_and_non_finite_points(broken) -> None:
    with pytest.raises(ValueError):
        min_area_obb(broken)


@pytest.mark.parametrize(
    "broken",
    [0, 1.5, np.float64(3.0), [1, 2, 3], np.zeros((2, 2, 4, 2)), torch.tensor(2.0)],
)
def test_min_area_obb_rejects_a_scalar_and_other_wrong_shapes(broken) -> None:
    # A scalar used to raise IndexError: its shape was indexed before its rank
    # was checked.
    with pytest.raises(ValueError, match=r"shape \(M, 4, 2\) or \(K, 2\)"):
        min_area_obb(broken)
