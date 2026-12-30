import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
import shapely
import supervision as sv
import torch
from roboflow_workflows.core_steps.common import oriented_geometry
from roboflow_workflows.core_steps.common.oriented import (
    CORNERS,
    native_corners,
    native_obb_from_inference,
    replace_native_corners,
    serialise_native_obb,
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
# Two more shapes a warp can give: an outline that crosses itself, and a simple
# quadrilateral with one corner pushed inwards.
BOW_TIE = [[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]]
CONCAVE = [[0.0, 0.0], [10.0, 0.0], [2.0, 2.0], [0.0, 10.0]]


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


@pytest.mark.parametrize("n", [67110012, 67110011])
def test_quad_area_of_the_reported_sliver_is_the_same_in_every_listing(n: int) -> None:
    """One outline whose area came out as 0.0 or 9.3e-10, by start corner.

    The two diagonals are ``(2n + 1, 2n - 1) / 32768`` and ``(1, 1) / 32768``,
    so the area is exactly ``1 / 32768**2``. Every corner is an exact float.
    """
    whole = np.array([[0, 0], [n, n - 1], [2 * n + 1, 2 * n - 1], [n + 1, n]])
    listed = all_listings(whole.astype(np.float64) / 32768)
    assert len(listed) == 8

    assert quad_area(listed).tolist() == [1 / 32768**2] * 8


def test_quad_area_does_not_depend_on_how_a_box_is_listed() -> None:
    rng = np.random.default_rng(151)
    rectangles = random_boxes(5_000, seed=157)
    # Thin, large and far away: where rounding differs most between listings.
    rectangles[:2_000] = [
        box(
            rng.uniform(-1, 1) * 10 ** rng.uniform(0, 7),
            rng.uniform(-1, 1) * 10 ** rng.uniform(0, 7),
            10 ** rng.uniform(-3, 4),
            10 ** rng.uniform(-6, 2),
            rng.uniform(-180, 180),
        )
        for _ in range(2_000)
    ]
    # Any four points: convex, concave and self-crossing outlines.
    quadrilaterals = rng.uniform(-500, 500, (5_000, 4, 2)) * 10 ** rng.uniform(
        -3, 4, (5_000, 1, 1)
    )

    for boxes in (rectangles, quadrilaterals):
        areas = quad_area(boxes)
        assert (areas > 0).all() and np.isfinite(areas).all()
        for listing in LISTINGS:
            assert same_bits(quad_area(boxes[:, listing]), areas)
    # The value is the area: the shoelace formula in exact arithmetic.
    for corners, area in zip(rectangles[:300], quad_area(rectangles[:300])):
        exact = [(Fraction(float(x)), Fraction(float(y))) for x, y in corners]
        following = exact[1:] + exact[:1]
        doubled = sum(
            (x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(exact, following)),
            Fraction(0),
        )
        assert area == pytest.approx(float(abs(doubled) / 2), rel=1e-6)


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
        assert oriented_iou(empty, empty).dtype == np.float64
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
    """Reference 1: one pair at a time through the object API of ``shapely``.

    The union comes from its own ``shapely`` operation, not from the sum of the
    two areas that ``oriented_iou`` uses.
    """
    polygon_a, polygon_b = Polygon(first), Polygon(second)
    union = polygon_a.union(polygon_b).area
    return polygon_a.intersection(polygon_b).area / union if union > 0 else 0.0


def _shoelace(points: np.ndarray) -> float:
    x, y = (points - points[0]).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def clipped_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Reference 2, without ``shapely``: clip one convex box by the other.

    Sutherland-Hodgman clipping in ``float64``, in coordinates relative to the
    first corner. Valid for convex boxes only.
    """
    origin = np.asarray(first, dtype=np.float64)[0]
    subject = np.asarray(first, dtype=np.float64) - origin
    clip = np.asarray(second, dtype=np.float64) - origin
    area_a, area_b = abs(_shoelace(subject)), abs(_shoelace(clip))
    inside_sign = 1.0 if _shoelace(clip) > 0 else -1.0
    points = [tuple(point) for point in subject]
    for index in range(4):
        start, end = clip[index], clip[(index + 1) % 4]

        def side(point: tuple) -> float:
            return inside_sign * (
                (end[0] - start[0]) * (point[1] - start[1])
                - (end[1] - start[1]) * (point[0] - start[0])
            )

        kept = []
        for position, current in enumerate(points):
            previous = points[position - 1]
            current_side, previous_side = side(current), side(previous)
            if (current_side >= 0) != (previous_side >= 0):
                ratio = previous_side / (previous_side - current_side)
                kept.append(
                    (
                        previous[0] + ratio * (current[0] - previous[0]),
                        previous[1] + ratio * (current[1] - previous[1]),
                    )
                )
            if current_side >= 0:
                kept.append(current)
        points = kept
        if not points:
            break
    shared = abs(_shoelace(np.array(points))) if len(points) >= 3 else 0.0
    union = area_a + area_b - shared
    return shared / union if union > 0 else 0.0


def pairwise_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``oriented_iou`` of row ``i`` against row ``i``, one call per pair."""
    return np.array(
        [
            oriented_iou(first[i : i + 1], second[i : i + 1])[0, 0]
            for i in range(len(first))
        ]
    )


def overlapping_random_pairs(count: int, seeds: tuple) -> tuple:
    """Random rotated boxes; half of the second set is moved onto the first."""
    first, second = random_boxes(count, seed=seeds[0]), random_boxes(count, seeds[1])
    rng, half = np.random.default_rng(seeds[2]), count // 2
    second[:half] += (first[:half].mean(axis=1) - second[:half].mean(axis=1))[
        :, None, :
    ] + rng.uniform(-20, 20, (half, 1, 2))
    return first, second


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

    def upright_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        """The upright formula in float64."""
        a, b = boxes_a[:, None, :], boxes_b[None, :, :]
        shared_width = np.clip(
            np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None
        )
        shared_height = np.clip(
            np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None
        )
        shared = shared_width * shared_height
        area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
        area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        return shared / (area_a + area_b - shared)

    result = oriented_iou(as_corners(first), as_corners(second))
    from_supervision = sv.box_iou_batch(first, second)

    assert result.shape == (60, 80)
    assert (result > 0).sum() > 1_000, "the boxes must overlap"
    assert np.abs(result - upright_iou(first, second)).max() <= 1e-9
    # `sv.box_iou_batch` returns float32 values, so it cannot agree to 1e-9:
    # the nearest float32 value is up to 6e-8 away from a float64 value in
    # [0, 1]. Largest difference measured on supervision 0.30.9: 3.0e-8.
    assert from_supervision.dtype == np.float32
    assert np.abs(result - from_supervision).max() <= 6e-8
    assert np.array_equal(result == 0.0, from_supervision == 0.0)


def test_oriented_iou_stays_within_1e_6_of_both_references_on_random_pairs() -> None:
    count = 20_000
    first, second = overlapping_random_pairs(count, seeds=(17, 23, 29))

    result = pairwise_iou(first, second)
    reference = np.array([shapely_iou(a, b) for a, b in zip(first, second)])
    clipped = np.array([clipped_iou(a, b) for a, b in zip(first, second)])

    assert (reference > 0.05).sum() > 6_000, "the pairs must overlap"
    assert np.abs(result - reference).max() <= 1e-6
    assert np.abs(result - clipped).max() <= 1e-6
    assert result.dtype == np.float64
    assert ((0.0 <= result) & (result <= 1.0)).all()


def test_oriented_iou_agrees_with_supervision_on_random_pairs() -> None:
    """``sv.oriented_box_iou_batch`` is compared here only; no block code calls it.

    It is reliable for random pairs (largest difference measured on supervision
    0.30.9: 2.9e-7) and not for boxes that are nearly the same box, so only
    random pairs are compared.
    """
    count = 3_000
    first, second = overlapping_random_pairs(count, seeds=(53, 59, 61))

    result = pairwise_iou(first, second)
    reference = np.array(
        [
            sv.oriented_box_iou_batch(first[i : i + 1], second[i : i + 1])[0, 0]
            for i in range(count)
        ]
    )

    assert (result > 0.05).sum() > 1_000, "the pairs must overlap"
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


def test_oriented_iou_is_as_exact_on_thin_long_boxes() -> None:
    count = 6_000
    first, second = thin_long_pairs(count, seed=43)

    result = pairwise_iou(first, second)
    against_itself = pairwise_iou(first, first.copy())
    reference = np.array([shapely_iou(a, b) for a, b in zip(first, second)])
    clipped = np.array([clipped_iou(a, b) for a, b in zip(first, second)])

    assert (reference > 0.05).sum() > 5_000, "the pairs must overlap"
    assert np.abs(result - reference).max() <= 1e-6
    assert np.abs(result - clipped).max() <= 1e-6
    assert ((0.0 <= result) & (result <= 1.0)).all()
    assert (against_itself == 1.0).all()


def test_oriented_iou_matrix_matches_pairwise_references() -> None:
    first, second = random_boxes(40, seed=31, span=200), random_boxes(30, 37, 200)

    matrix = oriented_iou(first, second)
    reference = np.array([[shapely_iou(a, b) for b in second] for a in first])
    clipped = np.array([[clipped_iou(a, b) for b in second] for a in first])

    assert matrix.shape == (40, 30) and matrix.dtype == np.float64
    assert (matrix > 0).sum() > 300, "the boxes must overlap"
    assert np.abs(matrix - reference).max() <= 1e-6
    assert np.abs(matrix - clipped).max() <= 1e-6
    # A value of the matrix is the value of the pair computed on its own.
    assert matrix[7, 11] == oriented_iou(first[7:8], second[11:12])[0, 0]


def float32_rounding(corners: list) -> list:
    return np.array(corners, dtype=np.float32).astype(np.float64).tolist()


NEARLY_COLLINEAR_CASES = [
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
    ("shifted by 0.01 px", box(200, 150, 120, 40, 30), box(200.01, 150, 120, 40, 30)),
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
    ("containment, other angle", box(200, 150, 120, 80, 30), box(200, 150, 30, 30, 75)),
    ("far apart", box(0, 0, 10, 10, 10), box(500, 500, 10, 10, 50)),
    # The next four pairs are the ones `sv.oriented_box_iou_batch` of
    # supervision 0.30.9 gets wrong: 0.70154, 0.47337, 0.0, and 0.99998 or
    # 0.64497 depending on the argument order. Correct: 0.99998 to 1.0.
    (
        "120x4 px at 113 degrees, turned by 1e-6 radians",
        box(200, 150, 120, 4, 113),
        box(200, 150, 120, 4, 113 + math.degrees(1e-6)),
    ),
    (
        "300x40 px at 1 degree, against its float32 rounding",
        box(150, 300, 300, 40, 1),
        float32_rounding(box(150, 300, 300, 40, 1)),
    ),
    (
        "20x20 px at 36 degrees, moved by 1e-6 px along both axes",
        box(200, 150, 20, 20, 36),
        box(200 + 1e-6, 150 + 1e-6, 20, 20, 36),
    ),
    (
        "120x4 px at 128 degrees, turned by 1e-6 radians",
        box(200, 150, 120, 4, 128),
        box(200, 150, 120, 4, 128 + math.degrees(1e-6)),
    ),
]
# Pairs of boxes that differ by less than 2e-4 px and must score above 0.9999.
NEARLY_IDENTICAL_NAMES = [name for name, _, _ in NEARLY_COLLINEAR_CASES[-4:]]


@pytest.mark.parametrize(
    "name,first,second",
    NEARLY_COLLINEAR_CASES,
    ids=[name for name, _, _ in NEARLY_COLLINEAR_CASES],
)
def test_oriented_iou_on_nearly_collinear_cases(name: str, first, second) -> None:
    first, second = np.array([first]), np.array([second])

    result = oriented_iou(first, second)[0, 0]

    assert result == pytest.approx(shapely_iou(first[0], second[0]), abs=1e-6), name
    assert result == pytest.approx(clipped_iou(first[0], second[0]), abs=1e-6), name
    assert 0.0 <= result <= 1.0
    assert result == oriented_iou(second, first)[0, 0]
    if name in NEARLY_IDENTICAL_NAMES:
        assert not np.array_equal(first, second)
        assert np.abs(first - second).max() < 2e-4
        assert result > 0.9999


def test_oriented_iou_known_values() -> None:
    tilted = TILTED
    half = np.array([box(200, 150, 60, 20, 30)])
    crossing = np.array([box(200, 150, 120, 40, -30)])
    upright = np.array([box(100, 100, 50, 50, 0)])

    assert oriented_iou(tilted, tilted.copy())[0, 0] == 1.0
    assert oriented_iou(tilted, half)[0, 0] == pytest.approx(0.25, abs=1e-12)
    # Two 40 px wide strips crossing at 60 degrees share a 40/sin(60) rhombus.
    shared = 40 * 40 / math.sin(math.radians(60))
    assert oriented_iou(tilted, crossing)[0, 0] == pytest.approx(
        shared / (9600 - shared), abs=1e-12
    )
    # Shifted by half of its width: 1250 shared of 3750 covered.
    assert oriented_iou(upright, upright + [25.0, 0.0])[0, 0] == pytest.approx(
        1 / 3, abs=1e-12
    )
    # Touching along an edge or at a corner is no overlap.
    assert oriented_iou(upright, upright + [50.0, 0.0])[0, 0] == 0.0
    assert oriented_iou(upright, upright + [50.0, 50.0])[0, 0] == 0.0


def nearly_identical_sweep() -> tuple:
    """The kind of pairs `sv.oriented_box_iou_batch` scores too low.

    30 box sizes, 36 angles, 4 ways of making an almost equal second box.
    """
    first, second = [], []
    for width in (20, 60, 120, 200, 300):
        for height in (1, 4, 10, 20, 40, 120):
            for degrees in range(0, 180, 5):
                corners = box(200, 150, width, height, degrees)
                first += [corners] * 4
                second += [
                    box(200, 150, width, height, degrees + math.degrees(1e-6)),
                    box(200, 150, width, height, degrees + math.degrees(1e-7)),
                    box(200 + 1e-6, 150 + 1e-6, width, height, degrees),
                    float32_rounding(corners),
                ]
    return np.array(first), np.array(second)


def test_oriented_iou_of_nearly_identical_boxes_is_exact() -> None:
    first, second = nearly_identical_sweep()
    assert len(first) == 4_320
    assert np.abs(first - second).max() < 2e-4

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)
    reference = np.array([shapely_iou(a, b) for a, b in zip(first, second)])
    clipped = np.array([clipped_iou(a, b) for a, b in zip(first, second)])

    assert np.abs(forward - reference).max() <= 1e-6
    assert np.abs(forward - clipped).max() <= 1e-6
    assert forward.min() > 0.999
    assert np.array_equal(forward, backward)


def boxes_of_every_kind() -> np.ndarray:
    """Random boxes, nearly identical boxes, equal boxes and broken boxes."""
    first, second = nearly_identical_sweep()
    return np.concatenate(
        (
            random_boxes(60, seed=71, span=200),
            first[::97],
            second[::97],
            first[::97],
            np.array([TRAPEZOID, POINT, LINE, WITH_NAN, WITH_INF, BOW_TIE, CONCAVE]),
        )
    )


def test_oriented_iou_is_symmetric() -> None:
    first, second = boxes_of_every_kind(), boxes_of_every_kind()[::-2].copy()

    forward, backward = oriented_iou(first, second), oriented_iou(second, first)

    assert forward.shape == (len(first), len(second))
    assert (forward > 0.999).sum() > 100, "nearly identical boxes must be compared"
    assert np.array_equal(forward, backward.T)


def test_oriented_iou_does_not_depend_on_the_row_order() -> None:
    first, second = boxes_of_every_kind(), boxes_of_every_kind()[::-2].copy()
    rng = np.random.default_rng(73)
    order_a, order_b = rng.permutation(len(first)), rng.permutation(len(second))

    matrix = oriented_iou(first, second)
    reordered = oriented_iou(first[order_a], second[order_b])

    assert np.array_equal(reordered, matrix[np.ix_(order_a, order_b)])
    # The other rows do not matter either: a pair alone gives the same value.
    for row, column in ((0, 0), (65, 3), (len(first) - 8, len(second) - 1)):
        alone = oriented_iou(first[row : row + 1], second[column : column + 1])
        assert alone[0, 0] == matrix[row, column]


def test_oriented_iou_does_not_depend_on_object_identity() -> None:
    boxes = boxes_of_every_kind()

    same_object = oriented_iou(boxes, boxes)
    copied = oriented_iou(boxes, boxes.copy())

    assert np.array_equal(same_object, copied)
    assert np.array_equal(same_object, same_object.T)
    assert np.array_equal(same_object, oriented_iou(boxes.tolist(), boxes))
    assert np.array_equal(
        same_object, oriented_iou(torch.tensor(boxes), torch.tensor(boxes))
    )
    # The last seven rows: a trapezoid, five boxes without a footprint and a
    # concave quadrilateral.
    valid = np.ones(len(boxes), dtype=bool)
    valid[-6:-1] = False
    assert (np.diag(same_object)[valid] == 1.0).all()
    assert (same_object[~valid] == 0.0).all() and (same_object[:, ~valid] == 0.0).all()


def test_oriented_iou_of_one_nearly_identical_pair_in_every_arrangement() -> None:
    """The pair for which ``sv.oriented_box_iou_batch`` depends on the order.

    A 120x4 px box at 128 degrees and the same box turned by 1e-6 rad.
    Supervision 0.30.9 gives 0.99998 for (A, B) and 0.64497 for (B, A).
    """
    first = np.array([box(200, 150, 120, 4, 128)])
    second = np.array([box(200, 150, 120, 4, 128 + math.degrees(1e-6))])
    reference = shapely_iou(first[0], second[0])
    assert reference == pytest.approx(0.99998498, abs=1e-7)
    rows, reversed_rows = np.concatenate((first, second)), np.concatenate(
        (second, first)
    )

    forward, backward = (
        oriented_iou(first, second)[0, 0],
        oriented_iou(second, first)[0, 0],
    )
    matrix, reversed_matrix = oriented_iou(rows, rows), oriented_iou(
        reversed_rows, reversed_rows
    )

    assert forward == pytest.approx(reference, abs=1e-6)
    assert forward == backward
    assert matrix.tolist() == [[1.0, forward], [forward, 1.0]]
    assert np.array_equal(matrix, reversed_matrix)
    assert np.array_equal(matrix, oriented_iou(rows, rows.copy()))


def test_oriented_iou_of_quadrilaterals() -> None:
    trapezoid, concave = np.array([TRAPEZOID]), np.array([CONCAVE])
    upright = np.array([box(5, 2, 6, 6, 0)])

    # The trapezoid covers 32 px. The box spans x from 2 to 8 and y from -1 to
    # 5, so it holds the 6x4 px middle part of the trapezoid: 24 px.
    assert shapely_iou(TRAPEZOID, upright[0]) == pytest.approx(24 / (32 + 36 - 24))
    assert oriented_iou(trapezoid, upright)[0, 0] == pytest.approx(24 / 44, abs=1e-12)
    # A concave quadrilateral whose outline does not cross itself is exact too.
    assert oriented_iou(concave, concave.copy())[0, 0] == 1.0
    assert oriented_iou(concave, upright)[0, 0] == pytest.approx(
        shapely_iou(CONCAVE, upright[0]), abs=1e-12
    )
    assert 0.0 < oriented_iou(concave, upright)[0, 0] < 1.0


def test_oriented_iou_of_one_box_listed_in_another_corner_order() -> None:
    other_start = np.roll(TILTED, 1, axis=1)
    other_winding = TILTED[:, ::-1]

    # The same footprint: exactly 1.0, in either argument order.
    assert oriented_iou(TILTED, other_start)[0, 0] == 1.0
    assert oriented_iou(other_winding, TILTED)[0, 0] == 1.0
    # Corners 0, 2, 1, 3 of a rectangle: the outline crosses itself.
    crossed = TILTED[:, [0, 2, 1, 3]]
    assert oriented_iou(crossed, TILTED)[0, 0] == 0.0


def test_oriented_iou_of_boxes_without_a_footprint_is_zero() -> None:
    unit = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    broken = np.array(
        [
            POINT,
            LINE,
            WITH_NAN,
            WITH_INF,
            BOW_TIE,
            unit * 1e200,  # its area is not a float64 number
            unit * 1.01e75,  # a coordinate above the documented limit
            unit * 0.99e-75,  # an area below the documented limit
            unit * 5e-324,  # the smallest float64 number
        ]
    )
    good = np.array([box(0.5, 0.5, 1, 1, 0), box(5, 5, 12, 12, 0)])
    count = len(broken)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        against_good = oriented_iou(broken, good)
        against_itself = oriented_iou(broken, broken.copy())
        good_against_broken = oriented_iou(good, broken)

    assert against_good.tolist() == [[0.0, 0.0]] * count
    assert against_itself.tolist() == [[0.0] * count] * count
    assert good_against_broken.tolist() == [[0.0] * count] * 2


# At 0.6e75 the largest coordinate of the shifted box is 0.9e75.
@pytest.mark.parametrize("scale", [1e-74, 1e-40, 1e-6, 1.0, 1e9, 1e40, 0.6e75])
def test_oriented_iou_is_measured_up_to_the_documented_limits(scale: float) -> None:
    unit = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    first = unit * scale
    shifted = first + [0.5 * scale, 0.0]
    tilted = np.array([box(0.5, 0.5, 1, 1, 30)]) * scale

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        against_itself = oriented_iou(first, first.copy())[0, 0]
        against_shifted = oriented_iou(first, shifted)[0, 0]
        against_tilted = oriented_iou(first, tilted)[0, 0]

    assert against_itself == 1.0
    # Shifted by half of its width: one third of the covered area is shared.
    assert against_shifted == pytest.approx(1 / 3, abs=1e-12)
    # The score does not depend on the size of the two boxes.
    assert against_tilted == pytest.approx(
        oriented_iou(unit, np.array([box(0.5, 0.5, 1, 1, 30)]))[0, 0], abs=1e-12
    )
    assert 0.5 < against_tilted < 1.0


def both_scores(first, second, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Row ``i`` against row ``i``: the plain scores and the grid scores.

    ``oriented_iou`` returns the plain score of a pair unless the grid
    contradicts it: the two scores differ by more than the tolerance, or the
    two shared areas differ by an amount that is material and resolved. An
    infinite tolerance with an infinite number of grid steps (no difference is
    resolved) gives every plain score. A negative tolerance gives every grid
    score.
    """
    with monkeypatch.context() as patch:
        patch.setattr(oriented_geometry, "_PLAIN_SCORE_TOLERANCE", np.inf)
        patch.setattr(oriented_geometry, "_RESOLVED_GRID_STEPS", np.inf)
        plain = pairwise_iou(np.asarray(first), np.asarray(second))
        patch.setattr(oriented_geometry, "_PLAIN_SCORE_TOLERANCE", -1.0)
        on_the_grid = pairwise_iou(np.asarray(first), np.asarray(second))
    return plain, on_the_grid


def got_the_plain_score(scores, plain, on_the_grid) -> np.ndarray:
    """Tell which pairs got their plain score, bit for bit.

    Every returned score is one of the two scores of its pair. A pair whose
    two scores differ by more than the tolerance got its grid score.
    """
    scores, plain, on_the_grid = (
        np.asarray(values, dtype=np.float64) for values in (scores, plain, on_the_grid)
    )
    is_plain = scores.view(np.int64) == plain.view(np.int64)
    is_grid = scores.view(np.int64) == on_the_grid.view(np.int64)
    assert (is_plain | is_grid).all()
    assert not (is_plain & (np.abs(plain - on_the_grid) > 1e-5)).any()
    return is_plain


def record_intersections(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record every ``shapely.intersection`` call: ``(pairs, grid size)``.

    The grid size is ``None`` for a plain call, without a precision grid.
    """
    calls = []
    real_intersection = shapely.intersection

    def recording_intersection(first, second, grid_size=None, **kwargs):
        calls.append((int(np.size(first)), grid_size))
        return real_intersection(first, second, grid_size=grid_size, **kwargs)

    monkeypatch.setattr(shapely, "intersection", recording_intersection)
    return calls


def test_oriented_iou_skips_pairs_whose_upright_bounds_do_not_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = record_intersections(monkeypatch)
    near = random_boxes(50, seed=83, span=200)
    far = random_boxes(40, seed=89, span=200) + 10_000.0

    assert not oriented_iou(near, far).any()
    assert calls == []

    # One box of the far set is put on top of one box of the near set.
    far[3] = near[7] + 0.01
    matrix = oriented_iou(near, far)
    bounds_a, bounds_b = corners_to_xyxy(near), corners_to_xyxy(far[3:4])
    bounds_overlap = (
        (bounds_a[:, 0] < bounds_b[:, 2])
        & (bounds_b[:, 0] < bounds_a[:, 2])
        & (bounds_a[:, 1] < bounds_b[:, 3])
        & (bounds_b[:, 1] < bounds_a[:, 3])
    )
    plain = sum(pairs for pairs, grid_size in calls if grid_size is None)
    on_the_grid = sum(pairs for pairs, grid_size in calls if grid_size is not None)

    # Only the pairs with overlapping bounds are intersected: once plain and
    # once on the grid.
    assert plain == on_the_grid == int(bounds_overlap.sum())
    assert 10 < plain < 50
    assert matrix[7, 3] > 0.9
    assert not matrix[~bounds_overlap, 3].any()
    assert not np.delete(matrix, 3, axis=1).any()


@pytest.mark.parametrize("chunk", [1, 7, 30, 64, 1199, 1200])
def test_oriented_iou_gives_the_same_result_for_any_chunk_size(
    monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    first, second = random_boxes(40, seed=31, span=200), random_boxes(30, 37, 200)
    # One block holds all 40 x 30 pairs.
    monkeypatch.setattr(oriented_geometry, "_OVERLAP_PAIRS_PER_CHUNK", 10**9)
    whole = oriented_iou(first, second)
    assert (whole > 0).sum() > 300

    monkeypatch.setattr(oriented_geometry, "_OVERLAP_PAIRS_PER_CHUNK", chunk)

    assert np.array_equal(oriented_iou(first, second), whole)
    assert np.array_equal(oriented_iou(second, first), whole.T)


@pytest.mark.parametrize(
    "chunk,rows_per_block", [(1, 1), (29, 1), (30, 1), (95, 3), (600, 20), (5000, 40)]
)
def test_oriented_iou_handles_a_bounded_number_of_pairs_per_block(
    monkeypatch: pytest.MonkeyPatch, chunk: int, rows_per_block: int
) -> None:
    # 40 x 30 boxes around one point: every pair is a candidate pair.
    rng = np.random.default_rng(41)
    first = np.array(
        [box(100, 100, 60, 50, degrees) for degrees in rng.uniform(0, 180, 40)]
    )
    second = np.array(
        [box(100, 100, 70, 40, degrees) for degrees in rng.uniform(0, 180, 30)]
    )
    handled = []
    real_shared_areas = oriented_geometry._shared_areas

    def recording_shared_areas(regions_a, regions_b, largest_coordinate):
        handled.append(len(regions_a))
        assert len(regions_b) == len(largest_coordinate) == len(regions_a)
        return real_shared_areas(regions_a, regions_b, largest_coordinate)

    monkeypatch.setattr(oriented_geometry, "_shared_areas", recording_shared_areas)
    monkeypatch.setattr(oriented_geometry, "_OVERLAP_PAIRS_PER_CHUNK", chunk)

    matrix = oriented_iou(first, second)

    assert (matrix > 0).all()
    # Whole rows of the first argument per block: `chunk // Nb`, at least one
    # and at most all 40.
    assert rows_per_block == min(40, max(1, chunk // 30))
    assert max(handled) == rows_per_block * 30 <= max(chunk, 30)
    assert handled[:-1] == [rows_per_block * 30] * (len(handled) - 1)
    assert len(handled) == math.ceil(40 / rows_per_block)
    assert sum(handled) == 40 * 30


def test_oriented_iou_block_size_follows_the_second_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The bound is `max(chunk, Nb)` pairs, whichever argument is the long one.
    long_side = np.array([box(100, 100, 60, 50, degrees) for degrees in range(90)])
    short_side = long_side[:2]
    handled = []
    real_shared_areas = oriented_geometry._shared_areas

    def recording_shared_areas(regions_a, regions_b, largest_coordinate):
        handled.append(len(regions_a))
        return real_shared_areas(regions_a, regions_b, largest_coordinate)

    monkeypatch.setattr(oriented_geometry, "_shared_areas", recording_shared_areas)
    monkeypatch.setattr(oriented_geometry, "_OVERLAP_PAIRS_PER_CHUNK", 20)

    forward = oriented_iou(short_side, long_side)
    assert handled == [90, 90]
    handled.clear()
    backward = oriented_iou(long_side, short_side)
    assert handled == [20] * 9

    assert np.array_equal(forward, backward.T)


def test_oriented_iou_does_not_modify_its_inputs() -> None:
    first, second = random_boxes(20, seed=97, span=200), random_boxes(20, 101, 200)
    first_before, second_before = first.copy(), second.copy()

    oriented_iou(first, second)
    oriented_iou(first, first)

    assert np.array_equal(first, first_before)
    assert np.array_equal(second, second_before)


# ------------------------------------- overlap: listings, thin boxes, the grid

# The 8 ways to list one quadrilateral: 4 start corners, 2 directions.
LISTINGS = [np.roll(np.arange(4), -start) for start in range(4)] + [
    np.roll(np.arange(4)[::-1], -start) for start in range(4)
]
FLOAT64_EPSILON = float(np.finfo(np.float64).eps)
# The thin-box limit of `oriented_iou`, as a part of the largest coordinate.
THIN_LIMIT = 2.0**25 * FLOAT64_EPSILON


def all_listings(corners) -> np.ndarray:
    """One box listed in all 8 ways, as 8 boxes."""
    corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    return np.array([corners[order] for order in LISTINGS])


def exact_overlap(first, second) -> tuple:
    """Reference 3: exact rational arithmetic on the same ``float64`` inputs.

    Sutherland-Hodgman clipping with ``fractions.Fraction``: every ``float64``
    is an exact fraction, so no step rounds. Valid for convex boxes only.

    Returns:
        ``(shared area, area of first, area of second)`` as fractions.
    """

    def area(points: list) -> Fraction:
        following = points[1:] + points[:1]
        return (
            sum(
                (x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, following)),
                Fraction(0),
            )
            / 2
        )

    def exact(points) -> list:
        listed = [(Fraction(float(x)), Fraction(float(y))) for x, y in points]
        # Counter-clockwise in a y-up frame, so "inside" is on the left.
        return listed if area(listed) > 0 else listed[::-1]

    subject, clip = exact(first), exact(second)
    points = subject
    for (start_x, start_y), (end_x, end_y) in zip(clip, clip[1:] + clip[:1]):

        def side(point: tuple) -> Fraction:
            across = (end_x - start_x) * (point[1] - start_y)
            return across - (end_y - start_y) * (point[0] - start_x)

        kept = []
        for position, current in enumerate(points):
            previous = points[position - 1]
            current_side, previous_side = side(current), side(previous)
            if (current_side >= 0) != (previous_side >= 0):
                ratio = previous_side / (previous_side - current_side)
                kept.append(
                    (
                        previous[0] + ratio * (current[0] - previous[0]),
                        previous[1] + ratio * (current[1] - previous[1]),
                    )
                )
            if current_side >= 0:
                kept.append(current)
        points = kept
        if not points:
            break
    shared = area(points) if len(points) >= 3 else Fraction(0)
    return shared, area(subject), area(clip)


def exact_iou(first, second) -> float:
    """Reference 3 as a score: the exact overlap, rounded once at the end."""
    shared, area_first, area_second = exact_overlap(first, second)
    union = area_first + area_second - shared
    return float(shared / union) if union > 0 else 0.0


def test_exact_iou_reference_on_hand_computed_cases() -> None:
    upright = box(25, 25, 50, 50, 0)
    shifted = (np.array(upright) + [25.0, 0.0]).tolist()

    assert exact_iou(upright, upright) == 1.0
    assert exact_iou(upright, upright[::-1]) == 1.0
    assert exact_iou(upright, shifted) == 1 / 3
    assert exact_iou(upright, (np.array(upright) + [50.0, 0.0]).tolist()) == 0.0
    assert exact_iou(TRAPEZOID, box(5, 2, 6, 6, 0)) == 24 / 44
    assert exact_overlap(upright, shifted) == (1250, 2500, 2500)
    assert exact_overlap(TRAPEZOID, box(5, 2, 6, 6, 0)) == (24, 32, 36)


def thin_limit_thickness(length: float, cx: float, cy: float, degrees: float) -> float:
    """The thickness at which a box of this length reaches the thin-box limit.

    The limit is on the area: ``2**25 * eps * m * e``, with ``m`` the largest
    absolute coordinate and ``e`` the longest edge. For a thin box ``e`` is its
    length, so the limit on the thickness is ``2**25 * eps * m``.
    """
    thickness = 1e-6 * length
    for _ in range(4):
        largest = np.abs(np.array(box(cx, cy, length, thickness, degrees))).max()
        thickness = THIN_LIMIT * largest
    return thickness


def test_the_thin_box_limit_is_the_documented_one() -> None:
    assert oriented_geometry._THIN_BOX_EPSILONS == 2.0**25
    assert oriented_geometry._OVERLAP_GRID_BITS == 46
    # 7.5e-9 of the largest coordinate: one eighth of the smallest float32
    # step, which is 2**-24 (6.0e-8) of the coordinate.
    assert THIN_LIMIT == 2.0**-27 == pytest.approx(7.45e-9, rel=1e-3)
    assert THIN_LIMIT == 2.0**-24 / 8
    # A long box that reaches 4,000 px: thinner than 3.0e-5 px has no footprint.
    limit = THIN_LIMIT * 4000.0
    assert limit == pytest.approx(2.98e-5, rel=1e-3)
    for factor, expected in ((0.99, 0.0), (1.01, 1.0)):
        thickness = factor * limit
        thin = np.array([[[0, 0], [4000, 0], [4000, thickness], [0, thickness]]])
        assert oriented_iou(thin, thin.copy())[0, 0] == expected
        assert oriented_iou(thin, thin)[0, 0] == expected


UNIT_SQUARE = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])


@pytest.mark.parametrize("offset", [0.0, 1e3, 1e6, 1e7, 1e8, -1e7, -1e8])
def test_oriented_iou_of_a_unit_square_far_from_the_origin(offset: float) -> None:
    """A 1 px square at coordinate 1e7 scored 0.0 against itself.

    The thin-box limit was 1.1e-7 of the largest coordinate then: more than one
    ``float32`` step. Every coordinate here is an exact float.
    """
    square = UNIT_SQUARE + offset
    shifted = square + [0.5, 0.0]

    assert oriented_iou(square, square.copy())[0, 0] == 1.0
    assert oriented_iou(square, square)[0, 0] == 1.0
    # Shifted by half of its width: exactly one third of the covered area.
    assert oriented_iou(square, shifted)[0, 0] == 1 / 3
    assert oriented_iou(shifted, square)[0, 0] == 1 / 3
    assert (
        oriented_iou(all_listings(square[0]), all_listings(shifted[0])).tolist()
        == [[1 / 3] * 8] * 8
    )


def test_a_unit_square_has_a_footprint_up_to_the_documented_coordinate() -> None:
    # The limit on the area of a 1 px square is `2**-27 * m`: 1 at `m = 2**27`.
    last = UNIT_SQUARE + (2.0**27 - 1)
    beyond = UNIT_SQUARE + 2.0**27
    assert np.abs(last).max() == 2.0**27 == pytest.approx(1.3e8, rel=0.04)
    assert np.abs(beyond).max() == 2.0**27 + 1

    assert oriented_iou(last, last.copy())[0, 0] == 1.0
    assert oriented_iou(beyond, beyond.copy())[0, 0] == 0.0


def upright(x1, y1, x2, y2) -> np.ndarray:
    """Upright rectangles as corners, from one value or one array per bound."""
    return np.stack(
        [
            np.stack([x1, y1], axis=-1),
            np.stack([x2, y1], axis=-1),
            np.stack([x2, y2], axis=-1),
            np.stack([x1, y2], axis=-1),
        ],
        axis=-2,
    ).astype(np.float64)


def test_oriented_iou_of_whole_number_rectangles_does_not_depend_on_the_origin() -> (
    None
):
    """Whole-number corners moved by a whole number stay exact floats.

    So the moved pair is the same pair, and its score must have the same bits.
    """
    rng = np.random.default_rng(167)
    count = 800
    x1, y1 = rng.integers(0, 300, (2, count))
    first = upright(
        x1, y1, x1 + rng.integers(1, 200, count), y1 + rng.integers(1, 200, count)
    )
    x1, y1 = x1 + rng.integers(-40, 40, count), y1 + rng.integers(-40, 40, count)
    second = upright(
        x1, y1, x1 + rng.integers(1, 200, count), y1 + rng.integers(1, 200, count)
    )

    unmoved = pairwise_iou(first, second)

    assert (unmoved > 0).sum() > 600 and len(set(unmoved.tolist())) > 400
    for reach in (1_000, 1_000_000, 10_000_000, 100_000_000):
        shift = rng.integers(-reach, reach + 1, (count, 1, 2)).astype(np.float64)
        shift[: count // 4] = rng.choice([-reach, reach], (count // 4, 1, 2))
        moved = pairwise_iou(first + shift, second + shift)
        assert same_bits(moved, unmoved), reach
        assert same_bits(pairwise_iou(second + shift, first + shift), unmoved), reach


def test_oriented_iou_measures_boxes_that_float32_corners_resolve() -> None:
    """Corners stored as ``float32``, as thin as that dtype can state.

    The thin-box limit is one eighth of the smallest ``float32`` step of the
    largest coordinate, so a box that is one such step thick has a footprint.
    """
    rng = np.random.default_rng(173)
    boxes, thickness_in_steps = [], []
    for _ in range(1_500):
        # Upright, exactly one float32 step thick, at coordinates 1 to 1e7. The
        # thin axis holds the largest coordinate of the box.
        near = np.float32(10 ** rng.uniform(0, 7))
        far = np.nextafter(near, np.float32(np.inf))
        low = np.float32(-rng.uniform(0.05, 1) * near)
        high = np.float32(rng.uniform(0.05, 1) * near)
        corners = upright(low, near, high, far)
        boxes.append(corners if rng.integers(0, 2) else corners[:, ::-1])
        thickness_in_steps.append(float(far - near) / np.spacing(near))
    assert set(thickness_in_steps) == {1.0}
    for _ in range(1_500):
        # Tilted, 16 float32 steps of its largest coordinate thick.
        reach = 10 ** rng.uniform(0, 7)
        cx, cy = rng.uniform(-1, 1, 2) * reach
        length, degrees = rng.uniform(0.05, 1) * reach, rng.uniform(0, 180)
        largest = np.abs(np.array(box(cx, cy, length, 0.0, degrees))).max()
        thickness = 16 * float(np.spacing(np.float32(largest)))
        stored = np.array(box(cx, cy, length, thickness, degrees), dtype=np.float32)
        boxes.append(stored.astype(np.float64))
    boxes = np.array(boxes)
    assert np.array_equal(boxes, boxes.astype(np.float32).astype(np.float64))
    longest_edge = np.linalg.norm(np.roll(boxes, -1, axis=1) - boxes, axis=2).max(
        axis=1
    )
    relative = quad_area(boxes) / (np.abs(boxes).max(axis=(1, 2)) * longest_edge)
    # Thin boxes: at most 2e-6 of the largest coordinate, above the limit.
    assert THIN_LIMIT < relative.min() and relative.max() < 2e-6

    for listing in (LISTINGS[0], LISTINGS[6]):
        assert pairwise_iou(boxes, boxes[:, listing]).tolist() == [1.0] * 3_000
    # The footprint is measured, not only recognised as the same box: a copy
    # shifted by a quarter of the length shares about 3 parts of 5.
    first_edge, second_edge = boxes[:, 1] - boxes[:, 0], boxes[:, 2] - boxes[:, 1]
    first_is_longer = np.linalg.norm(first_edge, axis=1) > np.linalg.norm(
        second_edge, axis=1
    )
    along = np.where(first_is_longer[:, None], first_edge, second_edge)
    shifted = boxes + along[:, None, :] / 4
    scores = pairwise_iou(boxes, shifted)
    assert 0.55 < scores.min() and scores.max() < 0.65
    for row in list(range(150)) + list(range(1_500, 1_650)):
        assert scores[row] == pytest.approx(
            exact_iou(boxes[row], shifted[row]), abs=1e-6
        )


def test_oriented_iou_of_the_reported_sliver_is_zero_in_every_listing() -> None:
    """One footprint that scored 0, 0.5 or 1 against itself, by start corner.

    It is 3.2e-13 px thick at coordinates up to 4,096 px: less than one
    ``float64`` step there. It is below the thin-box limit, so it has no
    measurable footprint in any listing.
    """
    n = 67110011
    whole = np.array([[0, 0], [n, n - 1], [2 * n + 1, 2 * n - 1], [n + 1, n]])
    polygon = whole.astype(np.float64) / 32768
    assert exact_iou(polygon, polygon[[1, 2, 3, 0]]) == 1.0
    listed = all_listings(polygon)
    good = np.array([box(2000, 2000, 300, 300, 45)])

    matrix = oriented_iou(listed, listed.copy())

    assert matrix.shape == (8, 8)
    assert matrix.tolist() == [[0.0] * 8] * 8
    assert oriented_iou(listed, good).tolist() == [[0.0]] * 8
    assert oriented_iou(good, listed).tolist() == [[0.0] * 8]


def box_just_above_the_thin_limit() -> np.ndarray:
    thickness = 1.02 * thin_limit_thickness(4000.0, 2100.0, 1900.0, 33.0)
    assert 2.5e-5 < thickness < 3.5e-5
    return np.array(box(2100.0, 1900.0, 4000.0, thickness, 33.0))


@pytest.mark.parametrize(
    "corners,other",
    [
        (TILTED[0], box(210, 155, 100, 50, 50)),
        (TRAPEZOID, box(5, 2, 6, 6, 0)),
        (CONCAVE, box(5, 2, 6, 6, 0)),
        (box(0, 0, 3.3, 0.04, 43.7), box(0.01, 0, 3.3, 0.04, 44.0)),
        (
            box_just_above_the_thin_limit(),
            box(2100.0, 1900.0 + 5e-6, 4000.0, 4e-5, 33.0 + 1e-10),
        ),
    ],
    ids=["tilted", "trapezoid", "concave", "at_the_origin", "just_above_the_limit"],
)
def test_oriented_iou_does_not_depend_on_how_a_box_is_listed(corners, other) -> None:
    listed, other_listed = all_listings(corners), all_listings(other)

    against_itself = oriented_iou(listed, listed.copy())
    forward = oriented_iou(listed, other_listed)
    backward = oriented_iou(other_listed, listed)

    # All 64 pairs of listings of one footprint: exactly 1.0.
    assert against_itself.tolist() == [[1.0] * 8] * 8
    assert np.array_equal(oriented_iou(listed, listed), against_itself)
    # Against another box: one value, bit for bit, in all 64 pairs of listings.
    assert 0.0 < forward[0, 0] < 1.0
    assert np.unique(forward).tolist() == [forward[0, 0]]
    assert np.array_equal(backward, forward.T)
    # One pair alone gives that value too.
    assert oriented_iou(listed[5:6], other_listed[2:3])[0, 0] == forward[0, 0]


def test_oriented_iou_listing_of_boxes_with_a_negative_zero() -> None:
    positive = np.array([[[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]])
    negative = np.array([[[-0.0, -0.0], [4.0, -0.0], [4.0, 2.0], [-0.0, 2.0]]])
    other = np.array([box(2, 1, 3, 3, 20)])

    assert oriented_iou(positive, negative)[0, 0] == 1.0
    scores = [
        oriented_iou(listing[None], other)[0, 0]
        for corners in (positive[0], negative[0])
        for listing in all_listings(corners)
    ]
    assert len(set(scores)) == 1 and 0.0 < scores[0] < 1.0


def near_duplicates_just_above_the_thin_limit(seed: int) -> list:
    """Pairs of thin boxes that are nearly the same box, with their size.

    Thickness: 1.001 to 1.1 times the thin-box limit. Lengths from 1e-3 to
    1e6 px, centred on the origin and up to 30 lengths away from it.
    """
    rng = np.random.default_rng(seed)
    pairs = []
    for length in (1e-3, 1e-1, 1.0, 30.0, 1e3, 4e3, 1e5, 1e6):
        for distance in (0.0, 0.3, 1.0, 30.0):
            for _ in range(3):
                cx, cy = rng.uniform(-1, 1, 2) * length * distance
                degrees = rng.uniform(0, 180)
                thickness = rng.uniform(1.001, 1.1) * thin_limit_thickness(
                    length, cx, cy, degrees
                )
                first = np.array(box(cx, cy, length, thickness, degrees))
                turn = math.degrees(thickness / length)
                seconds = [
                    # A tiny turn.
                    box(cx, cy, length, thickness, degrees + rng.uniform(-1, 1) * turn),
                    # A tiny shift.
                    first + rng.uniform(-0.5, 0.5, 2) * thickness,
                    # One float64 step per coordinate.
                    np.nextafter(first, first + rng.choice([-1.0, 1.0], (4, 2))),
                    # Another thickness.
                    box(cx, cy, length, thickness * rng.uniform(1.0, 1.5), degrees),
                    # All of these at once.
                    np.array(
                        box(
                            cx,
                            cy,
                            length,
                            thickness * rng.uniform(1.0, 1.2),
                            degrees + rng.uniform(-0.3, 0.3) * turn,
                        )
                    )
                    + rng.uniform(-0.2, 0.2, 2) * thickness,
                ]
                for second in seconds:
                    # Relisted from another corner or in the other direction.
                    relisted = np.array(second)[LISTINGS[rng.integers(0, 8)]]
                    pairs.append((first, relisted, length))
    return pairs


def test_oriented_iou_just_above_the_thin_limit_stays_within_1e_6_of_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The documented bound, where the error is largest.

    Largest error measured on 48,000 such pairs (seeds 0 to 99): 9.2e-8 for
    the 47,996 pairs that got their plain score, 2.7e-6 for the 4 pairs that
    got their grid score.
    """
    pairs = near_duplicates_just_above_the_thin_limit(seed=103)
    assert len(pairs) == 480
    assert {length for _, _, length in pairs} == {
        1e-3,
        1e-1,
        1.0,
        30.0,
        1e3,
        4e3,
        1e5,
        1e6,
    }

    errors, scores = [], []
    for first, second, _ in pairs:
        # Both boxes are above the limit: each has a footprint.
        assert oriented_iou(first[None], first[None].copy())[0, 0] == 1.0
        assert oriented_iou(second[None], second[None].copy())[0, 0] == 1.0
        score = oriented_iou(first[None], second[None])[0, 0]
        assert score == oriented_iou(second[None], first[None])[0, 0]
        scores.append(score)
        errors.append(abs(score - exact_iou(first, second)))

    errors, scores = np.array(errors), np.array(scores)
    plain, on_the_grid = both_scores(
        [first for first, _, _ in pairs],
        [second for _, second, _ in pairs],
        monkeypatch,
    )
    confirmed = got_the_plain_score(scores, plain, on_the_grid)
    # A plain score that the grid does not contradict: within 1e-6. A grid
    # score: within 1e-5.
    assert confirmed.sum() >= 470
    assert errors[confirmed].max() <= 1e-6
    assert errors.max() <= 1e-5
    # The pairs are near-duplicates, and they are not all the same case.
    assert min(scores) > 0.1 and (np.array(scores) > 0.99).sum() > 90
    assert len(set(scores)) > 300


# Ordinary boxes whose plain intersection with a copy of themselves, moved by
# one float64 step per coordinate, is empty with shapely 2.0.7 (GEOS 3.11.4).
# The grid score of such a pair contradicts the plain score and replaces it.
ONE_STEP_COPIES = [
    (
        [
            [-1.1881485231505526, -1.164595094633787],
            [1.2165899524005543, 1.13485132736757],
            [1.1881485231505526, 1.164595094633787],
            [-1.2165899524005543, -1.13485132736757],
        ],
        [
            [1.1881485231505529, 1.1645950946337873],
            [-1.2165899524005541, -1.1348513273675698],
            [-1.1881485231505524, -1.1645950946337869],
            [1.2165899524005546, 1.1348513273675702],
        ],
    ),
    (
        [
            [-31.441287008961435, -45.43509399345111],
            [31.45381741182374, 45.42642034320202],
            [31.441287008961435, 45.43509399345111],
            [-31.45381741182374, -45.42642034320202],
        ],
        [
            [31.453817411823742, 45.426420343202025],
            [31.44128700896144, 45.43509399345112],
            [-31.453817411823735, -45.42642034320201],
            [-31.44128700896144, -45.435093993451105],
        ],
    ),
    (
        [
            [-427.8190065159722, -318.2361499330392],
            [429.89202179507424, 315.4301809552484],
            [427.8190065159722, 318.2361499330392],
            [-429.89202179507424, -315.4301809552484],
        ],
        [
            [-427.81900651597226, -318.23614993303926],
            [429.8920217950742, 315.4301809552483],
            [427.81900651597215, 318.23614993303914],
            [-429.8920217950743, -315.43018095524843],
        ],
    ),
]


@pytest.mark.parametrize(
    "first,second", ONE_STEP_COPIES, ids=["3px", "110px", "1066px"]
)
def test_oriented_iou_of_a_box_and_its_copy_one_float_step_away(
    monkeypatch: pytest.MonkeyPatch, first, second
) -> None:
    first, second = np.array([first]), np.array([second])
    assert 0 < np.abs(first[0] - second[0][:, None]).min(axis=0).max() < 1e-12
    exact = exact_iou(first[0], second[0])
    assert exact > 1 - 1e-9

    score = oriented_iou(first, second)[0, 0]

    assert score == pytest.approx(exact, abs=1e-9)
    assert oriented_iou(second, first)[0, 0] == pytest.approx(exact, abs=1e-9)
    forward = oriented_iou(all_listings(first), all_listings(second))
    assert np.unique(forward).tolist() == [score]
    plain, on_the_grid = both_scores(first, second, monkeypatch)
    assert on_the_grid[0] == pytest.approx(exact, abs=1e-9)
    if shapely.geos_version == (3, 11, 4):
        # The version these pairs were found with: the plain intersection is
        # empty, and the grid score is returned.
        assert plain[0] == 0.0 and score == on_the_grid[0]


def one_step_copies(count: int, seed: int) -> tuple:
    """Boxes on and around the origin, and copies one ``float64`` step away."""
    rng = np.random.default_rng(seed)
    first, second = [], []
    for _ in range(count):
        length = 10 ** rng.uniform(0, 3.5)
        cx, cy = rng.uniform(-1, 1, 2) * length * rng.choice([0.0, 0.3])
        corners = np.array(
            box(cx, cy, length, length * 10 ** rng.uniform(-4, 0), rng.uniform(0, 180))
        )
        copy = np.nextafter(corners, corners + rng.choice([-1.0, 1.0], (4, 2)))
        first.append(corners)
        second.append(copy[LISTINGS[rng.integers(0, 8)]])
    return np.array(first), np.array(second)


def test_oriented_iou_of_one_step_copies_never_collapses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plain score of a few of these 30,000 pairs can be 0.0.

    How many depends on the last bit of the generated coordinates, so the
    number is not asserted: ``ONE_STEP_COPIES`` holds three such pairs as
    literal coordinates.
    """
    first, second = one_step_copies(30_000, seed=107)

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    # A copy one float64 step away shares all but a 1e-9 part of the box.
    assert forward.min() > 1 - 1e-6
    assert np.array_equal(forward, backward)
    plain, on_the_grid = both_scores(first, second, monkeypatch)
    assert on_the_grid.min() > 1 - 1e-6
    # A plain score is returned bit for bit; the others are grid scores. Only
    # an empty plain intersection is replaced here.
    confirmed = got_the_plain_score(forward, plain, on_the_grid)
    assert confirmed.sum() > 29_000
    assert plain[~confirmed].tolist() == [0.0] * int((~confirmed).sum())


def float64_steps(first: float, second: float) -> int:
    """Count the ``float64`` values between two non-negative numbers."""
    values = np.array([first, second], dtype=np.float64)
    assert (values >= 0).all()
    low, high = np.sort(values.view(np.int64)).tolist()
    return high - low


@pytest.mark.parametrize("height", [10.1, 10.2, 10.3, 7.7, 10.03, 10.07, 9.99])
def test_oriented_iou_of_upright_rectangles_near_a_threshold_is_the_plain_quotient(
    height: float,
) -> None:
    """Two 30 px wide rectangles, one moved by 10 px: 20 of 40 px are shared.

    The exact score is 0.5. The returned score is the ``float64`` quotient
    ``shared / (area + area - shared)`` of plain ``shapely``: 0.5 for the first
    four heights, 0.5000000000000001 for 10.03 and 9.99, 0.49999999999999994
    for 10.07. The helper does not round a score to a threshold; a block that
    compares a score with a threshold owns that comparison.

    When every pair was intersected on a precision grid the first four scored
    0.500000000000027, 0.4999999999999866, 0.5000000000000132 and
    0.4999999999999823: hundreds of ``float64`` steps from 0.5.
    """
    first = np.array([[[0, 0], [30, 0], [30, height], [0, height]]])
    second = first + [10.0, 0.0]
    polygon_a, polygon_b = Polygon(first[0]), Polygon(second[0])
    shared = polygon_a.intersection(polygon_b).area
    quotient = shared / (polygon_a.area + polygon_b.area - shared)

    score = oriented_iou(first, second)[0, 0]

    # Bit for bit the plain shapely quotient, in both orders and all listings.
    assert score == quotient
    assert oriented_iou(second, first)[0, 0] == quotient
    assert (
        oriented_iou(all_listings(first[0]), all_listings(second[0])).tolist()
        == [[quotient] * 8] * 8
    )
    # One float64 step from the exact score at most, on either side of it.
    assert float64_steps(score, 0.5) <= 1
    assert exact_iou(first[0], second[0]) == 0.5
    if height in (10.1, 10.2, 10.3, 7.7):
        assert score == 0.5
        assert (
            sv.box_iou_batch(corners_to_xyxy(first), corners_to_xyxy(second))[0, 0]
            == 0.5
        )


def test_oriented_iou_of_seeded_upright_rectangles_stays_within_1e_12_of_exact() -> (
    None
):
    """Whole-number width and shift, a random height: the quotient is rounded.

    The exact score of every pair is a ratio of two whole numbers. Measured on
    50,000 such pairs (seed 211): 18,595 scores differ from the correctly
    rounded exact score, by 4 ``float64`` steps at most (4.4e-16).
    """
    rng = np.random.default_rng(211)
    count = 2_000
    width = rng.integers(2, 200, count)
    shift = np.minimum(rng.integers(1, 200, count), width - 1)
    height = rng.uniform(0.5, 300, count)
    x1, y1 = rng.integers(0, 2_000, count), rng.uniform(0, 2_000, count)
    first = upright(x1, y1, x1 + width, y1 + height)
    second = upright(x1 + shift, y1, x1 + shift + width, y1 + height)

    scores = pairwise_iou(first, second)

    exact = np.array([exact_iou(a, b) for a, b in zip(first, second)])
    assert np.abs(scores - exact).max() <= 1e-12
    steps = [float64_steps(score, value) for score, value in zip(scores, exact)]
    assert max(steps) <= 8
    # The scores are not all the same case, and rounding does show.
    assert len(set(exact.tolist())) > 500 and 0.0 < exact.min() < exact.max() < 1.0
    assert sum(step > 0 for step in steps) > 200
    assert np.array_equal(pairwise_iou(second, first), scores)


def grid_of(*boxes) -> float:
    """The precision grid of a pair: 2**-46 to 2**-45 of its largest coordinate."""
    largest = max(np.abs(np.asarray(corners)).max() for corners in boxes)
    return float(2.0 ** (math.frexp(largest)[1] - 46))


# Boxes that share an edge up to one float64 step: the second is the first
# moved by its own thickness or length. They share nothing, or a sliver of
# 1e-17 of their area. With shapely 2.0.7 (GEOS 3.11.4) the plain intersection
# of the first two pairs is one whole box (a score of 1.0), and that of the
# third pair is 89 % of a box (a score of 0.79).
ABUTTING = [
    (
        [
            [-6.492598645241321e-07, -0.19297731705222929],
            [0.009726158550178707, -0.016231284484980086],
            [-0.13341632727183478, -0.008353769901942375],
            [-0.14314313508187804, -0.18509980246919158],
        ],
        [
            [-0.28628562090389154, -0.17722228788615388],
            [-0.2765588130938483, -0.0004762553189046632],
            [-0.13341632727183478, -0.008353769901942374],
            [-0.14314313508187804, -0.18509980246919158],
        ],
    ),
    (
        [
            [1083.2066429554397, -9800.725607866169],
            [9093.288722866917, 3813.0905148721336],
            [-1083.2066429554397, 9800.725607866169],
            [-9093.288722866917, -3813.0905148721336],
        ],
        [
            [-1083.2066429554397, 9800.725607866169],
            [-9093.288722866917, -3813.090514872133],
            [-19269.784088689274, 2174.544578121902],
            [-11259.702008777796, 15788.360700860205],
        ],
    ),
    (
        [
            [-570.5052039965609, -170.9723697213908],
            [-324.42220195302104, 592.2821474440711],
            [-800.6782819649046, 745.833188774372],
            [-1046.7612840084446, -17.421328391090015],
        ],
        [
            [-1639.1724617536304, -224.13857987466133],
            [-1162.9163817417468, -377.6896212049621],
            [-916.8333796982071, 385.5648959604998],
            [-1393.0894597100905, 539.1159372908007],
        ],
    ),
]


@pytest.mark.parametrize("first,second", ABUTTING, ids=["0.2px", "1e4px", "partial"])
def test_oriented_iou_of_boxes_that_abut_up_to_rounding_is_zero(
    monkeypatch: pytest.MonkeyPatch, first, second
) -> None:
    """A plain intersection can be wrong without being empty.

    These pairs are why a plain score counts only when the grid confirms it.
    """
    first, second = np.array([first]), np.array([second])
    exact = exact_iou(first[0], second[0])
    assert exact < 1e-16

    score = oriented_iou(first, second)[0, 0]

    assert score == pytest.approx(exact, abs=1e-9)
    assert oriented_iou(second, first)[0, 0] == score
    forward = oriented_iou(all_listings(first[0]), all_listings(second[0]))
    assert np.unique(forward).tolist() == [score]
    plain, on_the_grid = both_scores(first, second, monkeypatch)
    assert on_the_grid[0] == score
    if shapely.geos_version == (3, 11, 4):
        # The version these pairs were found with.
        assert plain[0] > 0.75


def abutting_pairs(count: int, seed: int) -> tuple:
    """Boxes and a copy moved by the thickness, by the length or by both."""
    rng = np.random.default_rng(seed)
    first, second = [], []
    for index in range(count):
        length = 10 ** rng.uniform(0, 3.5)
        thickness = length * 10 ** rng.uniform(-2, 0)
        cx, cy = rng.uniform(-1, 1, 2) * length * rng.choice([0.0, 0.3, 1.0, 5.0])
        degrees = rng.uniform(0, 180)
        angle = math.radians(degrees)
        front = np.array([math.cos(angle), math.sin(angle)])
        side = np.array([-math.sin(angle), math.cos(angle)])
        corners = np.array(box(cx, cy, length, thickness, degrees))
        moved = (
            side * thickness,  # the long edges meet
            front * length,  # the short edges meet
            side * thickness + front * length * rng.uniform(-0.9, 0.9),
        )[index % 3]
        first.append(corners)
        second.append((corners + moved)[LISTINGS[rng.integers(0, 8)]])
    return np.array(first), np.array(second)


def test_oriented_iou_of_seeded_boxes_that_abut_up_to_rounding_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With shapely 2.0.7 the plain score of 37 of these 6,000 pairs is 1.0.

    The exact overlap of every pair is below 3.3e-14: nothing, or a sliver
    left by rounding. Every returned score is within 1.6e-14 of it.
    """
    first, second = abutting_pairs(6_000, seed=197)
    assert max(exact_iou(a, b) for a, b in zip(first[:300], second[:300])) < 1e-12

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    assert forward.max() < 1e-12
    assert np.array_equal(forward, backward)
    plain, on_the_grid = both_scores(first, second, monkeypatch)
    confirmed = got_the_plain_score(forward, plain, on_the_grid)
    assert confirmed.sum() > 5_000
    # Only a plain intersection that failed (a whole box or a part of one) is
    # replaced.
    assert plain[~confirmed].min(initial=1.0) > 0.4


# A 1,671 x 1,309 px box and a box 0.0105 px thin that lies along one of its
# edges, outside it. The two share no area. With shapely 2.0.7 (GEOS 3.11.4)
# the plain intersection is the whole thin box. The thin box is 8e-6 of the
# large one, so the wrong plain score (8e-6) is within the score tolerance of
# the grid score (0.0): only the shared areas tell them apart.
THIN_BOX_ON_A_LARGE_ONE = (
    [
        [86.9685832826749, -1057.8132187105693],
        [1006.091651457843, 338.10047178884673],
        [-86.9685832826749, 1057.8132187105693],
        [-1006.091651457843, -338.10047178884673],
    ],
    [
        [-1006.091651457843, -338.1004717888467],
        [-86.9685832826749, 1057.8132187105693],
        [-86.97732776455283, 1057.8189764125448],
        [-1006.1003959397209, -338.0947140868713],
    ],
)


def shared_areas_of(first, second, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """Row ``i`` against row ``i``: what ``oriented_iou`` measured for the pair.

    Returns:
        Array ``(N, 3)``: the plain shared area, the grid shared area and the
        grid step. NaN for a pair that is never intersected.
    """
    measured = []
    real_shared_areas = oriented_geometry._shared_areas

    def recording_shared_areas(regions_a, regions_b, largest_coordinate):
        result = real_shared_areas(regions_a, regions_b, largest_coordinate)
        measured[-1] = [float(values[0]) for values in result]
        return result

    with monkeypatch.context() as patch:
        patch.setattr(oriented_geometry, "_shared_areas", recording_shared_areas)
        for a, b in zip(np.asarray(first), np.asarray(second)):
            measured.append([np.nan] * 3)
            oriented_iou(a[None], b[None])
    return np.array(measured)


def test_oriented_iou_of_a_thin_box_abutting_a_large_one_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plain intersection was the whole thin box, and its score was kept."""
    first, second = (np.array([corners]) for corners in THIN_BOX_ON_A_LARGE_ONE)
    shared, area_first, area_second = exact_overlap(first[0], second[0])
    assert shared == 0
    assert float(area_second / area_first) == pytest.approx(8e-6, rel=1e-3)

    assert oriented_iou(first, second)[0, 0] == 0.0
    assert oriented_iou(second, first)[0, 0] == 0.0
    # All 8 x 8 listings of the pair, in both argument orders.
    forward = oriented_iou(all_listings(first[0]), all_listings(second[0]))
    backward = oriented_iou(all_listings(second[0]), all_listings(first[0]))
    assert forward.shape == backward.shape == (8, 8)
    assert not forward.any() and not backward.any()

    plain, on_the_grid = both_scores(first, second, monkeypatch)
    assert on_the_grid[0] == 0.0
    plain_area, grid_area, _ = shared_areas_of(first, second, monkeypatch)[0]
    assert grid_area == 0.0
    if shapely.geos_version == (3, 11, 4):
        # The version this pair was found with: the plain intersection is the
        # whole thin box, and its score is within the score tolerance of 0.0.
        assert plain_area == pytest.approx(float(area_second), rel=1e-9)
        assert 7.9e-6 < plain[0] < 8.1e-6 < oriented_geometry._PLAIN_SCORE_TOLERANCE


def unequal_abutting_pairs(
    count: int, seed: int, moved_by: str, resized: str, at_the_origin: bool
) -> tuple:
    """A box and a copy moved by its own thickness or length, then resized.

    The moved copy shares one edge with the box, up to rounding. That edge is
    kept and the opposite edge is moved: ``thinned`` leaves 1e-7 to 1 of the
    copy, ``grown`` makes it 1 to 1e4 times as large. The two boxes share no
    area, or a sliver left by rounding.
    """
    rng = np.random.default_rng(seed)
    # Corner pairs of the box: the edge the copy keeps, and the opposite one.
    near, far = {"thickness": ((3, 2), (0, 1)), "length": ((1, 2), (0, 3))}[moved_by]
    first, second = [], []
    for _ in range(count):
        length = 10 ** rng.uniform(0, 3.5)
        thickness = length * 10 ** rng.uniform(-2, 0)
        if at_the_origin:
            cx, cy = rng.uniform(-0.3, 0.3, 2) * length * rng.integers(0, 2, 2)
        else:
            cx, cy = rng.uniform(0, 4000, 2)
        corners = np.array(box(cx, cy, length, thickness, rng.uniform(0, 180)))
        across = corners[near[0]] - corners[far[0]]
        if resized == "thinned":
            factor = 10 ** rng.uniform(-7, 0)
        else:
            factor = 10 ** rng.uniform(0, 4)
        other = corners + across
        other[near[0]] = other[far[0]] + across * factor
        other[near[1]] = other[far[1]] + across * factor
        first.append(corners)
        second.append(other[LISTINGS[rng.integers(0, 8)]])
    return np.array(first), np.array(second)


@pytest.mark.parametrize("at_the_origin", [True, False], ids=["origin", "away"])
@pytest.mark.parametrize("resized", ["thinned", "grown"])
@pytest.mark.parametrize("moved_by", ["thickness", "length"])
def test_oriented_iou_of_seeded_boxes_of_unequal_size_that_abut_is_exact(
    monkeypatch: pytest.MonkeyPatch, moved_by: str, resized: str, at_the_origin: bool
) -> None:
    """Abutting boxes of sizes up to 1e7 apart share nothing.

    With shapely 2.0.7 the plain intersection of some of these pairs is the
    whole smaller box. Where the smaller box is below 1e-5 of the larger one,
    that plain score is within the score tolerance of the grid score. Measured
    on 280,000 such pairs: the largest returned shared area was 1.1e-8 of the
    smaller box, and the largest score error 2.1e-12.

    How many plain intersections fail depends on the last bit of the generated
    coordinates, so no number of them is asserted here:
    ``THIN_BOX_ON_A_LARGE_ONE`` holds such a pair as literal coordinates.
    """
    # The pairs whose wrong plain score the score tolerance alone would keep
    # are thinned copies. They are most frequent for a copy moved by its own
    # length, at the origin (66 of 20,000): more of those.
    defect_layout = (moved_by, resized, at_the_origin) == ("length", "thinned", True)
    count = 2_500 if defect_layout else 500
    first, second = unequal_abutting_pairs(
        count, seed=223, moved_by=moved_by, resized=resized, at_the_origin=at_the_origin
    )
    footprint = np.array(
        [
            oriented_iou(a[None], a[None].copy())[0, 0] == 1.0
            and oriented_iou(b[None], b[None].copy())[0, 0] == 1.0
            for a, b in zip(first, second)
        ]
    )
    # Far from the origin the thinnest copies are below the thin-box limit.
    assert footprint.sum() > 0.7 * count
    first, second = first[footprint], second[footprint]

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    assert np.array_equal(forward, backward)
    plain, on_the_grid = both_scores(first, second, monkeypatch)
    for index, (a, b) in enumerate(zip(first, second)):
        shared, area_a, area_b = exact_overlap(a, b)
        smaller = float(min(area_a, area_b))
        exact = float(shared / (area_a + area_b - shared))
        # Nothing shared, or a sliver left by rounding.
        assert float(shared) < 1e-6 * smaller
        assert forward[index] == pytest.approx(exact, abs=1e-9)
        # The shared area the score stands for, against the smaller box.
        covered = float(area_a + area_b)
        returned = forward[index] * covered / (1 + forward[index])
        assert abs(returned - float(shared)) < 1e-6 * smaller
        wrong_plain = plain[index] * covered / (1 + plain[index]) > 0.01 * smaller
        if wrong_plain:
            assert forward[index] == on_the_grid[index] != plain[index]
    got_the_plain_score(forward, plain, on_the_grid)


def mixed_scale_pairs(count: int, seed: int, reach: tuple) -> tuple:
    """A small thin box near the origin and a box that reaches far beyond it.

    The large box starts near the small one and is ``10**reach[0]`` to
    ``10**reach[1]`` times as long, so the precision grid of the pair, which
    follows its largest coordinate, is coarse for the small box.
    """
    rng = np.random.default_rng(seed)
    first, second = [], []
    for _ in range(count):
        length = 10 ** rng.uniform(-1, 2)
        thickness = length * 10 ** rng.uniform(-7.5, -1)
        cx, cy = rng.uniform(-0.2, 0.2, 2) * length
        first.append(box(cx, cy, length, thickness, rng.uniform(0, 180)))
        far_length = length * 10 ** rng.uniform(*reach)
        far_thickness = far_length * 10 ** rng.uniform(-7.9, -1)
        degrees = rng.uniform(0, 180)
        direction = np.array(
            [math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]
        )
        centre = direction * far_length * 0.45 + rng.uniform(-0.3, 0.3, 2) * length
        second.append(box(centre[0], centre[1], far_length, far_thickness, degrees))
    return np.array(first), np.array(second)


@pytest.mark.parametrize("reach", [(1, 4), (4, 9)], ids=["1e1-1e4", "1e4-1e9"])
def test_oriented_iou_of_seeded_mixed_scale_pairs_is_the_plain_score(
    monkeypatch: pytest.MonkeyPatch, reach: tuple
) -> None:
    """The grid of such a pair is too coarse to check the small box.

    The two shared areas differ by more than 1e-5 of the small box for many of
    these pairs, and the plain one is right: the grid result is wrong by up to
    20 times the area of the small box. The difference is below what the grid
    resolves, so the plain score stands. Measured on 200,000 such pairs: no
    grid score returned, largest plain shared-area error 2.7e-9 of the smaller
    box.
    """
    first, second = mixed_scale_pairs(1_500, seed=227, reach=reach)

    scores = pairwise_iou(first, second)

    plain, on_the_grid = both_scores(first, second, monkeypatch)
    assert same_bits(scores, plain)
    assert same_bits(pairwise_iou(second, first), plain)
    assert (scores > 0).sum() > 300
    for row in np.nonzero(scores > 0)[0][:150]:
        shared, area_a, area_b = exact_overlap(first[row], second[row])
        returned = scores[row] * float(area_a + area_b) / (1 + scores[row])
        assert abs(returned - float(shared)) < 1e-6 * float(min(area_a, area_b))
    # What a rule on the smaller box alone would have replaced: pairs whose
    # two shared areas differ by a material part of the small box.
    plain_area, grid_area, step = shared_areas_of(first, second, monkeypatch).T
    difference = np.abs(plain_area - grid_area)
    smaller = np.minimum(quad_area(first), quad_area(second))
    perimeter = (
        np.minimum(
            obb_side_lengths(first).sum(axis=1), obb_side_lengths(second).sum(axis=1)
        )
        * 2
    )
    material = difference > 1e-5 * smaller
    assert material.sum() > (30 if reach == (1, 4) else 600)
    assert not (difference > 8 * step * perimeter).any()
    assert (np.abs(plain - on_the_grid) <= 1e-5).all()


def test_oriented_iou_intersects_every_pair_plain_and_on_its_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ordinary = TILTED, np.array([box(210, 155, 100, 50, 50)])
    plain, on_the_grid = both_scores(*ordinary, monkeypatch)
    calls = record_intersections(monkeypatch)

    # An ordinary pair: the grid confirms the plain score, which is returned
    # bit for bit.
    score = oriented_iou(*ordinary)[0, 0]
    assert calls == [(1, None), (1, grid_of(*ordinary))]
    assert 0.0 < score < 1.0
    assert score == plain[0] and abs(plain[0] - on_the_grid[0]) < 1e-9

    for first, second in ONE_STEP_COPIES + ABUTTING:
        first, second = np.array([first]), np.array([second])
        calls.clear()
        oriented_iou(first, second)
        assert calls == [(1, None), (1, grid_of(first, second))]
        assert 2.0**-46 <= calls[1][1] / np.abs([first, second]).max() <= 2.0**-45

    # Pairs of different sizes in one call: every pair on the grid of its own.
    small_first, small_second = (np.array([side]) for side in ONE_STEP_COPIES[0])
    first = np.concatenate((small_first, ordinary[0]))
    second = np.concatenate((small_second, ordinary[1]))
    calls.clear()
    matrix = oriented_iou(first, second)
    assert sorted(calls, key=str) == sorted(
        [
            (2, None),
            (1, grid_of(small_first, small_second)),
            (1, grid_of(*ordinary)),
        ],
        key=str,
    )
    assert matrix[0, 0] == oriented_iou(small_first, small_second)[0, 0]
    assert matrix[1, 1] == score
    assert matrix[0, 1] == matrix[1, 0] == 0.0


def set_shared_areas(monkeypatch: pytest.MonkeyPatch, first, second, expected: float):
    """Score one pair with its two shared areas replaced by set values.

    Returns ``score(plain_area, grid_area, grid_step=None)``. The real
    ``_shared_areas`` still runs: both of its areas must be ``expected``, and
    its grid step is kept unless one is given.
    """
    real_shared_areas = oriented_geometry._shared_areas

    def score(plain_area: float, grid_area: float, grid_step: float = None) -> float:
        def shared_areas(regions_a, regions_b, largest_coordinate):
            plain, on_the_grid, step = real_shared_areas(
                regions_a, regions_b, largest_coordinate
            )
            assert plain.tolist() == [pytest.approx(expected, abs=1e-9)]
            assert on_the_grid.tolist() == [pytest.approx(expected, abs=1e-9)]
            assert step.tolist() == [grid_of(first, second)]
            if grid_step is not None:
                step = np.array([grid_step])
            return np.array([plain_area]), np.array([grid_area]), step

        with monkeypatch.context() as patch:
            patch.setattr(oriented_geometry, "_shared_areas", shared_areas)
            forward = oriented_iou(first, second)[0, 0]
            assert oriented_iou(second, first)[0, 0] == forward
        return forward

    return score


def test_oriented_iou_returns_the_grid_score_only_when_it_contradicts_the_plain_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule on scores, on one pair of equal boxes with set shared areas."""
    assert oriented_geometry._PLAIN_SCORE_TOLERANCE == 1e-5
    first = np.array([[[0.0, 0.0], [30.0, 0.0], [30.0, 10.1], [0.0, 10.1]]])
    second = first + [10.0, 0.0]
    score = set_shared_areas(monkeypatch, first, second, expected=202.0)

    # Both boxes cover 303 square px: a shared area of 202 scores 0.5.
    assert score(202.0, 202.0) == 0.5
    # The grid differs by rounding: the plain score, bit for bit.
    assert score(202.0, 202.00000001) == 0.5
    assert score(202.0, 201.99999999) == 0.5
    # A plain intersection that failed: empty, a whole box, a part of a box.
    assert score(0.0, 202.0) == 0.5
    assert score(303.0, 202.0) == 0.5
    assert score(150.0, 202.0) == 0.5
    assert score(303.0, 0.0) == 0.0
    # The scores differ by more than the tolerance (by 3.7e-5): the grid score.
    assert score(202.0, 202.01) == pytest.approx(202.01 / (606 - 202.01), abs=1e-12)
    assert score(202.0, 202.01) - 0.5 == pytest.approx(3.7e-5, rel=0.01)
    # They differ by less (by 3.7e-6): the plain score. The difference of
    # 0.001 square px is resolved, and it is not material: 3.3e-6 of a box.
    assert score(202.0, 202.001) == 0.5
    # The score rule alone decides, whatever the grid step: a difference above
    # the tolerance is never kept because the grid is coarse.
    assert score(0.0, 202.0, grid_step=1e9) == 0.5
    assert score(303.0, 0.0, grid_step=1e9) == 0.0


def test_oriented_iou_compares_the_shared_areas_with_the_smaller_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule on shared areas, on a small box inside a large one.

    A 5 x 1 px box inside a 1,000 x 1,000 px box scores 5e-6: no plain
    intersection of this pair can differ from the grid by more than the score
    tolerance of 1e-5. The shared areas are compared instead: with the area of
    the smaller box (5 square px) and with what the grid resolves (8 grid
    steps times the perimeter of the smaller box, 12 px).
    """
    assert oriented_geometry._MATERIAL_SHARE_OF_SMALLER_BOX == 1e-5
    assert oriented_geometry._RESOLVED_GRID_STEPS == 8.0
    large = upright(0.0, 0.0, 1000.0, 1000.0)[None]
    small = upright(500.0, 500.0, 505.0, 501.0)[None]
    whole, nothing = 5 / (1_000_000 + 5 - 5), 0.0
    assert whole == 5e-6
    step = grid_of(large, small)
    assert step == 2.0**-36
    score = set_shared_areas(monkeypatch, large, small, expected=5.0)

    def of(shared: float) -> float:
        return shared / (1_000_005 - shared)

    # Agreement: the plain score.
    assert score(5.0, 5.0) == whole
    # The plain intersection is the whole smaller box and the grid says the
    # boxes share nothing. The scores differ by 5e-6, within the tolerance;
    # the difference is all of the smaller box and far above what the grid
    # resolves (8 steps x 12 px = 1.4e-9 square px): the grid score.
    assert abs(of(5.0) - of(0.0)) < 1e-5
    assert score(5.0, 0.0) == nothing
    assert score(0.0, 5.0) == whole
    assert score(5.0, 2.5) == of(2.5)
    # Material starts above 1e-5 of the smaller box: 5e-5 square px.
    assert score(5.0, 5.0 - 6e-5) == of(5.0 - 6e-5)
    assert score(5.0, 5.0 + 6e-5) == of(5.0 + 6e-5)
    # Resolved and not material (4e-5 square px): the plain score.
    assert score(5.0, 5.0 - 4e-5) == whole
    assert score(5.0, 5.0 + 4e-5) == whole
    # Material and not resolved: on a grid this coarse, 8 steps x 12 px is
    # 96 square px, so the grid cannot tell. The plain score.
    assert score(5.0, 0.0, grid_step=1.0) == whole
    assert score(5.0, 5.0 - 6e-5, grid_step=1.0) == whole
    # Resolved starts above 8 steps x 12 px. A step of 1e-6 resolves 9.6e-5.
    assert score(5.0, 5.0 - 9e-5, grid_step=1e-6) == whole
    assert score(5.0, 5.0 - 1e-4, grid_step=1e-6) == of(5.0 - 1e-4)
    # The smaller box and the smaller perimeter are taken from the pair,
    # whichever argument holds them: `score` checks both argument orders.


def test_oriented_iou_of_random_pairs_is_the_plain_shapely_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ordinary pair gets the score of one plain intersection, bit for bit."""
    first, second = overlapping_random_pairs(3_000, seeds=(179, 181, 191))

    scores = pairwise_iou(first, second)

    plain, on_the_grid = both_scores(first, second, monkeypatch)
    assert same_bits(scores, plain)
    assert np.abs(plain - on_the_grid).max() < 1e-9
    assert (scores > 0).sum() > 1_400
    for a, b, score in zip(first[:500], second[:500], scores[:500]):
        if score == 0.0:
            continue
        # The plain shapely score of the two canonical listings. The pair is
        # intersected in one of the two orders.
        listed = oriented_geometry._canonical_listing(np.array([a, b]))
        one, other = shapely.polygons(listed.reshape(2, 1, 4, 2))
        area_one, area_other = shapely.area(one)[0], shapely.area(other)[0]
        expected = {
            float(part / (area_one + area_other - part))
            for part in (
                shapely.area(shapely.intersection(one, other))[0],
                shapely.area(shapely.intersection(other, one))[0],
            )
        }
        assert float(score) in expected


def touching_pairs(count: int, seed: int) -> dict:
    """Pairs of boxes that share an edge or one corner, and no area."""
    rng = np.random.default_rng(seed)
    # Upright boxes with non-whole coordinates.
    x = np.sort(rng.uniform(-500, 500, (count, 3)), axis=1).T
    y = np.sort(rng.uniform(-500, 500, (count, 3)), axis=1).T
    upright_first = upright(x[0], y[0], x[1], y[1])
    pairs = {
        "upright_edge": (upright_first, upright(x[1], y[0], x[2], y[1])),
        "upright_corner": (upright_first, upright(x[1], y[1], x[2], y[2])),
    }
    # Tilted boxes: the second box is built from corner values of the first.
    tilted, on_the_edge, on_the_corner = [], [], []
    for _ in range(count):
        degrees = rng.uniform(0, 360)
        corners = np.array(
            box(
                rng.uniform(-500, 500),
                rng.uniform(-500, 500),
                rng.uniform(1, 300),
                rng.uniform(1, 300),
                degrees,
            )
        )
        front = np.array(
            [math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]
        )
        reach = front * rng.uniform(1, 300)
        # Shares the edge corner1 -> corner2: two corner values of the first.
        on_the_edge.append(
            [corners[1], corners[1] + reach, corners[2] + reach, corners[2]]
        )
        # Shares corner 1 only. Seen from that corner the first box lies
        # between the directions `side` (at `degrees + 90`) and `-front` (at
        # `degrees + 180`). This box lies between `turn` and `turn + 90`,
        # at least 20 degrees away from the first box on both sides.
        turn = math.radians(degrees + 180 + rng.uniform(20, 160))
        first_axis = np.array([math.cos(turn), math.sin(turn)]) * rng.uniform(1, 300)
        second_axis = np.array([-math.sin(turn), math.cos(turn)]) * rng.uniform(1, 300)
        on_the_corner.append(
            [
                corners[1],
                corners[1] + first_axis,
                corners[1] + first_axis + second_axis,
                corners[1] + second_axis,
            ]
        )
        tilted.append(corners)
    tilted = np.array(tilted)
    pairs["tilted_edge"] = (tilted, np.array(on_the_edge))
    pairs["tilted_corner"] = (tilted, np.array(on_the_corner))
    return pairs


@pytest.mark.parametrize(
    "layout", ["upright_edge", "upright_corner", "tilted_edge", "tilted_corner"]
)
def test_oriented_iou_of_boxes_that_only_touch_is_exactly_zero(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """A shared edge or corner is no shared area, plain and on the grid."""
    first, second = touching_pairs(1_500, seed=193)[layout]
    shared_values = [
        len({tuple(point) for point in a} & {tuple(point) for point in b})
        for a, b in zip(first.tolist(), second.tolist())
    ]
    assert set(shared_values) == {2 if layout.endswith("edge") else 1}
    # Both boxes have a footprint, and the exact overlap is zero.
    assert quad_area(first).min() >= 1.0 and quad_area(second).min() > 0.99
    assert [exact_iou(a, b) for a, b in zip(first[:100], second[:100])] == [0.0] * 100
    calls = record_intersections(monkeypatch)

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    assert forward.tolist() == [0.0] * 1_500
    assert backward.tolist() == [0.0] * 1_500
    on_the_grid = sum(pairs for pairs, grid_size in calls if grid_size is not None)
    plain = sum(pairs for pairs, grid_size in calls if grid_size is None)
    assert plain == on_the_grid
    if layout.startswith("upright"):
        # The upright bounds only touch: such a pair is never intersected.
        assert calls == []
    elif layout == "tilted_edge":
        # Every pair is intersected, in both orders.
        assert on_the_grid == 3_000
    else:
        assert on_the_grid > 1_000


# Pairs 1.001 to 1.1 times the thin-box limit thick whose plain intersection
# is empty with shapely 2.0.7 (GEOS 3.11.4). Found among 400,000 copies moved
# by up to 3 float64 steps per coordinate.
EMPTY_PLAIN_AT_THE_THIN_LIMIT = [
    (
        [
            [-0.21481125218047598, -0.4796463373797142],
            [0.5951750472557565, 0.10680246236805388],
            [0.5951750444427762, 0.10680246625326181],
            [-0.21481125499345632, -0.47964633349450625],
        ],
        [
            [-0.21481125499345638, -0.47964633349450625],
            [0.5951750444427762, 0.10680246625326184],
            [0.5951750472557565, 0.10680246236805388],
            [-0.21481125218047603, -0.47964633737971424],
        ],
    ),
    (
        [
            [-8.876694219812318, -18.72625090515224],
            [11.422048037848533, 3.363589808557162],
            [11.422047925303794, 3.363589911976499],
            [-8.876694332357058, -18.726250801732903],
        ],
        [
            [11.42204803784853, 3.363589808557162],
            [-8.876694219812322, -18.726250905152238],
            [-8.876694332357054, -18.726250801732895],
            [11.422047925303794, 3.363589911976498],
        ],
    ),
    (
        [
            [-408594.6223491073, -288184.72302915435],
            [408594.6242365785, 288184.7203530562],
            [408594.6223491073, 288184.72302915435],
            [-408594.6242365785, -288184.7203530562],
        ],
        [
            [-408594.62234910723, -288184.7230291543],
            [408594.6242365785, 288184.7203530562],
            [408594.62234910723, 288184.7230291542],
            [-408594.6242365783, -288184.72035305627],
        ],
    ),
]


@pytest.mark.parametrize(
    "first,second", EMPTY_PLAIN_AT_THE_THIN_LIMIT, ids=["1px", "30px", "1e6px"]
)
def test_oriented_iou_of_a_pair_measured_on_the_grid_at_the_thin_limit(
    monkeypatch: pytest.MonkeyPatch, first, second
) -> None:
    """The grid is coarsest relative to the box here: errors of 1.5e-6 to 3.2e-6."""
    first, second = np.array([first]), np.array([second])
    thickness = obb_side_lengths(first)[0].min()
    assert 1.0 < thickness / (THIN_LIMIT * np.abs(first).max()) < 1.11
    exact = exact_iou(first[0], second[0])
    assert exact > 1 - 1e-7

    score = oriented_iou(first, second)[0, 0]

    assert abs(score - exact) <= 1e-5
    assert oriented_iou(second, first)[0, 0] == score
    forward = oriented_iou(all_listings(first[0]), all_listings(second[0]))
    assert np.unique(forward).tolist() == [score]
    plain, on_the_grid = both_scores(first, second, monkeypatch)
    assert abs(on_the_grid[0] - exact) <= 1e-5
    if shapely.geos_version == (3, 11, 4):
        # The version these pairs were found with: the grid score is returned.
        assert plain[0] == 0.0 and score == on_the_grid[0]
        assert 1e-6 < abs(score - exact)


def test_oriented_iou_grid_of_a_pair_does_not_depend_on_the_other_pairs() -> None:
    # Boxes of very different sizes in one call: every pair gets its own grid.
    shapes = [box(0.3, 0.2, 1.0, 0.4, 25), box(0.5, 0.1, 0.8, 0.5, 70)]
    scales = [1e-6, 1e-3, 1.0, 37.0, 4e3, 1e6, 1e9]
    first = np.array([np.array(shapes[0]) * scale for scale in scales])
    second = np.array([np.array(shapes[1]) * scale for scale in reversed(scales)])
    same_size = oriented_iou(np.array(shapes[:1]), np.array(shapes[1:]))[0, 0]
    assert 0.1 < same_size < 0.9

    matrix = oriented_iou(first, second)

    assert matrix.shape == (7, 7)
    for row in range(7):
        for column in range(7):
            alone = oriented_iou(first[row : row + 1], second[column : column + 1])
            assert alone[0, 0] == matrix[row, column]
    # Boxes of one size: the score of the two shapes, at every size.
    assert np.diag(matrix[:, ::-1]) == pytest.approx(same_size, abs=1e-9)
    assert np.array_equal(oriented_iou(second, first), matrix.T)


# --------------------------------------------- overlap: pairs out of scale

# `oriented_iou` does not measure a pair whose smaller perimeter is below this
# part of its largest absolute coordinate.
SMALLEST_PAIR_SCALE = 2.0**-70

# A 2 px box beside a box with corners at 1e33 px. The large box lies in
# y >= x and the small one in y < x: they share nothing. With shapely 2.0.7
# (GEOS 3.11.4) the plain intersection is half of the small box. The grid of
# the pair is 3.7e19 px wide, so it could not contradict that, and the pair
# scored 5e-67.
OUT_OF_SCALE = (
    [[-1e33, -1e33], [1e33, 1e33], [0.0, 2e33], [-2e33, 0.0]],
    [[2.0, -1.0], [4.0, -1.0], [4.0, 1.0], [2.0, 1.0]],
)


def smaller_perimeter_over_largest_coordinate(first, second) -> np.ndarray:
    """Row ``i`` against row ``i``: the number the pair-scale rule compares."""
    first, second = np.asarray(first), np.asarray(second)
    perimeter = 2 * np.minimum(
        obb_side_lengths(first).sum(axis=1), obb_side_lengths(second).sum(axis=1)
    )
    largest = np.maximum(
        np.abs(first).max(axis=(1, 2)), np.abs(second).max(axis=(1, 2))
    )
    return perimeter / largest


def test_oriented_iou_of_the_reported_pair_33_decades_apart_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = (np.array([corners]) for corners in OUT_OF_SCALE)
    shared, area_first, area_second = exact_overlap(first[0], second[0])
    assert shared == 0 and area_second == 4
    # Each box has a footprint, and the pair is below the pair scale.
    assert oriented_iou(first, first.copy())[0, 0] == 1.0
    assert oriented_iou(second, second.copy())[0, 0] == 1.0
    scale = smaller_perimeter_over_largest_coordinate(first, second)[0]
    assert scale == pytest.approx(4e-33)
    assert scale < SMALLEST_PAIR_SCALE == oriented_geometry._SMALLEST_PAIR_SCALE

    assert oriented_iou(first, second)[0, 0] == 0.0
    assert oriented_iou(second, first)[0, 0] == 0.0
    # All 8 x 8 listings of the pair, in both argument orders.
    forward = oriented_iou(all_listings(first[0]), all_listings(second[0]))
    backward = oriented_iou(all_listings(second[0]), all_listings(first[0]))
    assert forward.shape == backward.shape == (8, 8)
    assert not forward.any() and not backward.any()

    # The pair is not intersected.
    calls = record_intersections(monkeypatch)
    oriented_iou(first, second)
    oriented_iou(second, first)
    assert calls == []
    # Without the rule it is, and the wrong plain intersection is returned.
    monkeypatch.setattr(oriented_geometry, "_SMALLEST_PAIR_SCALE", 0.0)
    unchecked = oriented_iou(first, second)[0, 0]
    assert [pairs for pairs, _ in calls] == [1, 1]
    if shapely.geos_version == (3, 11, 4):
        # The version this pair was found with: half of the small box.
        assert unchecked == pytest.approx(2 / float(area_first), rel=1e-9)
        assert unchecked == pytest.approx(5e-67, rel=1e-9)


def through_origin_pairs(count: int, seed: int, decades: tuple) -> tuple:
    """A box 1 to 10 px long at the origin and a far longer box through it.

    The second box is ``10**decades[0]`` to ``10**decades[1]`` times as long.
    One of its long edges passes within 3 lengths of the small box, so the two
    share a part of the small box, all of it or nothing.
    """
    rng = np.random.default_rng(seed)
    first, second = [], []
    for _ in range(count):
        length = 10 ** rng.uniform(0, 1)
        cx, cy = rng.uniform(-1, 1, 2) * length
        thickness = length * 10 ** rng.uniform(-1, 0)
        first.append(box(cx, cy, length, thickness, rng.uniform(0, 180)))
        far_length = length * 10 ** rng.uniform(*decades)
        far_thickness = far_length * 10 ** rng.uniform(-3, 0)
        degrees = rng.uniform(0, 180)
        angle = math.radians(degrees)
        normal = np.array([-math.sin(angle), math.cos(angle)])
        centre = normal * (far_thickness / 2 + rng.uniform(-3, 3) * length)
        second.append(box(centre[0], centre[1], far_length, far_thickness, degrees))
    return np.array(first), np.array(second)


def test_oriented_iou_of_seeded_pairs_10_to_20_decades_apart_is_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairs above the pair scale are measured, and measured right.

    Measured on 8,000 such pairs per decade from 1e18 to 1e21: every returned
    shared area was within 4.7e-14 of the smaller box.
    """
    first, second = through_origin_pairs(400, seed=233, decades=(10, 20))
    assert smaller_perimeter_over_largest_coordinate(first, second).min() > (
        SMALLEST_PAIR_SCALE
    )
    calls = record_intersections(monkeypatch)

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    assert np.array_equal(forward, backward)
    # Every pair with overlapping bounds is intersected, plain and on its grid.
    assert sum(pairs for pairs, grid_size in calls if grid_size is None) > 600
    assert len(calls) % 2 == 0
    overlapping = substantial = 0
    for a, b, score in zip(first, second, forward):
        shared, area_a, area_b = exact_overlap(a, b)
        exact = float(shared / (area_a + area_b - shared))
        assert score == pytest.approx(exact, abs=1e-9)
        # A score of 1e-20 to 1e-40 says little in absolute terms: the shared
        # area it stands for is compared with the smaller box.
        returned = score * float(area_a + area_b) / (1 + score)
        assert abs(returned - float(shared)) < 1e-6 * float(min(area_a, area_b))
        if shared == 0:
            assert score == 0.0
        if shared > Fraction(1, 100) * min(area_a, area_b):
            assert score == pytest.approx(exact, rel=1e-6)
            substantial += 1
        overlapping += shared > 0
    # Some pairs share a part of the small box, and some share nothing.
    assert overlapping > 100 and substantial > 80
    assert len(first) - overlapping > 50


def test_oriented_iou_of_seeded_pairs_below_the_pair_scale_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairs 23 to 40 decades apart are not measured: they score 0.0.

    The exact score of such a pair is below 2**-45 (2.8e-14); the largest one
    measured on 144,000 such pairs was 9.5e-44.
    """
    first, second = through_origin_pairs(400, seed=239, decades=(23, 40))
    assert smaller_perimeter_over_largest_coordinate(first, second).max() < (
        SMALLEST_PAIR_SCALE
    )
    # Each box has a footprint.
    for a, b in zip(first[:50], second[:50]):
        assert oriented_iou(a[None], a[None].copy())[0, 0] == 1.0
        assert oriented_iou(b[None], b[None].copy())[0, 0] == 1.0
    calls = record_intersections(monkeypatch)

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    assert calls == []
    assert forward.tolist() == backward.tolist() == [0.0] * 400
    assert not oriented_iou(first, second).any()
    exact = [exact_iou(a, b) for a, b in zip(first, second)]
    assert max(exact) < 2.0**-45
    # The pairs are not all disjoint: many of them share a part of the small box.
    assert sum(score > 0 for score in exact) > 100


def test_oriented_iou_measures_a_pair_at_the_pair_scale_and_not_one_below_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert oriented_geometry._SMALLEST_PAIR_SCALE == SMALLEST_PAIR_SCALE
    # A unit square has a perimeter of exactly 4: 2**-70 of 2**72.
    small = upright(0.0, 0.0, 1.0, 1.0)[None]
    at_the_scale = upright(-(2.0**72), 0.5, 2.0**72, 2.0**72)[None]
    beyond = float(np.nextafter(2.0**72, np.inf))
    below_the_scale = upright(-beyond, 0.5, beyond, beyond)[None]
    assert smaller_perimeter_over_largest_coordinate(small, at_the_scale)[0] == (
        SMALLEST_PAIR_SCALE
    )
    assert smaller_perimeter_over_largest_coordinate(small, below_the_scale)[0] < (
        SMALLEST_PAIR_SCALE
    )
    # Both large boxes cover the upper half of the unit square.
    for large in (at_the_scale, below_the_scale):
        assert exact_overlap(small[0], large[0])[0] == Fraction(1, 2)
        assert oriented_iou(large, large.copy())[0, 0] == 1.0
    exact = exact_iou(small[0], at_the_scale[0])
    assert 0 < exact < 2.0**-45
    calls = record_intersections(monkeypatch)

    # Equal to the scale: measured.
    score = oriented_iou(small, at_the_scale)[0, 0]
    assert calls == [(1, None), (1, grid_of(small, at_the_scale))]
    assert score == pytest.approx(exact, rel=1e-9)
    assert oriented_iou(at_the_scale, small)[0, 0] == score

    # One float64 step below the scale: not measured.
    calls.clear()
    assert oriented_iou(small, below_the_scale)[0, 0] == 0.0
    assert oriented_iou(below_the_scale, small)[0, 0] == 0.0
    assert calls == []
    # Both pairs in one call: each gets the result it gets alone.
    matrix = oriented_iou(small, np.concatenate((at_the_scale, below_the_scale)))
    assert matrix.tolist() == [[score, 0.0]]
    assert [pairs for pairs, _ in calls] == [1, 1]

    # The rule alone leaves the pair out: with a smaller scale it is measured.
    calls.clear()
    monkeypatch.setattr(oriented_geometry, "_SMALLEST_PAIR_SCALE", 2.0**-71)
    assert oriented_iou(small, below_the_scale)[0, 0] == pytest.approx(
        exact_iou(small[0], below_the_scale[0]), rel=1e-9
    )
    assert [pairs for pairs, _ in calls] == [1, 1]


@pytest.mark.parametrize(
    "decades",
    [(10, 21), (21, 23), (23, 40)],
    ids=["measured", "around the scale", "not measured"],
)
def test_oriented_iou_on_both_sides_of_the_pair_scale_is_symmetric_in_every_listing(
    decades: tuple,
) -> None:
    first, second = through_origin_pairs(60, seed=241, decades=decades)
    measured = (
        smaller_perimeter_over_largest_coordinate(first, second) >= SMALLEST_PAIR_SCALE
    )
    assert measured.all() == (decades == (10, 21))
    assert measured.any() == (decades != (23, 40))

    positive = 0
    for a, b, is_measured in zip(first, second, measured):
        forward = oriented_iou(all_listings(a), all_listings(b))
        backward = oriented_iou(all_listings(b), all_listings(a))
        assert np.unique(forward).tolist() == [oriented_iou(a[None], b[None])[0, 0]]
        assert np.array_equal(backward, forward.T)
        if not is_measured:
            assert not forward.any()
        positive += forward[0, 0] > 0
    # In one call, every pair gets the result it gets alone.
    matrix = oriented_iou(first, second)
    assert np.array_equal(np.diag(matrix), pairwise_iou(first, second))
    assert np.array_equal(oriented_iou(second, first), matrix.T)
    # Measured pairs that overlap score above 0.0; no other pair does.
    assert positive > {(10, 21): 20, (21, 23): 0, (23, 40): -1}[decades]
    assert positive <= int(measured.sum())


def test_oriented_iou_of_a_tiny_box_against_itself_is_one() -> None:
    """The pair-scale rule never removes a box against itself."""
    for tiny in (UNIT_SQUARE * 1e-20, np.array([box(0, 0, 3e-20, 1e-20, 30)])):
        assert np.abs(tiny).max() < 2e-20
        assert oriented_iou(tiny, tiny.copy())[0, 0] == 1.0
        listings = all_listings(tiny[0])
        assert oriented_iou(listings, listings.copy()).tolist() == [[1.0] * 8] * 8
    # The smallest perimeter a box with a footprint can have is 2**-25 of its
    # largest coordinate, far above the pair scale: a 1 px square at 2**27 px.
    last = UNIT_SQUARE + (2.0**27 - 1)
    assert smaller_perimeter_over_largest_coordinate(last, last)[0] == 2.0**-25
    assert oriented_iou(last, last.copy())[0, 0] == 1.0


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


INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


@pytest.mark.parametrize(
    "corners",
    [
        # The smallest int32 value in x: the box that was given an empty mask.
        [[INT32_MIN, 1], [3, 1], [3, 3], [INT32_MIN, 3]],
        [[1, 1], [INT32_MAX, 1], [INT32_MAX, 3], [1, 3]],
        [[1, 1], [3, 1], [3, INT32_MAX], [1, INT32_MAX]],
    ],
    ids=["min x", "max x", "max y"],
)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
def test_masks_of_boxes_at_the_int32_limits_equal_polygon_to_mask(
    corners, dtype
) -> None:
    as_int32 = np.array(corners, dtype=np.int32)
    assert as_int32.tolist() == corners
    expected = sv.polygon_to_mask(as_int32, resolution_wh=(5, 5)).astype(bool)
    assert expected.sum() == 12

    masks = corners_to_masks(np.array([corners], dtype=dtype), (5, 5))

    assert np.array_equal(masks[0], expected)
    assert masks.area.tolist() == [12]


# `corners_to_masks` does not rasterise a box whose top lies more than this
# many rows above the image.
MOST_ROWS_ABOVE_IMAGE = 2**20


@pytest.mark.parametrize(
    "corners",
    [
        [[1, INT32_MIN], [3, INT32_MIN], [3, 3], [1, 3]],
        [
            [INT32_MIN, INT32_MIN],
            [INT32_MAX, INT32_MIN],
            [INT32_MAX, INT32_MAX],
            [INT32_MIN, INT32_MAX],
        ],
        [[1, -1e8], [3, -1e8], [3, 3], [1, 3]],
    ],
    ids=["min y", "both limits", "-1e8"],
)
def test_masks_of_boxes_that_start_far_above_the_image_are_empty(corners) -> None:
    """A box that starts more than 2**20 rows above the image is not filled.

    Filling a polygon costs time for every row between its top and the top of
    the image. Measured without the limit: 11.5 s for the first box and 0.5 s
    for the third, for the 12 pixels each covers in a 5 x 5 image. No time is
    asserted here.
    """
    corners = np.array([corners], dtype=np.float64)
    assert corners[0, :, 1].min() < -MOST_ROWS_ABOVE_IMAGE
    assert corners.min() >= INT32_MIN and corners.max() <= INT32_MAX

    masks = corners_to_masks(corners, (5, 5))

    assert masks.shape == (1, 5, 5)
    assert masks.area.tolist() == [0]
    # The whole-number input gives the same result.
    as_int64 = corners_to_masks(corners.astype(np.int64), (5, 5))
    assert as_int64.area.tolist() == [0]


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
def test_mask_of_a_box_whose_top_is_at_the_row_limit_equals_polygon_to_mask(
    dtype,
) -> None:
    assert oriented_geometry._MOST_ROWS_ABOVE_IMAGE == MOST_ROWS_ABOVE_IMAGE
    top = -MOST_ROWS_ABOVE_IMAGE
    corners = [[1, top], [3, top], [3, 3], [1, 3]]
    expected = sv.polygon_to_mask(
        np.array(corners, dtype=np.int32), resolution_wh=(5, 5)
    ).astype(bool)
    assert expected.sum() == 12

    masks = corners_to_masks(np.array([corners], dtype=dtype), (5, 5))

    assert np.array_equal(masks[0], expected)
    assert masks.area.tolist() == [12]


@pytest.mark.parametrize(
    "top,dtype",
    [
        (-MOST_ROWS_ABOVE_IMAGE - 1, np.int32),
        (-MOST_ROWS_ABOVE_IMAGE - 1, np.int64),
        (-MOST_ROWS_ABOVE_IMAGE - 1, np.float64),
        # The limit is on the stored value, before it is truncated.
        (-MOST_ROWS_ABOVE_IMAGE - 0.5, np.float64),
    ],
)
def test_mask_of_a_box_whose_top_is_above_the_row_limit_is_empty(top, dtype) -> None:
    corners = np.array([[[1, top], [3, top], [3, 3], [1, 3]]], dtype=dtype)

    masks = corners_to_masks(corners, (5, 5))

    assert masks.shape == (1, 5, 5)
    assert masks.area.tolist() == [0]
    # Beside a box that is rasterised, each box keeps its own result.
    both = np.concatenate((corners, [[[1, 1], [3, 1], [3, 3], [1, 3]]]))
    assert corners_to_masks(both, (5, 5)).area.tolist() == [0, 9]


@pytest.mark.parametrize(
    "corners",
    [
        # One corner above the limit is enough: the top is the smallest y.
        [[1, 0], [3, -MOST_ROWS_ABOVE_IMAGE - 1], [4, 2], [2, 3]],
    ],
)
def test_mask_of_a_slanted_box_with_one_corner_above_the_row_limit_is_empty(
    corners,
) -> None:
    masks = corners_to_masks(np.array([corners], dtype=np.float64), (5, 5))

    assert masks.area.tolist() == [0]


@pytest.mark.parametrize(
    "corners",
    [
        # Far to the left with slanted edges, far below, and both.
        [[-1e9, 0], [3, 1], [3, 4], [-1e9, 3]],
        [[1, 1], [3, 1], [3, 1e9], [1, 1e9]],
        [[-1e9, 2], [2, 0], [4, 1e9], [-1e9, 1e9]],
        # Above the image, within the limit, with slanted edges.
        [[0, -1000], [4, -900], [3, 3], [1, 2]],
        [[2, -MOST_ROWS_ABOVE_IMAGE], [4, -70_000], [3, 4], [0, 1]],
    ],
    ids=["left", "below", "left and below", "above", "top at the limit"],
)
def test_masks_of_boxes_that_reach_far_beside_or_below_the_image_are_rasterised(
    corners,
) -> None:
    """Only the top is limited: these boxes cost no extra time."""
    expected = sv.polygon_to_mask(
        np.array(corners, dtype=np.int32), resolution_wh=(5, 5)
    ).astype(bool)
    assert expected.any()

    masks = corners_to_masks(np.array([corners], dtype=np.float64), (5, 5))

    assert np.array_equal(masks[0], expected)


@pytest.mark.parametrize(
    "corners",
    [
        [[INT32_MIN - 1.0, 1], [3, 1], [3, 3], [INT32_MIN - 1.0, 3]],
        [[1, INT32_MIN - 1.0], [3, INT32_MIN - 1.0], [3, 3], [1, 3]],
        [[1, 1], [INT32_MAX + 1.0, 1], [INT32_MAX + 1.0, 3], [1, 3]],
        [[1, 1], [3, 1], [3, INT32_MAX + 1.0], [1, INT32_MAX + 1.0]],
    ],
    ids=["below min x", "below min y", "above max x", "above max y"],
)
def test_masks_of_boxes_beyond_the_int32_range_are_empty(corners) -> None:
    corners = np.array([corners], dtype=np.float64)
    assert corners.min() == INT32_MIN - 1 or corners.max() == INT32_MAX + 1

    masks = corners_to_masks(corners, (5, 5))

    assert masks.shape == (1, 5, 5)
    assert masks.area.tolist() == [0]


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


def same_bits(first: np.ndarray, second: np.ndarray) -> bool:
    """Equal as stored: the sign of a zero counts too."""
    return first.shape == second.shape and first.tobytes() == second.tobytes()


def same_masks(first: np.ndarray, second: np.ndarray, image_hw: tuple) -> bool:
    return np.array_equal(
        corners_to_masks(first, image_hw).to_dense(),
        corners_to_masks(second, image_hw).to_dense(),
    )


def random_integer_quadrilaterals(count: int, seed: int) -> np.ndarray:
    """Convex quadrilaterals with whole-number corners, as a warp can leave."""
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < count:
        jitter = rng.uniform(-3, 3, (4, 2))
        corners = np.round(np.array(box(16, 16, 20, 14, rng.uniform(0, 360))) + jitter)
        edge = np.roll(corners, -1, axis=0) - corners
        following = np.roll(edge, -1, axis=0)
        turns = edge[:, 0] * following[:, 1] - edge[:, 1] * following[:, 0]
        if (turns > 0).all() or (turns < 0).all():
            result.append(corners)
    return np.array(result)


def test_grow_obb_by_zero_keeps_the_reported_quadrilateral() -> None:
    """Zero growth moved a corner by 3.6e-15 and 24 mask pixels with it."""
    quadrilateral = np.array([[[1.0, 7.0], [26.0, 4.0], [24.0, 28.0], [1.0, 27.0]]])
    before = quadrilateral.copy()

    grown = grow_obb(quadrilateral, 0, 0)

    assert same_bits(grown, before)
    assert not np.shares_memory(grown, quadrilateral)
    assert same_bits(quadrilateral, before)
    assert same_masks(grown, before, (32, 32))
    assert corners_to_masks(before, (32, 32)).to_dense().sum() > 400


# Narrower than the collapse allowance of `grow_obb`: 1.8e-15 px (2**-49) on
# the thin axis and 5 px on the other. The thin axis is the width, then the
# height.
NARROW = {
    "width": np.array(
        [
            [
                [1 - 2.0**-50, 0.0],
                [1 + 2.0**-50, 0.0],
                [1 + 2.0**-50, 5.0],
                [1 - 2.0**-50, 5.0],
            ]
        ]
    ),
    "height": np.array(
        [
            [
                [5.0, 1 - 2.0**-50],
                [0.0, 1 - 2.0**-50],
                [0.0, 1 + 2.0**-50],
                [5.0, 1 + 2.0**-50],
            ]
        ]
    ),
}


def serialises(corners: np.ndarray) -> bool:
    """Whether ``serialise_native_obb`` accepts a carrier with these corners."""
    carrier = native_obb_from_inference(
        {
            "task_type": "oriented-object-detection",
            "image": {"width": 64, "height": 64},
            "class_heading": {"plane": True},
            "predictions": [
                {
                    "class": "plane",
                    "class_id": 0,
                    "confidence": 0.9,
                    "heading": True,
                    "detection_id": "a",
                    "obb": [20.0, 20.0, 10.0, 4.0, 0.0],
                }
            ],
        }
    )
    try:
        serialise_native_obb(replace_native_corners(carrier, corners))
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("thin", ["width", "height"])
@pytest.mark.parametrize("zero", [0, 0.0, -0.0])
def test_grow_obb_by_zero_keeps_a_side_shorter_than_the_collapse_allowance(
    thin: str, zero
) -> None:
    """Zero growth collapsed this box: its area went from 8.9e-15 to 0.0."""
    narrow = NARROW[thin]
    before = narrow.copy()
    image_hw = (6, 3) if thin == "width" else (3, 6)
    assert obb_side_lengths(narrow)[0].tolist() == (
        [2.0**-49, 5.0] if thin == "width" else [5.0, 2.0**-49]
    )

    grown = grow_obb(narrow, zero, zero)

    assert same_bits(grown, before) and same_bits(narrow, before)
    assert quad_area(grown).tolist() == quad_area(before).tolist() == [5 * 2.0**-49]
    assert same_masks(grown, before, image_hw)
    assert corners_to_masks(grown, image_hw).to_dense().sum() == 12
    assert serialises(before) and serialises(grown)

    # Shrinking that side by its length still collapses it, exactly.
    dw, dh = (-(2.0**-49), 0) if thin == "width" else (0, -(2.0**-49))
    collapsed = grow_obb(narrow, dw, dh)
    assert quad_area(collapsed).tolist() == [0.0]
    assert corners_to_masks(collapsed, image_hw).to_dense().sum() == 6
    assert not serialises(collapsed)


@pytest.mark.parametrize("thin", ["width", "height"])
def test_grow_obb_keeps_a_short_side_beside_shrunk_and_grown_rows(thin: str) -> None:
    narrow = NARROW[thin][0]
    boxes = np.array(
        [box(40, 30, 20, 10, 30), narrow, box(20, 50, 12, 6, 113), narrow, narrow]
    )
    # Row 1: no growth. Row 3: the long side shrinks. Row 4: the long side grows.
    long_growth = np.array([-4.0, 0.0, 6.0, -2.0, 3.0])
    zero = np.array([-3.0, 0.0, 2.0, 0.0, -0.0])
    dw, dh = (zero, long_growth) if thin == "width" else (long_growth, zero)

    together = grow_obb(boxes, dw, dh)

    for row in range(len(boxes)):
        alone = grow_obb(boxes[row : row + 1], dw[row], dh[row])
        assert same_bits(together[row : row + 1], alone), row
    assert same_bits(together[1], narrow)
    # Zero growth on the thin axis and a change of the other axis: the thin
    # side is left as it is, bit for bit, and the long side becomes 3 and 8 px.
    thin_coordinate, long_coordinate = (0, 1) if thin == "width" else (1, 0)
    for row, length in ((3, 3.0), (4, 8.0)):
        assert same_bits(together[row][:, thin_coordinate], narrow[:, thin_coordinate])
        assert sorted(set(together[row][:, long_coordinate].tolist())) == [
            2.5 - length / 2,
            2.5 + length / 2,
        ]
        assert quad_area(together[row : row + 1]).tolist() == [length * 2.0**-49]
    # The ordinary rows: 20 x 10 and 12 x 6 px before the call.
    assert quad_area(together[[0, 2]]) == pytest.approx(
        [17 * 6, 14 * 12] if thin == "width" else [16 * 7, 18 * 8]
    )


@pytest.mark.parametrize("zero", [0, 0.0, -0.0, [0.0], np.zeros(2_000)])
def test_grow_obb_by_zero_returns_the_input_bit_for_bit(zero) -> None:
    quadrilaterals = random_integer_quadrilaterals(2_000, seed=109)
    rng = np.random.default_rng(113)
    tilted = np.array(
        [
            box(
                rng.uniform(-20, 600),
                rng.uniform(-20, 600),
                rng.uniform(1, 300),
                rng.uniform(1, 300),
                rng.uniform(-180, 180),
            )
            for _ in range(2_000)
        ]
    )
    if isinstance(zero, np.ndarray):
        zero = np.where(np.arange(2_000) % 2 == 0, 0.0, -0.0)
    # A coordinate of -0.0 keeps its sign too.
    with_negative_zero = np.array([[[-0.0, 0.0], [8.0, -0.0], [8.0, 5.0], [-0.0, 5.0]]])

    for boxes in (
        quadrilaterals,
        tilted,
        quadrilaterals[:, ::-1],
        tilted[:, [2, 3, 0, 1]],
    ):
        grown = grow_obb(boxes, zero, zero)
        assert same_bits(grown, boxes)
        assert not np.shares_memory(grown, boxes)
    assert same_bits(grow_obb(with_negative_zero, 0, 0), with_negative_zero)
    assert same_masks(grow_obb(quadrilaterals, zero, zero), quadrilaterals, (32, 32))
    assert same_masks(grow_obb(tilted, zero, zero)[:200], tilted[:200], (700, 700))


def test_grow_obb_gives_each_row_of_a_mixed_batch_the_result_it_gets_alone() -> None:
    quadrilaterals = random_integer_quadrilaterals(60, seed=127)
    boxes = np.concatenate((quadrilaterals, random_boxes(60, seed=131, span=300)))
    rng = np.random.default_rng(137)
    # Zero growth beside growth, shrinking, a collapse and a row left unchanged.
    dw = rng.choice([0.0, 0.0, 6.0, -2.0, -500.0], len(boxes))
    dh = rng.choice([0.0, 0.0, 4.0, -1.0, -500.0], len(boxes))
    boxes[7] = np.nan
    boxes[9] = [[3.0, 3.0]] * 4

    together = grow_obb(boxes, dw, dh)

    for row in range(len(boxes)):
        alone = grow_obb(boxes[row : row + 1], dw[row], dh[row])
        assert same_bits(together[row : row + 1], alone), row
    unchanged = (dw == 0) & (dh == 0)
    assert unchanged.sum() > 10 and (~unchanged).sum() > 60
    assert same_bits(together[unchanged], boxes[unchanged])
    moved = ~unchanged & np.isfinite(boxes).all(axis=(1, 2))
    moved[9] = False
    assert (np.abs(together[moved] - boxes[moved]).max(axis=(1, 2)) > 0.2).all()


@pytest.mark.parametrize("axis", ["width", "height"])
def test_grow_obb_by_zero_on_one_axis_keeps_the_length_of_that_axis(axis: str) -> None:
    boxes = np.concatenate(
        (random_boxes(500, seed=139), random_integer_quadrilaterals(500, seed=149))
    )

    def mean_axes(corners: np.ndarray) -> tuple:
        front = (corners[:, 1] - corners[:, 0] + corners[:, 2] - corners[:, 3]) / 2
        side = (corners[:, 3] - corners[:, 0] + corners[:, 2] - corners[:, 1]) / 2
        return np.linalg.norm(front, axis=1), np.linalg.norm(side, axis=1)

    width, height = mean_axes(boxes)
    dw, dh = (0, 7.5) if axis == "width" else (7.5, 0)
    grown = grow_obb(boxes, dw, dh)
    grown_width, grown_height = mean_axes(grown)

    if axis == "width":
        assert np.abs(grown_width - width).max() <= 1e-12
        assert grown_height == pytest.approx(height + 7.5, abs=1e-9)
    else:
        assert np.abs(grown_height - height).max() <= 1e-12
        assert grown_width == pytest.approx(width + 7.5, abs=1e-9)
    assert grown.mean(axis=1) == pytest.approx(boxes.mean(axis=1), abs=1e-9)


def test_grow_obb_of_upright_integer_rectangles_is_exact_in_every_listing() -> None:
    """Whole-number corners grown by an even whole number stay whole numbers.

    Rebuilding the corners from the centre left a coordinate up to 7.1e-15
    off the whole number in 1,062 of 20,000 such cases. Where it ends below the
    whole number, the truncation in ``corners_to_masks`` moves that edge by
    one pixel.
    """
    rng = np.random.default_rng(151)
    checked = 0
    for _ in range(5_000):
        x1, y1 = (int(value) for value in rng.integers(0, 200, 2))
        size_x, size_y = (int(value) for value in rng.integers(2, 120, 2))
        x2, y2 = x1 + size_x, y1 + size_y
        start = int(rng.integers(0, 4))
        # Growth and shrink that leave both sides positive.
        grow_x = 2 * int(rng.integers(-((size_x - 1) // 2), 30))
        grow_y = 2 * int(rng.integers(-((size_y - 1) // 2), 30))
        assert size_x + grow_x > 0 and size_y + grow_y > 0

        def listed(left: float, top: float, right: float, bottom: float) -> np.ndarray:
            corners = [[left, top], [right, top], [right, bottom], [left, bottom]]
            return np.roll(np.array(corners, dtype=np.float64), -start, axis=0)[None]

        corners = listed(x1, y1, x2, y2)
        expected = listed(
            x1 - grow_x // 2, y1 - grow_y // 2, x2 + grow_x // 2, y2 + grow_y // 2
        )
        # The front axis is corner0 -> corner1: x for an even start corner.
        dw, dh = (grow_x, grow_y) if start % 2 == 0 else (grow_y, grow_x)

        grown = grow_obb(corners, dw, dh)

        assert np.array_equal(grown, expected), (corners.tolist(), dw, dh)
        if checked < 300:
            assert same_masks(grown, expected, (260, 260))
        checked += 1
    assert checked == 5_000


def test_grow_obb_of_the_reported_tilted_integer_rectangle_is_exact() -> None:
    """A 25 x 25 px box along (7, 24), grown by 100 px along that axis.

    Each end moves by exactly (14, 48). Multiplying by a rounded unit vector
    left the last corner at 11.999999999999998: truncated to 11 by
    ``corners_to_masks``, which moved an edge by one pixel (3,338 mask pixels
    instead of 3,270).
    """
    corners = np.array([[[50.0, 50.0], [57.0, 74.0], [33.0, 81.0], [26.0, 57.0]]])
    expected = np.array([[[36.0, 2.0], [71.0, 122.0], [47.0, 129.0], [12.0, 9.0]]])
    assert obb_side_lengths(corners).tolist() == [[25.0, 25.0]]

    grown = grow_obb(corners, 100, 0)

    assert same_bits(grown, expected)
    assert same_masks(grown, expected, (140, 140))
    assert corners_to_masks(grown, (140, 140)).area.tolist() == [3_270]
    # Shrinking the result by the same amount gives the box back, exactly.
    assert same_bits(grow_obb(grown, -100, 0), corners)


PYTHAGOREAN_TRIPLES = [
    (3, 4, 5),
    (5, 12, 13),
    (8, 15, 17),
    (7, 24, 25),
    (20, 21, 29),
    (9, 40, 41),
    (12, 35, 37),
    (11, 60, 61),
    (28, 45, 53),
    (33, 56, 65),
]


def test_grow_obb_of_tilted_integer_rectangles_is_exact_in_every_listing() -> None:
    """Tilted rectangles whose corners and side lengths are whole numbers.

    The axes are multiples of a Pythagorean triple ``(a, b, c)``, so a growth
    of ``2 * k * c`` moves each end by exactly ``k * (a, b)``. With a rounded
    unit vector, 171 of 20,000 such results were not exact, and 99 had a
    corner whose truncated value was another pixel.
    """
    rng = np.random.default_rng(229)
    assert all(a * a + b * b == c * c for a, b, c in PYTHAGOREAN_TRIPLES)
    shrunk = masks_checked = 0
    for index in range(600):
        a, b, c = PYTHAGOREAN_TRIPLES[rng.integers(len(PYTHAGOREAN_TRIPLES))]
        if rng.integers(0, 2):
            a, b = b, a
        a, b = int(a * rng.choice([-1, 1])), int(b * rng.choice([-1, 1]))
        # Width `along * c` on the axis (a, b), height `across * c`.
        along, across = (int(value) for value in rng.integers(1, 6, 2))
        # Near the origin: a rounding error of 2e-15 shows only in a small
        # coordinate (one float64 step is 1.8e-15 at 12, and 5.7e-14 at 300).
        origin = rng.integers(-60, 120, 2)
        axis, normal = np.array([a, b]), np.array([-b, a])
        front, side = along * axis, across * normal
        # Growth and shrink that leave both sides positive.
        grow_along = int(rng.integers(-((along - 1) // 2), 4))
        grow_across = int(rng.integers(-((across - 1) // 2), 4))
        shrunk += grow_along < 0 or grow_across < 0
        base = np.array(
            [origin, origin + front, origin + front + side, origin + side],
            dtype=np.float64,
        )
        moved = np.array(
            [
                -grow_along * axis - grow_across * normal,
                grow_along * axis - grow_across * normal,
                grow_along * axis + grow_across * normal,
                -grow_along * axis + grow_across * normal,
            ],
            dtype=np.float64,
        )
        for order in LISTINGS:
            corners, expected = base[order][None], (base + moved)[order][None]
            # The front axis is corner0 -> corner1 of the listing.
            front_is_along = {int(order[0]), int(order[1])} in ({0, 1}, {2, 3})
            growth = (2 * grow_along * c, 2 * grow_across * c)
            dw, dh = growth if front_is_along else growth[::-1]
            assert obb_side_lengths(corners).tolist() == [
                [along * c, across * c] if front_is_along else [across * c, along * c]
            ]

            grown = grow_obb(corners, dw, dh)

            assert np.array_equal(grown, expected), (corners.tolist(), dw, dh)
            if index < 40:
                assert same_masks(grown, expected, (700, 700))
                masks_checked += 1
    assert shrunk > 100 and masks_checked == 320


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


def assert_corner_order(
    rectangle: np.ndarray, *, next_to_vertical: bool = False
) -> None:
    width, height = obb_side_lengths(rectangle[None])[0]
    angle = obb_angle(rectangle[None])[0]
    assert width >= height - 1e-6
    front, side = rectangle[1] - rectangle[0], rectangle[2] - rectangle[1]
    # corner0 -> corner1 points right, or straight down when it is vertical:
    # exactly, for the returned values.
    assert front[0] > 0 or (front[0] == 0 and front[1] > 0)
    if next_to_vertical:
        # An edge that points up and right by less than the rounding of the
        # angle has an angle of exactly -pi/2.
        assert -math.pi / 2 <= angle <= math.pi / 2
    else:
        assert -math.pi / 2 < angle <= math.pi / 2
    # corner1 -> corner2 is the front direction turned clockwise on screen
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
    """Every point lies inside the rectangle, to within 1e-8 px.

    The distance of every point from the line through each of the four edges
    is measured, with "inside" on the right of an edge (the corners run
    clockwise on screen). A direction taken from a 0.05 px short edge and
    applied to a point 4,000 px away would turn a corner error of 1e-12 px
    into 1e-8 px; a distance from the edge itself does not.
    """
    edges = np.roll(rectangle, -1, axis=0) - rectangle
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    assert (lengths > 0).all()
    offsets = points.reshape(-1, 1, 2) - rectangle[None]
    inside_by = (
        edges[None, :, 0] * offsets[..., 1] - edges[None, :, 1] * offsets[..., 0]
    ) / lengths
    assert inside_by.min() >= -1e-8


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


# ------------------------------------------------- min area: corner values


def is_relisting(rectangle: np.ndarray, corners: np.ndarray) -> bool:
    """The rectangle is one of the 8 listings of the corners, bit for bit."""
    corners = np.asarray(corners, dtype=np.float64)
    return any(same_bits(rectangle, corners[order]) for order in LISTINGS)


# Rectangles with whole-number corners. `min_area_obb` rebuilt a corner of
# each from the centre: 4.0 came back as 3.9999999999999996, which truncates
# to another pixel. The first mask lost 3 of its 8 pixels; the second lost 70
# pixels and gained 4.
REPORTED_RECTANGLES = {
    "8 pixels": ([[2, 1], [4, 3], [3, 4], [1, 2]], (6, 6), 8),
    "3,919 pixels": ([[25, 1], [67, 145], [43, 152], [1, 8]], (200, 200), 3_919),
}


@pytest.mark.parametrize("copies", [1, 2, 3])
@pytest.mark.parametrize("name", list(REPORTED_RECTANGLES))
def test_min_area_obb_of_the_reported_rectangles_keeps_their_corners_and_masks(
    name: str, copies: int
) -> None:
    corners, image_hw, pixels = REPORTED_RECTANGLES[name]
    corners = np.array(corners, dtype=np.float64)
    front, side = corners[1] - corners[0], corners[2] - corners[1]
    assert front @ side == 0, "an exact rectangle"
    assert corners_to_masks(corners[None], image_hw).area.tolist() == [pixels]

    results = []
    for listed in all_listings(corners):
        rectangle = min_area_obb(np.array([listed] * copies))

        # Every corner of the result is an input corner, bit for bit.
        assert is_relisting(rectangle, listed)
        assert_corner_order(rectangle)
        assert same_masks(rectangle[None], listed[None], image_hw)
        results.append(rectangle)
    # The 8 listings of the box give one result.
    assert all(same_bits(result, results[0]) for result in results)


def seeded_rectangles(kind: str, count: int, seed: int) -> list:
    """Single rectangles in a random listing.

    ``pythagorean``: tilted, with whole-number corners (the axes are multiples
    of a Pythagorean triple). ``float64``: what ``box`` gives at any angle.
    ``far``: the same, 1e5 to 1e7 px from the origin.
    """
    rng = np.random.default_rng(seed)
    rectangles = []
    for _ in range(count):
        if kind == "pythagorean":
            a, b, _ = PYTHAGOREAN_TRIPLES[rng.integers(len(PYTHAGOREAN_TRIPLES))]
            if rng.integers(0, 2):
                a, b = b, a
            a, b = int(a * rng.choice([-1, 1])), int(b * rng.choice([-1, 1]))
            along, across = (int(value) for value in rng.integers(1, 6, 2))
            origin = rng.integers(-60, 120, 2)
            front, side = along * np.array([a, b]), across * np.array([-b, a])
            corners = np.array(
                [origin, origin + front, origin + front + side, origin + side],
                dtype=np.float64,
            )
        else:
            if kind == "far":
                distance = 10 ** rng.uniform(5, 7)
                cx = distance * rng.choice([-1.0, 1.0])
                cy = distance * rng.uniform(-1, 1)
            else:
                cx, cy = rng.uniform(-50, 600, 2)
            corners = np.array(
                box(
                    cx,
                    cy,
                    rng.uniform(1, 300),
                    rng.uniform(1, 300),
                    rng.uniform(-180, 180),
                )
            )
        rectangles.append(corners[LISTINGS[rng.integers(0, 8)]])
    return rectangles


@pytest.mark.parametrize("copies", [1, 3])
@pytest.mark.parametrize("kind", ["pythagorean", "float64", "far"])
def test_min_area_obb_of_one_seeded_rectangle_returns_its_own_corners(
    monkeypatch: pytest.MonkeyPatch, kind: str, copies: int
) -> None:
    """One rectangle, alone or repeated, comes back as a relisting of itself.

    Measured on 4,000 rectangles per kind without the step that restores the
    input values: 920 of the tilted whole-number rectangles, 3,475 of the
    ``float64`` ones and 2,374 of the far ones did not come back as their own
    corners. A rebuilt corner was off by up to 2.7 ``float64`` epsilons times
    the largest coordinate (200,000 rectangles).
    """
    rectangles = seeded_rectangles(kind, 1_000, seed=251)

    for index, corners in enumerate(rectangles):
        rectangle = min_area_obb(np.array([corners] * copies))

        assert is_relisting(rectangle, corners), corners.tolist()
        assert_corner_order(rectangle)
        if index < 60 and kind != "far":
            assert same_masks(rectangle[None], corners[None], (700, 700))

    # The test would not pass without that step.
    monkeypatch.setattr(oriented_geometry, "_FITTED_CORNER_EPSILONS", -1.0)
    rebuilt = [min_area_obb(np.array([corners] * copies)) for corners in rectangles]
    not_restored = sum(
        not is_relisting(rectangle, corners)
        for rectangle, corners in zip(rebuilt, rectangles)
    )
    assert not_restored > 100


def test_min_area_obb_moves_a_coordinate_of_a_group_only_onto_a_close_input_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sub-pixel geometry of a group is not rounded.

    Measured on 20,000 groups of two random boxes: 3,150 results changed, by
    8.0e-13 px at most.
    """
    assert oriented_geometry._FITTED_CORNER_EPSILONS == 8.0
    changed = 0
    for seed in range(400):
        members = random_boxes(2, seed=700 + seed, span=600)
        if seed % 2:
            # Whole-number corners: the members are not exact rectangles.
            members = np.round(members)

        rectangle = min_area_obb(members)

        with monkeypatch.context() as patch:
            patch.setattr(oriented_geometry, "_FITTED_CORNER_EPSILONS", -1.0)
            rebuilt = min_area_obb(members)
        moved = np.abs(rectangle - rebuilt)
        assert moved.max() <= 8 * FLOAT64_EPSILON * np.abs(members).max()
        for axis in (0, 1):
            # A coordinate that moved is a coordinate of an input point.
            landed = rectangle[moved[:, axis] > 0, axis]
            assert np.isin(landed, members[..., axis]).all()
        assert_corner_order(rectangle)
        assert_points_inside(rectangle, members)
        changed += bool(moved.any())
    assert 20 < changed < 200


def test_min_area_obb_of_upright_whole_number_boxes_has_whole_number_corners() -> None:
    rng = np.random.default_rng(257)
    upright_results = 0
    for _ in range(800):
        members = []
        for _ in range(rng.integers(2, 4)):
            x1, y1 = rng.integers(-500, 500, 2)
            width, height = rng.integers(1, 300, 2)
            members.append(upright(x1, y1, x1 + width, y1 + height))
        members = np.array(members)

        rectangle = min_area_obb(members)

        angle = obb_angle(rectangle[None])[0]
        if angle not in (0.0, math.pi / 2):
            # The smallest rectangle around these members is a tilted one.
            assert 1e-3 < abs(angle) < math.pi / 2 - 1e-3
            continue
        upright_results += 1
        (x1, y1), (x2, y2) = members.min(axis=(0, 1)), members.max(axis=(0, 1))
        assert {tuple(corner) for corner in rectangle.tolist()} == {
            (x1, y1),
            (x2, y1),
            (x2, y2),
            (x1, y2),
        }
        assert_corner_order(rectangle)
    assert upright_results > 150


def test_min_area_obb_of_a_float32_rectangle_is_the_rectangle_around_it() -> None:
    """A rectangle with ``float32`` corners is not an exact rectangle any more.

    The result is the slightly larger rectangle around its four corners.
    Measured on 8,000 such rectangles: none came back as itself, and the
    corners moved by up to 1.2e-7 of the largest coordinate.
    """
    rng = np.random.default_rng(269)
    for _ in range(300):
        exact = np.array(
            box(
                rng.uniform(-50, 600),
                rng.uniform(-50, 600),
                rng.uniform(1, 300),
                rng.uniform(1, 300),
                rng.uniform(-180, 180),
            )
        )
        corners = exact.astype(np.float32).astype(np.float64)

        rectangle = min_area_obb(corners[None])

        assert_corner_order(rectangle)
        assert_points_inside(rectangle, corners)
        nearest = np.abs(rectangle[:, None, :] - corners[None, :, :]).max(axis=2)
        assert nearest.min(axis=1).max() <= 2e-7 * np.abs(corners).max()
        assert quad_area(rectangle[None])[0] == pytest.approx(
            quad_area(corners[None])[0], rel=1e-5
        )


# -------------------------------------------- min area: next to an axis


def turned_box(cx: float, cy: float, width: float, height: float, front) -> np.ndarray:
    """Corners of a box whose front axis is the given unit vector.

    ``box`` takes degrees; a turn of 1e-15 rad does not survive the conversion.
    """
    front = np.array(front, dtype=np.float64)
    side = np.array([-front[1], front[0]])
    centre = np.array([cx, cy])
    return np.array(
        [
            centre - front * width / 2 - side * height / 2,
            centre + front * width / 2 - side * height / 2,
            centre + front * width / 2 + side * height / 2,
            centre - front * width / 2 + side * height / 2,
        ]
    )


def next_to_an_axis(axis: str, turn: float) -> tuple:
    """A unit vector turned by ``turn`` radians from the x or the y axis."""
    if axis == "horizontal":
        return math.cos(turn), math.sin(turn)
    return -math.sin(turn), math.cos(turn)


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("turn", [9e-13, 1e-13, 1e-14, 2e-15, 9e-16, 1e-16])
def test_min_area_obb_keeps_the_area_of_a_thin_rectangle_next_to_an_axis(
    turn: float, sign: float, axis: str, copies: int
) -> None:
    """A 5,000 x 0.5 px rectangle turned by 9e-13 rad got 9e-9 more area.

    Every direction within 1e-12 of an axis was taken as that axis. The
    tolerance is 1e-15 now: the turns of 2e-15 and more keep their direction,
    and the two smaller ones change the area by 1e-11 relative at most.
    """
    assert oriented_geometry._AXIS_SNAP_TOLERANCE == 1e-15
    front = next_to_an_axis(axis, sign * turn)
    members = np.array([turned_box(0.0, 0.0, 5000.0, 0.5, front)] * copies)
    assert quad_area(members)[0] == pytest.approx(2500.0, rel=1e-12)

    rectangle = min_area_obb(members)

    assert quad_area(rectangle[None])[0] == pytest.approx(2500.0, rel=1e-9)
    assert sorted(obb_side_lengths(rectangle[None])[0]) == pytest.approx(
        [0.5, 5000.0], rel=1e-9
    )
    assert_corner_order(rectangle, next_to_vertical=True)
    assert_points_inside(rectangle, members)


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("width, height", [(4000.0, 0.4), (500.0, 0.05)])
def test_min_area_obb_keeps_the_area_at_the_thinnest_documented_ratio_next_to_an_axis(
    copies: int, width: float, height: float
) -> None:
    """The 1e-9 bound at a ratio of 1e-4, for turns of 1e-16 to 1e-11 rad."""
    rng = np.random.default_rng(263)
    for cx, cy in ((2100.0, 500.0), (-3000.0, 7000.0), (0.0, 0.0)):
        for _ in range(150):
            turn = 10 ** rng.uniform(-16, -11) * rng.choice([-1.0, 1.0])
            for axis in ("horizontal", "vertical"):
                corners = turned_box(cx, cy, width, height, next_to_an_axis(axis, turn))
                members = np.array([corners[LISTINGS[rng.integers(0, 8)]]] * copies)

                rectangle = min_area_obb(members)

                assert quad_area(rectangle[None])[0] == pytest.approx(
                    width * height, rel=1e-9
                )
                assert_corner_order(rectangle, next_to_vertical=True)
                assert_points_inside(rectangle, members)


@pytest.mark.parametrize(
    "corners,expected,angle",
    [
        (
            [[10, 20], [50, 20], [50, 30], [10, 30]],
            [[10, 20], [50, 20], [50, 30], [10, 30]],
            0.0,
        ),
        # A vertical box points straight down.
        (
            [[10, 20], [20, 20], [20, 60], [10, 60]],
            [[20, 20], [20, 60], [10, 60], [10, 20]],
            math.pi / 2,
        ),
    ],
    ids=["wide", "tall"],
)
def test_min_area_obb_of_an_upright_whole_number_rectangle_is_exact(
    corners, expected, angle: float
) -> None:
    for copies in (1, 2):
        for listed in all_listings(corners):
            rectangle = min_area_obb(np.array([listed] * copies))

            assert rectangle.tolist() == expected
            assert obb_angle(rectangle[None])[0] == angle
