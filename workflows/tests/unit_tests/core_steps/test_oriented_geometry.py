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


def test_oriented_iou_skips_pairs_whose_upright_bounds_do_not_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intersected = []
    real_intersection = shapely.intersection

    def counting_intersection(first, second, *args, **kwargs):
        intersected.append(len(first))
        return real_intersection(first, second, *args, **kwargs)

    monkeypatch.setattr(shapely, "intersection", counting_intersection)
    near = random_boxes(50, seed=83, span=200)
    far = random_boxes(40, seed=89, span=200) + 10_000.0

    assert not oriented_iou(near, far).any()
    assert intersected == []

    # One box of the far set is put on top of one box of the near set.
    far[3] = near[7] + 0.01
    matrix = oriented_iou(near, far)
    bounds_a, bounds_b = corners_to_xyxy(near), corners_to_xyxy(far[3:4])
    expected_pairs = int(
        (
            (bounds_a[:, 0] < bounds_b[:, 2])
            & (bounds_b[:, 0] < bounds_a[:, 2])
            & (bounds_a[:, 1] < bounds_b[:, 3])
            & (bounds_b[:, 1] < bounds_a[:, 3])
        ).sum()
    )

    assert sum(intersected) == expected_pairs < 50
    assert matrix[7, 3] > 0.9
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


def all_listings(corners) -> np.ndarray:
    """One box listed in all 8 ways, as 8 boxes."""
    corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    return np.array([corners[order] for order in LISTINGS])


def exact_iou(first, second) -> float:
    """Reference 3: exact rational arithmetic on the same ``float64`` inputs.

    Sutherland-Hodgman clipping with ``fractions.Fraction``: every ``float64``
    is an exact fraction, so no step rounds. Valid for convex boxes only.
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
    union = area(subject) + area(clip) - shared
    return float(shared / union) if union > 0 else 0.0


def test_exact_iou_reference_on_hand_computed_cases() -> None:
    upright = box(25, 25, 50, 50, 0)
    shifted = (np.array(upright) + [25.0, 0.0]).tolist()

    assert exact_iou(upright, upright) == 1.0
    assert exact_iou(upright, upright[::-1]) == 1.0
    assert exact_iou(upright, shifted) == 1 / 3
    assert exact_iou(upright, (np.array(upright) + [50.0, 0.0]).tolist()) == 0.0
    assert exact_iou(TRAPEZOID, box(5, 2, 6, 6, 0)) == 24 / 44


def thin_limit_thickness(length: float, cx: float, cy: float, degrees: float) -> float:
    """The thickness at which a box of this length reaches the thin-box limit.

    The limit is on the area: ``5e8 * eps * m * e``, with ``m`` the largest
    absolute coordinate and ``e`` the longest edge. For a thin box ``e`` is its
    length, so the limit on the thickness is ``5e8 * eps * m``.
    """
    thickness = 1e-6 * length
    for _ in range(4):
        largest = np.abs(np.array(box(cx, cy, length, thickness, degrees))).max()
        thickness = 5e8 * FLOAT64_EPSILON * largest
    return thickness


def test_the_thin_box_limit_is_the_documented_one() -> None:
    assert oriented_geometry._THIN_BOX_EPSILONS == 5e8
    assert oriented_geometry._OVERLAP_GRID_BITS == 46
    # A long box that reaches 4,000 px: thinner than 4.4e-4 px has no footprint.
    limit = 5e8 * FLOAT64_EPSILON * 4000.0
    assert limit == pytest.approx(4.44e-4, rel=1e-3)
    for factor, expected in ((0.99, 0.0), (1.01, 1.0)):
        thickness = factor * limit
        thin = np.array([[[0, 0], [4000, 0], [4000, thickness], [0, thickness]]])
        assert oriented_iou(thin, thin.copy())[0, 0] == expected
        assert oriented_iou(thin, thin)[0, 0] == expected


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
    assert 4e-4 < thickness < 5e-4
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
            box(2100.0, 1900.0 + 1e-4, 4000.0, 6e-4, 33.0 + 1e-9),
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


def test_oriented_iou_just_above_the_thin_limit_stays_within_1e_6_of_exact() -> None:
    """The documented bound, where the error is largest.

    Largest error measured on 51,200 such pairs (40 seeds): 4.5e-7.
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

    assert max(errors) <= 1e-6
    # The pairs are near-duplicates, and they are not all the same case.
    assert min(scores) > 0.1 and (np.array(scores) > 0.99).sum() > 90
    assert len(set(scores)) > 300


# Ordinary boxes that scored 0.0 against a copy of themselves moved by one
# float64 step per coordinate, before pairs were intersected on a grid.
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
def test_oriented_iou_of_a_box_and_its_copy_one_float_step_away(first, second) -> None:
    first, second = np.array([first]), np.array([second])
    assert 0 < np.abs(first[0] - second[0][:, None]).min(axis=0).max() < 1e-12
    exact = exact_iou(first[0], second[0])
    assert exact > 1 - 1e-9

    assert oriented_iou(first, second)[0, 0] == pytest.approx(exact, abs=1e-9)
    assert oriented_iou(second, first)[0, 0] == pytest.approx(exact, abs=1e-9)
    forward = oriented_iou(all_listings(first), all_listings(second))
    assert np.unique(forward).tolist() == [oriented_iou(first, second)[0, 0]]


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


def test_oriented_iou_of_one_step_copies_never_collapses() -> None:
    """Without a precision grid 20 of these 30,000 pairs score 0.0."""
    first, second = one_step_copies(30_000, seed=107)

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    # A copy one float64 step away shares all but a 1e-9 part of the box.
    assert forward.min() > 1 - 1e-6
    assert np.array_equal(forward, backward)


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
