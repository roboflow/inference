"""Geometry helpers for oriented boxes, inside their supported input domain.

The domain: finite coordinates with an absolute value up to 1e5 px, and box
sides that are exactly 0 or at least 1e-3 px long. Outside it the helpers only
promise the documented results for zero-area and non-finite boxes.
"""

import math
import warnings
from typing import Any, Union

import cv2
import numpy as np
import pytest
import shapely
import supervision as sv
import torch
from roboflow_workflows.core_steps.common.oriented import CORNERS, _corners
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
# What a rectangle can become after a warp, and an outline that crosses itself.
TRAPEZOID = [[0.0, 0.0], [10.0, 0.0], [8.0, 4.0], [2.0, 4.0]]
BOW_TIE = [[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]]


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


# ------------------------------------------------------------ measurements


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


def test_quad_area_ignores_winding_order_and_position() -> None:
    far_away = TILTED + [90_000.0, -90_000.0]

    assert quad_area(TILTED[:, ::-1]) == pytest.approx([4800.0])
    assert quad_area(far_away) == pytest.approx([4800.0], rel=1e-9)


@pytest.mark.parametrize("degrees", [0, 90, 180, -90, -150])
def test_obb_angle_follows_the_front_edge(degrees: float) -> None:
    angle = obb_angle(np.array([box(50, 50, 30, 10, degrees)]))[0]

    assert -math.pi < angle <= math.pi
    assert math.cos(angle) == pytest.approx(math.cos(math.radians(degrees)), abs=1e-9)
    assert math.sin(angle) == pytest.approx(math.sin(math.radians(degrees)), abs=1e-9)


def test_obb_angle_of_an_edge_pointing_left_is_pi() -> None:
    # The y difference of the first box is a negative zero.
    leftward = [[1.0, 0.0], [0.0, -0.0], [0.0, 1.0], [1.0, 1.0]]
    # Native boxes at -pi: the y difference can be -1e-14 next to a negative x,
    # and arctan2 rounds that to exactly -pi.
    rng = np.random.default_rng(0)
    native = np.array(
        [
            _corners([*rng.uniform(0, 4000, 2), *rng.uniform(1, 500, 2), -math.pi])
            for _ in range(200)
        ]
    )
    front = native[:, 1] - native[:, 0]

    assert obb_angle(np.array([leftward])).tolist() == [math.pi]
    assert (np.arctan2(front[:, 1], front[:, 0]) == -math.pi).any()
    assert -math.pi not in obb_angle(native).tolist()
    assert np.abs(obb_angle(native)) == pytest.approx(math.pi)


def test_inputs_may_be_lists_or_tensors_and_are_not_modified() -> None:
    original = TILTED.copy()
    as_tensor = torch.tensor(TILTED, dtype=torch.float32, requires_grad=True)

    from_list = corners_to_xyxy(TILTED.tolist())
    from_tensor = corners_to_xyxy(as_tensor)
    grow_obb(TILTED, 10, 10)
    translate_obb(TILTED, 5, 5)
    oriented_iou(TILTED, TILTED)
    min_area_obb(TILTED)
    corners_to_masks(TILTED, (300, 400))

    assert isinstance(from_tensor, np.ndarray) and from_tensor.dtype == np.float64
    assert np.array_equal(from_list, corners_to_xyxy(TILTED))
    assert from_tensor == pytest.approx(corners_to_xyxy(TILTED), abs=1e-4)
    assert np.array_equal(TILTED, original)


@pytest.mark.parametrize("shape", [(4, 2), (1, 3, 2), (2, 4, 3), (8,)])
def test_wrong_shapes_are_rejected(shape: tuple) -> None:
    for function in (corners_to_xyxy, obb_side_lengths, obb_angle, quad_area):
        with pytest.raises(ValueError, match=r"\(N, 4, 2\)"):
            function(np.zeros(shape))
    with pytest.raises(ValueError, match=r"\(N, 4, 2\)"):
        oriented_iou(TILTED, np.zeros(shape))
    with pytest.raises(ValueError, match=r"\(N, 4, 2\)"):
        grow_obb(np.zeros(shape), 1, 1)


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
    with pytest.raises(ValueError, match="at least one point"):
        min_area_obb(EMPTY)


def test_zero_area_boxes() -> None:
    slanted_line = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    degenerate = np.array([POINT, LINE, slanted_line])

    assert corners_to_xyxy(degenerate).tolist() == [
        [3, 3, 3, 3],
        [0, 0, 10, 0],
        [0, 0, 3, 3],
    ]
    assert obb_side_lengths(degenerate)[:2].tolist() == [[0.0, 0.0], [10.0, 0.0]]
    assert obb_angle(degenerate)[:2].tolist() == [0.0, 0.0]
    # Only `quad_area` shows that the slanted line has no footprint.
    assert quad_area(degenerate).tolist() == [0.0, 0.0, 0.0]
    assert obb_anchor_points(degenerate, "TOP_LEFT")[:2].tolist() == [[3, 3], [0, 0]]
    assert oriented_iou(degenerate, degenerate).tolist() == [[0.0] * 3] * 3
    assert oriented_iou(degenerate, TILTED).tolist() == [[0.0]] * 3
    assert np.array_equal(grow_obb(degenerate, 5, 5), degenerate)
    assert translate_obb(degenerate, 1, 2)[0].tolist() == [[4.0, 5.0]] * 4
    assert len(corners_to_masks(degenerate, (20, 20))) == 3


def test_non_finite_boxes_give_the_documented_results_without_a_warning() -> None:
    broken = np.array([WITH_NAN, WITH_INF])
    good = np.array([box(0.5, 0.5, 1, 1, 0)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        areas = quad_area(broken)
        overlaps = oriented_iou(broken, np.concatenate((good, broken)))
        grown = grow_obb(broken, 5, 5)
        masks = corners_to_masks(broken, (10, 10))

    assert np.isnan(corners_to_xyxy(broken)[0]).any()
    assert not np.isfinite(areas).any()
    assert overlaps.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert np.array_equal(grown, broken, equal_nan=True)
    assert masks.area.tolist() == [0, 0]
    with pytest.raises(ValueError, match="finite"):
        min_area_obb(broken)


# ---------------------------------------------------------------- anchors


@pytest.mark.parametrize("position", BOX_POSITIONS)
def test_anchor_points_equal_supervision(position: sv.Position) -> None:
    rng = np.random.default_rng(5)
    special = [box(50, 50, 20, 20, degrees) for degrees in (0, 45, 90, 135, -45)]
    special += [box(50, 50, 30, 10, degrees) for degrees in (0, 90, 180, -90)]
    special += [TRAPEZOID, POINT, LINE]
    quadrilaterals = random_boxes(200, seed=3) + rng.uniform(-8, 8, (200, 4, 2))
    corners = np.concatenate(
        (random_boxes(2_000, seed=11), np.array(special), quadrilaterals)
    )
    detections = sv.Detections(xyxy=corners_to_xyxy(corners), data={CORNERS: corners})

    expected = detections.get_anchors_coordinates(position)

    assert np.array_equal(obb_anchor_points(corners, position), expected)
    assert np.array_equal(obb_anchor_points(corners, position.value), expected)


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
    """The reference: one pair at a time through the object API of ``shapely``.

    The union comes from its own ``shapely`` operation, not from the sum of the
    two areas that ``oriented_iou`` uses.
    """
    polygon_a, polygon_b = Polygon(first), Polygon(second)
    union = polygon_a.union(polygon_b).area
    return polygon_a.intersection(polygon_b).area / union if union > 0 else 0.0


def reference_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.array([shapely_iou(a, b) for a, b in zip(first, second)])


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


def float32_rounding(corners: list) -> list:
    return np.array(corners, dtype=np.float32).astype(np.float64).tolist()


def near_duplicate_pairs() -> tuple:
    """Boxes against an almost equal box: the pairs fusion blocks must match.

    30 box sizes, 36 angles and 4 ways of making the second box. These are the
    pairs ``sv.oriented_box_iou_batch`` of supervision 0.30.9 scores too low.
    """
    first, second = [], []
    for width in (20, 60, 120, 200, 300):
        for height in (1, 4, 10, 20, 40, 120):
            for degrees in range(0, 180, 5):
                corners = box(200, 150, width, height, degrees)
                first += [corners] * 4
                second += [
                    box(200, 150, width, height, degrees + math.degrees(1e-6)),
                    box(200, 150, width, height, degrees + math.degrees(1e-4)),
                    box(200 + 1e-6, 150 + 1e-6, width, height, degrees),
                    float32_rounding(corners),
                ]
    return np.array(first), np.array(second)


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
        """The formula of ``sv.box_iou_batch``, in float64."""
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

    assert result.shape == (60, 80) and result.dtype == np.float64
    assert (result > 0).sum() > 1_000, "the boxes must overlap"
    assert np.abs(result - upright_iou(first, second)).max() <= 1e-9
    # `sv.box_iou_batch` returns float32 values, so it cannot agree to 1e-9:
    # the nearest float32 value is up to 6e-8 away from a float64 value in
    # [0, 1].
    assert from_supervision.dtype == np.float32
    assert np.abs(result - from_supervision).max() <= 6e-8
    assert np.array_equal(result == 0.0, from_supervision == 0.0)


def test_oriented_iou_stays_within_1e_6_of_shapely_on_random_pairs() -> None:
    first, second = overlapping_random_pairs(6_000, seeds=(17, 23, 29))

    result = pairwise_iou(first, second)
    reference = reference_iou(first, second)

    assert (reference > 0.05).sum() > 1_800, "the pairs must overlap"
    assert np.abs(result - reference).max() <= 1e-6
    assert result.dtype == np.float64
    assert ((0.0 <= result) & (result <= 1.0)).all()


def test_oriented_iou_stays_within_1e_6_of_shapely_on_thin_long_pairs() -> None:
    first, second = thin_long_pairs(2_000, seed=43)

    result = pairwise_iou(first, second)
    reference = reference_iou(first, second)

    assert (reference > 0.05).sum() > 1_600, "the pairs must overlap"
    assert np.abs(result - reference).max() <= 1e-6
    assert (pairwise_iou(first, first.copy()) == 1.0).all()


def test_oriented_iou_stays_within_1e_6_of_shapely_on_near_duplicates() -> None:
    first, second = near_duplicate_pairs()
    assert len(first) == 4_320
    assert np.abs(first - second).max() < 0.05

    forward, backward = pairwise_iou(first, second), pairwise_iou(second, first)

    assert np.abs(forward - reference_iou(first, second)).max() <= 1e-6
    # The lowest score: a 300 x 1 px box turned by 1e-4 rad (0.985).
    assert forward.min() > 0.98
    assert np.array_equal(forward, backward)


def test_oriented_iou_agrees_with_supervision_on_random_pairs() -> None:
    """No block code calls ``sv.oriented_box_iou_batch``. It is reliable for
    random pairs only, not for boxes that are nearly the same box."""
    count = 2_000
    first, second = overlapping_random_pairs(count, seeds=(53, 59, 61))

    result = pairwise_iou(first, second)
    reference = np.array(
        [
            sv.oriented_box_iou_batch(first[i : i + 1], second[i : i + 1])[0, 0]
            for i in range(count)
        ]
    )

    assert (result > 0.05).sum() > 600, "the pairs must overlap"
    assert np.abs(result - reference).max() <= 1e-4


NEARLY_COLLINEAR_CASES = {
    "identical": (box(200, 150, 120, 40, 30), box(200, 150, 120, 40, 30)),
    "angle differs by 1e-6 radians": (
        box(200, 150, 120, 40, 30),
        box(200, 150, 120, 40, 30 + math.degrees(1e-6)),
    ),
    "angle differs by 1e-4 radians": (
        box(200, 150, 120, 40, 30),
        box(200, 150, 120, 40, 30 + math.degrees(1e-4)),
    ),
    "shifted by 0.01 px": (box(200, 150, 120, 40, 30), box(200.01, 150, 120, 40, 30)),
    "touching edges": (box(100, 100, 50, 50, 0), box(150, 100, 50, 50, 0)),
    "touching corners": (box(100, 100, 50, 50, 0), box(150, 150, 50, 50, 0)),
    "containment": (box(200, 150, 120, 40, 30), box(200, 150, 60, 20, 30)),
    "far apart": (box(0, 0, 10, 10, 10), box(500, 500, 10, 10, 50)),
    # `sv.oriented_box_iou_batch` of supervision 0.30.9 scores the next three
    # pairs 0.70, 0.47 and 0.0. Correct: 0.99998 to 1.0.
    "120x4 px at 113 degrees, turned by 1e-6 radians": (
        box(200, 150, 120, 4, 113),
        box(200, 150, 120, 4, 113 + math.degrees(1e-6)),
    ),
    "300x40 px at 1 degree, against its float32 rounding": (
        box(150, 300, 300, 40, 1),
        float32_rounding(box(150, 300, 300, 40, 1)),
    ),
    "20x20 px at 36 degrees, moved by 1e-6 px": (
        box(200, 150, 20, 20, 36),
        box(200 + 1e-6, 150 + 1e-6, 20, 20, 36),
    ),
}


@pytest.mark.parametrize("name", list(NEARLY_COLLINEAR_CASES))
def test_oriented_iou_on_nearly_collinear_cases(name: str) -> None:
    first, second = (np.array([corners]) for corners in NEARLY_COLLINEAR_CASES[name])

    result = oriented_iou(first, second)[0, 0]

    assert result == pytest.approx(shapely_iou(first[0], second[0]), abs=1e-6), name
    assert 0.0 <= result <= 1.0
    assert result == oriented_iou(second, first)[0, 0]


def test_oriented_iou_known_values() -> None:
    half = np.array([box(200, 150, 60, 20, 30)])
    crossing = np.array([box(200, 150, 120, 40, -30)])
    upright = np.array([box(100, 100, 50, 50, 0)])

    assert oriented_iou(TILTED, TILTED.copy())[0, 0] == 1.0
    # 1e-9: the intersection is computed on a grid of 1e-9 px.
    assert oriented_iou(TILTED, half)[0, 0] == pytest.approx(0.25, abs=1e-9)
    # Two 40 px wide strips crossing at 60 degrees share a 40/sin(60) rhombus.
    shared = 40 * 40 / math.sin(math.radians(60))
    assert oriented_iou(TILTED, crossing)[0, 0] == pytest.approx(
        shared / (9600 - shared), abs=1e-9
    )
    # Shifted by half of its width: 1250 shared of 3750 covered.
    assert oriented_iou(upright, upright + [25.0, 0.0])[0, 0] == pytest.approx(
        1 / 3, abs=1e-9
    )
    # Touching along an edge or at a corner is no overlap.
    assert oriented_iou(upright, upright + [50.0, 0.0])[0, 0] == 0.0
    assert oriented_iou(upright, upright + [50.0, 50.0])[0, 0] == 0.0
    # A trapezoid inside its own bounds: 32 of 40 square pixels.
    bounds = np.array([[[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]]])
    assert oriented_iou(np.array([TRAPEZOID]), bounds)[0, 0] == pytest.approx(0.8)


def test_oriented_iou_of_boxes_that_abut_exactly_is_zero() -> None:
    """Without the grid GEOS 3.11.4 scores this pair 1.0, and 0.0 after a roll."""
    angle = 2.1348
    first = _corners([100, 200, 120, 40, angle])[None]
    # Moved by exactly its own height along its side axis: one shared edge.
    second = translate_obb(first, -40 * math.sin(angle), 40 * math.cos(angle))

    for winding in (second, second[:, ::-1]):
        for shift in range(4):
            rolled = np.roll(winding, shift, axis=1)
            assert oriented_iou(first, rolled)[0, 0] < 1e-9, (shift, rolled)
            assert oriented_iou(rolled, first)[0, 0] < 1e-9, (shift, rolled)


def test_oriented_iou_of_random_boxes_that_abut_exactly_is_zero() -> None:
    boxes = random_boxes(2_000, seed=83)
    widths_heights = obb_side_lengths(boxes)
    angles = obb_angle(boxes)
    neighbours = translate_obb(
        boxes,
        -widths_heights[:, 1] * np.sin(angles),
        widths_heights[:, 1] * np.cos(angles),
    )

    assert pairwise_iou(boxes, neighbours).max() < 1e-9


@pytest.mark.parametrize("shift", [1e-14, 1e-13, 1e-12])
def test_oriented_iou_of_a_copy_moved_by_less_than_rounding_is_one(
    shift: float,
) -> None:
    """Without the grid GEOS 3.11.4 scores some of these pairs 0.0."""
    boxes = np.concatenate((TILTED, random_boxes(2_000, seed=89)))

    scores = pairwise_iou(boxes, boxes + shift)

    assert scores.min() > 0.999
    assert np.array_equal(scores, pairwise_iou(boxes + shift, boxes))


def test_oriented_iou_at_both_ends_of_the_supported_domain() -> None:
    # 1e-3 px sides next to coordinates of 1e5 px, and a box 1e5 px long.
    tiny = np.array([box(99_000.0, -99_000.0, 2e-3, 1e-3, 30)])
    tiny_shifted = tiny + [1e-3 * math.cos(math.radians(30)), 5e-4]
    huge = np.array([box(0.0, 0.0, 1e5, 1e-3, 30)])
    huge_turned = np.array([box(0.0, 0.0, 1e5, 1e-3, 30 + 1e-7)])

    for first, second in ((tiny, tiny_shifted), (huge, huge_turned), (huge, tiny)):
        result = oriented_iou(first, second)[0, 0]
        # The 1e-9 px grid moves the score of a 1e-3 px thin box by about 2e-6.
        assert result == pytest.approx(shapely_iou(first[0], second[0]), abs=1e-5)
    assert 0.1 < oriented_iou(tiny, tiny_shifted)[0, 0] < 0.9
    assert oriented_iou(huge, huge_turned)[0, 0] > 0.9


def boxes_of_every_kind() -> np.ndarray:
    """Random boxes, nearly identical boxes, equal boxes and broken boxes."""
    first, second = near_duplicate_pairs()
    return np.concatenate(
        (
            random_boxes(60, seed=71, span=200),
            first[::97],
            second[::97],
            first[::97],
            np.array([TRAPEZOID, POINT, LINE, WITH_NAN, WITH_INF, BOW_TIE]),
        )
    )


def test_oriented_iou_is_symmetric() -> None:
    first, second = boxes_of_every_kind(), boxes_of_every_kind()[::-2].copy()

    forward, backward = oriented_iou(first, second), oriented_iou(second, first)

    assert forward.shape == (len(first), len(second))
    assert (forward > 0.99).sum() > 100, "nearly identical boxes must be compared"
    assert np.array_equal(forward, backward.T)


def test_oriented_iou_does_not_depend_on_row_order_or_object_identity() -> None:
    first, second = boxes_of_every_kind(), boxes_of_every_kind()[::-2].copy()
    rng = np.random.default_rng(73)
    order_a, order_b = rng.permutation(len(first)), rng.permutation(len(second))

    matrix = oriented_iou(first, second)
    reordered = oriented_iou(first[order_a], second[order_b])

    assert np.array_equal(reordered, matrix[np.ix_(order_a, order_b)])
    # The other rows do not matter either: a pair alone gives the same value.
    for row, column in ((0, 0), (65, 3), (len(first) - 7, len(second) - 1)):
        alone = oriented_iou(first[row : row + 1], second[column : column + 1])
        assert alone[0, 0] == matrix[row, column]
    # The same object on both sides, a copy of it, and a footprint against itself.
    against_itself = oriented_iou(first, first)
    assert np.array_equal(against_itself, oriented_iou(first, first.copy()))
    assert np.array_equal(against_itself, against_itself.T)
    footprint = quad_area(first[:-6]) > 0
    assert (np.diag(against_itself)[:-6][footprint] == 1.0).all()
    assert (np.diag(against_itself)[-5:] == 0.0).all()


def test_oriented_iou_never_intersects_pairs_with_separate_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    intersection = shapely.intersection

    def recording(first: Any, second: Any, **kwargs: Any) -> Any:
        calls.append(len(first))
        return intersection(first, second, **kwargs)

    monkeypatch.setattr(shapely, "intersection", recording)
    spread = np.array([box(100 * column, 0, 20, 10, 15) for column in range(50)])

    apart = oriented_iou(spread, spread + [0.0, 500.0])
    diagonal = oriented_iou(spread, spread + [1.0, 1.0])

    assert not apart.any()
    assert calls == [50], "only the 50 overlapping pairs of the second call"
    assert (np.diag(diagonal) > 0.5).all() and np.count_nonzero(diagonal) == 50


# ------------------------------------------------------------------ masks


def full_frame_mask(corners: np.ndarray, image_hw: tuple) -> np.ndarray:
    return sv.polygon_to_mask(
        np.asarray(corners).astype(np.int32), (image_hw[1], image_hw[0])
    ).astype(bool)


def test_masks_equal_full_frame_polygon_to_mask() -> None:
    corners = random_boxes(120, seed=7, span=400)
    image_hw = (300, 400)

    masks = corners_to_masks(corners, image_hw)

    assert isinstance(masks, sv.CompactMask) and masks.shape == (120, 300, 400)
    for index, polygon in enumerate(corners):
        assert np.array_equal(masks[index], full_frame_mask(polygon, image_hw))


def test_mask_of_a_hand_computed_box() -> None:
    # An upright 4 x 2 box: the outline pixels are part of the mask.
    upright = np.array([[[2.0, 1.0], [6.0, 1.0], [6.0, 3.0], [2.0, 3.0]]])

    masks = corners_to_masks(upright, (6, 10))

    expected = np.zeros((6, 10), dtype=bool)
    expected[1:4, 2:7] = True
    assert np.array_equal(masks[0], expected)
    assert masks.area.tolist() == [15]


def test_mask_of_a_box_partly_or_fully_outside_the_image() -> None:
    partly = np.array([box(0, 0, 40, 20, 30)])
    outside = np.array([box(-500, -500, 40, 20, 30), box(900, 100, 40, 20, 30)])

    masks = corners_to_masks(np.concatenate((partly, outside)), (100, 120))

    assert np.array_equal(masks[0], full_frame_mask(partly[0], (100, 120)))
    assert 0 < masks.area[0] < 40 * 20
    assert masks.area[1:].tolist() == [0, 0]


def test_masks_store_only_the_box_region() -> None:
    # 200 small boxes in an 8K frame: dense masks would take 6.6 GB.
    corners = random_boxes(200, seed=9, span=4000)[:, :, :] * [1.0, 0.5]

    masks = corners_to_masks(corners, (4320, 7680))

    assert masks.shape == (200, 4320, 7680)
    for index in (0, 57, 199):
        crop = masks.crop(index)
        bounds = corners_to_xyxy(corners[index : index + 1])[0]
        assert crop.shape[0] <= bounds[3] - bounds[1] + 2
        assert crop.shape[1] <= bounds[2] - bounds[0] + 2


def test_masks_work_as_detections_mask_for_the_repo_annotators() -> None:
    corners = np.array([box(200, 150, 120, 40, 30), box(90, 60, 60, 30, -20)])
    masks = corners_to_masks(corners, (300, 400))
    inside = masks[0] | masks[1]
    detections = sv.Detections(
        xyxy=corners_to_xyxy(corners), mask=masks, class_id=np.array([0, 1])
    )
    scene = np.random.default_rng(1).integers(0, 255, (300, 400, 3), dtype=np.uint8)

    blurred = MaskAwareBlurAnnotator(kernel_size=15).annotate(scene.copy(), detections)
    background = BackgroundColorAnnotator(color=sv.Color.BLACK, opacity=1.0).annotate(
        scene.copy(), detections
    )
    compared = ModelComparisonAnnotator(opacity=1.0).annotate(
        scene.copy(), detections[:1], detections[1:]
    )

    # Blur changes pixels inside the rotated boxes only.
    assert (blurred[~inside] == scene[~inside]).all()
    assert (blurred[inside] != scene[inside]).any()
    # Background colour keeps the rotated boxes and paints everything else.
    assert (background[inside] == scene[inside]).all()
    assert not background[~inside].any()
    # Model comparison paints each model's rotated box, not its bounds.
    bounds = np.zeros((300, 400), dtype=bool)
    for x1, y1, x2, y2 in corners_to_xyxy(corners).astype(int):
        bounds[y1:y2, x1:x2] = True
    corner_of_bounds = bounds & ~inside
    assert (compared[masks[0]] != scene[masks[0]]).any()
    assert len(np.unique(compared[corner_of_bounds], axis=0)) == 1


@pytest.mark.parametrize("image_hw", [(0, 10), (10, -1), (10,), (1, 2, 3)])
def test_masks_reject_an_image_size_that_is_not_two_positive_numbers(
    image_hw: tuple,
) -> None:
    with pytest.raises(ValueError):
        corners_to_masks(TILTED, image_hw)


# ------------------------------------------------------- grow and translate


def test_grow_obb_keeps_centre_angle_and_corner_order() -> None:
    grown = grow_obb(TILTED, 20, 10)

    assert grown == pytest.approx(np.array([box(200, 150, 140, 50, 30)]))
    assert obb_angle(grown) == pytest.approx(obb_angle(TILTED))


def test_grow_obb_accepts_one_value_per_box_and_negative_values() -> None:
    boxes = np.array([box(200, 150, 120, 40, 30), box(90, 60, 60, 30, -20)])

    grown = grow_obb(boxes, [10, -20], [-10, 6])

    assert obb_side_lengths(grown) == pytest.approx(np.array([[130, 30], [40, 36]]))
    assert grown.mean(axis=1) == pytest.approx(boxes.mean(axis=1))
    with pytest.raises(ValueError, match="one number per box"):
        grow_obb(boxes, [1, 2, 3], 0)


def test_grow_obb_by_zero_returns_the_input_coordinates() -> None:
    boxes = np.concatenate((random_boxes(500, seed=13), np.array([TRAPEZOID])))

    unchanged = grow_obb(boxes, 0, 0)
    only_height = grow_obb(boxes[:500], 0, 7)

    assert np.array_equal(unchanged, boxes) and unchanged is not boxes
    assert obb_side_lengths(only_height) == pytest.approx(
        obb_side_lengths(boxes[:500]) + [0.0, 7.0]
    )


def test_grow_obb_of_an_upright_whole_number_box_is_exact() -> None:
    upright = np.array([[[2.0, 1.0], [6.0, 1.0], [6.0, 3.0], [2.0, 3.0]]])

    assert grow_obb(upright, 4, 2).tolist() == [[[0, 0], [8, 0], [8, 4], [0, 4]]]
    assert grow_obb(upright[:, [1, 2, 3, 0]], 2, 4).tolist() == [
        [[8, 0], [8, 4], [0, 4], [0, 0]]
    ]


@pytest.mark.parametrize("degrees", [0, 30, 113, 200])
@pytest.mark.parametrize("axis", ["width", "height", "both"])
@pytest.mark.parametrize("beyond", [0.0, 1.0, 500.0])
def test_grow_obb_collapses_a_clamped_side_exactly(
    degrees: float, axis: str, beyond: float
) -> None:
    corners = np.array([box(2000, -1500, 120, 40, degrees)])
    dw = -(120 + beyond) if axis in ("width", "both") else 0.0
    dh = -(40 + beyond) if axis in ("height", "both") else 0.0

    collapsed = grow_obb(corners, dw, dh)

    # A side shrunk by its own length, or by more, stops at zero: the paired
    # corners are one point, bit for bit, and the box has no area at all.
    assert quad_area(collapsed).tolist() == [0.0]
    width, height = obb_side_lengths(collapsed)[0]
    assert width == (0.0 if axis in ("width", "both") else pytest.approx(120))
    assert height == (0.0 if axis in ("height", "both") else pytest.approx(40))
    assert collapsed.mean(axis=1) == pytest.approx(np.array([[2000, -1500]]))
    # A collapsed box stays as it is when it is grown again.
    assert np.array_equal(grow_obb(collapsed, 10, 10), collapsed)


def test_grow_obb_keeps_a_side_that_does_not_reach_zero() -> None:
    shrunk = grow_obb(TILTED, -119.999, -39.0)

    assert obb_side_lengths(shrunk) == pytest.approx(np.array([[1e-3, 1.0]]), rel=1e-6)
    assert quad_area(shrunk) == pytest.approx([1e-3], rel=1e-6)


def test_grow_obb_scales_a_quadrilateral_about_the_mean_of_its_corners() -> None:
    trapezoid = np.array([TRAPEZOID])

    # W = 8 (between the midpoints of the slanted sides), H = 4.
    doubled = grow_obb(trapezoid, 8, 4)
    parallelogram = np.array([[[0.0, 0.0], [10.0, 0.0], [13.0, 4.0], [3.0, 4.0]]])
    grown = grow_obb(parallelogram, 5, 0)

    # Written out by hand: every corner twice as far from (5, 2), the mean of
    # the corners and the CENTER anchor. The area centroid, (5, 11/6), moves.
    assert doubled == pytest.approx(
        np.array([[[-5.0, -2.0], [15.0, -2.0], [11.0, 6.0], [-1.0, 6.0]]])
    )
    assert obb_anchor_points(trapezoid, sv.Position.CENTER).tolist() == [[5.0, 2.0]]
    assert obb_anchor_points(doubled, sv.Position.CENTER) == pytest.approx(
        np.array([[5.0, 2.0]])
    )
    assert obb_side_lengths(grown) == pytest.approx(np.array([[15.0, 5.0]]))
    assert quad_area(grown) == pytest.approx([60.0])
    # Both sides at zero: every corner is the mean of the corners.
    assert grow_obb(trapezoid, -100, -100)[0].tolist() == [[5.0, 2.0]] * 4


def test_translate_obb() -> None:
    boxes = np.array([box(200, 150, 120, 40, 30), TRAPEZOID])

    moved = translate_obb(boxes, [10, -5], 2.5)

    assert moved == pytest.approx(boxes + [[[10, 2.5]], [[-5, 2.5]]])
    assert obb_side_lengths(moved) == pytest.approx(obb_side_lengths(boxes))
    assert translate_obb(boxes, 0, 0).tolist() == boxes.tolist()
    with pytest.raises(ValueError, match="one number per box"):
        translate_obb(boxes, [1, 2, 3], 0)


# ------------------------------------------------------------ min_area_obb


def assert_corner_order(rectangle: np.ndarray) -> None:
    """The documented order: width first, pointing right or down, clockwise."""
    width, height = obb_side_lengths(rectangle[None])[0]
    front = rectangle[1] - rectangle[0]
    side = rectangle[2] - rectangle[1]
    assert width >= height * (1 - 1e-9)
    assert front[0] > 0 or (front[0] == 0 and front[1] > 0)
    assert front[0] * side[1] - front[1] * side[0] >= 0, "clockwise on screen"


def test_min_area_obb_of_one_box_is_that_box() -> None:
    for degrees in (0, 30, 45, 90, 113, 169, -60):
        member = np.array([box(200, 150, 120, 40, degrees)])

        fitted = min_area_obb(member)

        assert fitted.shape == (4, 2) and fitted.dtype == np.float64
        assert_corner_order(fitted)
        assert quad_area(fitted[None]) == pytest.approx([4800.0], rel=1e-9)
        assert oriented_iou(fitted[None], member)[0, 0] == pytest.approx(1.0, abs=1e-9)


def test_min_area_obb_around_two_boxes_in_a_row() -> None:
    # Two 40 x 20 boxes side by side along a 30 degree axis: one 80 x 20 box.
    step = 40 * np.array([math.cos(math.radians(30)), math.sin(math.radians(30))])
    members = np.array(
        [box(100, 100, 40, 20, 30), box(100 + step[0], 100 + step[1], 40, 20, 30)]
    )

    fitted = min_area_obb(members)

    expected = np.array(box(100 + step[0] / 2, 100 + step[1] / 2, 80, 20, 30))
    assert fitted == pytest.approx(expected, abs=1e-9)
    assert obb_angle(fitted[None]) == pytest.approx([math.radians(30)])


@pytest.mark.parametrize(
    "members, expected",
    [
        # Upright and wide: starts top left, runs right.
        ([box(50, 50, 30, 10, 0)], [[35, 45], [65, 45], [65, 55], [35, 55]]),
        # The same footprint listed from another corner gives the same result.
        ([box(50, 50, 30, 10, 180)], [[35, 45], [65, 45], [65, 55], [35, 55]]),
        # Upright and tall: the long side runs straight down.
        ([box(50, 50, 10, 30, 0)], [[55, 35], [55, 65], [45, 65], [45, 35]]),
        # A square: the direction closer to the x axis is the width.
        ([box(50, 50, 20, 20, 90)], [[40, 40], [60, 40], [60, 60], [40, 60]]),
        # Two upright boxes with whole-number corners: exact corners.
        (
            [[[0, 0], [4, 0], [4, 2], [0, 2]], [[0, 2], [4, 2], [4, 6], [0, 6]]],
            [[4, 0], [4, 6], [0, 6], [0, 0]],
        ),
    ],
)
def test_min_area_obb_corner_order_is_fixed(members: list, expected: list) -> None:
    fitted = min_area_obb(np.array(members, dtype=np.float64))

    assert fitted.tolist() == expected
    assert_corner_order(fitted)


def test_min_area_obb_of_a_square_at_45_degrees_points_down_and_right() -> None:
    fitted = min_area_obb(np.array([box(50, 50, 20, 20, 45)]))

    front = fitted[1] - fitted[0]
    assert front == pytest.approx(20 * np.array([math.sqrt(0.5), math.sqrt(0.5)]))
    assert_corner_order(fitted)


def test_min_area_obb_contains_every_member_and_matches_opencv() -> None:
    rng = np.random.default_rng(19)
    for _ in range(200):
        members = random_boxes(int(rng.integers(2, 6)), seed=int(rng.integers(1e9)))

        fitted = min_area_obb(members)

        points = members.reshape(-1, 2)
        front = (fitted[1] - fitted[0]) / np.linalg.norm(fitted[1] - fitted[0])
        side = (fitted[3] - fitted[0]) / np.linalg.norm(fitted[3] - fitted[0])
        along_front, along_side = (points - fitted[0]) @ front, (
            points - fitted[0]
        ) @ side
        width, height = obb_side_lengths(fitted[None])[0]
        assert along_front.min() >= -1e-9 and along_front.max() <= width + 1e-9
        assert along_side.min() >= -1e-9 and along_side.max() <= height + 1e-9
        assert_corner_order(fitted)
        # The same rectangle as `cv2.minAreaRect`, which works in float32.
        (_, _), (cv_width, cv_height), _ = cv2.minAreaRect(points.astype(np.float32))
        assert width * height == pytest.approx(cv_width * cv_height, rel=1e-4)


@pytest.mark.parametrize(
    "width, height", [(4000.0, 1.0), (500.0, 0.05), (20_000.0, 1e-3)]
)
@pytest.mark.parametrize("degrees", [0.0, 30.0, 45.0, 113.0, 169.0])
@pytest.mark.parametrize("copies", [1, 2])
def test_min_area_obb_keeps_the_area_of_a_thin_long_box(
    width: float, height: float, degrees: float, copies: int
) -> None:
    member = np.array([box(3000, -2000, width, height, degrees)] * copies)

    fitted = min_area_obb(member)

    assert obb_side_lengths(fitted[None]) == pytest.approx(
        np.array([[width, height]]), rel=1e-6
    )
    assert quad_area(fitted[None]) == pytest.approx([width * height], rel=1e-6)


def test_min_area_obb_accepts_points_and_tensors() -> None:
    points = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0], [2.0, 1.0]])

    assert min_area_obb(points).tolist() == [[0, 0], [4, 0], [4, 2], [0, 2]]
    assert min_area_obb(torch.tensor(points)).tolist() == min_area_obb(points).tolist()
    assert min_area_obb(TILTED.tolist()) == pytest.approx(min_area_obb(TILTED))


@pytest.mark.parametrize(
    "points, expected",
    [
        ([POINT], [[3, 3]] * 4),
        ([LINE], [[0, 0], [10, 0], [10, 0], [0, 0]]),
        # Collinear and slanted, listed right to left: a -> b points right.
        ([[6.0, 6.0], [3.0, 3.0], [0.0, 0.0]], [[0, 0], [6, 6], [6, 6], [0, 0]]),
        # Vertical: a -> b points straight down.
        ([[5.0, 9.0], [5.0, 1.0]], [[5, 1], [5, 9], [5, 9], [5, 1]]),
    ],
)
def test_min_area_obb_of_a_point_and_of_collinear_points(
    points: list, expected: list
) -> None:
    fitted = min_area_obb(np.array(points, dtype=np.float64))

    assert fitted.tolist() == expected
    assert quad_area(fitted[None]).tolist() == [0.0]


@pytest.mark.parametrize(
    "broken", [np.zeros((3,)), np.zeros((2, 3)), np.zeros((2, 3, 2)), np.float64(1.0)]
)
def test_min_area_obb_rejects_wrong_shapes(
    broken: Union[np.ndarray, np.float64],
) -> None:
    with pytest.raises(ValueError, match=r"\(M, 4, 2\) or \(K, 2\)"):
        min_area_obb(broken)
