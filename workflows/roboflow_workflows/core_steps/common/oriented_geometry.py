"""Pure geometry on oriented-box corners, shared by OBB-aware blocks.

Conventions
-----------
* ``corners`` has shape ``(N, 4, 2)``: N boxes, four consecutive ``[x, y]``
  points each, in image pixels (x to the right, y down). The edge
  ``corner0 -> corner1`` runs along the box's front axis. A box is normally a
  rectangle; after a perspective warp it can be any convex quadrilateral, so
  every function says what it does for one.
* Inputs may be NumPy arrays, nested sequences or ``torch.Tensor`` objects of any
  device and real dtype; tensors are moved to host ``float64`` first (in tensor
  mode the corners already live host-side, inside ``bboxes_metadata``). Results
  are NumPy ``float64`` arrays or masks. Inputs are never modified.
* ``N == 0`` (any array with zero elements) is accepted everywhere and gives an
  empty result of the documented shape. Any other shape raises ``ValueError``.
* Only public ``supervision`` names are used. ``shapely`` (a declared
  dependency) is imported by the two functions that need it.

Supported input domain
----------------------
Results are correct and deterministic for finite coordinates with an absolute
value up to 1e5 px and for box sides that are exactly 0 or at least 1e-3 px
long. For a quadrilateral that is not a rectangle, the side limit applies to
its thickness: the smallest distance between two opposite edges. Outside this
domain the functions promise only what is listed here for zero-area boxes and
non-finite values; nothing handles precision beyond it.

* ``corners_to_xyxy``, ``obb_side_lengths``, ``obb_anchor_points``,
  ``translate_obb``: NaN or inf propagate. A slanted line has a bound of
  positive width and height: test for an empty footprint with ``quad_area``.
* ``obb_angle``: 0.0 when the front edge has zero length; NaN propagates.
* ``quad_area``: 0.0 for a point or a line; NaN or inf for a non-finite box.
* ``oriented_iou``: 0.0 for a zero-area, non-finite or self-crossing box, also
  against itself.
* ``corners_to_masks``: a line or a point gives the pixels its outline touches;
  a non-finite box gives an all-False mask.
* ``grow_obb``: a box with a zero side, parallel axes or non-finite corners is
  returned unchanged.
* ``min_area_obb``: a point or collinear points give a rectangle whose
  ``quad_area`` is exactly 0.0; no points or a non-finite point raise an error.
"""

from typing import Any, Optional, Tuple, Union

import cv2
import numpy as np
import supervision as sv

_ANCHOR_SIGNS = {
    sv.Position.CENTER: (0.0, 0.0),
    sv.Position.CENTER_LEFT: (-1.0, 0.0),
    sv.Position.CENTER_RIGHT: (1.0, 0.0),
    sv.Position.TOP_CENTER: (0.0, -1.0),
    sv.Position.TOP_LEFT: (-1.0, -1.0),
    sv.Position.TOP_RIGHT: (1.0, -1.0),
    sv.Position.BOTTOM_LEFT: (-1.0, 1.0),
    sv.Position.BOTTOM_CENTER: (0.0, 1.0),
    sv.Position.BOTTOM_RIGHT: (1.0, 1.0),
}
# `oriented_iou`: `shapely.intersection` snaps its result to a grid of this many
# pixels, so edges that coincide to within rounding give the right shared area.
_INTERSECTION_GRID = 1e-9
# `grow_obb`: a side left shorter than this many pixels is at zero. A side
# measured from corners inside the supported domain is off by less than 2e-10.
_COLLAPSED_SIDE = 1e-9
# `min_area_obb`: points are collinear when none lies farther from the line
# through the two extreme points than this fraction of their distance.
_COLLINEAR_RELATIVE_TOLERANCE = 1e-9
# `min_area_obb`: a direction with a component below this is the exact axis (the
# cosine of the 90 degrees that `cv2.minAreaRect` reports is 6.1e-17, not 0).
_AXIS_SNAP_TOLERANCE = 1e-15


def _host_float64(value: Any) -> np.ndarray:
    """Convert an array, a nested sequence or a tensor to a host ``float64`` array."""
    if hasattr(value, "detach"):
        # Through float64 before `.numpy()`: NumPy has no bfloat16.
        value = value.detach().cpu().double().numpy()
    return np.asarray(value, dtype=np.float64)


def _as_corners(corners: Any, *, name: str = "corners") -> np.ndarray:
    result = _host_float64(corners)
    if result.size == 0:
        return np.empty((0, 4, 2), dtype=np.float64)
    if result.ndim != 3 or result.shape[1:] != (4, 2):
        raise ValueError(f"`{name}` must have shape (N, 4, 2); got {result.shape}.")
    return result


def _per_box(value: Any, count: int, *, name: str) -> np.ndarray:
    result = _host_float64(value)
    if result.ndim > 1 or (result.ndim == 1 and result.shape[0] not in (1, count)):
        raise ValueError(
            f"`{name}` must be a number or one number per box ({count}); "
            f"got shape {result.shape}."
        )
    return np.broadcast_to(result, (count,))


def corners_to_xyxy(corners: Any) -> np.ndarray:
    """Compute the upright bounds of each box.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``; rectangles or quadrilaterals.

    Returns:
        Array ``(N, 4)`` of ``[x_min, y_min, x_max, y_max]``.
    """
    corners = _as_corners(corners)
    return np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1)


def obb_side_lengths(corners: Any) -> np.ndarray:
    """Measure the two sides that meet at corner 0.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.

    Returns:
        Array ``(N, 2)``: ``|corner0 -> corner1|`` (width, along the front axis)
        and ``|corner0 -> corner3|`` (height). The opposite edges of a
        quadrilateral can differ from these two.
    """
    corners = _as_corners(corners)
    width = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
    height = np.linalg.norm(corners[:, 3] - corners[:, 0], axis=1)
    return np.stack((width, height), axis=1)


def obb_angle(corners: Any) -> np.ndarray:
    """Measure the direction of the front axis.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.

    Returns:
        Array ``(N,)`` of angles in radians, in ``(-pi, pi]``: the direction of
        ``corner0 -> corner1``, measured from the +x axis towards the +y axis
        (clockwise on screen), as in the native ``obb`` tuple. For a
        quadrilateral it is the direction of that one edge.
    """
    corners = _as_corners(corners)
    # Adding 0.0 turns -0.0 into +0.0: arctan2(-0.0, -0.0) is -pi, not 0.0.
    front = corners[:, 1] - corners[:, 0] + 0.0
    angle = np.arctan2(front[:, 1], front[:, 0])
    # A y of -1e-14 next to a negative x (a native box at -pi) rounds to -pi.
    return np.where(angle == -np.pi, np.pi, angle)


def quad_area(corners: Any) -> np.ndarray:
    """Compute the area enclosed by each box.

    Half of the cross product of the two diagonals (the shoelace formula).

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.

    Returns:
        Array ``(N,)`` of non-negative areas in square pixels, for any simple
        quadrilateral in either winding order. A self-intersecting ("bow-tie")
        quadrilateral gives the absolute difference of its two lobes.
    """
    corners = _as_corners(corners)
    with np.errstate(invalid="ignore", over="ignore"):
        first = corners[:, 2] - corners[:, 0]
        second = corners[:, 3] - corners[:, 1]
        return 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])


def obb_anchor_points(corners: Any, position: Union[sv.Position, str]) -> np.ndarray:
    """Locate one anchor on each box, following the rule ``supervision`` uses.

    The results equal ``sv.Detections.get_anchors_coordinates(position)`` for
    detections that carry these corners in ``data["xyxyxyxy"]``. The rule is
    image-relative: of the two sides meeting at corner 1, the one with the larger
    horizontal extent acts as the width (a tie goes to ``corner0 -> corner1``).
    The width direction is flipped to point right and the height direction to
    point down, and an anchor is the mean of the corners plus or minus half of
    each side. So "top left" is the corner that is up and left on screen, never
    a fixed corner index. For a quadrilateral that is not a parallelogram a
    corner anchor can fall slightly off the outline.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.
        position: An ``sv.Position`` or its string value.

    Returns:
        Array ``(N, 2)`` of ``[x, y]`` anchors.

    Raises:
        ValueError: For ``sv.Position.CENTER_OF_MASS`` (defined on a mask, not
            on a box) or for an unknown position.
    """
    position = sv.Position(position)
    if position not in _ANCHOR_SIGNS:
        raise ValueError(
            f"{position} is not supported for oriented boxes: it is defined on a "
            "mask, not on box corners."
        )
    corners = _as_corners(corners)
    sign_x, sign_y = _ANCHOR_SIGNS[position]
    center = corners.mean(axis=1)
    first = (corners[:, 1] - corners[:, 0]) / 2
    second = (corners[:, 2] - corners[:, 1]) / 2
    first_is_width = (np.abs(first[:, 0]) >= np.abs(second[:, 0]))[:, None]
    width = np.where(first_is_width, first, second)
    height = np.where(first_is_width, second, first)
    width = np.where((width[:, 0] < 0)[:, None], -width, width)
    height = np.where((height[:, 1] < 0)[:, None], -height, height)
    return center + sign_x * width + sign_y * height


def oriented_iou(corners_a: Any, corners_b: Any) -> np.ndarray:
    """Compute pairwise intersection over union of two sets of boxes.

    The overlap is the polygon intersection, computed in ``float64`` with
    ``shapely``: ``area(A and B) / (area(A) + area(B) - area(A and B))``, for
    rectangles and any other quadrilateral whose outline does not cross itself.
    ``[i, j]`` depends only on the coordinates of its two boxes:

    * it is symmetric: ``oriented_iou(a, b)`` equals ``oriented_iou(b, a).T``
      bit for bit, because each pair is intersected in one fixed order;
    * it does not depend on the order of the rows, on the other rows, or on
      whether both arguments are the same object;
    * a box against a box with equal coordinates scores exactly 1.0.

    A box without a footprint scores 0.0 against every box, itself included: a
    non-finite box, a box with zero area and a quadrilateral whose outline
    crosses itself. Boxes that only touch share no area and score 0.0. Pairs
    whose upright bounds do not overlap are never intersected.

    The intersection is computed on a grid of 1e-9 px (the ``grid_size`` of
    ``shapely.intersection``). Without it GEOS 3.11.4 can return a wrong shared
    area for two boxes whose edges coincide to within ``float64`` rounding: two
    boxes that abut exactly scored up to 1.0, and a box against a copy moved by
    1e-14 px scored 0.0. Measured with the grid on 20,000 random pairs of each
    kind: every abutting pair scores 0.0, and every copy moved by 1e-14 to
    1e-6 px scores above 0.999999. The grid moves a score by about 2e-9 divided
    by the shorter side in pixels: less than 1e-9 for sides of 5 px or more
    and about 2e-6 for a box 1e-3 px thin at coordinates of 1e5 px (both
    measured against the intersection without a grid).

    Args:
        corners_a: Boxes of shape ``(Na, 4, 2)``.
        corners_b: Boxes of shape ``(Nb, 4, 2)``.

    Returns:
        ``float64`` array ``(Na, Nb)`` with values in ``[0, 1]``. An empty side
        gives ``(0, Nb)``, ``(Na, 0)`` or ``(0, 0)``.
    """
    # Imported here: few importers of this module need shapely.
    import shapely

    boxes_a = _as_corners(corners_a, name="corners_a")
    boxes_b = _as_corners(corners_b, name="corners_b")
    overlaps = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    if overlaps.size == 0:
        return overlaps
    regions_a, areas_a = _footprints(boxes_a)
    regions_b, areas_b = _footprints(boxes_b)
    bounds_a, bounds_b = corners_to_xyxy(boxes_a), corners_to_xyxy(boxes_b)
    # A box without a footprint has an area of 0.0 here, so it is in no pair.
    candidates = (
        (areas_a > 0)[:, None]
        & (areas_b > 0)[None, :]
        & (bounds_a[:, None, 0] < bounds_b[None, :, 2])
        & (bounds_b[None, :, 0] < bounds_a[:, None, 2])
        & (bounds_a[:, None, 1] < bounds_b[None, :, 3])
        & (bounds_b[None, :, 1] < bounds_a[:, None, 3])
    )
    rows, columns = np.nonzero(candidates)
    if not len(rows):
        return overlaps
    first, second = boxes_a.reshape(-1, 8)[rows], boxes_b.reshape(-1, 8)[columns]
    # One fixed order per pair: the box with the smaller value at the first
    # coordinate where the two differ goes first, so (A, B) equals (B, A).
    differs = first != second
    position = differs.argmax(axis=1)
    pair = np.arange(len(rows))
    swapped = first[pair, position] > second[pair, position]
    shared = shapely.area(
        shapely.intersection(
            np.where(swapped, regions_b[columns], regions_a[rows]),
            np.where(swapped, regions_a[rows], regions_b[columns]),
            grid_size=_INTERSECTION_GRID,
        )
    )
    # Both areas are positive and the shared area exceeds neither beyond rounding.
    scores = np.clip(shared / (areas_a[rows] + areas_b[columns] - shared), 0.0, 1.0)
    # Equal coordinates: exactly 1.0, not 1.0 minus a rounding error.
    scores[~differs.any(axis=1)] = 1.0
    overlaps[rows, columns] = scores
    return overlaps


def _footprints(boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(polygons, areas)`` per box; ``None`` and 0.0 without a footprint."""
    import shapely

    polygons = np.full(len(boxes), None, dtype=object)
    areas = np.zeros(len(boxes), dtype=np.float64)
    finite = np.isfinite(boxes).all(axis=(1, 2))
    built = shapely.polygons(boxes[finite])
    measured = shapely.area(built)
    # GEOS can raise when it intersects an outline that crosses itself.
    usable = shapely.is_valid(built) & (measured > 0)
    polygons[finite] = np.where(usable, built, None)
    areas[finite] = np.where(usable, measured, 0.0)
    return polygons, areas


def corners_to_masks(corners: Any, image_hw: Tuple[int, int]) -> sv.CompactMask:
    """Rasterise each box into a mask of the image.

    Mask ``i`` equals ``sv.polygon_to_mask(corners[i], (width, height))``: corner
    coordinates are truncated towards zero and the outline pixels are included,
    which is also where ``sv.OrientedBoxAnnotator`` draws. Parts outside the
    image are dropped.

    Memory: every box is rasterised only inside its own clipped bounds and stored
    run-length encoded, so N masks never take N full frames. The result can be
    assigned to ``sv.Detections.mask``. ``masks.crop(i)`` with
    ``masks.offsets[i]`` stays box-sized; ``masks[i]`` and iteration build one
    full frame at a time; ``masks.to_dense()`` builds all N frames.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.
        image_hw: ``(height, width)`` of the image, both positive.

    Returns:
        An ``sv.CompactMask`` with N masks for an image of ``image_hw``.

    Raises:
        ValueError: If ``image_hw`` is not a pair of positive numbers.
    """
    height, width = (int(value) for value in image_hw)
    if height <= 0 or width <= 0:
        raise ValueError(f"`image_hw` must be a positive (height, width): {image_hw}")
    corners = _as_corners(corners)
    if not len(corners):
        return sv.CompactMask.from_dense(
            np.zeros((0, 1, 1), dtype=bool),
            np.empty((0, 4), dtype=np.float64),
            image_shape=(height, width),
        )
    masks = []
    for polygon in corners:
        # CompactMask stores a mask with no pixels as a 1x1 all-False crop.
        x1, y1, crop = 0, 0, np.zeros((1, 1), dtype=bool)
        if np.isfinite(polygon).all():
            # Truncated first, as sv.polygon_to_mask does: the shift is then exact.
            vertices = polygon.astype(np.int32)
            left, top = np.maximum(vertices.min(axis=0), 0)
            right = min(int(vertices[:, 0].max()), width - 1)
            bottom = min(int(vertices[:, 1].max()), height - 1)
            if left <= right and top <= bottom:
                x1, y1 = int(left), int(top)
                crop = sv.polygon_to_mask(
                    vertices - np.array([x1, y1], dtype=np.int32),
                    resolution_wh=(right - x1 + 1, bottom - y1 + 1),
                ).astype(bool)
        crop_height, crop_width = crop.shape
        masks.append(
            sv.CompactMask.from_dense(
                crop[None],
                np.array([[0, 0, crop_width - 1, crop_height - 1]]),
                image_shape=(crop_height, crop_width),
            ).with_offset(x1, y1, new_image_shape=(height, width))
        )
    return sv.CompactMask.merge(masks)


def grow_obb(corners: Any, dw: Any, dh: Any) -> np.ndarray:
    """Grow or shrink each box along its own axes, keeping centre and angle.

    A rectangle with sides ``w`` (front axis) and ``h`` becomes a rectangle with
    sides ``w + dw`` and ``h + dh`` around the same centre and at the same angle.
    Corner order is kept. A growth of zero returns the input coordinates.

    A side never becomes negative: a side that would be left shorter than
    1e-9 px stops at zero and collapses exactly. With the width at zero,
    corners 0 and 1 become one point and so do corners 3 and 2; with the height
    at zero, corners 0 and 3, and corners 1 and 2. The paired corners are equal
    bit for bit, so ``quad_area`` of the box is exactly 0.0 and
    ``serialise_native_obb`` rejects it, at any angle.

    A non-rectangular quadrilateral is scaled about the mean of its four corners
    (the point ``obb_anchor_points`` returns for ``CENTER``). For a
    quadrilateral that is not a parallelogram this is not the area centroid.
    Its front axis is the mean of the edges ``corner0 -> corner1`` and
    ``corner3 -> corner2``, its side axis the mean of ``corner0 -> corner3`` and
    ``corner1 -> corner2``; ``W`` and ``H`` are the lengths of these two
    vectors. The front part of every corner offset from that centre is scaled
    by ``(W + dw) / W`` and the side part by ``(H + dh) / H``. For a rectangle
    this is the rule above.

    A box is returned unchanged when ``W`` or ``H`` is zero, its two axes are
    parallel, or a corner, ``dw`` or ``dh`` is not finite.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.
        dw: Pixels to add to the total width; one number or one per box.
        dh: Pixels to add to the total height; one number or one per box.

    Returns:
        New corners of shape ``(N, 4, 2)``.
    """
    corners = _as_corners(corners)
    count = len(corners)
    dw = _per_box(dw, count, name="dw")
    dh = _per_box(dh, count, name="dh")
    # Rows that cannot be grown are returned unchanged; their arithmetic is quiet.
    with np.errstate(all="ignore"):
        center = corners.mean(axis=1)
        front = (corners[:, 1] - corners[:, 0] + corners[:, 2] - corners[:, 3]) / 2
        side = (corners[:, 3] - corners[:, 0] + corners[:, 2] - corners[:, 1]) / 2
        width = np.linalg.norm(front, axis=1)
        height = np.linalg.norm(side, axis=1)
        cross = front[:, 0] * side[:, 1] - front[:, 1] * side[:, 0]
        valid = (
            np.isfinite(corners).all(axis=(1, 2))
            & np.isfinite(dw)
            & np.isfinite(dh)
            & (width > 0)
            & (height > 0)
            & (np.abs(cross) > 1e-12 * width * height)
        )
        # A side that stops at zero loses exactly its own length.
        no_width = width + dw < _COLLAPSED_SIDE
        no_height = height + dh < _COLLAPSED_SIDE
        growth_front = np.where(no_width, -width, dw)
        growth_side = np.where(no_height, -height, dh)
        # Each corner in the (front, side) basis: +-0.5 for a parallelogram.
        offsets = corners - center[:, None, :]
        along_front = (
            offsets[..., 0] * side[:, None, 1] - offsets[..., 1] * side[:, None, 0]
        ) / cross[:, None]
        along_side = (
            front[:, None, 0] * offsets[..., 1] - front[:, None, 1] * offsets[..., 0]
        ) / cross[:, None]
        # A corner moves by its share of the growth; it is not rebuilt.
        move_front = (growth_front[:, None] * along_front)[..., None] * front[:, None]
        move_side = (growth_side[:, None] * along_side)[..., None] * side[:, None]
        grown = corners + move_front / width[:, None, None]
        grown = grown + move_side / height[:, None, None]
        # The corners of a collapsed pair would differ by rounding: merge them.
        merged_width = (grown[:, [0, 0, 2, 2]] + grown[:, [1, 1, 3, 3]]) / 2
        grown = np.where(no_width[:, None, None], merged_width, grown)
        merged_height = (grown[:, [0, 1, 1, 0]] + grown[:, [3, 2, 2, 3]]) / 2
        grown = np.where(no_height[:, None, None], merged_height, grown)
    return np.where(valid[:, None, None], grown, corners)


def translate_obb(corners: Any, dx: Any, dy: Any) -> np.ndarray:
    """Move each box without changing its shape.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``; rectangles or quadrilaterals.
        dx: Pixels to add to x; one number or one per box.
        dy: Pixels to add to y; one number or one per box.

    Returns:
        New corners of shape ``(N, 4, 2)``, in the same order.
    """
    corners = _as_corners(corners)
    dx = _per_box(dx, len(corners), name="dx")
    dy = _per_box(dy, len(corners), name="dy")
    return corners + np.stack((dx, dy), axis=1)[:, None, :]


def min_area_obb(corners_stack: Any) -> np.ndarray:
    """Fit the smallest rotated rectangle around a group of boxes.

    The orientation is the best of a few candidate directions. The first one is
    the angle ``cv2.minAreaRect`` returns. OpenCV computes it in ``float32``, so
    for a thin, long box it is slightly off (a 4000 x 1 px rectangle got a result
    1.0005 px wide). The smallest rectangle around a set of points has a side
    along an edge of their convex hull, so every hull edge of the ``float64``
    points is one more candidate. The extents along a candidate and along its
    normal are measured in ``float64`` on all points; the smallest area wins,
    and a later candidate replaces an earlier one only when its area is
    strictly smaller. Every input point lies inside the result, up to the
    rounding of the corner values (below 1e-8 px in the supported domain).

    A winning direction with an x or y component below 1e-15 is taken as the
    exact axis, so whole-number boxes whose smallest rectangle is upright give
    whole-number corners. The corners of another rectangle can differ from the
    input by rounding: a caller with a single member should keep that member.

    A point and collinear points (none farther from the line through the two
    extreme points than 1e-9 times their distance) give ``[a, b, b, a]`` built
    from those two points, so ``quad_area`` of the result is exactly 0.0.

    Corner order of the result is fixed, because ``cv2.minAreaRect`` does not
    keep one across OpenCV versions:

    * the longer side is the width, so ``corner0 -> corner1`` runs along it;
    * that edge points right (``dx > 0``), or straight down when it is vertical;
    * when both sides are equal within 1e-9 relative, the direction closer to the
      x axis is the width; for a square at 45 degrees, the one pointing down;
    * corners continue clockwise on screen: ``corner1 -> corner2`` is the front
      direction turned by +90 degrees.

    The result has no front of its own: a caller that keeps a ``heading`` flag
    for it must decide that separately.

    Args:
        corners_stack: The members, of shape ``(M, 4, 2)`` with ``M >= 1``, or
            any ``(K, 2)`` array of points with ``K >= 1``.

    Returns:
        One rectangle of shape ``(4, 2)``.

    Raises:
        ValueError: For no points, a non-finite coordinate or another shape.
    """
    points = _host_float64(corners_stack)
    if points.size == 0:
        raise ValueError("`corners_stack` must hold at least one point.")
    if (
        points.ndim not in (2, 3)
        or points.shape[-1] != 2
        or (points.ndim == 3 and points.shape[1] != 4)
    ):
        raise ValueError(
            f"`corners_stack` must be (M, 4, 2) or (K, 2); got {points.shape}."
        )
    points = points.reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("`corners_stack` must hold finite coordinates.")
    collapsed = _collapsed_rectangle(points)
    if collapsed is not None:
        return collapsed
    first = _rightward_axis(_smallest_area_direction(points))
    second = _rightward_axis(np.array([-first[1], first[0]]))
    first_length, second_length = np.ptp(points @ first), np.ptp(points @ second)
    if abs(first_length - second_length) <= 1e-9 * max(first_length, second_length):
        # Equal sides: the direction closer to the x axis; at 45 degrees, down.
        closer = abs(first[1]) - abs(second[1])
        first_is_front = closer < -1e-9 or (closer <= 1e-9 and first[1] >= second[1])
    else:
        first_is_front = first_length > second_length
    front = first if first_is_front else second
    side = np.array([-front[1], front[0]])
    # Measured on the points, not relative to their mean: along an exact axis
    # a corner is then an input coordinate, exactly.
    along_front, along_side = points @ front, points @ side
    low_front, high_front = along_front.min(), along_front.max()
    low_side, high_side = along_side.min(), along_side.max()
    return np.array(
        [
            low_front * front + low_side * side,
            high_front * front + low_side * side,
            high_front * front + high_side * side,
            low_front * front + high_side * side,
        ]
    )


def _smallest_area_direction(points: np.ndarray) -> np.ndarray:
    """Pick the unit direction of the smallest bounding rectangle (``min_area_obb``)."""
    import shapely

    # OpenCV works in float32 (centring keeps its precision) and only proposes
    # a direction; all lengths below are measured in float64.
    centred = (points - points.mean(axis=0)).astype(np.float32)
    angle = np.deg2rad(cv2.minAreaRect(centred)[2])
    candidates = [np.array([np.cos(angle), np.sin(angle)])]
    # The hull is computed on the float64 points: in float32 the two corners of
    # a short side can merge (a 20,000 x 0.001 px box).
    hull = shapely.get_coordinates(shapely.convex_hull(shapely.multipoints(points)))
    edges = np.diff(hull, axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    candidates += list(edges[lengths > 0] / lengths[lengths > 0, None])
    best, best_area = candidates[0], np.inf
    for direction in candidates:
        normal = np.array([-direction[1], direction[0]])
        area = np.ptp(points @ direction) * np.ptp(points @ normal)
        if area < best_area:
            best, best_area = direction, area
    return best


def _collapsed_rectangle(points: np.ndarray) -> Optional[np.ndarray]:
    """Build ``[a, b, b, a]`` for a point or collinear points, otherwise ``None``."""
    # The point farthest from any point of a collinear set is one of its ends.
    start = points[np.argmax(np.hypot(*(points - points[0]).T))]
    end = points[np.argmax(np.hypot(*(points - start).T))]
    span = end - start
    length = float(np.hypot(span[0], span[1]))
    if length == 0.0:
        return np.tile(start, (4, 1))
    offsets = points - start
    # Distance of every point from the line through the two ends.
    distance = np.abs(span[0] * offsets[:, 1] - span[1] * offsets[:, 0]) / length
    if distance.max() > _COLLINEAR_RELATIVE_TOLERANCE * length:
        return None
    # The edge a -> b points right, or straight down when it is vertical.
    if span[0] < 0 or (span[0] == 0 and span[1] < 0):
        start, end = end, start
    return np.array([start, end, end, start])


def _rightward_axis(axis: np.ndarray) -> np.ndarray:
    """Flip a unit vector so it points right, or straight down when vertical."""
    x, y = float(axis[0]), float(axis[1])
    if abs(x) < _AXIS_SNAP_TOLERANCE:
        return np.array([0.0, 1.0])
    if abs(y) < _AXIS_SNAP_TOLERANCE:
        return np.array([1.0, 0.0])
    return np.array([x, y]) if x > 0 else np.array([-x, -y])
