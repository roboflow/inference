"""Pure geometry on oriented-box corners, shared by OBB-aware blocks.

Conventions
-----------
* ``corners`` is an array of shape ``(N, 4, 2)``: N boxes, four ``[x, y]`` points
  each, in image pixels (x to the right, y down). The points are consecutive
  (a winding order) and the edge ``corner0 -> corner1`` runs along the box's
  front axis. A box is normally a rectangle; after a perspective warp it can be
  any convex quadrilateral, so every function says what it does for one.
* Inputs may be NumPy arrays, nested sequences or ``torch.Tensor`` objects on any
  device and of any real dtype (``bfloat16`` and tensors that require gradients
  included). Tensors are detached, moved to host memory and converted to
  ``float64`` first: in tensor mode the corners already live host-side (NumPy
  arrays inside ``bboxes_metadata``), so there is no device implementation. Every
  function returns NumPy ``float64`` arrays, except ``corners_to_masks`` (an
  ``sv.CompactMask``). Inputs are never modified.
* An empty input (``N == 0``; any array with zero elements) is accepted
  everywhere and yields an empty result of the documented shape. Any other shape
  raises ``ValueError``.
* Only names exported from ``supervision/__init__.py`` are used.
* ``oriented_iou`` uses ``shapely``, a declared dependency of this package. It
  is imported when that function runs, not when this module is imported.

Behaviour per function
----------------------
=====================  ==============  ==========================================
function               result          degenerate boxes and non-finite values
=====================  ==============  ==========================================
``corners_to_xyxy``    ``(N, 4)``      a point gives a bound of zero width and
                                       height; a line gives zero width or zero
                                       height only when it is vertical or
                                       horizontal; a slanted line gives a bound
                                       with positive width and height, so test
                                       for an empty footprint with ``quad_area``,
                                       not with the bound; NaN or inf propagate
``obb_side_lengths``   ``(N, 2)``      a collapsed side has length 0; NaN or inf
                                       propagate
``obb_angle``          ``(N,)``        0.0 when the front edge has zero length;
                                       NaN propagates
``quad_area``          ``(N,)``        0.0 for a point or a line; NaN propagates
``obb_anchor_points``  ``(N, 2)``      all anchors of a point are that point; NaN
                                       propagates
``oriented_iou``       ``(Na, Nb)``    0.0 for every pair with a zero-area,
                                       non-finite, self-crossing, out-of-range
                                       or thin box (thinner than 1.1e-7 of its
                                       largest absolute coordinate), including
                                       such a box against itself
``corners_to_masks``   N masks         the pixels the outline touches (a line or
                                       one pixel); a non-finite box gives an
                                       all-False mask
``grow_obb``           ``(N, 4, 2)``   a box with a zero-length edge (any of the
                                       four), parallel axes or non-finite corners
                                       is returned unchanged
``translate_obb``      ``(N, 4, 2)``   plain addition; NaN or inf propagate
``min_area_obb``       ``(4, 2)``      a point or collinear points give a
                                       collapsed rectangle whose ``quad_area`` is
                                       exactly 0.0; no points or non-finite
                                       points raise ``ValueError``
=====================  ==============  ==========================================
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
_INT32_LIMIT = float(2**31 - 1)
# `oriented_iou` handles the rows of its first argument in blocks of
# `max(1, _OVERLAP_PAIRS_PER_CHUNK // Nb)` rows. Besides the `(Na, Nb)` result
# and what it keeps per box (`Na + Nb` polygons and listings), its working
# memory is bounded by `max(_OVERLAP_PAIRS_PER_CHUNK, Nb)` pairs: the
# candidate mask, the pair indices and the intersections of one block.
_OVERLAP_PAIRS_PER_CHUNK = 65536
# `oriented_iou` measures a box only within these limits; see its docstring.
_LARGEST_OVERLAP_COORDINATE = 1e75
_SMALLEST_OVERLAP_AREA = 1e-150
# `oriented_iou` intersects a pair on a grid of 2**-46 to 2**-45 of the largest
# absolute coordinate of the pair; see `_shared_areas`. Measured with shapely
# 2.0.7 (GEOS 3.11.4): grids of 2**-40, 2**-44, 2**-46 and 2**-48 all removed
# the empty intersections of nearly identical boxes (240,000 pairs each). The
# grid is 128 float64 steps of the coordinate: a coarser one would raise the
# thin-box limit below, and a finer one was not measured beyond 2**-48.
_OVERLAP_GRID_BITS = 46
# `oriented_iou`: a box has a measurable footprint only when its area is at
# least this many float64 epsilons times its largest absolute coordinate times
# its longest edge. Measured against exact rational arithmetic: the largest
# error just above this limit was 4.6e-7 (51,200 nearly identical pairs). With
# a limit of 2.5e8 the same pairs reached 1.02e-6.
_THIN_BOX_EPSILONS = 5e8
# Points are collinear when none lies farther from the line through the two
# extreme points than this fraction of the distance between those two points.
_COLLINEAR_RELATIVE_TOLERANCE = 1e-9
# `grow_obb`: a side is at zero when what is left of it is not longer than
# this fraction of its length plus this many float64 epsilons times the largest
# absolute coordinate of the box (the rounding error of the measured side).
_COLLAPSED_SIDE_TOLERANCE = 1e-12
_COLLAPSED_SIDE_COORDINATE_EPSILONS = 8.0


def _host_float64(value: Any) -> np.ndarray:
    """Convert an array, a nested sequence or a tensor to a host ``float64`` array.

    A tensor is detached and moved to host memory, then converted to ``float64``
    before ``.numpy()``: NumPy has no ``bfloat16``, and a tensor that requires
    gradients cannot be converted directly.
    """
    if hasattr(value, "detach"):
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
        and ``|corner0 -> corner3|`` (height). For a quadrilateral these are the
        lengths of those two edges only; the opposite edges can differ.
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
        (clockwise on screen). This is the angle of the native ``obb`` tuple.
        For a quadrilateral it is the direction of that one edge. A front edge
        of zero length gives 0.0 and an edge pointing left gives ``pi``, also
        when its y difference is a negative zero or a negative number too small
        to change the rounded result. ``-pi`` is never returned.
    """
    corners = _as_corners(corners)
    # Adding 0.0 turns -0.0 into +0.0: arctan2(-0.0, -1.0) is -pi, outside the
    # documented interval, and arctan2(-0.0, -0.0) is -pi instead of 0.0.
    front = corners[:, 1] - corners[:, 0] + 0.0
    angle = np.arctan2(front[:, 1], front[:, 0])
    # A tiny negative y next to a negative x also rounds to exactly -pi.
    return np.where(angle == -np.pi, np.pi, angle)


def quad_area(corners: Any) -> np.ndarray:
    """Compute the area enclosed by each box with the shoelace formula.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.

    Returns:
        Array ``(N,)`` of non-negative areas in square pixels. Exact for any
        simple quadrilateral in either winding order. A self-intersecting
        ("bow-tie") quadrilateral gives the absolute difference of its two lobes.
        The result does not depend on where the box lies: coordinates are taken
        relative to corner 0 before they are multiplied.
    """
    corners = _as_corners(corners)
    # NaN or inf propagate as NaN; keep their arithmetic quiet.
    with np.errstate(invalid="ignore", over="ignore"):
        # Products of raw coordinates cancel catastrophically far from the
        # origin (a unit square at 1e8 would give 0.0).
        local = corners - corners[:, :1, :]
        x, y = local[..., 0], local[..., 1]
        following_x, following_y = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
        return 0.5 * np.abs((x * following_y - following_x * y).sum(axis=1))


def obb_anchor_points(corners: Any, position: Union[sv.Position, str]) -> np.ndarray:
    """Locate one anchor on each box, following the rule ``supervision`` uses.

    The results equal ``sv.Detections.get_anchors_coordinates(position)`` for
    detections that carry these corners in ``data["xyxyxyxy"]``. The rule is
    image-relative: of the two sides meeting at corner 1, the one with the larger
    horizontal extent acts as the width (a tie goes to ``corner0 -> corner1``).
    The width direction is flipped to point right and the height direction to
    point down. An anchor is then the mean of the corners plus or minus half of
    each side, so "top left" is the corner that is up and left on screen, never
    a fixed corner index. For a rectangle or a parallelogram every anchor lies
    on the box. For another quadrilateral the same formula is applied to the
    edges ``corner0 -> corner1`` and ``corner1 -> corner2`` and a corner anchor
    can fall slightly off the outline.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.
        position: An ``sv.Position`` or its string value.

    Returns:
        Array ``(N, 2)`` of ``[x, y]`` anchors.

    Raises:
        ValueError: For ``sv.Position.CENTER_OF_MASS``, which ``supervision``
            defines on a mask and not on a box, or for an unknown position.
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
    ``shapely``: ``area(A and B) / (area(A) + area(B) - area(A and B))``. It
    holds for rectangles and for any other quadrilateral whose outline does not
    cross or touch itself (convex, or simple and concave).

    The value of ``[i, j]`` depends only on the footprints of ``corners_a[i]``
    and ``corners_b[j]``:

    * it is symmetric: ``oriented_iou(a, b)`` equals ``oriented_iou(b, a).T``
      bit for bit. Each pair is intersected in one fixed order, chosen from the
      coordinates of its two boxes;
    * it does not depend on the order of the rows, on the other rows, or on
      whether both arguments are the same object;
    * it does not depend on how a box is listed. The same four corners can be
      listed in 8 ways (4 start corners, 2 directions). All 8 listings of one
      footprint give bit-identical scores, because every box is first relisted
      in one canonical way: the listing whose 8 coordinates
      ``x0, y0, ..., x3, y3`` come first in lexicographic order;
    * a box against a box with the same footprint corners scores exactly 1.0,
      in any of the 8 listings.

    Precision grid: each pair is intersected on a grid of its own, a power of
    two between ``2**-46`` and ``2**-45`` of the largest absolute coordinate of
    its two boxes (128 ``float64`` steps at that coordinate; 5.8e-11 px at
    4,000 px). Reason, measured with shapely 2.0.7 (GEOS 3.11.4): without a
    grid the intersection of two nearly identical boxes can come back empty.
    Of 300,000 boxes (long side 1 to 3,162 px, short side 1e-6 to 1 of it,
    centred within 5 box lengths of the origin), 130 scored 0.0 against a copy
    of themselves moved by one ``float64`` step per coordinate. With the grid
    none of the same 300,000 scored below 0.99.

    Accuracy, measured against exact rational arithmetic on the same
    ``float64`` inputs (``fractions.Fraction``), on nearly identical pairs
    (tiny turn, tiny shift, one to three ``float64`` steps per coordinate,
    another thickness, another listing) with box lengths from 1e-3 to 1e6 px.
    The error grows as a box gets thinner. With ``r`` the thickness of a box
    divided by its largest absolute coordinate:

    * ``r`` of 1e-2 or more (a 40 px thick box at 4,000 px): largest error
      4.3e-12 on 52,341 pairs;
    * ``r`` of 1e-5 or more: largest error 4.9e-9 on 169,306 pairs;
    * ``r`` from 1.1e-7 (the thin-box limit below) to 1.2e-7: largest error
      4.6e-7 on 51,200 pairs.

    So every measured score of two boxes with a footprint was within 1e-6 of
    the exact value. A box thinner than the limit has no measurable footprint.

    Boxes without a measurable footprint score 0.0 against every box, themselves
    included:

    * a box with a NaN or infinite coordinate;
    * a box with zero area (a point, a line);
    * a quadrilateral whose outline crosses or touches itself (a "bow-tie"; a
      rectangle listed in a non-consecutive corner order is one);
    * a thin box: its area is below ``5e8 * eps * m * e``, with ``eps`` the
      ``float64`` epsilon (2.2e-16), ``m`` its largest absolute coordinate and
      ``e`` its longest edge. For a long box this is a thickness below 1.1e-7
      of ``m``: 4.4e-4 px for a box that reaches 4,000 px, less than two
      ``float32`` steps there (2.4e-4 px each). The precision grid cannot
      measure a thinner box to 1e-6;
    * a box outside the range in which the intersection is reliable: a
      coordinate above 1e75 in absolute value, or an area below 1e-150 square
      pixels. Reason, measured with shapely 2.0.7 (GEOS 3.11.4) without a
      precision grid, on up to 7,500 nearly identical or edge-sharing pairs
      per box size: the intersection raised ``GEOSException`` for 3 to 29
      pairs at every tested size from 1e104 to 1e152 px, and from 1e-160 to
      1e-104 px for boxes at the origin. It raised for no pair at any tested
      size from 1e-100 to 1e100 px. The two limits keep 25 orders of magnitude
      of margin at each end. With the precision grid it raised for none of
      4,000 such pairs at each of 11 sizes from 1e-74 to 5e74 px.

    Cost: pairs whose upright bounds do not overlap are never intersected, so
    they cost only the comparison of the bounds. Boxes that touch only along an
    edge or at a corner share no area and score 0.0. Working memory besides the
    result: see ``_OVERLAP_PAIRS_PER_CHUNK``.

    Args:
        corners_a: Boxes of shape ``(Na, 4, 2)``.
        corners_b: Boxes of shape ``(Nb, 4, 2)``.

    Returns:
        ``float64`` array ``(Na, Nb)`` with values in ``[0, 1]``; ``[i, j]``
        compares ``corners_a[i]`` with ``corners_b[j]``. An empty side gives
        ``(0, Nb)``, ``(Na, 0)`` or ``(0, 0)``.
    """
    # Imported here: `common/oriented.py`, and through it `common/utils.py`,
    # import this module, and only this function needs shapely.
    import shapely

    boxes_a = _as_corners(corners_a, name="corners_a")
    boxes_b = _as_corners(corners_b, name="corners_b")
    overlaps = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    if overlaps.size == 0:
        return overlaps
    listed_a, regions_a, areas_a = _footprints(boxes_a)
    listed_b, regions_b, areas_b = _footprints(boxes_b)
    bounds_a, bounds_b = corners_to_xyxy(boxes_a), corners_to_xyxy(boxes_b)
    measurable_a, measurable_b = areas_a > 0, areas_b > 0
    # NaN for a box with a NaN coordinate; such a box is in no candidate pair.
    largest_a = np.abs(boxes_a).max(axis=(1, 2))
    largest_b = np.abs(boxes_b).max(axis=(1, 2))
    # Rows of the first argument are handled in blocks, so the candidate mask
    # and the pair indices never cover more than one block.
    rows_per_block = max(1, _OVERLAP_PAIRS_PER_CHUNK // len(boxes_b))
    for start in range(0, len(boxes_a), rows_per_block):
        block = slice(start, start + rows_per_block)
        # A box without a footprint has an area of 0.0 here, and NaN bounds
        # compare as False, so such a box is in no candidate pair.
        with np.errstate(invalid="ignore"):
            candidates = (
                measurable_a[block, None]
                & measurable_b[None, :]
                & (bounds_a[block, None, 0] < bounds_b[None, :, 2])
                & (bounds_b[None, :, 0] < bounds_a[block, None, 2])
                & (bounds_a[block, None, 1] < bounds_b[None, :, 3])
                & (bounds_b[None, :, 1] < bounds_a[block, None, 3])
            )
        rows, columns = np.nonzero(candidates)
        if not len(rows):
            continue
        rows += start
        first, second = listed_a[rows], listed_b[columns]
        # One fixed order per pair of boxes: the box with the smaller value at
        # the first coordinate where the two canonical listings differ goes
        # first. The pair (A, B) and the pair (B, A) are then intersected by
        # the same call.
        differs = first != second
        position = differs.argmax(axis=1)
        pair = np.arange(len(rows))
        swapped = first[pair, position] > second[pair, position]
        shared = _shared_areas(
            np.where(swapped, regions_b[columns], regions_a[rows]),
            np.where(swapped, regions_a[rows], regions_b[columns]),
            np.maximum(largest_a[rows], largest_b[columns]),
        )
        # Adding two numbers does not depend on their order. Both areas are
        # positive and the shared area exceeds neither by more than rounding,
        # so the union is positive.
        union = areas_a[rows] + areas_b[columns] - shared
        scores = np.clip(shared / union, 0.0, 1.0)
        # Equal footprints: exactly 1.0, not 1.0 minus a rounding error.
        scores[~differs.any(axis=1)] = 1.0
        overlaps[rows, columns] = scores
    return overlaps


def _shared_areas(
    first: np.ndarray, second: np.ndarray, largest_coordinate: np.ndarray
) -> np.ndarray:
    """Measure the area each pair of polygons shares, on a precision grid.

    Each pair is intersected on a grid of its own: a power of two between
    ``2**-46`` and ``2**-45`` of the largest absolute coordinate of its two
    boxes (128 steps of ``float64`` at that coordinate). The grid is chosen
    from the pair alone, so the result does not depend on the other pairs.
    ``shapely.intersection`` takes one grid per call, so pairs are grouped by
    grid. Without a grid the intersection of some nearly identical boxes comes
    back empty; see ``oriented_iou`` for the measurement.

    Args:
        first: Polygons, one per pair.
        second: Polygons, one per pair.
        largest_coordinate: The largest absolute coordinate of each pair.

    Returns:
        Array of shared areas, one per pair.
    """
    import shapely

    # largest == mantissa * 2**exponent with the mantissa in [0.5, 1).
    exponents = np.frexp(largest_coordinate)[1]
    shared = np.empty(len(first), dtype=np.float64)
    for exponent in np.unique(exponents):
        chosen = exponents == exponent
        shared[chosen] = shapely.area(
            shapely.intersection(
                first[chosen],
                second[chosen],
                grid_size=float(np.ldexp(1.0, int(exponent) - _OVERLAP_GRID_BITS)),
            )
        )
    return shared


# The 8 ways to list one quadrilateral: 4 start corners, 2 directions.
_LISTINGS = np.concatenate(
    (
        (np.arange(4)[:, None] + np.arange(4)[None, :]) % 4,
        (np.arange(4)[:, None] - np.arange(4)[None, :]) % 4,
    )
)


def _canonical_listing(boxes: np.ndarray) -> np.ndarray:
    """List every box from one fixed corner in one fixed direction.

    Of the 8 listings of a box (4 start corners, 2 directions) the result is
    the one whose 8 flattened coordinates ``x0, y0, ..., x3, y3`` come first in
    lexicographic order. So all 8 listings of one footprint give the same
    array, bit for bit (a negative zero becomes a positive zero).

    Returns:
        Array ``(N, 8)``. A box with a NaN coordinate keeps its own listing.
    """
    count = len(boxes)
    listings = boxes[:, _LISTINGS].reshape(count, 8, 8)
    smallest = np.ones((count, 8), dtype=bool)
    # NaN compares as False: such a box ends with no listing selected, and
    # `argmax` then picks its first one, the listing it came in.
    with np.errstate(invalid="ignore"):
        for coordinate in range(8):
            values = np.where(smallest, listings[:, :, coordinate], np.inf)
            smallest &= values == values.min(axis=1, keepdims=True)
    return listings[np.arange(count), smallest.argmax(axis=1)] + 0.0


def _footprints(boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the canonical listing, one polygon and its area per box.

    For ``oriented_iou``. The polygon and the area are built from the canonical
    listing, so they do not depend on how the caller listed the corners.

    Returns:
        ``(listings, polygons, areas)``; ``listings`` has shape ``(N, 8)``. A
        box without a measurable footprint (see ``oriented_iou``) has ``None``
        and an area of 0.0.
    """
    import shapely

    listed = _canonical_listing(boxes)
    polygons = np.full(len(boxes), None, dtype=object)
    areas = np.zeros(len(boxes), dtype=np.float64)
    # NaN and infinity fail this comparison too.
    with np.errstate(invalid="ignore"):
        in_range = np.abs(boxes).max(axis=(1, 2)) <= _LARGEST_OVERLAP_COORDINATE
    if not in_range.any():
        return listed, polygons, areas
    corners = listed[in_range].reshape(-1, 4, 2)
    built = shapely.polygons(corners)
    measured = shapely.area(built)
    # A thinner box cannot be measured to 1e-6 on the precision grid of
    # `_shared_areas`; see the thin-box rule in `oriented_iou`.
    longest_edge = np.linalg.norm(
        np.roll(corners, -1, axis=1) - corners, axis=2
    ).max(axis=1)
    thinnest_area = (
        _THIN_BOX_EPSILONS
        * np.finfo(np.float64).eps
        * np.abs(corners).max(axis=(1, 2))
        * longest_edge
    )
    # An outline that crosses or touches itself is not a valid polygon, and
    # GEOS can raise when it intersects one.
    usable = (
        shapely.is_valid(built)
        & (measured >= _SMALLEST_OVERLAP_AREA)
        & (quad_area(corners) >= thinnest_area)
    )
    polygons[in_range] = np.where(usable, built, None)
    areas[in_range] = np.where(usable, measured, 0.0)
    return listed, polygons, areas


def corners_to_masks(corners: Any, image_hw: Tuple[int, int]) -> sv.CompactMask:
    """Rasterise each box into a mask of the image.

    Mask ``i`` equals ``sv.polygon_to_mask(corners[i], (width, height))``: corner
    coordinates are truncated towards zero and the outline pixels are included,
    which is also where ``sv.OrientedBoxAnnotator`` draws. Parts outside the
    image are dropped.

    Memory: every box is rasterised only inside its own clipped bounds and stored
    run-length encoded in an ``sv.CompactMask``, so building N masks never
    allocates N full frames. The result can be assigned to ``sv.Detections.mask``.
    Reading ``masks.crop(i)`` with ``masks.offsets[i]`` stays box-sized. Reading
    ``masks[i]`` or iterating builds one full ``(height, width)`` array at a
    time. ``masks.to_dense()`` and ``np.asarray(masks)`` build all N frames.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``; coordinates must fit in ``int32``.
        image_hw: ``(height, width)`` of the image, both positive.

    Returns:
        An ``sv.CompactMask`` with N masks for an image of ``image_hw``.

    Raises:
        ValueError: If ``image_hw`` is not a pair of positive integers (Python
            or NumPy integers; a float is rejected, also a whole one). A value
            that is not a sequence, such as one number or ``None``, is rejected
            the same way.
    """
    try:
        image_hw = tuple(image_hw)
    except TypeError:
        raise ValueError(
            f"`image_hw` must be a pair of positive integers; got {image_hw}."
        ) from None
    if len(image_hw) != 2 or any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value <= 0
        for value in image_hw
    ):
        raise ValueError(
            f"`image_hw` must be a pair of positive integers; got {image_hw}."
        )
    height, width = (int(value) for value in image_hw)
    corners = _as_corners(corners)
    if not len(corners):
        return sv.CompactMask.from_dense(
            np.zeros((0, 1, 1), dtype=bool),
            np.empty((0, 4), dtype=np.float64),
            image_shape=(height, width),
        )
    masks = []
    for polygon in corners:
        region = None
        if np.isfinite(polygon).all() and np.abs(polygon).max() <= _INT32_LIMIT:
            # Truncating here keeps the result identical to a full-frame
            # sv.polygon_to_mask call: a whole-pixel shift of integers is exact.
            vertices = polygon.astype(np.int32)
            x1, y1 = np.maximum(vertices.min(axis=0), 0)
            x2 = min(int(vertices[:, 0].max()), width - 1)
            y2 = min(int(vertices[:, 1].max()), height - 1)
            if x1 <= x2 and y1 <= y2:
                region = (int(x1), int(y1), x2 - int(x1) + 1, y2 - int(y1) + 1)
        if region is None:
            # CompactMask stores a mask with no pixels as a 1x1 all-False crop.
            x1, y1, region_width, region_height = 0, 0, 1, 1
            crop = np.zeros((1, 1), dtype=bool)
        else:
            x1, y1, region_width, region_height = region
            crop = sv.polygon_to_mask(
                vertices - np.array([x1, y1], dtype=np.int32),
                resolution_wh=(region_width, region_height),
            ).astype(bool)
        masks.append(
            sv.CompactMask.from_dense(
                crop[None],
                np.array([[0, 0, region_width - 1, region_height - 1]]),
                image_shape=(region_height, region_width),
            ).with_offset(x1, y1, new_image_shape=(height, width))
        )
    return sv.CompactMask.merge(masks)


def grow_obb(corners: Any, dw: Any, dh: Any) -> np.ndarray:
    """Grow or shrink each box along its own axes, keeping centre and angle.

    A rectangle with sides ``w`` (front axis) and ``h`` becomes a rectangle with
    sides ``w + dw`` and ``h + dh`` around the same centre and at the same angle.
    Corner order is kept. A side never becomes negative: it stops at zero.

    Every corner is moved by its share of the growth: half of ``dw`` along the
    front axis and half of ``dh`` along the side axis, away from the centre.
    The corner is not rebuilt from the centre. So a growth of zero on both axes
    returns the input coordinates bit for bit (in a new array), a growth of
    zero on one axis moves the corners along the other axis only, and an
    upright box with whole-number corners grown by an even whole number has
    whole-number corners again, exactly.

    A side that stops at zero collapses exactly:

    * width at zero: corners 0 and 1 become one point (the mean of the two grown
      corners), and so do corners 3 and 2;
    * height at zero: corners 0 and 3 become one point, and so do corners 1 and
      2;
    * both at zero: all four corners equal the centre.

    The paired corners are then bit-for-bit equal, ``quad_area`` of the box is
    exactly 0.0 and ``serialise_native_obb`` rejects it, at any angle. The same
    rule applies to a quadrilateral.

    A side is at zero when what is left of it, ``w + dw``, is not longer than
    ``1e-12 * w + 8 * eps * m``. ``eps`` is the ``float64`` epsilon (2.2e-16)
    and ``m`` is the largest absolute coordinate of that box. The same rule
    applies to the height. The reason: the side is measured from the corners in
    ``float64``, and the measured length is off by up to 1.2 ``eps`` times
    ``m`` (measured on 60,000 random boxes). The measured width of a turned
    120 px box can be 120.00000000000003, and a 0.5 px wide box at coordinate
    8,000 measures 0.5 plus 9e-13. Without the allowance, shrinking by the
    exact side would leave a sliver with a positive area. The allowance grows
    with the coordinates: it is about 1.4e-11 px at coordinate 8,000. A side
    left shorter than the allowance collapses too. A side left longer is kept
    as it is, however short.

    A non-rectangular quadrilateral is scaled about its centroid (the mean of its
    corners) instead. Its front axis is the mean of the edges
    ``corner0 -> corner1`` and ``corner3 -> corner2``; its side axis is the mean
    of ``corner0 -> corner3`` and ``corner1 -> corner2``. ``W`` and ``H`` are the
    lengths of these two mean vectors: the distances between the midpoints of
    opposite edges. Every corner offset from the centroid is split along the two
    axes; the front part is scaled by ``(W + dw) / W`` and the side part by
    ``(H + dh) / H``. So ``W`` grows by exactly ``dw`` and ``H`` by exactly
    ``dh``. For a parallelogram these are its side lengths. For a rectangle the
    two rules are the same rule, so there is no tolerance-dependent switch.

    A box is returned unchanged when it cannot be grown along two axes: any of
    its four edges has zero length (two consecutive corners coincide), its two
    axes are parallel, or a corner, ``dw`` or ``dh`` is not finite.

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
    if not count:
        return corners.copy()
    # Non-finite rows are returned unchanged; keep their arithmetic quiet.
    with np.errstate(all="ignore"):
        center = corners.mean(axis=1)
        front = (corners[:, 1] - corners[:, 0] + corners[:, 2] - corners[:, 3]) / 2
        side = (corners[:, 3] - corners[:, 0] + corners[:, 2] - corners[:, 1]) / 2
        width = np.linalg.norm(front, axis=1)
        height = np.linalg.norm(side, axis=1)
        cross = front[:, 0] * side[:, 1] - front[:, 1] * side[:, 0]
        edges = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
        valid = (
            np.isfinite(corners).all(axis=(1, 2))
            & np.isfinite(dw)
            & np.isfinite(dh)
            & (edges > 0).all(axis=1)
            & (width > 0)
            & (height > 0)
            & (np.abs(cross) > 1e-12 * width * height)
        )
        row = valid[:, None]
        center = np.where(row, center, 0.0)
        front = np.where(row, front, [1.0, 0.0])
        side = np.where(row, side, [0.0, 1.0])
        width = np.where(valid, width, 1.0)
        height = np.where(valid, height, 1.0)
        cross = np.where(valid, cross, 1.0)
        offsets = np.where(valid[:, None, None], corners, 0.0) - center[:, None, :]
        # What is left of a side counts as zero when it is rounding error. The
        # error of a measured side grows with the coordinates it comes from.
        largest_coordinate = np.where(valid, np.abs(corners).max(axis=(1, 2)), 0.0)
        coordinate_error = (
            _COLLAPSED_SIDE_COORDINATE_EPSILONS
            * np.finfo(np.float64).eps
            * largest_coordinate
        )
        growth_front = np.where(valid, dw, 0.0)
        growth_side = np.where(valid, dh, 0.0)
        no_width = ~(
            width + growth_front > _COLLAPSED_SIDE_TOLERANCE * width + coordinate_error
        )
        no_height = ~(
            height + growth_side
            > _COLLAPSED_SIDE_TOLERANCE * height + coordinate_error
        )
        # A side that stops at zero loses exactly its own length.
        growth_front = np.where(no_width, -width, growth_front)
        growth_side = np.where(no_height, -height, growth_side)
        # Coordinates of each corner in the (front, side) basis of its own box:
        # plus or minus one half for a rectangle or a parallelogram.
        along_front = (
            offsets[..., 0] * side[:, None, 1] - offsets[..., 1] * side[:, None, 0]
        ) / cross[:, None]
        along_side = (
            front[:, None, 0] * offsets[..., 1] - front[:, None, 1] * offsets[..., 0]
        ) / cross[:, None]
        # Every corner moves by its share of the growth along each axis. The
        # corner itself is not rebuilt from the centre, so a growth of zero
        # leaves it as it is, and whole numbers stay whole numbers.
        unit_front = (front / width[:, None])[:, None, :]
        unit_side = (side / height[:, None])[:, None, :]
        displacement = (growth_front[:, None] * along_front)[..., None] * unit_front
        displacement += (growth_side[:, None] * along_side)[..., None] * unit_side
        placed = np.where(valid[:, None, None], corners, 0.0)
        # Adding a zero would still turn a coordinate of -0.0 into +0.0.
        grown = np.where(displacement == 0.0, placed, placed + displacement)
        # Every corner is moved on its own, so the two corners of a collapsed
        # pair would differ by rounding and leave a box with a tiny positive
        # area. Give both corners of such a pair one value.
        no_width, no_height = no_width[:, None, None], no_height[:, None, None]
        without_width = (grown[:, [0, 0, 2, 2]] + grown[:, [1, 1, 3, 3]]) / 2
        without_height = (grown[:, [0, 1, 1, 0]] + grown[:, [3, 2, 2, 3]]) / 2
        grown = np.where(no_width, without_width, grown)
        grown = np.where(no_height, without_height, grown)
        grown = np.where(no_width & no_height, center[:, None, :], grown)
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
    count = len(corners)
    shift = np.stack(
        (_per_box(dx, count, name="dx"), _per_box(dy, count, name="dy")), axis=1
    )
    return corners + shift[:, None, :]


def min_area_obb(corners_stack: Any) -> np.ndarray:
    """Fit the smallest rotated rectangle around a group of boxes.

    The orientation is the best of a few candidate directions. The first
    candidate is the angle ``cv2.minAreaRect`` returns. It is computed in
    ``float32``, so for a thin, long box it is slightly off: a 4000 x 1 px
    rectangle got a result 1.0005 px wide. The smallest rectangle around a set
    of points always has a side along an edge of their convex hull, so every
    hull edge is one more candidate: ``cv2.convexHull`` (public) picks the hull
    points, and each edge direction is computed from the ``float64`` points.
    For every candidate the extents along it and along its normal are measured
    in ``float64``; the candidate with the smallest area wins, and a later
    candidate replaces an earlier one only when its area is strictly smaller.
    Because the extents are measured on all points, every input point lies
    inside the result.

    Accuracy for one rectangle, alone or repeated: the area of the result is
    within 1e-9 relative of ``width * height`` when the short side is at least
    1e-4 of the long side. This holds in the measured range: 5,000 random
    rectangles per ratio, long side 50 to 5,000 px, centre within 8,000 px of
    the origin, any turn. A thinner rectangle gets a larger error, for two
    reasons, measured in the same range:

    * the ``float64`` rounding of the corners grows relative to the short side.
      The worst relative error stayed below 2e-10 at a ratio of 1e-4, 2e-9 at
      1e-5, 2e-8 at 1e-6 and 2e-7 at 1e-7. The edges of the stored corners,
      measured without ``float32``, give errors of the same size;
    * the hull points are picked in ``float32``. At a ratio of 3e-8 and below
      the two corners of a short side can merge there and the hull can shrink
      to two points (76 of 5,000 rectangles at 3e-8, none at 1e-7). When the
      two points are opposite corners, the diagonal is the only hull edge and
      the area of the result is up to twice the true area. A 5,000 px long
      rectangle at a ratio of 3e-8 is 0.00015 px thick.

    A point and collinear points are handled first, in ``float64`` and without
    ``cv2.minAreaRect`` (its ``float32`` angle would give a line a small positive
    area). The points count as collinear when none of them lies farther from the
    line through the two extreme points than 1e-9 times the distance between
    those two points. The result is then ``[a, b, b, a]`` built from the two
    extreme points themselves, with ``a -> b`` following the rules below, so its
    ``quad_area`` is exactly 0.0. When all points coincide, the result is that
    point four times.

    Corner order of the result is fixed, because ``cv2.minAreaRect`` does not
    keep one across OpenCV versions:

    * the longer side is the width, so ``corner0 -> corner1`` runs along it;
    * that edge points right (``dx > 0``), or straight down when it is vertical,
      so ``obb_angle`` of the result lies in ``(-pi/2, pi/2]``;
    * when both sides are equal within 1e-9 relative, the direction closer to the
      x axis is the width;
    * corners continue clockwise on screen: ``corner1 -> corner2`` is the front
      direction turned by +90 degrees.

    The result has no notion of a front of its own: a caller that keeps a
    ``heading`` flag for it must decide that separately.

    Args:
        corners_stack: The members, of shape ``(M, 4, 2)`` with ``M >= 1``, or
            any ``(K, 2)`` array of points with ``K >= 1``.

    Returns:
        One rectangle of shape ``(4, 2)``.

    Raises:
        ValueError: If there are no points, a coordinate is not finite, or the
            shape is neither ``(M, 4, 2)`` nor ``(K, 2)``.
    """
    points = _host_float64(corners_stack)
    if points.size == 0:
        raise ValueError("`corners_stack` must hold at least one point.")
    if points.ndim not in (2, 3) or points.shape[-1] != 2:
        raise ValueError(
            "`corners_stack` must have shape (M, 4, 2) or (K, 2); "
            f"got {points.shape}."
        )
    if points.ndim == 3 and points.shape[1] != 4:
        raise ValueError(
            "`corners_stack` must have shape (M, 4, 2) or (K, 2); "
            f"got {points.shape}."
        )
    points = points.reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("`corners_stack` must hold finite coordinates.")
    collapsed = _collapsed_rectangle(points)
    if collapsed is not None:
        return collapsed
    origin = points.mean(axis=0)
    local = points - origin
    first = _rightward_axis(_smallest_area_direction(local))
    second = _rightward_axis(np.array([-first[1], first[0]]))
    first_length, second_length = np.ptp(local @ first), np.ptp(local @ second)
    if abs(first_length - second_length) <= 1e-9 * max(first_length, second_length):
        first_angle = np.arctan2(first[1], first[0])
        second_angle = np.arctan2(second[1], second[0])
        if abs(abs(first_angle) - abs(second_angle)) <= 1e-9:
            # A square at 45 degrees: take the direction pointing down-right.
            front = first if first_angle >= second_angle else second
        else:
            front = first if abs(first_angle) < abs(second_angle) else second
    else:
        front = first if first_length > second_length else second
    side = np.array([-front[1], front[0]])
    along_front, along_side = local @ front, local @ side
    low_front, high_front = along_front.min(), along_front.max()
    low_side, high_side = along_side.min(), along_side.max()
    return origin + np.array(
        [
            low_front * front + low_side * side,
            high_front * front + low_side * side,
            high_front * front + high_side * side,
            low_front * front + high_side * side,
        ]
    )


def _smallest_area_direction(local: np.ndarray) -> np.ndarray:
    """Pick the unit direction along which the bounding rectangle is smallest.

    Candidates: the ``cv2.minAreaRect`` angle, then one direction per edge of
    the convex hull. See ``min_area_obb``.
    """
    # OpenCV works in float32: centring keeps its precision. It only proposes
    # directions and hull points; all lengths below are measured in float64.
    # A short side of 3e-8 of the long side or less can merge in float32: the
    # hull can then hold only a diagonal, and the area is up to twice too large.
    local32 = local.astype(np.float32)
    angle = np.deg2rad(cv2.minAreaRect(local32)[2])
    candidates = [np.array([np.cos(angle), np.sin(angle)])]
    hull = local[cv2.convexHull(local32, returnPoints=False).reshape(-1)]
    edges = np.roll(hull, -1, axis=0) - hull
    for edge, length in zip(edges, np.hypot(edges[:, 0], edges[:, 1])):
        if length > 0:
            candidates.append(edge / length)
    best, best_area = candidates[0], None
    # Coordinates too large to multiply give inf or NaN: the first one stays.
    with np.errstate(over="ignore", invalid="ignore"):
        for direction in candidates:
            normal = np.array([-direction[1], direction[0]])
            area = np.ptp(local @ direction) * np.ptp(local @ normal)
            if best_area is None:
                best_area = area
            elif area < best_area:
                best, best_area = direction, area
    return best


def _collapsed_rectangle(points: np.ndarray) -> Optional[np.ndarray]:
    """Build ``[a, b, b, a]`` for a point or collinear points, otherwise ``None``."""
    # The point farthest from any point of a collinear set is one end of it;
    # the point farthest from that end is the other end.
    start = points[np.argmax(np.hypot(*(points - points[0]).T))]
    end = points[np.argmax(np.hypot(*(points - start).T))]
    span = end - start
    length = float(np.hypot(span[0], span[1]))
    if length == 0.0:
        return np.tile(start, (4, 1))
    offsets = points - start
    # Distance of every point from the line through the two ends. Coordinates
    # too large to multiply are left to the general path.
    with np.errstate(invalid="ignore", over="ignore"):
        distance = np.abs(span[0] * offsets[:, 1] - span[1] * offsets[:, 0]) / length
    if not distance.max() <= _COLLINEAR_RELATIVE_TOLERANCE * length:
        return None
    # The edge a -> b points right, or straight down when it is vertical.
    if span[0] < 0 or (span[0] == 0 and span[1] < 0):
        start, end = end, start
    return np.array([start, end, end, start])


def _rightward_axis(axis: np.ndarray) -> np.ndarray:
    """Flip a unit vector so it points right, or straight down when vertical."""
    x, y = float(axis[0]), float(axis[1])
    if abs(x) < 1e-12:
        return np.array([0.0, 1.0])
    if abs(y) < 1e-12:
        return np.array([1.0, 0.0])
    return np.array([x, y]) if x > 0 else np.array([-x, -y])
