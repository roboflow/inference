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
``quad_area``          ``(N,)``        0.0 for a point or a line; NaN for a box
                                       with a NaN or infinite coordinate
``obb_anchor_points``  ``(N, 2)``      all anchors of a point are that point; NaN
                                       propagates
``oriented_iou``       ``(Na, Nb)``    0.0 for every pair with a zero-area,
                                       non-finite, self-crossing, out-of-range
                                       or thin box (thinner than 7.5e-9 of its
                                       largest absolute coordinate), including
                                       such a box against itself; 0.0 for a pair
                                       whose smaller perimeter is below 8.5e-22
                                       (``2**-70``) of its largest absolute
                                       coordinate
``corners_to_masks``   N masks         the pixels the outline touches (a line or
                                       one pixel); a non-finite box, one with a
                                       coordinate outside the ``int32`` range,
                                       or one whose top lies more than ``2**20``
                                       rows above the image gives an all-False
                                       mask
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
# `corners_to_masks` rasterises a box only when every coordinate fits in int32.
_SMALLEST_INT32 = float(-(2**31))
_LARGEST_INT32 = float(2**31 - 1)
# `corners_to_masks` rasterises a box only when its top is at most this many
# rows above the image (1,048,576). Filling a polygon costs time for every row
# between its top and the top of the image, inside the OpenCV fill behind
# `sv.polygon_to_mask`: 0.5 s for a top at -1e8 and 11.5 s at the smallest
# int32, against 5.6 ms at this limit. Clipping the polygon first would change
# pixels on slanted edges, so a box above the limit is not rasterised. The
# limit is 16 times 65,535 px, the largest side a JPEG image can have. A box
# that reaches far below or beside the image costs nothing extra, so only the
# top is limited.
_MOST_ROWS_ABOVE_IMAGE = float(2**20)
# `oriented_iou` handles the rows of its first argument in blocks of
# `max(1, _OVERLAP_PAIRS_PER_CHUNK // Nb)` rows. Besides the `(Na, Nb)` result
# and what it keeps per box (`Na + Nb` polygons and listings), its working
# memory is bounded by `max(_OVERLAP_PAIRS_PER_CHUNK, Nb)` pairs: the
# candidate mask, the pair indices and the intersections of one block.
_OVERLAP_PAIRS_PER_CHUNK = 65536
# `oriented_iou` measures a box only within these limits; see its docstring.
_LARGEST_OVERLAP_COORDINATE = 1e75
_SMALLEST_OVERLAP_AREA = 1e-150
# `oriented_iou` intersects every pair twice: plain, and on a grid of 2**-46 to
# 2**-45 of the largest absolute coordinate of the pair; see `_shared_areas`.
# The grid score only checks the plain one. Measured with shapely 2.0.7
# (GEOS 3.11.4): grids of 2**-40, 2**-44, 2**-46 and 2**-48 all removed the
# empty intersections of nearly identical boxes (240,000 pairs each). The grid
# is 128 float64 steps of the coordinate: a coarser one would be less accurate
# for the thinnest boxes, and a finer one was not measured beyond 2**-48.
_OVERLAP_GRID_BITS = 46
# `oriented_iou` returns the plain score of a pair unless the grid contradicts
# it. Three numbers decide; see "Plain score and precision grid" in its
# docstring for the rule and the measurements.
#
# 1. The two scores differ by more than this: the grid score is returned.
#    Measured on 1,099,989 pairs of boxes of similar size with nearly collinear
#    edges, 200,000 of them at the thin-box limit below: the two scores
#    differed by at most 6.7e-6 for the 1,099,085 pairs whose plain score was
#    right, and by at least 0.02 for the 904 pairs whose plain score was wrong.
#    The largest error of a grid score was 6.7e-6.
_PLAIN_SCORE_TOLERANCE = 1e-5
# 2. A score cannot tell when one box is much smaller than the other: a plain
#    intersection that wrongly is the whole smaller box changes the score by
#    less than the tolerance above. So the two shared areas are also compared.
#    Their difference is material when it is more than this part of the area
#    of the smaller box.
_MATERIAL_SHARE_OF_SMALLER_BOX = 1e-5
# 3. A material difference counts against the plain score only when the grid
#    resolves it: it is more than this many grid steps times the perimeter of
#    the box with the smaller perimeter. Rounding the corners to the grid moves
#    every edge by up to half a step, which changes a shared area by up to
#    about one step times that perimeter; a larger difference is not rounding
#    of the grid. Without this condition the grid score would replace correct
#    plain scores of a small box against a box that reaches far away: the grid
#    of such a pair is coarse for the small box.
_RESOLVED_GRID_STEPS = 8.0
# `oriented_iou`: a box has a measurable footprint only when its area is at
# least this many float64 epsilons times its largest absolute coordinate times
# its longest edge: a thickness of 2**-27 (7.5e-9) of the coordinate, one
# eighth of the smallest float32 step there. Measured against exact rational
# arithmetic just above this limit: the largest error was 1.5e-7 for a plain
# score (59,993 nearly identical pairs) and 4.2e-6 for a grid score (66 pairs).
# Among 999,934 copies moved by up to three float64 steps that got their plain
# score, one was off by 1.6e-6 (and 5 by more than 2e-7).
# With 2**23 the plain scores of the same kind of pairs reached 3.7e-7 and the
# grid scores 7.5e-6 (36,000 pairs).
_THIN_BOX_EPSILONS = 2.0**25
# `oriented_iou` does not measure a pair whose smaller perimeter is below this
# part (8.5e-22) of the largest absolute coordinate of the pair: the pair
# scores 0.0. With the thin-box rule above, the exact score of such a pair is
# below 2**-45 (2.8e-14); see "Pairs that are not measured" in the docstring.
# Reason, measured with shapely 2.0.7 (GEOS 3.11.4): the intersection is
# wrong, without an error, for a pair that spans about 30 decades of scale
# (first wrong results at a size ratio of 1e30; none in 64,000 pairs from 1e22
# to 1e29). The rule starts at 1e22: about 7 decades of margin.
_SMALLEST_PAIR_SCALE = 2.0**-70
# Points are collinear when none lies farther from the line through the two
# extreme points than this fraction of the distance between those two points.
_COLLINEAR_RELATIVE_TOLERANCE = 1e-9
# `grow_obb`: a side is at zero when what is left of it is not longer than
# this fraction of its length plus this many float64 epsilons times the largest
# absolute coordinate of the box (the rounding error of the measured side).
_COLLAPSED_SIDE_TOLERANCE = 1e-12
_COLLAPSED_SIDE_COORDINATE_EPSILONS = 8.0
# `min_area_obb`: a coordinate of the result takes the nearest coordinate of
# the input points when the two differ by at most this many float64 epsilons
# times the largest absolute input coordinate. The corners are rebuilt as
# `origin + extent * direction`, which rounds. Measured on 200,000 rectangles
# (alone or repeated up to 5 times, long side 1 to 5,000 px, short side 1e-4
# to 1 of it, up to 1e7 px from the origin): a rebuilt corner was off by up to
# 2.7 epsilons times the largest coordinate.
_FITTED_CORNER_EPSILONS = 8.0
# `min_area_obb`: a direction with a component below this is taken as the
# exact axis. The first candidate direction comes from the cosine and the sine
# of the `cv2.minAreaRect` angle, and the cosine of 90 degrees is 6.1e-17, not
# 0. Turning a direction by less than 1e-15 rad changes the area of the fitted
# rectangle by at most 1e-15 * (1 / ratio + ratio) relative, with `ratio` the
# short side divided by the long side: 1e-11 at a ratio of 1e-4.
_AXIS_SNAP_TOLERANCE = 1e-15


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
    """Compute the area enclosed by each box.

    The area is half of the cross product of the two diagonals,
    ``corner0 -> corner2`` and ``corner1 -> corner3``. This is the shoelace
    formula of a quadrilateral with its terms collected.

    * All 8 listings of one box (4 start corners, 2 directions) give the same
      value, bit for bit: another listing swaps the two diagonals or flips
      their signs, which changes at most the sign of the cross product.
    * The value does not depend on where the box lies: only differences of
      corners are multiplied.
    * The value is rounded as ``float64`` arithmetic rounds it. A box thinner
      than the rounding of its own coordinates (less than about one ``float64``
      step of its largest coordinate) can get any small area, 0.0 included.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``.

    Returns:
        Array ``(N,)`` of non-negative areas in square pixels, for any simple
        quadrilateral in either winding order. A self-intersecting ("bow-tie")
        quadrilateral gives the absolute difference of its two lobes. A box
        with a NaN or infinite coordinate gives NaN.
    """
    corners = _as_corners(corners)
    # Half of the cross product of the two diagonals: the shoelace formula of a
    # quadrilateral with its terms collected. Only differences of corners are
    # multiplied; products of raw coordinates cancel catastrophically far from
    # the origin (a unit square at 1e8 would give 0.0). Another listing of the
    # same box swaps the diagonals or flips their signs, which changes at most
    # the sign of the cross product, so all 8 listings give the same bits.
    with np.errstate(invalid="ignore", over="ignore"):
        first = corners[:, 2] - corners[:, 0]
        second = corners[:, 3] - corners[:, 1]
        area = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    # An infinite corner would give inf for some listings and NaN for others.
    return np.where(np.isfinite(corners).all(axis=(1, 2)), area, np.nan)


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

    Plain score and precision grid: every pair is intersected twice. Once
    plain, without a precision grid. Once on a grid of its own: a power of two
    between ``2**-46`` and ``2**-45`` of the largest absolute coordinate of its
    two boxes (128 ``float64`` steps at that coordinate; 5.8e-11 px at
    4,000 px). The result is the plain score, bit for bit, unless the grid
    contradicts it. Then the plain intersection failed and the result is the
    grid score. The grid contradicts the plain score in two cases:

    * the two scores differ by more than 1e-5;
    * the two shared areas differ by an amount that is both material and
      resolved. Material: more than 1e-5 of the area of the smaller box of
      the pair. Resolved: more than 8 grid steps times the perimeter of the
      box with the smaller perimeter.

    The second case is for boxes of very different size. A plain intersection
    that wrongly is one whole small box changes the score by less than 1e-5
    when that box is below 1e-5 of the other one, so the scores cannot tell.
    "Resolved" keeps the grid from overruling what it cannot check. Rounding
    the corners to the grid changes a shared area by up to about one grid step
    times that perimeter. The grid follows the largest coordinate of the pair,
    so for a small box next to a box that reaches far away this rounding is
    more than 1e-5 of the small box. Such a pair keeps its plain score.
    Measured: 400,000 pairs of a small box near the origin and a box reaching
    10 to 1e9 times farther all kept their plain score, whose shared area was
    within 2.7e-9 of the small box. For 115,927 of them the two shared areas
    differed by more than 1e-5 of the small box; there the grid result was the
    wrong one, by up to 17 times the area of the small box.

    The score itself. An ordinary pair gets the plain ``shapely`` score: the
    ``float64`` quotient ``shared / (area A + area B - shared)``. The quotient
    is rounded as ``float64`` arithmetic rounds it, and the score is not
    rounded or snapped afterwards. Measured against the exact score: of
    50,000 upright pairs with whole-number width and shift, 18,595 differed
    from the correctly rounded exact score, by 4 ``float64`` steps at most
    (4.4e-16); 11,888 random rotated pairs were within 1.9e-15. So a pair
    whose exact score equals a threshold can fall on either side of it. Two
    30 px wide rectangles, one moved by 10 px, have an exact score of 0.5;
    they score 0.5 at a height of 10.1, 0.5000000000000001 at 10.03 and
    0.49999999999999994 at 10.07. The block that compares a score with a
    threshold owns that comparison.

    Why the plain score is checked. Measured with shapely 2.0.7 (GEOS 3.11.4),
    the plain intersection of two boxes with nearly collinear edges can fail in
    four ways, without an error:

    * it is empty for two nearly identical boxes. Of 300,000 boxes (long side
      1 to 3,162 px, short side 1e-4 to 1 of it, centred on the origin or
      within 0.3 box lengths of it), 191 had a plain score of 0.0 against a
      copy of themselves moved by one ``float64`` step per coordinate;
    * it is one whole box for two boxes that only abut. Of 100,000 boxes (long
      side 1 to 3,162 px, short side 1e-2 to 1 of it), 613 had a plain score
      above 0.999 against a copy moved by their own thickness, and 1,715 of
      100,000 against a copy moved by their own length. The exact score of
      such a pair is 0.0, or the sliver that rounding leaves (2.2e-16 at most
      in these pairs);
    * it is a part of a box for such pairs: of 100,000 copies moved by the
      thickness and along the length, 30 had a plain score of 0.45 to 1.0;
    * it is the whole smaller box for two boxes of very different size that
      only abut. Boxes against a copy moved by its own thickness or length
      and then thinned to 1e-7 to 1 of it: of 146,437 such pairs, 428 had a
      wrong plain intersection, and for 146 of them the plain score was
      within 1e-5 of the grid score. The exact score of such a pair is 0.0;
      the wrong plain scores were up to 9.9e-6.

    The grid score was right for every one of these pairs. The returned scores
    of 800,000 pairs with nearly collinear edges (the first three layouts
    above and five more: a copy moved along or across its own axes, a box
    inside another one that shares an edge with it, one half of a box, a grown
    box) were all within 7.6e-13 of the exact value. The returned scores of
    263,033 abutting pairs of unequal size (the thinned copies above, copies
    grown 1 to 1e4 times, and thinned copies that are also shortened; at the
    origin and up to 4,000 px away) were all within 2.1e-12 of the exact
    value: 1,178 of them got their grid score, each one for a wrong plain
    intersection, and none scored above 0.0 where the exact score is 0.0.

    Accuracy, measured against exact rational arithmetic on the same
    ``float64`` inputs (``fractions.Fraction``), on nearly identical pairs
    (tiny turn, tiny shift, one to three ``float64`` steps per coordinate,
    another thickness, another listing) with box lengths from 1e-3 to 1e6 px.
    The error grows as a box gets thinner. With ``r`` the thickness of a box
    divided by its largest absolute coordinate, for the pairs that got their
    plain score:

    * ``r`` of 1e-2 or more (a 40 px thick box at 4,000 px): largest error
      4.8e-14 on 52,861 pairs;
    * ``r`` of 1e-5 or more: largest error 5.2e-11 on 171,302 pairs;
    * ``r`` of 1e-7 or more: largest error 4.4e-9 on 249,506 pairs;
    * ``r`` from 7.5e-9 (the thin-box limit below) to 8.2e-9: largest error
      1.5e-7 on 59,993 pairs. Of the 999,934 copies of such boxes, moved by
      up to three ``float64`` steps, that got their plain score, 5 were off by
      more than 2e-7 and one by 1.6e-6 (0.9999983633651855 for an exact
      0.999999992583896).

    For the pairs that got their grid score: largest error 9.2e-9 on 42 pairs
    with ``r`` of 1e-7 or more, and 4.2e-6 on 66 pairs with ``r`` from 7.5e-9
    to 8.2e-9 (the 66 of 1,000,000 copies moved by up to three ``float64``
    steps whose plain intersection was empty).

    So every measured score of two boxes with a footprint was within 1e-5 of
    the exact value. A plain score was within 1e-6, except the one copy at the
    thin-box limit named above (1.6e-6). A box thinner than the limit has no
    measurable footprint.

    Accuracy relative to the smaller box: the shared area that a returned
    score stands for, compared with the exact shared area and divided by the
    area of the smaller box of the pair. A score alone hides an error in a
    small box next to a large one. Measured on 4,994,330 pairs with a
    footprint, in 94 layouts (those named in this docstring, more with nearly
    collinear edges, mixed-scale pairs, and abutting pairs moved 10 to 1e6 box
    lengths away from the origin): at most 1.1e-8 for the 958,395 abutting,
    mixed-scale and far-away pairs, and at most 3.7e-6 overall, reached at the
    thin-box limit. 6,205 pairs got their grid score; the plain shared area of
    every one of them was off by more than 1e-4 of the smaller box, and that
    of no other pair was.

    Boxes without a measurable footprint score 0.0 against every box, themselves
    included:

    * a box with a NaN or infinite coordinate;
    * a box with zero area (a point, a line);
    * a quadrilateral whose outline crosses or touches itself (a "bow-tie"; a
      rectangle listed in a non-consecutive corner order is one);
    * a thin box: its area is below ``2**25 * eps * m * e``, with ``eps`` the
      ``float64`` epsilon (2.2e-16), ``m`` its largest absolute coordinate and
      ``e`` its longest edge. For a long box this is a thickness below 7.5e-9
      of ``m``: 3.0e-5 px for a box that reaches 4,000 px. That is one eighth
      of the smallest ``float32`` step at ``m`` (6.0e-8 of ``m``), so a box
      with ``float32`` corners that is one such step thick has a footprint. A
      1 px square has a footprint up to coordinate 1.3e8 px (``2**27``). The
      rule uses absolute coordinates, not coordinates relative to the box: a
      stored coordinate near ``m`` is already rounded to ``eps * m``. A
      thinner box is not measured, because the error of a grid score grows as
      a box gets thinner: just above this limit it was 6.7e-6 at most
      (200,000 pairs, whichever score was returned);
    * a box outside the range in which the intersection of boxes of one
      size is reliable: a coordinate above 1e75 in absolute value, or an area
      below 1e-150 square pixels. These two limits are per box; a pair has
      one more limit, see "Pairs that are not measured" below. Reason,
      measured with shapely 2.0.7 (GEOS 3.11.4) without a precision grid, on
      up to 7,500 nearly identical or edge-sharing pairs per box size: the
      intersection raised ``GEOSException`` for 3 to 29 pairs at every tested
      size from 1e104 to 1e152 px, and from 1e-160 to 1e-104 px for boxes at
      the origin. It raised for no pair at any tested size from 1e-100 to
      1e100 px. The two limits keep 25 orders of magnitude of margin at each
      end. The two intersections of this function, plain and on the grid,
      raised for none of 4,000 such pairs at each of 11 sizes from 1e-74 to
      5e74 px.

    Pairs that are not measured. Two boxes that each have a footprint score
    0.0, without being intersected, when they are too far apart in scale: the
    smaller of their two perimeters is below ``2**-70`` (8.5e-22) of the
    largest absolute coordinate of the pair. The exact score of such a pair
    is below ``2**-45`` (2.8e-14). Proof, with ``S`` the box with the smaller
    perimeter ``P``, ``B`` the other box and ``m`` that largest coordinate:

    * ``area(S) <= (P / 4)**2``: no quadrilateral has more area per perimeter
      than a square;
    * the thin-box rule gives each box an area of at least ``2**-27`` times
      its own largest coordinate times its own longest edge, and a longest
      edge is at least a quarter of a perimeter. If ``m`` belonged to ``S``,
      ``area(S)`` would be at least ``2**-27 * m * P / 4``, more than
      ``(P / 4)**2``. So ``m`` belongs to ``B``, and
      ``area(B) >= 2**-27 * m * P / 4``;
    * the score is at most ``area(S) / area(B) <= 2**25 * P / m < 2**-45``.

    A box against itself is never such a pair: a box with a footprint has a
    perimeter of at least ``2**-25`` of its largest coordinate.

    Reason: measured with shapely 2.0.7 (GEOS 3.11.4), the intersection is
    wrong, without an error, for a pair that spans about 30 decades of scale.
    The grid cannot check it there, and the ``relate`` predicate of GEOS is
    wrong for such a pair too. Measured against exact rational arithmetic on
    8,000 pairs per decade of ``k``: a box 1 to 10 px long at the origin and
    a box ``10**k`` times longer whose long edge passes through it. With
    this rule switched off, no returned shared area was off by more than
    1e-4 of the smaller box for ``k`` from 22 to 29 (64,000 pairs; worst
    1.1e-9, at 29). 6 were off at ``k = 30``, 90 at 31, 740 at 32 and 2,887
    at 33. At 33, 285 pairs that share nothing scored above 0.0: a box with
    corners at 1e33 px and a 2 px box beside it scored 5e-67. With the rule
    (``k`` from 18 to 40, 184,000 pairs): no pair is removed up to
    ``k = 21``, 7,746 of 8,000 at 22 and every pair from 23 on. The 32,254
    pairs that were measured were all within 4.7e-14 of the smaller box, no
    pair that shares nothing scored above 0.0, and the largest exact score
    of a removed pair was 8.4e-42. So the rule leaves about 7 decades
    between the first removed pairs (1e22) and the first wrong ones (1e30).

    Cost: pairs whose upright bounds do not overlap are never intersected, so
    they cost only the comparison of the bounds. Neither are the pairs that
    are not measured. Every other pair is intersected twice. Boxes that touch
    only along an edge or at a corner share no area and score 0.0. Working
    memory besides the result: see ``_OVERLAP_PAIRS_PER_CHUNK``.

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
    perimeters_a, perimeters_b = _perimeters(listed_a), _perimeters(listed_b)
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
        # A pair that is out of scale is not measured and keeps its 0.0; see
        # "Pairs that are not measured" in the docstring. Both terms are the
        # same for (A, B) and (B, A) and for every listing of a box.
        in_scale = ~(
            np.minimum(perimeters_a[rows], perimeters_b[columns])
            < _SMALLEST_PAIR_SCALE * np.maximum(largest_a[rows], largest_b[columns])
        )
        rows, columns = rows[in_scale], columns[in_scale]
        if not len(rows):
            continue
        first, second = listed_a[rows], listed_b[columns]
        # One fixed order per pair of boxes: the box with the smaller value at
        # the first coordinate where the two canonical listings differ goes
        # first. The pair (A, B) and the pair (B, A) are then intersected by
        # the same call.
        differs = first != second
        position = differs.argmax(axis=1)
        pair = np.arange(len(rows))
        swapped = first[pair, position] > second[pair, position]
        plain, on_the_grid, grid_step = _shared_areas(
            np.where(swapped, regions_b[columns], regions_a[rows]),
            np.where(swapped, regions_a[rows], regions_b[columns]),
            np.maximum(largest_a[rows], largest_b[columns]),
        )
        # Adding two numbers does not depend on their order. Both areas are
        # positive and a shared area exceeds neither by more than rounding,
        # so the union is positive.
        covered = areas_a[rows] + areas_b[columns]
        scores = np.clip(plain / (covered - plain), 0.0, 1.0)
        checked = np.clip(on_the_grid / (covered - on_the_grid), 0.0, 1.0)
        # The plain score stands unless the grid contradicts it: the two
        # scores differ by more than the tolerance, or the two shared areas
        # differ by an amount that matters for the smaller box (material) and
        # that is more than rounding to the grid can cause (resolved). Then
        # the plain intersection failed (see the docstring) and the grid score
        # is the result. Every term is the same for (A, B) and (B, A).
        difference = np.abs(plain - on_the_grid)
        material = difference > _MATERIAL_SHARE_OF_SMALLER_BOX * np.minimum(
            areas_a[rows], areas_b[columns]
        )
        resolved = difference > _RESOLVED_GRID_STEPS * grid_step * np.minimum(
            perimeters_a[rows], perimeters_b[columns]
        )
        confirmed = (np.abs(scores - checked) <= _PLAIN_SCORE_TOLERANCE) & ~(
            material & resolved
        )
        scores = np.where(confirmed, scores, checked)
        # Equal footprints: exactly 1.0, not 1.0 minus a rounding error.
        scores[~differs.any(axis=1)] = 1.0
        overlaps[rows, columns] = scores
    return overlaps


def _shared_areas(
    first: np.ndarray, second: np.ndarray, largest_coordinate: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure the area each pair of polygons shares: plain and on a grid.

    The plain intersection, without a precision grid, is the ``shapely``
    result that ``oriented_iou`` returns for an ordinary pair. It can fail
    without an error for boxes with nearly collinear edges (empty for nearly
    identical boxes, a whole box for boxes that only abut; see ``oriented_iou``
    for the measurements), so every pair is also intersected on a grid of its
    own: a power of two between ``2**-46`` and ``2**-45`` of the largest
    absolute coordinate of its two boxes (128 steps of ``float64`` at that
    coordinate). The grid is chosen from the pair alone, so the result does
    not depend on the other pairs. ``shapely.intersection`` takes one grid per
    call, so pairs are grouped by grid. GEOS errors are not caught.

    Args:
        first: Polygons, one per pair.
        second: Polygons, one per pair.
        largest_coordinate: The largest absolute coordinate of each pair.

    Returns:
        ``(plain, on_the_grid, grid_step)``: the two shared areas and the grid
        step of each pair, one value per pair each.
    """
    import shapely

    plain = shapely.area(shapely.intersection(first, second))
    # largest == mantissa * 2**exponent with the mantissa in [0.5, 1).
    grid_step = np.ldexp(1.0, np.frexp(largest_coordinate)[1] - _OVERLAP_GRID_BITS)
    on_the_grid = np.empty(len(first), dtype=np.float64)
    for step in np.unique(grid_step):
        chosen = grid_step == step
        on_the_grid[chosen] = shapely.area(
            shapely.intersection(first[chosen], second[chosen], grid_size=float(step))
        )
    return plain, on_the_grid, grid_step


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


def _perimeters(listed: np.ndarray) -> np.ndarray:
    """Add up the four edge lengths of every canonical listing ``(N, 8)``.

    For ``oriented_iou``. The edges are added in the order of the canonical
    listing, so all 8 listings of one footprint give the same bits. A box with
    a non-finite coordinate gives NaN or infinity; such a box is in no
    candidate pair.
    """
    corners = listed.reshape(-1, 4, 2)
    with np.errstate(invalid="ignore", over="ignore"):
        edges = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
        return edges.sum(axis=1)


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
    # A thinner box is not measured; see the thin-box rule in `oriented_iou`.
    longest_edge = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2).max(
        axis=1
    )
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

    Boxes far above the image: a box whose smallest y is below ``-2**20``
    (1,048,576 rows above the image) is not rasterised and gets an all-False
    mask, the result a box outside the ``int32`` range gets. The reason is
    time. Filling a polygon costs time for every row between its top and the
    top of the image, in ``sv.polygon_to_mask`` (the fill runs inside OpenCV):
    measured for one box, less than 0.001 s for a top at -100 px, 0.5 s at
    -1e8 px and 11.5 s at the smallest ``int32``. With the limit one box costs
    5.6 ms at most (measured at a top of exactly ``-2**20``). Clipping the
    polygon before the fill is not an option: it changes pixels on slanted
    edges. The limit is 16 times 65,535 px, the largest side a JPEG image can
    have. Only the top is limited: a box that reaches far below or beside the
    image costs nothing extra and is rasterised.

    Args:
        corners: Boxes of shape ``(N, 4, 2)``. A box is rasterised when every
            coordinate lies within ``[-2**31, 2**31 - 1]`` (the ``int32``
            range, both ends included) and its smallest y is at least
            ``-2**20``; any other box gets an all-False mask.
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
        if (
            np.isfinite(polygon).all()
            and polygon.min() >= _SMALLEST_INT32
            and polygon.max() <= _LARGEST_INT32
            and polygon[:, 1].min() >= -_MOST_ROWS_ABOVE_IMAGE
        ):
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
    The corner is not rebuilt from the centre, and the move along an axis is
    ``(share * axis vector) / axis length``: multiplied first, divided last.
    So:

    * a growth of zero on both axes returns the input coordinates bit for bit
      (in a new array), and a growth of zero on one axis moves the corners
      along the other axis only;
    * an upright box with whole-number corners grown by an even whole number
      has whole-number corners again, exactly;
    * a tilted rectangle with whole-number corners gets exact whole-number
      corners when the exact result has them and its side length is a whole
      number. Example: a box along ``(7, 24)``, 25 px long, grown by 100 px
      along that side: each end moves by exactly ``(14, 48)``.

    Limit: the product ``share * axis vector`` exceeds the ``float64`` range
    (1.8e308) when half of the growth times the side length does, which takes
    coordinates and growth near 1e154 and above (a 1e150 px side grown by
    1e160 px). Such a row comes back with infinite or NaN corners. Nothing
    handles this case.

    A side that stops at zero collapses exactly:

    * width at zero: corners 0 and 1 become one point (the mean of the two grown
      corners), and so do corners 3 and 2;
    * height at zero: corners 0 and 3 become one point, and so do corners 1 and
      2;
    * both at zero: all four corners equal the centre.

    The paired corners are then bit-for-bit equal, ``quad_area`` of the box is
    exactly 0.0 and ``serialise_native_obb`` rejects it, at any angle. The same
    rule applies to a quadrilateral.

    Only a side that is shrunk can collapse. A side with zero or positive
    growth is kept, however short it is: a box narrower than the allowance
    below comes back bit for bit from a growth of zero (``-0.0`` counts as
    zero).

    A shrunk side is at zero when what is left of it, ``w + dw``, is not longer
    than ``1e-12 * w + 8 * eps * m``. ``eps`` is the ``float64`` epsilon
    (2.2e-16) and ``m`` is the largest absolute coordinate of that box. The
    same rule applies to the height. The reason: the side is measured from the
    corners in ``float64``, and the measured length is off by up to 1.2 ``eps``
    times ``m`` (measured on 60,000 random boxes). The measured width of a
    turned 120 px box can be 120.00000000000003, and a 0.5 px wide box at
    coordinate 8,000 measures 0.5 plus 9e-13. Without the allowance, shrinking
    by the exact side would leave a sliver with a positive area. The allowance
    grows with the coordinates: it is about 1.4e-11 px at coordinate 8,000. A
    shrunk side left shorter than the allowance collapses too. A side left
    longer is kept as it is, however short.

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
        # Only a side that is shrunk can collapse (-0.0 is not below zero): a
        # growth of zero keeps a side that is shorter than the allowance.
        no_width = (growth_front < 0) & ~(
            width + growth_front > _COLLAPSED_SIDE_TOLERANCE * width + coordinate_error
        )
        no_height = (growth_side < 0) & ~(
            height + growth_side > _COLLAPSED_SIDE_TOLERANCE * height + coordinate_error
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
        # leaves it as it is. The share is multiplied by the axis vector first
        # and divided by the length of that vector last: a product of whole
        # numbers is exact, and a division rounds correctly, so whole numbers
        # stay whole numbers for upright and for tilted boxes. A unit vector
        # (the axis divided by its length first) is already rounded, and
        # `(growth / length) * axis` rounds the ratio.
        displacement = (
            (growth_front[:, None] * along_front)[..., None] * front[:, None, :]
        ) / width[:, None, None]
        displacement += (
            (growth_side[:, None] * along_side)[..., None] * side[:, None, :]
        ) / height[:, None, None]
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
    inside the result, up to the rounding of the corner values.

    A winning direction whose x or y component is below 1e-15 in absolute
    value is taken as the exact axis: the first candidate comes from the
    cosine and the sine of the ``cv2.minAreaRect`` angle, and the cosine of 90
    degrees is 6.1e-17, not 0. This turns the direction by less than 1e-15 rad
    and changes the area of the result by at most
    ``1e-15 * (1 / ratio + ratio)`` relative, with ``ratio`` the short side
    divided by the long side: 1e-11 at a ratio of 1e-4. Any other direction
    is kept as it is, however close to an axis.

    Corner values. A corner is rebuilt as ``origin + extent * direction``,
    which rounds: a corner at 4.0 came back as 3.9999999999999996, and
    ``corners_to_masks`` truncates that to another pixel. So a coordinate of
    the result takes an input value that it equals up to rounding: an input
    value at most ``8 * eps * m`` away, with ``eps`` the ``float64`` epsilon
    (2.2e-16) and ``m`` the largest absolute input coordinate (1.4e-11 px at
    8,000 px). A corner that is that close to an input point in x and in y
    takes both coordinates of that point. Otherwise x and y are handled on
    their own: each takes the nearest x or y of the input points when it is
    that close. Any other coordinate is kept, so sub-pixel geometry is never
    rounded. What this gives:

    * one rectangle, alone or repeated, comes back with its own corner
      values, bit for bit, relisted by the corner-order rule below. Measured:
      all of 200,000 rectangles did (alone or repeated up to 5 times, long
      side 1 to 5,000 px, short side 1e-4 to 1 of it, centred up to 1e7 px
      from the origin); their rebuilt corners were off by up to
      ``2.7 * eps * m`` before this step;
    * boxes with whole-number corners whose smallest rectangle is upright
      give whole-number corners. Measured on 10,290 such groups of two or
      three upright boxes: all did; 1,327 did not before this step;
    * for a group of different boxes a coordinate moves only when it is that
      close to an input value. Measured on 20,000 groups of two random
      boxes: 3,150 results changed, by 8.0e-13 px at most.

    Two limits of the first point:

    * a rectangle within 1e-15 rad of an axis is fitted as the upright
      rectangle around it (the axis rule above), whose corners differ from
      its own by up to 1e-15 times its length. Measured on 48,000 thin and
      ordinary rectangles turned by 1e-16 to 1e-11 rad from an axis: 172 did
      not come back as their own corners. All 172 were centred on the origin
      and turned by 8.9e-16 to 1.1e-15 rad, and their corners moved by
      5.0e-12 px at most;
    * a rectangle whose corners were rounded to ``float32`` is not an exact
      rectangle any more. The result is the slightly larger rectangle around
      it: none of 8,000 such rectangles (1 to 300 px, up to 600 px from the
      origin) came back as itself, and their corners moved by up to 1.2e-7 of
      the largest coordinate. A caller with a single member should keep that
      member instead of fitting it.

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
    * that edge points right (``dx > 0``), or straight down when it is vertical
      (``dx == 0`` and ``dy > 0``). This holds exactly for the returned
      values. ``obb_angle`` of the result lies in ``(-pi/2, pi/2]``, with one
      exception: for an edge that points up and right by less than the
      rounding of the angle (``dx`` below about 1.7e-16 of its length) the
      angle rounds to exactly ``-pi/2``. Measured: 182 of the 48,000
      rectangles next to an axis named above;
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
    fitted = origin + np.array(
        [
            low_front * front + low_side * side,
            high_front * front + low_side * side,
            high_front * front + high_side * side,
            low_front * front + high_side * side,
        ]
    )
    fitted = _with_input_coordinates(fitted, points)
    # The corner-order rule is applied to the returned values: an input corner
    # can lie a rounding error to the other side of a vertical front edge.
    # Starting at the opposite corner turns the front edge around and keeps
    # the direction of the listing.
    front_x, front_y = fitted[1] - fitted[0]
    if front_x < 0 or (front_x == 0 and front_y < 0):
        fitted = fitted[[2, 3, 0, 1]]
    return fitted


def _with_input_coordinates(fitted: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Give a fitted corner the input values it equals up to rounding.

    For ``min_area_obb``. A corner is rebuilt as ``origin + extent *
    direction``, which rounds: a corner at 4.0 can come back as
    3.9999999999999996. "Equal up to rounding" means: not farther apart than
    ``_FITTED_CORNER_EPSILONS`` ``float64`` epsilons times the largest
    absolute input coordinate. Two steps:

    1. for x and for y on their own, a coordinate of the result takes the
       nearest coordinate of the input points when the two are that close;
    2. a corner that is that close to an input point in x and in y takes both
       coordinates of the nearest such point. This overrules step 1, which
       can pick the coordinate of another point: the corners of a rectangle
       turned by 1e-12 rad differ by less than the rounding in one coordinate.

    Any other coordinate is kept.

    Args:
        fitted: The four corners, shape ``(4, 2)``.
        points: The input points, shape ``(K, 2)``.

    Returns:
        A new array ``(4, 2)``.
    """
    result = fitted.copy()
    tolerance = (
        _FITTED_CORNER_EPSILONS * np.finfo(np.float64).eps * np.abs(points).max()
    )
    # Coordinates too large to multiply give corners of inf or NaN: those fail
    # every comparison and are kept.
    with np.errstate(invalid="ignore", over="ignore"):
        for axis in (0, 1):
            known = np.unique(points[:, axis])
            # The two input values around each fitted coordinate.
            position = np.searchsorted(known, fitted[:, axis])
            below = known[np.clip(position - 1, 0, len(known) - 1)]
            above = known[np.clip(position, 0, len(known) - 1)]
            nearest = np.where(
                np.abs(fitted[:, axis] - below) <= np.abs(above - fitted[:, axis]),
                below,
                above,
            )
            close = np.abs(nearest - fitted[:, axis]) <= tolerance
            result[:, axis] = np.where(close, nearest, fitted[:, axis])
        # Distance of every fitted corner to every input point: the larger of
        # the two coordinate differences, shape (4, K).
        distance = np.abs(points[None, :, :] - fitted[:, None, :]).max(axis=2)
        nearest_point = distance.argmin(axis=1)
        is_input_point = distance[np.arange(len(fitted)), nearest_point] <= tolerance
        result[is_input_point] = points[nearest_point[is_input_point]]
    return result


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
    if abs(x) < _AXIS_SNAP_TOLERANCE:
        return np.array([0.0, 1.0])
    if abs(y) < _AXIS_SNAP_TOLERANCE:
        return np.array([1.0, 0.0])
    return np.array([x, y]) if x > 0 else np.array([-x, -y])
