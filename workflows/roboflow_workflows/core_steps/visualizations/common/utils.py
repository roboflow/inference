import copy
import dataclasses
from functools import lru_cache
from typing import Any, List, Optional, Tuple

import numpy as np
import pycocotools.mask as mask_utils
import supervision as sv
from roboflow_workflows.core_steps.common.keypoints import (
    KEYPOINT_PADDING_CLASS_NAME,
    MAX_KEYPOINT_SLOTS,
    MAX_KEYPOINTS_PADDING_CELLS,
)
from roboflow_workflows.execution_engine.constants import RLE_MASK_KEY_IN_SV_DETECTIONS
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.utils.image_encoding import convert_gray_image_to_bgr

UNKNOWN_CLASS_COLOR = sv.Color.GREY
UNKNOWN_CLASS_COLOR_RGB = UNKNOWN_CLASS_COLOR.as_rgb()


class NegativeSafeColorPalette(sv.ColorPalette):
    """Color palette that paints unknown (negative) ids in a fixed gray.

    Supervision's ``ColorPalette.by_idx`` raises on negative indices. Workflow
    parsers keep unmatched VLM labels as ``class_id == -1`` while preserving
    the model's original string in ``class_name``. This palette renders those
    detections in a neutral gray so they stay visible without colliding with a
    real class color.

    Non-negative indices keep the usual wrap-around palette lookup.
    """

    def by_idx(self, idx: int) -> sv.Color:
        """Return the color for ``idx``, or gray when ``idx`` is negative.

        Args:
            idx: Palette index. Negative values (unknown class or pending
                track) map to ``UNKNOWN_CLASS_COLOR``.

        Returns:
            Palette color for a non-negative index, or gray for a negative
            index.

        Raises:
            ValueError: If the palette is empty and ``idx`` is non-negative.
        """
        if idx < 0:
            return UNKNOWN_CLASS_COLOR
        if not self.colors:
            raise ValueError("A color palette must contain at least one color.")
        return self.colors[idx % len(self.colors)]


def ensure_color_image(image: WorkflowImageData) -> WorkflowImageData:
    """Give a single-channel image three equal channels, so it can hold color.

    Args:
        image: Image a block is about to draw on, in either representation.

    Returns:
        ``image`` itself when it already has color. Otherwise a new image in the
        same representation; the input is unchanged.
    """
    if image.is_tensor_materialised():
        if image.tensor_image.shape[0] != 1:
            return image

        color_image = WorkflowImageData.copy_and_replace(
            origin_image_data=image,
            tensor_image=image.tensor_image.expand(3, -1, -1).clone(),
        )
        return color_image

    bgr_image = convert_gray_image_to_bgr(image.numpy_image)
    if bgr_image is image.numpy_image:
        return image

    color_image = WorkflowImageData.copy_and_replace(
        origin_image_data=image, numpy_image=bgr_image
    )
    return color_image


def ensure_dense_masks(detections: sv.Detections) -> sv.Detections:
    """Decode RLE side-channel masks so Supervision annotators can read ``mask``.

    RLE-first blocks return ``mask=None`` with COCO RLE in ``data["rle_mask"]``.
    Returns a shallow copy with ``mask`` set; the input is unchanged.
    """
    if (
        detections.mask is not None
        or RLE_MASK_KEY_IN_SV_DETECTIONS not in detections.data
    ):
        return detections
    detections = copy.copy(detections)
    detections.mask = np.array(
        [
            mask_utils.decode(rle).astype(bool)
            for rle in detections.data[RLE_MASK_KEY_IN_SV_DETECTIONS]
        ]
    )
    return detections


def pad_key_points_to_edges(key_points: sv.KeyPoints, *, edges: Any) -> sv.KeyPoints:
    """Give every instance a slot for each vertex the 1-based ``edges`` name.

    Keypoint arrays end at the last slot any instance fills, so when no instance
    has a skeleton's last vertices, or any vertex at all, an edge to them points
    past the last slot, and supervision's edge annotator fails the run instead of
    skipping the edge. The added slots sit at (0, 0), which the annotator reads as
    a missing vertex.

    Args:
        key_points (sv.KeyPoints): Keypoints an edge annotator is about to draw.
        edges (Any): The annotator's edges, as pairs of 1-based vertex numbers.

    Returns:
        A copy with the added slots, or ``key_points`` itself when the edges fit,
        are not pairs of vertex numbers, or ask for more slots than the keypoint
        slot and padding limits allow.
    """
    try:
        needed = max((int(vertex) for edge in edges for vertex in edge), default=0)
    except (TypeError, ValueError):
        return key_points

    instances, slots = key_points.xy.shape[:2]
    if (
        instances == 0
        or needed <= slots
        or needed > MAX_KEYPOINT_SLOTS
        or instances * needed > MAX_KEYPOINTS_PADDING_CELLS
    ):
        return key_points

    def pad(values: Any) -> Any:
        if not isinstance(values, np.ndarray) or values.shape[:2] != (instances, slots):
            return values

        padding = [(0, 0), (0, needed - slots)] + [(0, 0)] * (values.ndim - 2)
        fill = KEYPOINT_PADDING_CLASS_NAME if values.dtype.kind in "OSU" else 0
        padded = np.pad(values, padding, constant_values=fill)
        return padded

    padded_key_points = dataclasses.replace(
        key_points,
        **{
            field.name: pad(getattr(key_points, field.name))
            for field in dataclasses.fields(key_points)
            if field.name != "data"
        },
        data={name: pad(values) for name, values in key_points.data.items()},
    )
    return padded_key_points


def wrap_color_palette(palette: sv.ColorPalette) -> NegativeSafeColorPalette:
    """Wrap a palette so negative ids resolve to gray instead of raising.

    Args:
        palette: Palette produced by a visualization block's ``getPalette``.

    Returns:
        A ``NegativeSafeColorPalette`` with the same colors. The input is
        returned unchanged when it is already a safe palette.
    """
    if isinstance(palette, NegativeSafeColorPalette):
        return palette
    return NegativeSafeColorPalette(colors=list(palette.colors))


# Palettes with a Matplotlib colormap name that is capitalized, not lower-cased.
_CAPITALIZED_MATPLOTLIB_PALETTES = frozenset(
    {
        "Greys_R",
        "Purples_R",
        "Blues_R",
        "Greens_R",
        "Oranges_R",
        "Reds_R",
        "Wistia",
        "Pastel1",
        "Pastel2",
        "Paired",
        "Accent",
        "Dark2",
        "Set1",
        "Set2",
        "Set3",
    }
)

_NOT_A_SUPERVISION_PALETTE = object()

# Custom colors are workflow input, so the number of distinct palettes a
# process may be asked for is not bounded. The number it keeps is.
COLOR_PALETTE_CACHE_SIZE = 64


def resolve_color_palette(
    color_palette: str,
    palette_size: Any,
    custom_colors: Any,
) -> NegativeSafeColorPalette:
    """Build the palette a colorable visualization block draws with.

    Args:
        color_palette: ``"CUSTOM"``, the name of a supervision palette
            (``"DEFAULT"``, ``"ROBOFLOW"``, ``"LEGACY"``) or
            ``"Matplotlib <colormap>"``.
        palette_size: Number of colors, used for Matplotlib palettes only.
        custom_colors: Colors of a ``"CUSTOM"`` palette, in any format
            ``str_to_color`` accepts.

    Returns:
        The palette, wrapped so negative ids are painted gray.
    """
    if color_palette == "CUSTOM":
        palette = sv.ColorPalette(
            colors=[str_to_color(color) for color in custom_colors]
        )
    else:
        # read the attribute once: supervision builds its named palettes anew
        # on every access, so ``hasattr`` followed by ``getattr`` builds two
        palette = getattr(sv.ColorPalette, color_palette, _NOT_A_SUPERVISION_PALETTE)

        if palette is _NOT_A_SUPERVISION_PALETTE:
            palette_name = color_palette.replace("Matplotlib ", "")

            if palette_name in _CAPITALIZED_MATPLOTLIB_PALETTES:
                palette_name = palette_name.capitalize()
            else:
                palette_name = palette_name.lower()

            palette = sv.ColorPalette.from_matplotlib(palette_name, int(palette_size))
    wrapped_palette = wrap_color_palette(palette)

    return wrapped_palette


@lru_cache(maxsize=COLOR_PALETTE_CACHE_SIZE)
def _resolved_palette_colors(
    color_palette: str,
    palette_size: Any,
    custom_colors: Optional[Tuple[Any, ...]],
) -> Tuple[sv.Color, ...]:
    palette = resolve_color_palette(color_palette, palette_size, custom_colors)

    return tuple(palette.colors)


def get_color_palette(
    color_palette: str,
    palette_size: Any,
    custom_colors: Any,
) -> NegativeSafeColorPalette:
    """Return the palette for these settings, resolving it only the first time.

    Supervision builds ``sv.ColorPalette.DEFAULT`` (and ``ROBOFLOW``, ``LEGACY``)
    from hex strings on every access, and blocks ask for their palette on every
    frame. The resolved colors are kept per
    ``(color_palette, palette_size, custom_colors)``, for the most recently used
    ``COLOR_PALETTE_CACHE_SIZE`` combinations. Failed resolutions are not kept.

    Every call returns a new palette object with its own list of colors, so a
    caller that edits the palette it got does not change what later calls
    return. The ``sv.Color`` objects in it are shared: treat them as read-only.

    Args:
        color_palette: See ``resolve_color_palette``.
        palette_size: See ``resolve_color_palette``.
        custom_colors: See ``resolve_color_palette``.

    Returns:
        The same palette ``resolve_color_palette`` returns for these arguments.
    """
    try:
        key = (
            color_palette,
            palette_size,
            tuple(custom_colors) if custom_colors is not None else None,
        )
        hash(key)
    except TypeError:
        # arguments that cannot be a cache key: resolve them as before
        palette = resolve_color_palette(color_palette, palette_size, custom_colors)

        return palette

    colors: List[sv.Color] = list(_resolved_palette_colors(*key))

    return NegativeSafeColorPalette(colors=colors)


def str_to_color(color: str) -> sv.Color:
    if color.startswith("#"):
        return sv.Color.from_hex(color)
    elif color.startswith("rgb"):
        r, g, b = map(int, color[4:-1].split(","))
        return sv.Color.from_rgb_tuple((r, g, b))
    elif color.startswith("bgr"):
        b, g, r = map(int, color[4:-1].split(","))
        return sv.Color.from_bgr_tuple((b, g, r))
    elif hasattr(sv.Color, color.upper()):
        return getattr(sv.Color, color.upper())
    else:
        raise ValueError(
            f"Invalid text color: {color}; valid formats are #RRGGBB, rgb(R, G, B), bgr(B, G, R), or a valid color name (like WHITE, BLACK, or BLUE)."
        )
