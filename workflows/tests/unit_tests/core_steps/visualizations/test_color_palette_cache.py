"""Colorable visualization blocks resolve a palette once, not on every frame.

`sv.ColorPalette.DEFAULT` (and `ROBOFLOW`, `LEGACY`) are class properties that
parse their hex colors again on every access, and the tensor-native Bounding
Box and Label blocks ask for the palette on every frame. `getPalette` now keeps
the resolved colors per `(color_palette, palette_size, custom_colors)`.
"""

import threading
from typing import List, Type
from unittest import mock

import pytest
import supervision as sv
from roboflow_workflows.core_steps.visualizations.common import (
    base_colorable,
    base_colorable_tensor,
)
from roboflow_workflows.core_steps.visualizations.common import utils as common_utils
from roboflow_workflows.core_steps.visualizations.common.utils import (
    COLOR_PALETTE_CACHE_SIZE,
    UNKNOWN_CLASS_COLOR,
    NegativeSafeColorPalette,
    get_color_palette,
    resolve_color_palette,
)

COLORABLE_BLOCKS = [
    base_colorable.ColorableVisualizationBlock,
    base_colorable_tensor.ColorableVisualizationBlock,
]


@pytest.fixture(autouse=True)
def empty_palette_cache():
    common_utils._resolved_palette_colors.cache_clear()
    yield
    common_utils._resolved_palette_colors.cache_clear()


@pytest.mark.parametrize("block", COLORABLE_BLOCKS)
def test_default_palette_is_resolved_once_for_repeated_calls(block: Type) -> None:
    # given
    with mock.patch.object(
        sv.ColorPalette, "from_hex", wraps=sv.ColorPalette.from_hex
    ) as from_hex:
        # when - as a block does for every frame
        palettes = [block.getPalette("DEFAULT", 10, []) for _ in range(5)]

    # then
    assert from_hex.call_count == 1
    assert all(palette.colors == sv.ColorPalette.DEFAULT.colors for palette in palettes)


@pytest.mark.parametrize("block", COLORABLE_BLOCKS)
def test_custom_palette_is_resolved_once_for_repeated_calls(block: Type) -> None:
    # given
    custom_colors = ["#FF0000", "rgb(0, 255, 0)", "BLUE"]

    with mock.patch.object(
        common_utils, "str_to_color", wraps=common_utils.str_to_color
    ) as str_to_color:
        # when
        palettes = [block.getPalette("CUSTOM", 10, custom_colors) for _ in range(5)]

    # then
    assert str_to_color.call_count == len(custom_colors)
    assert all(
        palette.colors == [sv.Color.RED, sv.Color.GREEN, sv.Color.BLUE]
        for palette in palettes
    )


@pytest.mark.parametrize("block", COLORABLE_BLOCKS)
def test_matplotlib_palette_is_resolved_once_per_palette_size(block: Type) -> None:
    # given
    with mock.patch.object(
        sv.ColorPalette, "from_matplotlib", wraps=sv.ColorPalette.from_matplotlib
    ) as from_matplotlib:
        # when
        of_eight = [block.getPalette("Matplotlib Viridis", 8, []) for _ in range(3)]
        of_five = [block.getPalette("Matplotlib Viridis", 5, []) for _ in range(3)]

    # then
    assert from_matplotlib.call_args_list == [
        mock.call("viridis", 8),
        mock.call("viridis", 5),
    ]
    assert all(
        palette.colors == sv.ColorPalette.from_matplotlib("viridis", 8).colors
        for palette in of_eight
    )
    assert all(
        palette.colors == sv.ColorPalette.from_matplotlib("viridis", 5).colors
        for palette in of_five
    )


@pytest.mark.parametrize(
    "color_palette, palette_size, custom_colors",
    [
        ("DEFAULT", 10, []),
        ("ROBOFLOW", 10, []),
        ("LEGACY", 10, None),
        ("CUSTOM", 10, ["#FF0000", "#00FF00"]),
        ("CUSTOM", 10, []),
        ("Matplotlib Viridis", 8, []),
        ("Matplotlib Pastel1", 6, []),
        ("Matplotlib Tab20", "7", []),
    ],
)
def test_kept_palette_equals_a_freshly_resolved_one(
    color_palette: str, palette_size, custom_colors
) -> None:
    # given
    expected = resolve_color_palette(color_palette, palette_size, custom_colors)

    # when
    first = get_color_palette(color_palette, palette_size, custom_colors)
    second = get_color_palette(color_palette, palette_size, custom_colors)

    # then
    for palette in (first, second):
        assert isinstance(palette, NegativeSafeColorPalette)
        assert palette.colors == expected.colors
        assert palette.by_idx(-1) == UNKNOWN_CLASS_COLOR


def test_each_call_returns_its_own_palette_so_callers_cannot_corrupt_the_kept_one() -> (
    None
):
    # given
    expected = list(sv.ColorPalette.DEFAULT.colors)
    first = get_color_palette("DEFAULT", 10, [])

    # when - a caller edits the palette it was given
    first.colors.clear()
    first.colors.append(sv.Color.BLACK)
    second = get_color_palette("DEFAULT", 10, [])
    second.colors.reverse()
    third = get_color_palette("DEFAULT", 10, [])

    # then
    assert first is not second and second is not third
    assert first.colors == [sv.Color.BLACK]
    assert third.colors == expected


def test_palettes_are_kept_apart_by_name_size_and_custom_colors() -> None:
    # when
    red = get_color_palette("CUSTOM", 10, ["#FF0000"])
    blue = get_color_palette("CUSTOM", 10, ["#0000FF"])
    default = get_color_palette("DEFAULT", 10, ["#0000FF"])
    roboflow = get_color_palette("ROBOFLOW", 10, ["#0000FF"])
    red_again = get_color_palette("CUSTOM", 10, ["#FF0000"])

    # then
    assert red.colors == red_again.colors == [sv.Color.RED]
    assert blue.colors == [sv.Color.BLUE]
    assert default.colors == sv.ColorPalette.DEFAULT.colors
    assert roboflow.colors == sv.ColorPalette.ROBOFLOW.colors


def test_number_of_kept_palettes_is_bounded() -> None:
    # given - custom colors come from workflow inputs: any number of distinct lists
    distinct_palettes = COLOR_PALETTE_CACHE_SIZE * 3

    # when
    for index in range(distinct_palettes):
        palette = get_color_palette("CUSTOM", 10, [f"#{index:06x}"])
        assert palette.colors == [sv.Color.from_hex(f"#{index:06x}")]

    # then
    cache_info = common_utils._resolved_palette_colors.cache_info()
    assert cache_info.maxsize == COLOR_PALETTE_CACHE_SIZE
    assert cache_info.currsize == COLOR_PALETTE_CACHE_SIZE


def test_failed_resolution_is_raised_every_time_and_not_kept() -> None:
    # when / then
    for _ in range(2):
        with pytest.raises(ValueError, match="Invalid text color"):
            get_color_palette("CUSTOM", 10, ["not-a-color"])
    assert common_utils._resolved_palette_colors.cache_info().currsize == 0


@pytest.mark.parametrize(
    "color_palette, palette_size, custom_colors",
    [
        ("CUSTOM", 10, [["#FF0000"]]),
        ("CUSTOM", 10, None),
        ("CUSTOM", 10, 5),
        ("Matplotlib Viridis", [8], []),
        ("Matplotlib not_a_palette", 8, []),
        (5, 10, []),
    ],
)
def test_input_that_cannot_be_resolved_fails_as_it_did_without_the_cache(
    color_palette, palette_size, custom_colors
) -> None:
    # given
    with pytest.raises(Exception) as expected:
        resolve_color_palette(color_palette, palette_size, custom_colors)

    # when
    with pytest.raises(Exception) as raised:
        get_color_palette(color_palette, palette_size, custom_colors)

    # then
    assert type(raised.value) is type(expected.value)
    assert str(raised.value) == str(expected.value)


def test_input_that_cannot_be_a_cache_key_is_still_resolved() -> None:
    # given - custom colors are ignored unless the palette is CUSTOM
    unhashable_custom_colors = [["#FF0000"]]

    # when
    palette = get_color_palette("DEFAULT", [10], unhashable_custom_colors)

    # then
    assert palette.colors == sv.ColorPalette.DEFAULT.colors
    assert common_utils._resolved_palette_colors.cache_info().currsize == 0


def test_concurrent_callers_all_get_the_right_palette() -> None:
    # given
    threads_number = 16
    start = threading.Barrier(threads_number)
    wrong: List[str] = []
    requests = [
        ("DEFAULT", [], sv.ColorPalette.DEFAULT.colors),
        ("ROBOFLOW", [], sv.ColorPalette.ROBOFLOW.colors),
        ("CUSTOM", ["#FF0000"], [sv.Color.RED]),
        ("CUSTOM", ["#0000FF"], [sv.Color.BLUE]),
    ]

    def worker(index: int) -> None:
        start.wait()
        for round_index in range(50):
            name, custom_colors, expected = requests[(index + round_index) % 4]
            palette = get_color_palette(name, 10, custom_colors)
            if palette.colors != expected:
                wrong.append(name)

    threads = [
        threading.Thread(target=worker, args=(index,))
        for index in range(threads_number)
    ]

    # when
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # then
    assert wrong == []
