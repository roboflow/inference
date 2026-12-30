"""Bounded-memory mask pixel counts (review finding blocks-pixels-geometry-8)."""

import numpy as np
import torch
from roboflow_workflows.v2.blocks.geometry import _mask_counts
from roboflow_workflows.v2.blocks.geometry._mask_counts import (
    mask_areas,
    mask_pixel_counts,
)
from roboflow_workflows.v2.blocks.visualization.annotations.anchors import (
    mass_centres,
)
from roboflow_workflows.v2.blocks.visualization.annotations.blend import (
    paint_instances,
)


def _random_masks(seed: int, shape: tuple) -> torch.Tensor:
    generator = np.random.default_rng(seed)
    masks = torch.from_numpy(generator.random(shape) < 0.6)

    return masks


def test_counts_match_int64_reference_across_block_boundaries() -> None:
    # 600 rows and 700 columns span three 255-pixel blocks on each axis.
    masks = _random_masks(seed=0, shape=(3, 600, 700))

    areas = mask_areas(masks)
    per_column = mask_pixel_counts(masks, dim=1)
    per_row = mask_pixel_counts(masks, dim=2)

    assert areas.dtype == torch.int64
    assert torch.equal(areas, masks.sum(dim=(1, 2), dtype=torch.int64))
    assert torch.equal(per_column, masks.sum(dim=1, dtype=torch.int64))
    assert torch.equal(per_row, masks.sum(dim=2, dtype=torch.int64))


def test_full_masks_do_not_overflow_uint8_blocks() -> None:
    masks = torch.ones((2, 300, 1000), dtype=torch.bool)

    areas = mask_areas(masks)

    assert areas.tolist() == [300_000, 300_000]


def test_uint8_masks_count_nonzero_values_once() -> None:
    masks = torch.zeros((1, 10, 10), dtype=torch.uint8)
    masks[0, :4, :4] = 255

    areas = mask_areas(masks)

    assert areas.tolist() == [16]


def test_counts_are_exact_with_many_partial_blocks(monkeypatch) -> None:
    # A smaller block forces several partial sums on a small raster.
    monkeypatch.setattr(_mask_counts, "COUNT_BLOCK", 7)
    masks = _random_masks(seed=1, shape=(4, 50, 33))

    areas = mask_areas(masks)

    assert torch.equal(areas, masks.sum(dim=(1, 2), dtype=torch.int64))


def test_paint_instances_paints_largest_first_with_stable_ties() -> None:
    canvas = torch.zeros((3, 4, 4), dtype=torch.uint8)
    masks = torch.zeros((3, 4, 4), dtype=torch.bool)
    masks[0, :2, :2] = True
    masks[1] = True
    masks[2, :2, :2] = True
    colors = torch.tensor([[10, 10, 10], [20, 20, 20], [30, 30, 30]], dtype=torch.uint8)

    colored = paint_instances(canvas, masks, colors)

    # Row 1 is largest and paints first; rows 0 and 2 tie, so row 2 paints
    # before row 0 and row 0 ends on top, as V1's flipped argsort orders them.
    assert colored[:, 0, 0].tolist() == [10, 10, 10]
    assert colored[:, 3, 3].tolist() == [20, 20, 20]


def test_mass_centres_match_float_reference() -> None:
    masks = _random_masks(seed=2, shape=(2, 300, 280))
    reference = []
    for mask in masks.numpy():
        ys, xs = np.nonzero(mask)
        reference.append([int(np.mean(xs + 0.5)), int(np.mean(ys + 0.5))])

    centres = mass_centres(masks)

    assert centres.tolist() == reference
