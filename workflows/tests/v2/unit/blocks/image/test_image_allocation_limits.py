"""Block allocation limits apply before building output pixels or slice batches."""

import pytest
import torch
from roboflow_workflows.v2.blocks.image.image_slicer.v2 import slice_rectangles
from roboflow_workflows.v2.blocks.image.primitives.mosaic.v1 import MosaicBlock
from roboflow_workflows.v2.data.batch import Batch
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.image import ImageData


def _image(height=2):
    return ImageData.from_tensor(torch.zeros((3, height, 2), dtype=torch.uint8))


@pytest.mark.parametrize("size", [(1, 100000), (10000, 10000)])
def test_resize_rejects_excessive_side_or_area_before_interpolation(size):
    with pytest.raises(ContractError, match="resize requested"):
        _image().resize(size)


@pytest.mark.parametrize("method", ["area", "bilinear"])
def test_resize_rejects_excessive_intermediate_for_opposite_aspect_ratios(method):
    with pytest.raises(ContractError, match="resize intermediate"):
        _image(height=10000).resize((2, 10000), interpolation=method)


@pytest.mark.parametrize(
    "count, tile_size, columns", [(0, 10000, None), (1, 64, 20000), (2, 6000, 1)]
)
def test_mosaic_checks_full_canvas_including_unused_tiles(count, tile_size, columns):
    with pytest.raises(ContractError, match="mosaic"):
        MosaicBlock().run(
            images=Batch.of([_image()] * count),
            tile_size=tile_size,
            columns=columns,
            background=0,
        )


def test_slicer_checks_aggregate_output_pixels_before_cropping():
    with pytest.raises(ContractError, match="total pixels"):
        slice_rectangles(
            (1080, 1920), slice_wh=(640, 640), overlap_ratio_wh=(0.95, 0.95)
        )


def test_slicer_counts_distinct_anchors_before_building_the_grid():
    with pytest.raises(ContractError, match="slices"):
        slice_rectangles((1080, 1920), slice_wh=(1, 1), overlap_ratio_wh=(0, 0))
    assert slice_rectangles(
        (400, 400), slice_wh=(400, 400), overlap_ratio_wh=(0.999, 0.999)
    ) == [(0, 0, 400, 400)]
