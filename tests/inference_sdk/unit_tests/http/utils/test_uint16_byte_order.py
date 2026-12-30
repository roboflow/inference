from typing import Optional, Tuple

import numpy as np
import pytest

from inference_sdk.http.utils.loaders import (
    load_static_inference_input,
    load_static_inference_input_async,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, expected_scale", [(None, None), (32, 0.5)])
@pytest.mark.parametrize("shape", [(32, 64), (32, 64, 3)])
async def test_uint16_numpy_byte_order_does_not_change_jpeg(
    shape: Tuple[int, ...], limit: Optional[int], expected_scale: Optional[float]
) -> None:
    # Use distinct high and low bytes and a read-only view of foreign-endian data.
    image = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) * 31
    swapped = image.astype(image.dtype.newbyteorder("S"))
    swapped.setflags(write=False)
    images = [image[:, ::-1], swapped[:, ::-1]]

    result = load_static_inference_input(
        inference_input=images, max_height=limit, max_width=limit
    )
    async_result = await load_static_inference_input_async(
        inference_input=images, max_height=limit, max_width=limit
    )

    assert len(result) == 2
    assert result[0][1] == expected_scale
    assert result[1] == result[0]
    assert async_result == result
    np.testing.assert_array_equal(swapped, image)
