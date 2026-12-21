import numpy as np
import pytest
import torch
from pydantic import ValidationError
from roboflow_workflows.core_steps.classical_cv.pixel_color_count.v2 import (
    ColorPixelCountManifest,
    PixelationCountBlockV2,
)
from roboflow_workflows.core_steps.classical_cv.pixel_color_count.v2_tensor import (
    PixelationCountBlockV2 as TensorPixelationCountBlockV2,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)


@pytest.fixture(params=[False, True], ids=["numpy", "tensor"])
def block_and_image(request):
    def make(pixels):
        parent = ImageParentMetadata(parent_id="image")
        if not request.param:
            return PixelationCountBlockV2(), WorkflowImageData(
                parent_metadata=parent, numpy_image=pixels
            )
        if pixels.ndim == 2:
            chw = torch.from_numpy(pixels.copy()).unsqueeze(0)
        else:
            chw = torch.from_numpy(pixels[:, :, ::-1].copy()).permute(2, 0, 1)
        return TensorPixelationCountBlockV2(), WorkflowImageData(
            parent_metadata=parent, tensor_image=chw
        )

    return make


def test_pixel_color_count_requires_explicit_mode():
    fields = {
        "type": "roboflow_core/pixel_color_count@v2",
        "name": "count",
        "images": "$inputs.image",
        "target_color": "#fff",
    }
    with pytest.raises(ValidationError, match="color_mode"):
        ColorPixelCountManifest.model_validate(fields)
    with pytest.raises(ValidationError, match="grayscale"):
        ColorPixelCountManifest.model_validate({**fields, "color_mode": "auto"})
    assert (
        ColorPixelCountManifest.model_validate(
            {**fields, "color_mode": "grayscale"}
        ).image
        == "$inputs.image"
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
def test_pixel_color_count_grayscale_matches_inclusive_tolerance(
    block_and_image, dtype
):
    pixels = np.array([[126, 127, 128], [129, 130, 250]], dtype=dtype)
    block, image = block_and_image(pixels)
    assert block.run(
        image=image, target_color="#808080", tolerance=1, color_mode="grayscale"
    ) == {"matching_pixels_count": 3}


def test_pixel_color_count_color_matches_each_channel(block_and_image):
    pixels = np.array([[[0, 0, 255], [255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    block, image = block_and_image(pixels)
    assert block.run(
        image=image, target_color="#f00", tolerance=0, color_mode="color"
    ) == {"matching_pixels_count": 2}


@pytest.mark.parametrize(
    "color_mode,channels,required", [("color", 1, 3), ("grayscale", 3, 1)]
)
def test_pixel_color_count_rejects_mode_mismatch(
    block_and_image, color_mode, channels, required
):
    pixels = np.zeros((2, 2), dtype=np.uint8)
    if channels == 3:
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    block, image = block_and_image(pixels)
    with pytest.raises(
        RuntimeInputError, match=f"{color_mode} mode expects {required}"
    ) as error:
        block.run(image=image, target_color="#fff", tolerance=0, color_mode=color_mode)
    assert error.value.context == "workflow_execution | step_execution"


@pytest.mark.parametrize("target_color", ["#f00", "(100, 100)"])
def test_pixel_color_count_rejects_a_non_neutral_grayscale_target(
    block_and_image, target_color
):
    block, image = block_and_image(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="neutral RGB target_color"):
        block.run(
            image=image,
            target_color=target_color,
            tolerance=255,
            color_mode="grayscale",
        )


def test_pixel_color_count_accepts_numpy_singleton_channel():
    pixels = np.array([[[0], [255], [255]]], dtype=np.uint8)
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"), numpy_image=pixels
    )
    for block in (PixelationCountBlockV2(), TensorPixelationCountBlockV2()):
        assert block.run(
            image=image,
            target_color=(255, 255, 255),
            tolerance=0,
            color_mode="grayscale",
        ) == {"matching_pixels_count": 2}
