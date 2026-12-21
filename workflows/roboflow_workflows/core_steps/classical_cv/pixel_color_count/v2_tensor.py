from typing import Type, Union

import torch
from roboflow_workflows.core_steps.classical_cv.pixel_color_count.v1_tensor import (
    PixelationCountBlockV1,
    _mirror_cv2_scalar_bound,
)
from roboflow_workflows.core_steps.classical_cv.pixel_color_count.v2 import (
    ColorMode,
    ColorPixelCountManifest,
    _count_grayscale_pixels,
    _grayscale_target,
    _numpy_channels,
    _validate_channels,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.prototypes.block import BlockResult


class PixelationCountBlockV2(PixelationCountBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[ColorPixelCountManifest]:
        return ColorPixelCountManifest

    def run(
        self,
        image: WorkflowImageData,
        target_color: Union[str, tuple],
        tolerance: int,
        color_mode: ColorMode,
    ) -> BlockResult:
        tensor = image.tensor_image if image.is_tensor_materialised() else None
        channels = (
            tensor.shape[0]
            if tensor is not None
            else _numpy_channels(image.numpy_image)
        )
        _validate_channels(color_mode, channels)
        if color_mode == "color":
            return super().run(
                image=image, target_color=target_color, tolerance=tolerance
            )

        intensity = _grayscale_target(target_color)
        if tensor is not None and tensor.dtype == torch.uint8:
            lower = _mirror_cv2_scalar_bound(intensity - tolerance)
            upper = _mirror_cv2_scalar_bound(intensity + tolerance)
            pixels = tensor.to(torch.int16)
            count = int(((pixels >= lower) & (pixels <= upper)).sum().item())
        else:
            count = _count_grayscale_pixels(image.numpy_image, intensity, tolerance)
        return {"matching_pixels_count": count}
