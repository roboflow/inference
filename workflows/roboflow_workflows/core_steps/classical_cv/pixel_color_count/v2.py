from typing import List, Literal, Tuple, Type, Union

import cv2
import numpy as np
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.classical_cv.pixel_color_count.v1 import (
    ColorPixelCountManifest as V1Manifest,
)
from roboflow_workflows.core_steps.classical_cv.pixel_color_count.v1 import (
    PixelationCountBlockV1,
    convert_color_to_bgr_tuple,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlockManifest,
)

ColorMode = Literal["color", "grayscale"]


def _validate_channels(color_mode: ColorMode, channels: int) -> None:
    if color_mode == "color":
        expected_channels = 3
    elif color_mode == "grayscale":
        expected_channels = 1
    else:
        raise ValueError(f"Unsupported Pixel Color Count color mode: {color_mode!r}")
    if channels != expected_channels:
        # The caller picked a mode that does not fit the image. RuntimeInputError
        # passes through the executor unwrapped, so servers answer HTTP 400.
        raise RuntimeInputError(
            public_message=(
                f"Pixel Color Count in {color_mode} mode expects {expected_channels} "
                f"image channel(s), received {channels}."
            ),
            context="workflow_execution | step_execution",
        )


def _numpy_channels(image: np.ndarray) -> int:
    if image.ndim == 2:
        return 1
    if image.ndim == 3:
        return image.shape[2]
    raise ValueError("Pixel Color Count expects an HxW or HxWxC image.")


def _grayscale_target(target_color: Union[str, Tuple[int, int, int]]) -> int:
    channels = convert_color_to_bgr_tuple(target_color)
    if len(channels) != 3 or len(set(channels)) != 1:
        raise ValueError(
            "Pixel Color Count grayscale mode needs a neutral RGB target_color "
            "with equal R, G, and B values."
        )
    return channels[0]


def _count_grayscale_pixels(image: np.ndarray, intensity: int, tolerance: int) -> int:
    mask = cv2.inRange(image, intensity - tolerance, intensity + tolerance)
    return int(cv2.countNonZero(mask))


class ColorPixelCountManifest(V1Manifest):
    model_config = ConfigDict(
        json_schema_extra={
            **V1Manifest.model_config["json_schema_extra"],
            "version": "v2",
            "long_description": V1Manifest.model_config["json_schema_extra"][
                "long_description"
            ]
            + "\n\nSet color_mode to color for three-channel images or grayscale for single-channel inputs such as threshold masks. In grayscale mode, target_color must have equal red, green and blue components, for example #fff for white. The tolerance applies to the pixel intensity.",
        }
    )
    type: Literal["roboflow_core/pixel_color_count@v2"]
    color_mode: ColorMode = Field(
        description=(
            "Color mode expects a three-channel image. Grayscale mode expects "
            "one channel and a neutral RGB target_color with equal components."
        ),
        examples=["color", "grayscale"],
    )

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.IMAGE_ANALYSIS]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class PixelationCountBlockV2(PixelationCountBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return ColorPixelCountManifest

    def run(
        self,
        image: WorkflowImageData,
        target_color: Union[str, tuple],
        tolerance: int,
        color_mode: ColorMode,
    ) -> BlockResult:
        pixels = image.numpy_image
        _validate_channels(color_mode, _numpy_channels(pixels))
        if color_mode == "color":
            return super().run(
                image=image, target_color=target_color, tolerance=tolerance
            )
        intensity = _grayscale_target(target_color)
        count = _count_grayscale_pixels(pixels, intensity, tolerance)
        return {"matching_pixels_count": count}
