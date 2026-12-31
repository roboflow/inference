from dataclasses import replace
from typing import List, Literal, Optional, Type, Union

import cv2 as cv
import numpy as np
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import is_native_obb, native_corners
from roboflow_workflows.core_steps.common.oriented_geometry import quad_area
from roboflow_workflows.core_steps.common.tensor_native import instance_mask_to_numpy
from roboflow_workflows.execution_engine.constants import (
    AREA_CONVERTED_KEY_IN_SV_DETECTIONS,
    AREA_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
)

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.object_detection import Detections

OUTPUT_KEY = "predictions"
SHORT_DESCRIPTION = (
    "Measure the area of detected objects and optionally convert to real-world units."
)
LONG_DESCRIPTION = """
Measure the area of detected objects. For instance segmentation masks, the area is computed by counting non-zero mask pixels (correctly handling holes). For bounding-box-only detections, the area is width multiplied by height. For oriented detections (rotated boxes), the area is the area of the rotated box itself. Optionally converts pixel areas to real-world units using a `pixels_per_unit` calibration value.

## How This Block Works

This block calculates the area of each detected object and stores two values per detection:

- **`area_px`** — area in square pixels (always computed)
- **`area_converted`** — area in real-world units: `area_px / (pixels_per_unit ** 2)` (equals `area_px` when `pixels_per_unit` is 1.0)

Both values are attached to each detection and included in the serialized JSON output. The block returns a copy of the input detections with these fields added and leaves the input detections unchanged (v1 writes the two fields into its input), so downstream blocks (e.g., label visualization) can display the area values.

### Area Computation

The block operates in three modes depending on the type of predictions it receives:

1. **Mask Pixel Area (Instance Segmentation)**: When the input detections include segmentation masks, the block counts the non-zero pixels in each mask using `cv2.countNonZero`. This correctly handles masks with holes — hole pixels are zero and are excluded from the count.

2. **Bounding Box Area (Object Detection)**: When no segmentation mask is available, the block falls back to computing the area as the bounding box width multiplied by height (`w * h`).

3. **Oriented Box Area (Oriented Object Detection)**: For oriented detections, the area is the area enclosed by the four corners of the rotated box (width multiplied by height of the box itself), not the area of its upright bounds. After a perspective correction an oriented box can be a quadrilateral that is not a rectangle; the area is then the area of that quadrilateral. The output stays an oriented prediction. `area_px` and `area_converted` are attached to each oriented detection and included in the serialized JSON output, as for other detections.

### Unit Conversion

Set the `pixels_per_unit` input to convert pixel areas to real-world units (e.g., cm², in², mm²). Because area is two-dimensional, the conversion squares the ratio:

```
area_converted = area_px / (pixels_per_unit ** 2)
```

For example, if your calibration is 130 pixels/cm, a detection with `area_px = 16900` would have `area_converted = 16900 / 16900 = 1.0 cm²`.

**How to determine pixels_per_unit:** Place an object of known size in the camera's field of view (e.g., a ruler or calibration target). Measure its length in pixels in the image and divide by its real-world length. For instance, if a 10 cm reference object spans 1300 pixels, then `pixels_per_cm = 1300 / 10 = 130`. If you are using perspective correction, the calibration object must be placed on the same plane from which the perspective correction was calculated.

## Common Use Cases

- **Size-Based Filtering**: Filter out small noise detections by chaining with a filtering block to keep only detections above a minimum area threshold.
- **Quality Control**: Verify that manufactured components meet size specifications by comparing measured areas against expected ranges.
- **Agricultural Analysis**: Measure leaf area, crop coverage, or canopy extent from aerial or close-up imagery.
- **Medical Imaging**: Quantify the area of wounds, lesions, or anatomical structures. Use `pixels_per_unit` to get real-world measurements for clinical documentation.

## Connecting to Other Blocks

- **Upstream -- Detection and Segmentation Models**: Connect the output of an object detection, oriented object detection or instance segmentation model to the `predictions` input. Instance segmentation models (which produce masks) yield more accurate area measurements than bounding-box-only detections.
- **Upstream -- Camera Calibration Block**: Use `roboflow_core/camera_calibration@v1` upstream to correct lens distortion before detection.
- **Upstream -- Perspective Correction Block**: Use `roboflow_core/perspective_correction@v1` upstream to transform angled images to a top-down view so that area measurements reflect true object footprints.
- **Downstream -- Visualization**: Pass the output `predictions` to label or polygon visualization blocks. The `area_px` and `area_converted` fields are available for display as labels.
- **Downstream -- Filtering Blocks**: Use the enriched detections with a filtering block to keep only detections whose area meets a threshold.

## Requirements

This block requires detection predictions from an object detection, oriented object detection or instance segmentation model. No additional environment variables, API keys, or external dependencies are needed beyond OpenCV and NumPy (included with inference). For the most accurate area measurements, use instance segmentation models that produce per-object masks.
"""


class MaskAreaMeasurementManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Mask Area Measurement",
            "version": "v2",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "transformation",
            "ui_manifest": {
                "section": "classical_cv",
                "icon": "far fa-ruler-combined",
                "blockPriority": 12,
                "opencv": True,
            },
        }
    )
    type: Literal["roboflow_core/mask_area_measurement@v2"]

    predictions: Selector(
        kind=[
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(
        description="Detection predictions to measure areas for. Object detection, oriented object detection and instance segmentation predictions are supported.",
        examples=["$steps.model.predictions"],
    )

    pixels_per_unit: Union[float, Selector(kind=[FLOAT_KIND])] = Field(  # type: ignore
        default=1.0,
        description="Number of pixels per real-world unit of length (e.g., pixels per cm). "
        "The converted area is computed as area_px / (pixels_per_unit ** 2). "
        "Default 1.0 means no conversion (area_converted equals area_px).",
        examples=[1.0, 130.0],
    )

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name=OUTPUT_KEY,
                kind=[
                    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                ],
            ),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.DETECTION_PROCESSING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


def compute_detection_areas(
    detections: Union[Detections, InstanceDetections],
) -> List[float]:
    """Compute the area of all detections in square pixels.

    For bounding-box-only detections, areas are computed in a single vectorized
    operation. For detections with segmentation masks, the area is the count of
    non-zero mask pixels (via ``cv2.countNonZero``). This correctly handles masks
    with holes — hole pixels are zero and are not counted. Falls back to the
    bounding box area when the mask pixel count is zero.

    Args:
        detections: A supervision Detections object.

    Returns:
        List of areas in square pixels, one per detection.
    """
    n = len(detections)
    if n == 0:
        return []

    areas = []
    for i in range(n):
        if isinstance(detections, InstanceDetections):
            count = cv.countNonZero(
                instance_mask_to_numpy(detections, i).astype(np.uint8)
            )
            if count > 0:
                areas.append(float(count))
                continue
        x1, y1, x2, y2 = detections.xyxy[i]
        areas.append(float((x2 - x1) * (y2 - y1)))

    return areas


class MaskAreaMeasurementBlockV2(WorkflowBlock):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return MaskAreaMeasurementManifest

    def run(
        self,
        predictions: Union[Detections, InstanceDetections],
        pixels_per_unit: float = 1.0,
    ) -> BlockResult:
        if is_native_obb(predictions):
            # The area of the rotated box (or quadrilateral), not of its bounds.
            areas_px = quad_area(native_corners(predictions))
        else:
            areas_px = np.array(compute_detection_areas(predictions))
        scale = pixels_per_unit**2 if pixels_per_unit > 0 else 1.0
        areas_converted = areas_px / scale
        num_detections = len(predictions)
        bboxes_metadata = predictions.bboxes_metadata
        if bboxes_metadata is None:
            bboxes_metadata = [{} for _ in range(num_detections)]
        else:
            bboxes_metadata = [
                dict(box_metadata) if box_metadata is not None else {}
                for box_metadata in bboxes_metadata
            ]
        for i in range(num_detections):
            bboxes_metadata[i][AREA_KEY_IN_SV_DETECTIONS] = float(areas_px[i])
            bboxes_metadata[i][AREA_CONVERTED_KEY_IN_SV_DETECTIONS] = float(
                areas_converted[i]
            )
        # Every step wired to the same selector holds the same input object, so
        # the areas go into a new carrier with its own row dicts. The tensors,
        # the masks and `image_metadata` are shared with the input, not copied.
        return {OUTPUT_KEY: replace(predictions, bboxes_metadata=bboxes_metadata)}
