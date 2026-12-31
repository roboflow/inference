import math
from typing import List, Literal, Optional, Tuple, Type, Union

import cv2 as cv
import numpy as np
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import is_native_obb, native_corners
from roboflow_workflows.core_steps.common.oriented_geometry import quad_area
from roboflow_workflows.core_steps.common.tensor_native import instance_mask_to_numpy
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    LIST_OF_VALUES_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    STRING_KIND,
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

OUTPUT_KEY = "dimensions"
SHORT_DESCRIPTION = (
    "Measure the dimensions of objects in relation to a reference object."
)
LONG_DESCRIPTION = """
The [**Size Measurement Block**](https://www.

## How This Block Works

youtube.com/watch?v=FQY7TSHfZeI) calculates the dimensions of objects relative to a reference object. It uses one model to detect the reference object and another to detect the objects to measure. The block outputs the dimensions of the objects in terms of the reference object.

- **Reference Object**: This is the known object used as a baseline for measurements. Its dimensions are known and used to scale the measurements of other objects.
- **Object to Measure**: This is the object whose dimensions are being calculated. The block measures these dimensions relative to the reference object.

### Block Usage

To use the Size Measurement Block, follow these steps:

1. **Select Models**: Choose a model to detect the reference object and another model to detect the objects you want to measure.
2. **Configure Inputs**: Provide the predictions from both models as inputs to the block.
3. **Set Reference Dimensions**: Specify the known dimensions of the reference object in the format 'width,height' or as a tuple (width, height). The width belongs to the side of the reference that is closer to horizontal in the image. An oriented reference is matched by length instead, see Oriented Detections below.
4. **Run the Block**: Execute the block to calculate the dimensions of the detected objects relative to the reference object.

### Example

Imagine you have a scene with a calibration card and several packages. The calibration card has known dimensions of 5.0 inches by 3.0 inches. You want to measure the dimensions of packages in the scene.

- **Reference Object**: Calibration card with dimensions 5.0 inches (width) by 3.0 inches (height).
- **Objects to Measure**: Packages detected in the scene.

The block will use the known dimensions of the calibration card to calculate the dimensions of each package. For example, if a package is detected with a width of 100 pixels and a height of 60 pixels, and the calibration card is detected with a width of 50 pixels and a height of 30 pixels, the block will calculate the package's dimensions as:

- **Width**: (100 pixels / 50 pixels) * 5.0 inches = 10.0 inches
- **Height**: (60 pixels / 30 pixels) * 3.0 inches = 6.0 inches

This allows you to obtain the real-world dimensions of the packages based on the reference object's known size.

### Oriented Detections

Both inputs accept oriented detections (rotated boxes). An oriented box is measured along its own sides, not along its upright bounds. The side closer to horizontal is the width and the other side is the height, the same rule the block applies to masks. A box turned by exactly 45 degrees has no side closer to horizontal: read `longer` and `shorter` for it. After a perspective correction an oriented box can be a quadrilateral that is not a rectangle; the block then measures the smallest rotated rectangle around it. The reference and the objects to measure can be of different prediction types.

An oriented reference is matched to `reference_dimensions` by length: the larger of the two numbers belongs to the longer side of the reference box and the smaller number to the shorter side. The two scales therefore do not depend on how the reference is turned in the image, nor on the order of the two numbers. As in v1, the scale of the reference side closer to horizontal is applied to the width of the measured objects and the scale of the other side to their height. If the two sides of the reference box are equal, the numbers are used in the order given. For every other reference (a box, a mask or a polygon) the rule of v1 holds: the first number belongs to the side closer to horizontal and the second to the other side. The names `width` and `height` of the measured objects always follow the horizontal rule.

[Watch the video tutorial](https://www.youtube.com/watch?v=FQY7TSHfZeI)
"""


class SizeMeasurementManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Size Measurement",
            "version": "v2",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "transformation",
            "ui_manifest": {
                "section": "classical_cv",
                "icon": "far fa-ruler",
                "blockPriority": 10,
                "opencv": True,
            },
        }
    )
    type: Literal["roboflow_core/size_measurement@v2"]

    object_predictions: Selector(
        kind=[
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(
        description="Model predictions to measure the dimensions of. Oriented detections are measured along their own sides.",
        examples=["$segmentation.object_predictions"],
    )

    reference_predictions: Union[
        list,
        Selector(
            kind=[
                TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                LIST_OF_VALUES_KIND,
            ]
        ),
    ] = Field(
        description="Reference detections or a polygon given as [x, y] vertices in pixel coordinates. If multiple detections are provided, the highest confidence detection is used. An oriented reference detection is measured along its own sides.",
        examples=[
            "$segmentation.reference_predictions",
            [[1.25, 2.25], [11.75, 2.25], [11.75, 7.75], [1.25, 7.75]],
        ],
    )
    reference_dimensions: Union[
        str,
        Tuple[float, float],
        List[float],
        Selector(
            kind=[STRING_KIND, LIST_OF_VALUES_KIND],
        ),
    ] = Field(
        description="Dimensions of the reference object in desired units, (e.g. inches), as (width, height). Will be used to convert the pixel dimensions of the other objects to real-world units. Width is the side of the reference closer to horizontal in the image, as in v1. For an oriented reference detection the larger number is matched to the longer side of the box and the smaller number to the shorter side, however the box is turned and in whichever order the numbers are given.",
        examples=[(4.5, 3.0), "5.0,5.0", "$inputs.reference_dimensions"],
    )

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(name=OUTPUT_KEY, kind=[LIST_OF_VALUES_KIND]),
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


def horizontal_score(angle: float) -> float:
    """
    Determine how close an angle is to horizontal (0 or 180 degrees).
    Lower score means more horizontal.
    """
    mod_angle = abs(angle % 180)
    return min(mod_angle, 180 - mod_angle)


def compute_aligned_dimensions(contour: np.ndarray) -> Tuple[float, float]:
    """
    Compute the width and height of an object based on its contour, ensuring proper orientation.

    This function:
    1. Finds the minimum area rectangle that encloses the contour
    2. Determines which edges correspond to width and height by analyzing their angles
    3. Returns dimensions where width is the more horizontal edge and height is the more vertical edge

    Args:
        contour (np.ndarray): Array of points representing the object's contour

    Returns:
        Tuple[float, float]: A tuple of (width_pixels, height_pixels) where:
            - width_pixels: Length of the more horizontal edge
            - height_pixels: Length of the more vertical edge

    Note:
        The function uses angle analysis to ensure consistent width/height assignment
        regardless of the object's rotation. The edge closer to horizontal (0° or 180°)
        is always considered the width.
    """
    rect = cv.minAreaRect(contour)
    box = cv.boxPoints(rect)
    box = np.array(box, dtype=np.float32)

    edge1 = box[1] - box[0]
    edge2 = box[2] - box[1]

    len_edge1 = np.linalg.norm(edge1)
    len_edge2 = np.linalg.norm(edge2)

    angle1 = np.degrees(np.arctan2(edge1[1], edge1[0]))
    angle2 = np.degrees(np.arctan2(edge2[1], edge2[0]))

    h_score1 = horizontal_score(angle1)
    h_score2 = horizontal_score(angle2)

    if h_score1 < h_score2:
        width_pixels = len_edge1
        height_pixels = len_edge2
    else:
        width_pixels = len_edge2
        height_pixels = len_edge1

    return float(width_pixels), float(height_pixels)


def get_detection_dimensions(
    detection: Union[Detections, InstanceDetections], index: int
) -> Tuple[Optional[float], Optional[float]]:
    """
    Retrieve the width and height dimensions of a detected object in pixels.

    Args:
        detection (sv.Detections): Detection object containing masks and/or bounding boxes
        index (int): Index of the specific detection to analyze

    Returns:
        Tuple[float, float]: A tuple of (width_pixels, height_pixels) where:
            - width_pixels: Width of the object in pixels
            - height_pixels: Height of the object in pixels

    Notes:
        The function uses two methods to compute dimensions:
        1. If a segmentation mask is available:
           - Extracts the largest contour from the mask
           - Uses compute_aligned_dimensions() to get orientation-aware measurements
        2. If no mask is available:
           - Falls back to using the bounding box dimensions
           - Simply computes width and height as box edges
    """
    if isinstance(detection, InstanceDetections):
        mask = instance_mask_to_numpy(detection, index).astype(np.uint8)
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv.contourArea)
            if cv.contourArea(largest_contour) > 0:
                return compute_aligned_dimensions(largest_contour)

    else:
        bbox = detection.xyxy[index].detach().to("cpu").numpy()
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return float(w), float(h)

    return None, None


def get_oriented_dimensions(
    corners: np.ndarray,
) -> Tuple[Optional[float], Optional[float]]:
    """Measure one oriented box along its own sides.

    The side closer to horizontal is the width, as for a mask contour. A
    rectangle is measured by its two sides in float64. A quadrilateral that
    is not a rectangle (an oriented box after a perspective correction) is
    measured as the smallest rotated rectangle around it, also in float64.

    Args:
        corners (np.ndarray): Ordered corners of one box, shape `(4, 2)`.

    Returns:
        Tuple[Optional[float], Optional[float]]: Pixel width and height,
            or `(None, None)` for a box without area or with a non-finite corner.
    """
    if not np.isfinite(corners).all() or not quad_area(corners[None])[0] > 0:
        return None, None

    # float32 loses the short side of a long, thin rectangle (10,000 x 0.0011 px).
    edge1 = corners[1] - corners[0]
    edge2 = corners[2] - corners[1]
    len_edge1 = float(np.linalg.norm(edge1))
    len_edge2 = float(np.linalg.norm(edge2))
    if (
        np.linalg.norm(corners[0] + corners[2] - corners[1] - corners[3])
        <= 1e-6 * min(len_edge1, len_edge2)
        and abs(float(np.dot(edge1, edge2))) <= 1e-6 * len_edge1 * len_edge2
    ):
        h_score1 = horizontal_score(np.degrees(np.arctan2(edge1[1], edge1[0])))
        h_score2 = horizontal_score(np.degrees(np.arctan2(edge2[1], edge2[0])))
        if h_score1 < h_score2:
            return len_edge1, len_edge2
        return len_edge2, len_edge1

    # The smallest rectangle around the corners has a side along one of the six
    # lines through two corners. OpenCV would take float32 points and lose the
    # short side of a long, thin quadrilateral.
    centred = corners - corners.mean(axis=0)
    best = None
    for i in range(3):
        for j in range(i + 1, 4):
            direction = centred[j] - centred[i]
            length = np.linalg.norm(direction)
            if length == 0:
                continue
            direction = direction / length
            normal = np.array([-direction[1], direction[0]])
            along = float(np.ptp(centred @ direction))
            across = float(np.ptp(centred @ normal))
            if best is None or along * across < best[0]:
                best = (along * across, direction, normal, along, across)
    _, direction, normal, along, across = best
    h_score1 = horizontal_score(np.degrees(np.arctan2(direction[1], direction[0])))
    h_score2 = horizontal_score(np.degrees(np.arctan2(normal[1], normal[0])))
    if h_score1 < h_score2:
        return along, across
    return across, along


def pair_reference_dimensions_by_length(
    width_pixels: float,
    height_pixels: float,
    width_actual: float,
    height_actual: float,
) -> Tuple[float, float]:
    """Order the declared dimensions of an oriented reference by side length.

    Which side of a turned box is closer to horizontal changes when the box is
    turned past 45 degrees, while the declared dimensions stay the same. The
    larger declared dimension is therefore given to the longer pixel side and
    the smaller one to the shorter side, whatever the names of the sides and
    the order of the declared numbers.

    Args:
        width_pixels (float): Length of the side closer to horizontal.
        height_pixels (float): Length of the other side.
        width_actual (float): First declared dimension.
        height_actual (float): Second declared dimension.

    Returns:
        Tuple[float, float]: The declared dimension of the side closer to
            horizontal and the declared dimension of the other side. Sides of
            equal length (to one part in a million) keep the declared order.
    """
    if math.isclose(width_pixels, height_pixels, rel_tol=1e-6):
        return width_actual, height_actual
    larger = max(width_actual, height_actual)
    smaller = min(width_actual, height_actual)
    if width_pixels > height_pixels:
        return larger, smaller
    return smaller, larger


def get_polygon_dimensions(polygon: list) -> Tuple[Optional[float], Optional[float]]:
    """Measure the sides of the reference polygon's bounding rectangle.

    Args:
        polygon (list): Reference vertices as `[x, y]` pixel coordinates.

    Returns:
        Tuple[Optional[float], Optional[float]]: Pixel width and height,
            or `(None, None)` for a degenerate polygon.
    """
    polygon = np.array(polygon)
    if len(polygon) < 3:
        return None, None

    # OpenCV requires float32 for floating-point contours.
    if np.issubdtype(polygon.dtype, np.floating) and np.all(
        np.abs(polygon) <= np.finfo(np.float32).max
    ):
        polygon = polygon.astype(np.float32, copy=False)

    if cv.contourArea(polygon) > 0:
        dimensions = compute_aligned_dimensions(polygon)
        if np.isfinite(dimensions).all():
            return dimensions

    return None, None


def parse_reference_dimensions(
    reference_dimensions: Union[str, Tuple[float, float], List[float]],
) -> Tuple[float, float]:
    """Parse reference dimensions from various input formats."""
    if isinstance(reference_dimensions, str):
        parts = reference_dimensions.split(",")
        if len(parts) != 2:
            raise ValueError(
                "reference_dimensions must be a string in the format 'width,height'"
            )
        try:
            reference_dimensions = [float(p.strip()) for p in parts]
        except ValueError:
            raise ValueError("Invalid format for reference_dimensions")

    if len(reference_dimensions) != 2:
        raise ValueError("reference_dimensions must have two values (width, height)")

    return tuple(reference_dimensions)


class SizeMeasurementBlockV2(WorkflowBlock):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return SizeMeasurementManifest

    def run(
        self,
        reference_predictions: Union[list, Detections, InstanceDetections],
        object_predictions: Union[Detections, InstanceDetections],
        reference_dimensions: Union[str, Tuple[float, float], List[float]],
    ) -> BlockResult:
        ref_width_actual, ref_height_actual = parse_reference_dimensions(
            reference_dimensions
        )
        reference_is_oriented = False

        if hasattr(reference_predictions, "confidence"):
            if len(reference_predictions.confidence) == 0:
                return {OUTPUT_KEY: None}

            reference_is_oriented = is_native_obb(reference_predictions)
            ref_index = int(
                np.argmax(reference_predictions.confidence.detach().to("cpu").numpy())
            )
            if reference_is_oriented:
                ref_width_pixels, ref_height_pixels = get_oriented_dimensions(
                    native_corners(reference_predictions)[ref_index]
                )
            else:
                ref_width_pixels, ref_height_pixels = get_detection_dimensions(
                    reference_predictions, ref_index
                )
        elif isinstance(reference_predictions, list):
            if len(reference_predictions) < 2:
                return {OUTPUT_KEY: None}

            ref_width_pixels, ref_height_pixels = get_polygon_dimensions(
                reference_predictions
            )

        if not ref_width_pixels or not ref_height_pixels:
            return {OUTPUT_KEY: None}

        if reference_is_oriented:
            ref_width_actual, ref_height_actual = pair_reference_dimensions_by_length(
                width_pixels=ref_width_pixels,
                height_pixels=ref_height_pixels,
                width_actual=ref_width_actual,
                height_actual=ref_height_actual,
            )

        width_scale = ref_width_actual / ref_width_pixels
        height_scale = ref_height_actual / ref_height_pixels

        object_corners = (
            native_corners(object_predictions)
            if is_native_obb(object_predictions)
            else None
        )

        dimensions = []
        for i in range(len(object_predictions)):
            if object_corners is not None:
                obj_w_pixels, obj_h_pixels = get_oriented_dimensions(object_corners[i])
            else:
                obj_w_pixels, obj_h_pixels = get_detection_dimensions(
                    object_predictions, i
                )
            if obj_w_pixels and obj_h_pixels and obj_w_pixels > 0 and obj_h_pixels > 0:
                obj_w_actual = obj_w_pixels * width_scale
                obj_h_actual = obj_h_pixels * height_scale
                dimensions.append(
                    {
                        "width": obj_w_actual,
                        "height": obj_h_actual,
                        "longer": max(obj_w_actual, obj_h_actual),
                        "shorter": min(obj_w_actual, obj_h_actual),
                    }
                )
            else:
                dimensions.append(None)

        return {OUTPUT_KEY: dimensions}
