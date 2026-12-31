"""Native OBB response entities shared by server and Workflow schema introspection."""

from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    StrictBool,
    field_validator,
    model_validator,
)
from roboflow_workflows.core_steps.common.inference_response_entities import (
    CvInferenceResponse,
    InferenceResponseImage,
    WithVisualizationResponse,
)


class OrientedObjectDetectionPrediction(BaseModel):
    """Native rectangle/front tuple, expressed in original-image pixels and CW radians."""

    obb: List[float] = Field(
        min_length=5,
        max_length=5,
        description="Ordered cx, cy, width, height, clockwise angle; sides remain ordered.",
    )
    confidence: float = Field(ge=0, le=1, description="Sigmoid class confidence.")
    class_name: str = Field(alias="class", description="Frozen class name.")
    class_id: int = Field(description="Native dataset category identifier.")
    heading: StrictBool = Field(description="Whether this class has a semantic front.")
    detection_id: str = Field(
        description="Stable query/category identity within an input result."
    )
    parent_id: Optional[str] = Field(
        default=None, description="Input image region identity."
    )

    @field_validator("obb")
    @classmethod
    def _check_obb(cls, value):
        import math

        if not all(math.isfinite(v) for v in value) or value[2] <= 0 or value[3] <= 0:
            raise ValueError("OBB requires finite geometry and positive ordered sides")
        return value


class OrientedObjectDetectionInferenceResponse(
    CvInferenceResponse, WithVisualizationResponse
):
    """Native task response; AABB geometry is never substituted for an OBB."""

    predictions: List[OrientedObjectDetectionPrediction] = Field(
        description="Native oriented detections."
    )
    task_type: Literal["oriented-object-detection"] = Field(
        default="oriented-object-detection", description="Native task identity."
    )
    class_heading: Dict[str, bool] = Field(
        description="Frozen class heading capabilities."
    )


class OrientedWorkflowRowValues(BaseModel):
    """Optional values that Workflow blocks add to a row.

    A row holds a field only after a block wrote it; the keys and value types
    are those of ordinary detections. The response of the model itself
    (``OrientedObjectDetectionPrediction``) has none of these fields.
    """

    tracker_id: Optional[int] = Field(
        default=None, description="Track identity, written by a tracker block."
    )
    path_deviation: Optional[float] = Field(
        default=None, description="Distance from the reference path (Path Deviation)."
    )
    time_in_zone: Optional[float] = Field(
        default=None, description="Seconds spent in the zone (Time in Zone)."
    )
    data: Optional[str] = Field(
        default=None, description="Decoded content of a detected code."
    )
    velocity: Optional[List[float]] = Field(
        default=None, description="Velocity along x and y (Velocity)."
    )
    speed: Optional[float] = Field(default=None, description="Speed (Velocity).")
    smoothed_velocity: Optional[List[float]] = Field(
        default=None, description="Smoothed velocity along x and y (Velocity)."
    )
    smoothed_speed: Optional[float] = Field(
        default=None, description="Smoothed speed (Velocity)."
    )
    area_px: Optional[float] = Field(
        default=None, description="Area in square pixels (Mask Area Measurement)."
    )
    area_converted: Optional[float] = Field(
        default=None,
        description="Area in the configured real-world unit (Mask Area Measurement).",
    )
    nearest_target_distance: Optional[float] = Field(
        default=None,
        description="Distance to the nearest target (Nearest Neighbor Detection "
        "Match); null when there is none.",
    )


class OrientedWorkflowRectanglePrediction(
    OrientedWorkflowRowValues, OrientedObjectDetectionPrediction
):
    """Native rectangle inside a Workflow: the model row plus the optional values."""

    @model_validator(mode="before")
    @classmethod
    def _accept_model_row(cls, value: Any) -> Any:
        # A row object of the model response stays valid here, as it was.
        if isinstance(value, OrientedObjectDetectionPrediction) and not isinstance(
            value, cls
        ):
            return value.model_dump(by_alias=True)
        return value


class OrientedQuadrilateralPrediction(OrientedWorkflowRowValues):
    """Ordered native footprint after a general affine/projective transform."""

    geometry_type: Literal["quadrilateral"] = Field(
        description="Explicit nonrectangular footprint."
    )
    corners: List[Tuple[float, float]] = Field(
        min_length=4,
        max_length=4,
        description="Four ordered float pixel corners; first edge follows the native front axis.",
    )
    confidence: float = Field(ge=0, le=1, description="Retained class confidence.")
    class_name: str = Field(alias="class", description="Frozen class name.")
    class_id: int = Field(description="Native category identifier.")
    heading: StrictBool = Field(description="Whether the class has semantic front.")
    detection_id: str = Field(description="Stable source detection identity.")
    parent_id: Optional[str] = Field(
        default=None, description="Parent image/crop identity."
    )


class OrientedWorkflowInferenceResponse(CvInferenceResponse):
    """Wire schema for native rectangle or explicitly warped quadrilateral results."""

    predictions: List[
        Union[OrientedWorkflowRectanglePrediction, OrientedQuadrilateralPrediction]
    ] = Field(description="Native predictions after supported Workflow operations.")
    task_type: Literal["oriented-object-detection"] = Field(
        default="oriented-object-detection", description="Native task identity."
    )
    class_heading: Dict[str, bool] = Field(
        description="Frozen class heading capabilities."
    )
    frame_parent_id: Optional[str] = Field(
        default=None,
        description="Identity of the image or crop the predictions were made on. "
        "Present only when the parent_id of a prediction names something else, "
        "such as the detection it was made from; the parent_id of every other "
        "prediction then equals this value. When absent, the parent_id of the "
        "first prediction is that identity.",
    )
    original_image: Optional[InferenceResponseImage] = Field(
        default=None,
        description="Original image dimensions before transformation, when known. "
        "The image field gives the dimensions used by the returned predictions.",
    )
    perspective_transform: Optional[List[FiniteFloat]] = Field(
        default=None,
        min_length=9,
        max_length=9,
        description=(
            "Row-major 3x3 matrix from original image coordinates to prediction coordinates. "
            "To draw boxes on the original image, apply the inverse to each corner [x, y, 1] "
            "and divide by the third component. "
            "Box coordinates use pixel edges, so a full-width box spans x = 0 to x = width. "
            "An explicit null means the original image coordinates cannot be recovered."
        ),
    )
