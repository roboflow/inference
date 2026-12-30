"""Shared model selection and detection parameters for batched vision tasks."""

from typing import Any, List, Optional

from pydantic import (
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)
from roboflow_workflows.v2.blocks.models.common import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_DETECTIONS,
    EMPTY_CLASS_FILTER_MESSAGE,
)
from roboflow_workflows.v2.data.kinds import (
    BOOLEAN_KIND,
    FLOAT_KIND,
    INTEGER_KIND,
    LIST_OF_VALUES_KIND,
    STRING_KIND,
)
from roboflow_workflows.v2.engine.declaration import BlockParams, Ref, DependentResource


class ModelSelectionParams(BlockParams):
    model_id: StrictStr | Ref(STRING_KIND) = Field(
        description=(
            "Model id (or local path) of the model in the 'models' resource, "
            "one for every image of the step; a selector may choose it per "
            "run, not per image. To serve images with different models, "
            "route them to one step per model."
        ),
        examples=["rfdetr-nano", "yolov8n-640", "$inputs.model_id"],
    )
    model_package_id: Optional[StrictStr] | Ref(STRING_KIND, allow_none=True) = Field(
        default=None,
        description=(
            "Exact model package to load, one for every image of the step; "
            "None lets the loader choose. A selector may choose it per run, "
            "not per image. A model supplied without a package id rejects a "
            "package. List a model's package ids with "
            'inference_models.AutoModel.describe_model("<model_id>").'
        ),
        examples=[None, "$inputs.model_package_id"],
    )

    @field_validator("model_id", "model_package_id")
    @classmethod
    def _reject_empty(cls, value: Optional[str]) -> Optional[str]:
        if value == "":
            raise ValueError("must be a non-empty string")

        return value


class ClassFilteredModelParams(ModelSelectionParams):
    class_filter: Optional[List[StrictStr]] | Ref(
        LIST_OF_VALUES_KIND, allow_none=True
    ) = Field(
        default=None,
        description=(
            "Class names to keep for every image of the step; omit or null to "
            "keep every class. Every name must be a class of the serving model. "
            "A selector may choose the list per run, not per image. Applied "
            "after the model's own post-processing."
        ),
        examples=[["person", "car"], "$inputs.class_filter"],
    )

    @field_validator("class_filter")
    @classmethod
    def _reject_empty_filter(cls, value: Any) -> Any:
        if isinstance(value, list) and not value:
            raise ValueError(EMPTY_CLASS_FILTER_MESSAGE)

        return value


class DetectionParams(ClassFilteredModelParams):
    iou_threshold: Optional[StrictFloat] | Ref(FLOAT_KIND) = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            f"NMS IoU threshold, 0..1. Unset: {DEFAULT_IOU_THRESHOLD} for models "
            "with NMS. Setting it for a model without NMS (e.g. RF-DETR) fails "
            "the step."
        ),
        examples=[0.5, "$inputs.iou_threshold"],
    )
    max_detections: Optional[StrictInt] | Ref(INTEGER_KIND) = Field(
        default=None,
        ge=1,
        description=(
            f"Maximum detections per image. Unset: {DEFAULT_MAX_DETECTIONS} for "
            "models that read it. Setting it for a model that does not read it "
            "fails the step."
        ),
        examples=[100, "$inputs.max_detections"],
    )
    class_agnostic_nms: Optional[StrictBool] | Ref(BOOLEAN_KIND) = Field(
        default=None,
        description=(
            "Run NMS across classes. Unset: False for models with NMS. Setting "
            "it for a model without NMS fails the step."
        ),
        examples=[True, "$inputs.class_agnostic_nms"],
    )


def model_dependencies(
    params: ModelSelectionParams, *, task_type: str
) -> List[DependentResource]:
    """Describe the model requested by one batched block.

    Args:
        params: Validated model selection fields.
        task_type: Prediction family of the calling block.

    Returns:
        The dependency including any selected package ID.
    """
    resources = [
        DependentResource(
            resource_type="model",
            identifier=params.model_id,
            details={
                "resource": "models",
                "task_type": task_type,
                "model_package_id": params.model_package_id,
            },
        )
    ]

    return resources
