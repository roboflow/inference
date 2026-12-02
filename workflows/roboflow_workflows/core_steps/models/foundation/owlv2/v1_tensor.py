from typing import List, Type

from roboflow_workflows.core_steps.common.tensor_native import (
    native_detections_from_inference_predictions,
)
from roboflow_workflows.core_steps.models.foundation.owlv2 import v1
from roboflow_workflows.environment import WORKFLOWS_IMAGE_TENSOR_DEVICE
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.prototypes.block import BlockResult, WorkflowBlockManifest


class BlockManifest(v1.BlockManifest):
    discover_work_operations = v1.BlockManifest.discover_work_operations
    discover_dependent_resources = v1.BlockManifest.discover_dependent_resources
    get_actual_restrictions = v1.BlockManifest.get_actual_restrictions

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="predictions",
                kind=[TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND],
            )
        ]


class OwlV2ModelBlockV1(v1.OwlV2ModelBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    @staticmethod
    def _format_predictions(images, responses, text_prompts) -> BlockResult:
        names = dict(enumerate(text_prompts))
        return [
            {
                "predictions": native_detections_from_inference_predictions(
                    image=image,
                    predictions=response["predictions"],
                    class_names=names,
                    prediction_type="object-detection",
                    device=WORKFLOWS_IMAGE_TENSOR_DEVICE,
                )
            }
            for image, response in zip(images, responses)
        ]
