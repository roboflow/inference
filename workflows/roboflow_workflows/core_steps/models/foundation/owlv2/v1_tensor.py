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
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlockManifest,
    roboflow_platform_model,
)


class BlockManifest(v1.BlockManifest):
    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="predictions",
                kind=[TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND],
            )
        ]

    def discover_dependent_resources(self) -> List[DependentResource]:
        return [roboflow_platform_model(model_id=self.model_id)]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.MODEL_INFERENCE]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )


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
