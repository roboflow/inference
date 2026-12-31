"""Native OBB model block with the same explicit task identity as the server."""

from typing import List, Literal, Optional, Union

from pydantic import ConfigDict, Field, PositiveInt
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import (
    native_obb_from_inference,
    native_obb_to_tensor,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_batch_of_sv_detections,
)
from roboflow_workflows.core_steps.visualizations.common.utils import ensure_color_image
from roboflow_workflows.environment import (
    ENABLE_TENSOR_DATA_REPRESENTATION,
    HOSTED_DETECT_URL,
    LOCAL_INFERENCE_API_URL,
    WORKFLOWS_REMOTE_API_KEY_TRANSPORT,
    WORKFLOWS_REMOTE_API_TARGET,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    IMAGE_KIND,
    INTEGER_KIND,
    LIST_OF_VALUES_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    ROBOFLOW_MODEL_ID_KIND,
    FloatZeroToOne,
    ImageInputField,
    RoboflowModelField,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
    roboflow_platform_model,
)
from roboflow_workflows.prototypes.models_provider import ModelsProvider

from inference_sdk import InferenceConfiguration, InferenceHTTPClient


class BlockManifest(WorkflowBlockManifest):
    """Native OBB inputs and output kind, without ordinary detection compatibility."""

    model_config = ConfigDict(
        json_schema_extra={
            "name": "Oriented Object Detection Model",
            "version": "v1",
            "block_type": "model",
            "short_description": "Detect objects with rotated bounding boxes and "
            "predict which way they face when heading is enabled.",
            "license": "Apache-2.0",
            "search_keywords": [
                "obb",
                "rfdetr",
                "rf-detr",
                "rotated bounding boxes",
                "oriented bounding boxes",
            ],
            "ui_manifest": {
                "section": "model",
                "icon": "far fa-chart-network",
                "blockPriority": 0,
                "inference": True,
            },
        }
    )
    type: Literal["roboflow_core/roboflow_oriented_object_detection_model@v1"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    model_id: Union[Selector(kind=[ROBOFLOW_MODEL_ID_KIND]), str] = RoboflowModelField
    confidence: Union[FloatZeroToOne, Selector(kind=[FLOAT_ZERO_TO_ONE_KIND])] = Field(
        default=0.5,
        description="Minimum sigmoid class confidence.",
        examples=[0.5, "$inputs.confidence"],
    )
    max_detections: Union[PositiveInt, Selector(kind=[INTEGER_KIND])] = Field(
        default=300,
        description="Maximum native detections per image.",
        examples=[300, "$inputs.max_detections"],
    )
    class_filter: Union[Optional[List[str]], Selector(kind=[LIST_OF_VALUES_KIND])] = (
        Field(
            default=None,
            description="Optional frozen class names to retain.",
            examples=[["forklift"], "$inputs.class_filter"],
        )
    )

    @classmethod
    def get_compatible_task_types(cls):
        return ["oriented-object-detection"]

    @classmethod
    def get_parameters_accepting_batches(cls):
        return ["images"]

    @classmethod
    def describe_outputs(cls):
        return [
            OutputDefinition(
                name="predictions", kind=[ORIENTED_OBJECT_DETECTION_PREDICTION_KIND]
            )
        ]

    @classmethod
    def get_execution_engine_compatibility(cls):
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        """Declare native model inference.

        Returns:
            The work performed by this block.
        """
        return [WorkOperation.MODEL_INFERENCE]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        """Declare the selected native model.

        Returns:
            The model dependency, retaining selectors for discovery.
        """
        return [roboflow_platform_model(model_id=self.model_id)]


class RoboflowOrientedObjectDetectionModelBlockV1(WorkflowBlock):
    """Execute the native model and preserve geometry/front in Workflow transport."""

    def __init__(self, model_manager: ModelsProvider, api_key, step_execution_mode):
        self._model_manager = model_manager
        self._api_key = api_key
        self._mode = step_execution_mode

    @classmethod
    def get_init_parameters(cls):
        return ["model_manager", "api_key", "step_execution_mode"]

    @classmethod
    def get_manifest(cls):
        return BlockManifest

    def run(
        self,
        images: Batch[WorkflowImageData],
        model_id,
        confidence,
        max_detections,
        class_filter,
    ):
        """Infer and attach the exact image/crop lineage to native detections.

        Args:
            images: Workflow input images or crops.
            model_id: Native registered model version.
            confidence: Numeric sigmoid threshold.
            max_detections: Per-image output cap.
            class_filter: Optional accepted class names.

        Returns:
            Native prediction output for each input image.
        """
        if self._mode is StepExecutionMode.LOCAL:
            self._model_manager.add_model(model_id=model_id, api_key=self._api_key)
            responses = self._model_manager.run_oriented_object_detection(
                model_id=model_id,
                images=[i.to_inference_format(numpy_preferred=True) for i in images],
                api_key=self._api_key,
                confidence=confidence,
                max_detections=max_detections,
                class_filter=class_filter,
            )
        elif self._mode is StepExecutionMode.REMOTE:
            # The hosted API serves this task on the API v0 route /{model_id}; a
            # self-hosted server also has /infer/oriented_object_detection (API v1).
            hosted = WORKFLOWS_REMOTE_API_TARGET == "hosted"
            client = InferenceHTTPClient(
                api_url=HOSTED_DETECT_URL if hosted else LOCAL_INFERENCE_API_URL,
                api_key=self._api_key,
            )
            if hosted:
                client.select_api_v0()
            else:
                client.select_api_v1()
            client.configure(
                InferenceConfiguration(
                    api_key_transport=WORKFLOWS_REMOTE_API_KEY_TRANSPORT,
                    confidence_threshold=confidence,
                    max_detections=max_detections,
                    class_filter=class_filter,
                    client_downsizing_disabled=True,
                )
            )
            responses = client.infer(
                [i.base64_image for i in images], model_id=model_id
            )
            responses = responses if isinstance(responses, list) else [responses]
        else:
            raise ValueError("Unknown native OBB step execution mode")
        detections = [native_obb_from_inference(r) for r in responses]
        detections = attach_parents_coordinates_to_batch_of_sv_detections(
            images=images, predictions=detections
        )
        if ENABLE_TENSOR_DATA_REPRESENTATION:
            detections = [native_obb_to_tensor(d) for d in detections]
        return [{"predictions": d} for d in detections]


class NativeOBBVisualizationManifest(WorkflowBlockManifest):
    """Draw native footprints and fronts without axis-aligned replacement."""

    model_config = ConfigDict(
        json_schema_extra={
            "name": "Oriented Box Visualization",
            "version": "v1",
            "block_type": "visualization",
            "short_description": "Draw rotated bounding boxes and highlight the "
            "front edge when available.",
            "license": "Apache-2.0",
            "deprecated": True,
            "deprecation_message": "This block is deprecated. Use the [Bounding Box Visualization](bounding_box_visualization.md) block in version 2 instead: it draws oriented boxes and can mark their front edge.",
            "search_keywords": [
                "obb",
                "annotator",
                "rotated bounding boxes",
                "oriented bounding boxes",
            ],
            "ui_manifest": {
                "section": "visualization",
                "icon": "far fa-object-group",
                "blockPriority": 0,
            },
        }
    )
    type: Literal["roboflow_core/oriented_box_visualization@v1"]
    image: Selector(kind=[IMAGE_KIND]) = Field(
        description="Image in the same frame as the detections."
    )
    predictions: Selector(kind=[ORIENTED_OBJECT_DETECTION_PREDICTION_KIND]) = Field(
        description="Native rectangles or ordered quadrilaterals."
    )
    thickness: int = Field(default=2, gt=0, description="Outline thickness in pixels.")

    @classmethod
    def describe_outputs(cls):
        return [OutputDefinition(name="image", kind=[IMAGE_KIND])]

    @classmethod
    def get_execution_engine_compatibility(cls):
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        """Declare native footprint visualization.

        Returns:
            The work performed by this block.
        """
        return [WorkOperation.VISUALIZATION]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        """Declare unrestricted execution.

        Args:
            ignore_environment_restrictions: Whether to omit host restrictions.

        Returns:
            A complete empty restriction declaration.
        """
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        """Declare that no external resources are required.

        Returns:
            A complete empty resource declaration.
        """
        return []


class NativeOBBVisualizationBlockV1(WorkflowBlock):
    """Render the current ordered corner carrier in either representation."""

    @classmethod
    def get_manifest(cls):
        return NativeOBBVisualizationManifest

    def run(self, image, predictions, thickness):
        """Draw a copy of the input image and return it.

        Args:
            image: Workflow image.
            predictions: Native prediction carrier.
            thickness: Outline width.

        Returns:
            Annotated image output.
        """
        from roboflow_workflows.core_steps.common.oriented import (
            _native_obb_to_sv,
            annotate_native_obb,
        )

        image = ensure_color_image(image)

        scene = image.numpy_image.copy()
        annotated = annotate_native_obb(
            scene, _native_obb_to_sv(predictions), thickness=thickness
        )
        return {
            "image": WorkflowImageData.copy_and_replace(
                origin_image_data=image, numpy_image=annotated
            )
        }
