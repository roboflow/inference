import logging
from typing import Dict, List, Literal, Optional, Type, Union

import numpy as np
import requests
import supervision as sv
from pycocotools import mask as mask_utils
from pydantic import ConfigDict, Field, model_validator, validator
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.inference_response_entities import (
    InferenceResponseImage,
    InstanceSegmentationInferenceResponse,
)
from roboflow_workflows.core_steps.common.segmentation_entities import (
    InstanceSegmentationPrediction,
    InstanceSegmentationRLEPrediction,
    Point,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_batch_of_sv_detections,
    attach_prediction_type_info_to_sv_detections_batch,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.prompts import (
    Sam3Prompt,
)
from roboflow_workflows.core_steps.models.workload_presets import (
    REQUIRES_GPU_FOR_LOCAL_EXECUTION,
    hosted_endpoint_disabled_by_flag,
)
from roboflow_workflows.environment import (
    API_BASE_URL,
    CORE_MODEL_SAM3_ENABLED,
    HOSTED_CORE_MODEL_URL,
    LOCAL_INFERENCE_API_URL,
    ROBOFLOW_INTERNAL_SERVICE_NAME,
    ROBOFLOW_INTERNAL_SERVICE_SECRET,
    SAM3_EXEC_MODE,
    WORKFLOWS_REMOTE_API_KEY_TRANSPORT,
    WORKFLOWS_REMOTE_API_TARGET,
    WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
)
from roboflow_workflows.execution_engine.constants import (
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    RLE_MASK_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    DICTIONARY_KIND,
    FLOAT_KIND,
    IMAGE_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    LIST_OF_VALUES_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    ROBOFLOW_MODEL_ID_KIND,
    STRING_KIND,
    ImageInputField,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
    incomplete_discovery,
    invalid_resource_identifier_problem,
)
from roboflow_workflows.offline import ensure_builtin_remote_execution_allowed
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    DependentResourceType,
    Runtime,
    Severity,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
    roboflow_platform_model,
)
from roboflow_workflows.prototypes.models_provider import ModelsProvider
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
)

from inference_sdk import InferenceConfiguration, InferenceHTTPClient

logger = get_logger(__name__)

SHORT_DESCRIPTION = "Run SAM3 with text prompts for zero-shot segmentation."

LONG_DESCRIPTION = """
Run Segment Anything 3 (SAM3), a zero-shot instance segmentation model, on an image.

You can use text prompts for open-vocabulary segmentation - just specify class names and SAM3 will
segment those objects in the image.

This block supports two output formats:
- **rle** (default): Returns masks in RLE (Run-Length Encoding) format, which is more memory-efficient
- **polygons**: Returns polygon coordinates for each mask

RLE format is recommended for high-resolution images or workflows with many detections.
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "SAM 3",
            "version": "v3",
            "short_description": SHORT_DESCRIPTION,
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": [
                "Sam",
                "SAM3",
                "segment anything",
                "segment anything 3",
            ],
            "ui_manifest": {
                "section": "model",
                "icon": "fa-solid fa-eye",
                "blockPriority": 9.48,
                "needsGPU": True,
                "inference": True,
            },
        },
        protected_namespaces=(),
    )

    type: Literal["roboflow_core/sam3@v3"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField

    model_id: Union[Selector(kind=[ROBOFLOW_MODEL_ID_KIND]), Optional[str]] = Field(
        default="sam3/sam3_final",
        description="model version. You only need to change this for fine tuned sam3 models.",
        examples=[
            "sam3/sam3_final",
            "$inputs.model_variant",
        ],
    )

    class_names: Optional[
        Union[List[str], str, Selector(kind=[LIST_OF_VALUES_KIND, STRING_KIND])]
    ] = Field(
        title="Class Names",
        default=None,
        description="List of classes to recognise",
        examples=[["car", "person"], "$inputs.classes"],
    )
    class_mapping: Optional[Union[Dict[str, str], Selector(kind=[DICTIONARY_KIND])]] = (
        Field(
            default=None,
            title="Class Mapping",
            description="Maps class names in predictions to different output names. Applied after inference, e.g. {'cat': 'gato'} renames 'cat' predictions to 'gato'.",
            examples=[{"cat": "gato", "dog": "perro"}],
        )
    )
    confidence: Union[Selector(kind=[FLOAT_KIND]), float] = Field(
        default=0.5,
        title="Confidence Threshold",
        description="Minimum confidence threshold for predicted masks",
        examples=[0.3],
    )

    per_class_confidence: Optional[
        Union[List[float], Selector(kind=[LIST_OF_VALUES_KIND])]
    ] = Field(
        default=None,
        title="Per-Class Confidence",
        description="List of confidence thresholds per class (must match class_names length)",
        examples=[[0.3, 0.5, 0.7]],
    )

    apply_nms: Union[Selector(kind=[BOOLEAN_KIND]), bool] = Field(
        default=True,
        title="Apply NMS",
        description="Whether to apply Non-Maximum Suppression across prompts",
    )

    nms_iou_threshold: Union[Selector(kind=[FLOAT_KIND]), float] = Field(
        default=0.9,
        title="NMS IoU Threshold",
        description="IoU threshold for cross-prompt NMS. Must be in [0.0, 1.0]",
        examples=[0.5, 0.9],
    )

    output_format: Literal["rle", "polygons"] = Field(
        default="rle",
        title="Output Format",
        description="'rle' returns efficient RLE encoding (recommended), 'polygons' returns polygon coordinates",
        examples=["rle", "polygons"],
    )

    use_compact_masks: bool = Field(
        default=False,
        title="Use Compact Masks",
        description=(
            "Opt in to crop-scoped CompactMask objects instead of dense NumPy masks "
            "for RLE predictions. Enable only when downstream blocks support "
            "CompactMask; custom blocks requiring NumPy arrays must explicitly "
            "convert with np.asarray(predictions.mask). Polygon output and "
            "tensor-native execution are unchanged."
        ),
        examples=[False, True],
    )

    @validator("nms_iou_threshold")
    def _validate_nms_iou_threshold(cls, v):
        if isinstance(v, (int, float)) and (v < 0.0 or v > 1.0):
            raise ValueError("nms_iou_threshold must be between 0.0 and 1.0")
        return v

    @model_validator(mode="after")
    def _validate_per_class_confidence_length(self) -> "BlockManifest":
        if not isinstance(self.per_class_confidence, list):
            return self

        # Determine class_names length, handling both list and comma-separated string
        if isinstance(self.class_names, list):
            class_names_length = len(self.class_names)
        elif isinstance(self.class_names, str):
            class_names_length = len(self.class_names.split(","))
        else:
            return self

        if len(self.per_class_confidence) != class_names_length:
            raise ValueError(
                f"per_class_confidence length ({len(self.per_class_confidence)}) "
                f"must match class_names length ({class_names_length})"
            )
        return self

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images", "boxes"]

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="predictions",
                kind=[
                    # RLE first since it's the default and more efficient
                    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    INSTANCE_SEGMENTATION_PREDICTION_KIND,
                ],
            ),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        """Return the block's coarse execution restrictions.

        Returns:
            Restrictions that apply on this host, each with a stable ``code``.
        """
        restrictions = [
            RuntimeRestriction(
                code="requires_gpu_for_local_execution",
                severity=Severity.HARD,
                note="Requires a GPU; run_locally() loads a model that needs CUDA.",
                applies_to_runtimes=[Runtime.SELF_HOSTED_CPU],
                applies_to_step_execution_modes=[StepExecutionMode.LOCAL],
            ),
        ]
        if not CORE_MODEL_SAM3_ENABLED:
            restrictions.append(
                RuntimeRestriction(
                    code="hosted_endpoint_disabled_by_flag",
                    severity=Severity.HARD,
                    note=(
                        "CORE_MODEL_SAM3_ENABLED=False on Roboflow Hosted "
                        "Serverless: the SAM3 endpoint is not registered, so "
                        "run_remotely() returns 404."
                    ),
                    applies_to_runtimes=[Runtime.HOSTED_SERVERLESS],
                    applies_to_step_execution_modes=[StepExecutionMode.REMOTE],
                )
            )
        return restrictions

    @classmethod
    def get_supported_model_variants(cls) -> Optional[List[str]]:
        """Return list of model_id variants that can satisfy this block."""
        return ["sam3/sam3_final"]

    def discover_dependent_resources(
        self,
    ) -> Optional[Union[List[DependentResource], Discovery[DependentResource]]]:
        """Declare the SAM3 model this step uses.

        Returns:
            ``[]`` under proxy execution (``SAM3_EXEC_MODE == "remote"``): the
            proxy runs its own fixed SAM3 server-side. Otherwise the platform
            model named by ``model_id`` (a selector is returned verbatim). A
            missing ``model_id`` (``None``) gives an incomplete discovery with
            an ``invalid_resource_identifier`` problem.
        """
        if SAM3_EXEC_MODE == "remote":
            # Proxy execution ignores the configured model id — the proxy runs
            # its own fixed SAM3 server-side; nothing to declare.
            return []
        if self.model_id is None:
            # LOCAL and SDK REMOTE execution both pass `model_id` on, and None
            # names no model: the resource is unknown, not a known absence.
            missing_model_id = invalid_resource_identifier_problem(
                node_id=f"$steps.{self.name}",
                declaration="resources",
                field="model_id",
                resource_type=DependentResourceType.ROBOFLOW_PLATFORM_MODEL.value,
            )
            return incomplete_discovery([], [missing_model_id])
        return [roboflow_platform_model(model_id=self.model_id)]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.MODEL_INFERENCE]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return actual_restrictions_of(
            declared=[
                REQUIRES_GPU_FOR_LOCAL_EXECUTION,
                hosted_endpoint_disabled_by_flag("CORE_MODEL_SAM3_ENABLED"),
            ],
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )


class SegmentAnything3BlockV3(WorkflowBlock):

    def __init__(
        self,
        model_manager: ModelsProvider,
        api_key: Optional[str],
        step_execution_mode: StepExecutionMode,
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        self._model_manager = model_manager
        self._api_key = api_key
        self._step_execution_mode = step_execution_mode
        self._platform_client = platform_client

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return ["model_manager", "api_key", "step_execution_mode", "platform_client"]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        images: Batch[WorkflowImageData],
        model_id: str,
        class_names: Optional[Union[List[str], str]],
        confidence: float,
        class_mapping: Optional[Dict[str, str]] = None,
        per_class_confidence: Optional[List[float]] = None,
        apply_nms: bool = True,
        nms_iou_threshold: float = 0.9,
        output_format: Literal["rle", "polygons"] = "rle",
        use_compact_masks: bool = False,
    ) -> BlockResult:
        """Run SAM3 with an opt-in compact representation for RLE predictions.

        Args:
            images: Images in workflow batch order.
            model_id: SAM3 model identifier.
            class_names: Text prompts in class order.
            confidence: Minimum prediction confidence.
            class_mapping: Optional mapping of predicted class names.
            per_class_confidence: Optional confidence thresholds in prompt order.
            apply_nms: Whether to suppress overlapping masks.
            nms_iou_threshold: Mask overlap threshold for suppression.
            output_format: RLE or polygon prediction format.
            use_compact_masks: Use CompactMask for RLE output; defaults to dense NumPy masks.

        Returns:
            Predictions aligned with the input image order.
        """

        if isinstance(class_names, str):
            class_names = class_names.split(",")
        elif isinstance(class_names, list):
            class_names = class_names
        else:
            raise ValueError(f"Invalid class names type: {type(class_names)}")

        if SAM3_EXEC_MODE == "remote":
            logger.debug("Running SAM3 v3 via inference proxy (SAM3_EXEC_MODE=remote)")
            result = self.run_via_request(
                images=images,
                class_names=class_names,
                confidence=confidence,
                per_class_confidence=per_class_confidence,
                apply_nms=apply_nms,
                nms_iou_threshold=nms_iou_threshold,
                output_format=output_format,
                use_compact_masks=use_compact_masks,
            )
        elif self._step_execution_mode is StepExecutionMode.LOCAL:
            logger.debug(f"Running SAM3 v3 locally with output_format={output_format}")
            result = self.run_locally(
                images=images,
                model_id=model_id,
                class_names=class_names,
                confidence=confidence,
                per_class_confidence=per_class_confidence,
                apply_nms=apply_nms,
                nms_iou_threshold=nms_iou_threshold,
                output_format=output_format,
                use_compact_masks=use_compact_masks,
            )
        elif self._step_execution_mode is StepExecutionMode.REMOTE:
            logger.debug("Running SAM3 v3 remotely via SDK")
            result = self.run_remotely(
                images=images,
                model_id=model_id,
                class_names=class_names,
                confidence=confidence,
                per_class_confidence=per_class_confidence,
                apply_nms=apply_nms,
                nms_iou_threshold=nms_iou_threshold,
                output_format=output_format,
                use_compact_masks=use_compact_masks,
            )
        else:
            raise ValueError(
                f"Unknown step execution mode: {self._step_execution_mode}"
            )

        if class_mapping:
            result = self._apply_class_mapping(result, class_mapping)
        return result

    def run_locally(
        self,
        images: Batch[WorkflowImageData],
        model_id: str,
        class_names: Optional[List[str]],
        confidence: float,
        per_class_confidence: Optional[List[float]] = None,
        apply_nms: bool = True,
        nms_iou_threshold: float = 0.9,
        output_format: Literal["rle", "polygons"] = "rle",
        use_compact_masks: bool = False,
    ) -> BlockResult:
        """Run SAM3 locally and prepare workflow predictions.

        Args:
            images: Images in workflow batch order.
            model_id: SAM3 model identifier.
            class_names: Text prompts in class order.
            confidence: Minimum prediction confidence.
            per_class_confidence: Optional confidence thresholds in prompt order.
            apply_nms: Whether to suppress overlapping masks.
            nms_iou_threshold: Mask overlap threshold for suppression.
            output_format: RLE or polygon prediction format.
            use_compact_masks: Use CompactMask for RLE output; defaults to dense NumPy masks.

        Returns:
            Predictions aligned with the input image order.
        """
        if class_names is None:
            class_names = []
        if len(class_names) == 0:
            class_names.append(None)

        self._model_manager.add_model(
            model_id=model_id,
            api_key=self._api_key,
        )

        # Determine format to request from model
        model_format = "rle" if output_format == "rle" else "polygon"

        all_detections = []
        for single_image in images:
            # Build unified prompt list: one per class name
            unified_prompts: List[Sam3Prompt] = []
            for idx, class_name in enumerate(class_names):
                prompt_thresh = (
                    per_class_confidence[idx] if per_class_confidence else None
                )
                unified_prompts.append(
                    Sam3Prompt(
                        type="text", text=class_name, output_prob_thresh=prompt_thresh
                    )
                )

            # Single batched request with all prompts
            sam3_response = self._model_manager.run_sam3_segmentation(
                model_id=model_id,
                image=single_image.to_inference_format(numpy_preferred=True),
                prompts=[
                    prompt.model_dump(exclude_none=True) for prompt in unified_prompts
                ],
                api_key=self._api_key,
                output_prob_thresh=confidence,
                nms_iou_threshold=nms_iou_threshold if apply_nms else None,
                format=model_format,
            )[0]

            image_width = single_image.numpy_image.shape[1]
            image_height = single_image.numpy_image.shape[0]

            if output_format == "rle":
                # RLE output: build sv.Detections with RLE in data
                detections = self._convert_rle_response_to_sv_detections(
                    sam3_response=sam3_response,
                    class_names=class_names,
                    confidence=confidence,
                    image_height=image_height,
                    image_width=image_width,
                )
            else:
                # Polygon output: use existing conversion
                inference_response = self._convert_polygon_response_to_inference_format(
                    sam3_response=sam3_response,
                    class_names=class_names,
                    confidence=confidence,
                    image_height=image_height,
                    image_width=image_width,
                )
                detections = sv.Detections.from_inference(
                    inference_response.model_dump(by_alias=True, exclude_none=True)
                )
                detections[DETECTION_ID_KEY] = np.array(
                    [p.detection_id for p in inference_response.predictions]
                )
                detections[PARENT_ID_KEY] = np.array([""] * len(detections))
                detections[IMAGE_DIMENSIONS_KEY] = np.array(
                    [[image_height, image_width]] * len(detections)
                )

            all_detections.append(detections)

        return self._post_process_result(
            images=images,
            predictions=all_detections,
            output_format=output_format,
            use_compact_masks=use_compact_masks,
        )

    def run_remotely(
        self,
        images: Batch[WorkflowImageData],
        model_id: str,
        class_names: Optional[List[str]],
        confidence: float,
        per_class_confidence: Optional[List[float]] = None,
        apply_nms: bool = True,
        nms_iou_threshold: float = 0.9,
        output_format: Literal["rle", "polygons"] = "rle",
        use_compact_masks: bool = False,
    ) -> BlockResult:
        """Run per-image SAM3 requests with bounded SDK concurrency.

        Args:
            images: Images in workflow batch order.
            model_id: SAM3 model identifier.
            class_names: Text prompts in class order.
            confidence: Default minimum prediction confidence.
            per_class_confidence: Optional confidence overrides in prompt order.
            apply_nms: Whether the server suppresses overlapping masks.
            nms_iou_threshold: Mask overlap threshold for suppression.
            output_format: Requested RLE or polygon response representation.
            use_compact_masks: Opt in to compact masks for RLE predictions.

        Returns:
            Predictions aligned with the input image order.
        """
        ensure_builtin_remote_execution_allowed("SAM3 remote execution")
        results: List[dict] = []
        group_size = max(1, WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS)
        for start in range(0, len(images), group_size):
            # Finish conversion and release response data before the next group.
            # An HTTP failure propagates here, preventing any later dispatch.
            results.extend(
                self._run_remote_batch(
                    images=images[start : start + group_size],
                    model_id=model_id,
                    class_names=class_names,
                    confidence=confidence,
                    per_class_confidence=per_class_confidence,
                    apply_nms=apply_nms,
                    nms_iou_threshold=nms_iou_threshold,
                    output_format=output_format,
                    use_compact_masks=use_compact_masks,
                )
            )
        return results

    def _run_remote_batch(
        self,
        images: Batch[WorkflowImageData],
        model_id: str,
        class_names: Optional[List[str]],
        confidence: float,
        per_class_confidence: Optional[List[float]] = None,
        apply_nms: bool = True,
        nms_iou_threshold: float = 0.9,
        output_format: Literal["rle", "polygons"] = "rle",
        use_compact_masks: bool = False,
    ) -> BlockResult:
        """Request and convert one concurrency-sized group of images."""
        ensure_builtin_remote_execution_allowed("SAM3 remote execution")
        if len(images) == 0:
            return []

        if class_names is None:
            class_names = []
        if len(class_names) == 0:
            class_names.append(None)

        api_url = (
            LOCAL_INFERENCE_API_URL
            if WORKFLOWS_REMOTE_API_TARGET != "hosted"
            else HOSTED_CORE_MODEL_URL
        )
        client = InferenceHTTPClient(
            api_url=api_url,
            api_key=self._api_key,
        )
        client.configure(
            InferenceConfiguration(
                api_key_transport=WORKFLOWS_REMOTE_API_KEY_TRANSPORT,
                # The endpoint segments exactly one image per request.
                max_batch_size=1,
                max_concurrent_requests=WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
            )
        )
        if WORKFLOWS_REMOTE_API_TARGET == "hosted":
            client.select_api_v0()

        model_format = "rle" if output_format == "rle" else "polygon"

        http_prompts: List[dict] = []
        for idx, class_name in enumerate(class_names):
            prompt_data = {"type": "text", "text": class_name}
            if per_class_confidence is not None:
                prompt_data["output_prob_thresh"] = per_class_confidence[idx]
            http_prompts.append(prompt_data)

        responses = client.sam3_concept_segment(
            inference_input=[single_image.base64_image for single_image in images],
            prompts=http_prompts,
            model_id=model_id,
            output_prob_thresh=confidence,
            nms_iou_threshold=nms_iou_threshold if apply_nms else None,
            format=model_format,
        )
        # A single-image batch comes back as a bare dict.
        if not isinstance(responses, list):
            responses = [responses]
        if len(responses) != len(images):
            raise ValueError(
                f"SAM3 returned {len(responses)} responses for {len(images)} images"
            )

        all_detections = []
        for single_image, resp_json in zip(images, responses):
            image_width = single_image.numpy_image.shape[1]
            image_height = single_image.numpy_image.shape[0]

            if output_format == "rle":
                detections = self._convert_rle_json_response_to_sv_detections(
                    resp_json=resp_json,
                    class_names=class_names,
                    confidence=confidence,
                    image_height=image_height,
                    image_width=image_width,
                )
            else:
                inference_response = (
                    self._convert_polygon_json_response_to_inference_format(
                        resp_json=resp_json,
                        class_names=class_names,
                        confidence=confidence,
                        image_height=image_height,
                        image_width=image_width,
                    )
                )
                detections = sv.Detections.from_inference(
                    inference_response.model_dump(by_alias=True, exclude_none=True)
                )
                detections[DETECTION_ID_KEY] = np.array(
                    [p.detection_id for p in inference_response.predictions]
                )
                detections[PARENT_ID_KEY] = np.array([""] * len(detections))
                detections[IMAGE_DIMENSIONS_KEY] = np.array(
                    [[image_height, image_width]] * len(detections)
                )

            all_detections.append(detections)

        return self._post_process_result(
            images=images,
            predictions=all_detections,
            output_format=output_format,
            use_compact_masks=use_compact_masks,
        )

    def run_via_request(
        self,
        images: Batch[WorkflowImageData],
        class_names: Optional[List[str]],
        confidence: float,
        per_class_confidence: Optional[List[float]] = None,
        apply_nms: bool = True,
        nms_iou_threshold: float = 0.9,
        output_format: Literal["rle", "polygons"] = "rle",
        use_compact_masks: bool = False,
    ) -> BlockResult:
        """Run SAM3 through the inference proxy and prepare predictions.

        Args:
            images: Images in workflow batch order.
            class_names: Text prompts in class order.
            confidence: Minimum prediction confidence.
            per_class_confidence: Optional confidence thresholds in prompt order.
            apply_nms: Whether to suppress overlapping masks.
            nms_iou_threshold: Mask overlap threshold for suppression.
            output_format: RLE or polygon prediction format.
            use_compact_masks: Use CompactMask for RLE output; defaults to dense NumPy masks.

        Returns:
            Predictions aligned with the input image order.
        """
        ensure_builtin_remote_execution_allowed("SAM3 inference proxy execution")
        if class_names is None:
            class_names = []
        if len(class_names) == 0:
            class_names.append(None)

        endpoint = f"{API_BASE_URL}/inferenceproxy/seg-preview"
        api_key = self._api_key
        model_format = "rle" if output_format == "rle" else "polygon"

        all_detections = []
        for single_image in images:
            # Build unified prompt list payloads for HTTP
            http_prompts: List[dict] = []
            for idx, class_name in enumerate(class_names):
                prompt_data = {"type": "text", "text": class_name}
                if per_class_confidence is not None:
                    prompt_data["output_prob_thresh"] = per_class_confidence[idx]
                http_prompts.append(prompt_data)

            # Prepare image for remote API (base64)
            http_image = {"type": "base64", "value": single_image.base64_image}

            payload = {
                "image": http_image,
                "prompts": http_prompts,
                "output_prob_thresh": confidence,
                "nms_iou_threshold": nms_iou_threshold if apply_nms else None,
                "format": model_format,
            }

            try:
                headers = {"Content-Type": "application/json"}
                if ROBOFLOW_INTERNAL_SERVICE_NAME:
                    headers["X-Roboflow-Internal-Service-Name"] = (
                        ROBOFLOW_INTERNAL_SERVICE_NAME
                    )
                if ROBOFLOW_INTERNAL_SERVICE_SECRET:
                    headers["X-Roboflow-Internal-Service-Secret"] = (
                        ROBOFLOW_INTERNAL_SERVICE_SECRET
                    )

                headers = self._platform_client.build_api_headers(
                    explicit_headers=headers
                )

                response = requests.post(
                    self._platform_client.wrap_url(f"{endpoint}?api_key={api_key}"),
                    json=payload,
                    headers=headers,
                    timeout=60,
                )
                response.raise_for_status()
                resp_json = response.json()
            except Exception as e:
                raise Exception(f"SAM3 request failed: {e}")

            image_width = single_image.numpy_image.shape[1]
            image_height = single_image.numpy_image.shape[0]

            if output_format == "rle":
                # RLE output
                detections = self._convert_rle_json_response_to_sv_detections(
                    resp_json=resp_json,
                    class_names=class_names,
                    confidence=confidence,
                    image_height=image_height,
                    image_width=image_width,
                )
            else:
                # Polygon output
                inference_response = (
                    self._convert_polygon_json_response_to_inference_format(
                        resp_json=resp_json,
                        class_names=class_names,
                        confidence=confidence,
                        image_height=image_height,
                        image_width=image_width,
                    )
                )
                detections = sv.Detections.from_inference(
                    inference_response.model_dump(by_alias=True, exclude_none=True)
                )
                detections[DETECTION_ID_KEY] = np.array(
                    [p.detection_id for p in inference_response.predictions]
                )
                detections[PARENT_ID_KEY] = np.array([""] * len(detections))
                detections[IMAGE_DIMENSIONS_KEY] = np.array(
                    [[image_height, image_width]] * len(detections)
                )

            all_detections.append(detections)

        return self._post_process_result(
            images=images,
            predictions=all_detections,
            output_format=output_format,
            use_compact_masks=use_compact_masks,
        )

    @staticmethod
    def build_rle_prediction(
        rle: dict,
        bbox: List[float],
        pred_confidence: float,
        class_name: str,
        class_id: int,
    ) -> InstanceSegmentationRLEPrediction:
        x, y, w, h = bbox
        return InstanceSegmentationRLEPrediction(
            **{
                "x": x + w / 2,
                "y": y + h / 2,
                "width": w,
                "height": h,
                "confidence": pred_confidence,
                "class": class_name,
                "class_id": class_id,
                "rle": rle,
            }
        )

    @staticmethod
    def build_rle_detections(
        predictions: List[InstanceSegmentationRLEPrediction],
        image_height: int,
        image_width: int,
    ) -> sv.Detections:
        if len(predictions) == 0:
            return sv.Detections.empty()

        xyxy_list = []
        for p in predictions:
            x1 = p.x - p.width / 2
            y1 = p.y - p.height / 2
            x2 = p.x + p.width / 2
            y2 = p.y + p.height / 2
            xyxy_list.append([x1, y1, x2, y2])

        detections = sv.Detections(
            xyxy=np.array(xyxy_list, dtype=np.float32),
            confidence=np.array([p.confidence for p in predictions], dtype=np.float32),
            class_id=np.array([p.class_id for p in predictions], dtype=int),
        )
        detections["class_name"] = np.array([p.class_name for p in predictions])
        detections[DETECTION_ID_KEY] = np.array([p.detection_id for p in predictions])
        detections[PARENT_ID_KEY] = np.array([p.parent_id or "" for p in predictions])
        detections[IMAGE_DIMENSIONS_KEY] = np.array(
            [[image_height, image_width]] * len(detections)
        )
        detections[RLE_MASK_KEY_IN_SV_DETECTIONS] = np.array(
            [p.rle for p in predictions], dtype=object
        )

        return detections

    def _convert_rle_response_to_sv_detections(
        self,
        sam3_response,
        class_names: List[Optional[str]],
        confidence: float,
        image_height: int,
        image_width: int,
    ) -> sv.Detections:
        predictions: List[InstanceSegmentationRLEPrediction] = []

        for prompt_result in sam3_response.prompt_results:
            idx = prompt_result.prompt_index
            class_name = class_names[idx] if idx < len(class_names) else "foreground"
            if class_name is None:
                class_name = "foreground"

            for prediction in prompt_result.predictions:
                if prediction.confidence < confidence:
                    continue

                rle = prediction.masks
                if not isinstance(rle, dict) or "counts" not in rle:
                    continue

                bbox = mask_utils.toBbox(rle)
                pred = self.build_rle_prediction(
                    rle=rle,
                    bbox=bbox,
                    pred_confidence=prediction.confidence,
                    class_name=class_name,
                    class_id=idx,
                )
                predictions.append(pred)

        return self.build_rle_detections(predictions, image_height, image_width)

    def _convert_rle_json_response_to_sv_detections(
        self,
        resp_json: dict,
        class_names: List[Optional[str]],
        confidence: float,
        image_height: int,
        image_width: int,
    ) -> sv.Detections:
        predictions: List[InstanceSegmentationRLEPrediction] = []

        for prompt_result in resp_json.get("prompt_results", []):
            idx = prompt_result.get("prompt_index", 0)
            class_name = class_names[idx] if idx < len(class_names) else "foreground"
            if class_name is None:
                class_name = "foreground"

            for prediction in prompt_result.get("predictions", []):
                pred_confidence = prediction.get("confidence", 0.0)
                if pred_confidence < confidence:
                    continue

                rle = prediction.get("masks")
                if not isinstance(rle, dict) or "counts" not in rle:
                    continue

                bbox = mask_utils.toBbox(rle)
                pred = self.build_rle_prediction(
                    rle=rle,
                    bbox=bbox,
                    pred_confidence=pred_confidence,
                    class_name=class_name,
                    class_id=idx,
                )
                predictions.append(pred)

        return self.build_rle_detections(predictions, image_height, image_width)

    @staticmethod
    def build_polygon_prediction(
        mask: List[List[float]],
        pred_confidence: float,
        class_name: str,
        class_id: int,
    ) -> Optional[InstanceSegmentationPrediction]:
        if len(mask) < 3:
            return None

        x_coords = [coord[0] for coord in mask]
        y_coords = [coord[1] for coord in mask]
        min_x, max_x = np.min(x_coords), np.max(x_coords)
        min_y, max_y = np.min(y_coords), np.max(y_coords)

        return InstanceSegmentationPrediction(
            **{
                "x": (min_x + max_x) / 2,
                "y": (min_y + max_y) / 2,
                "width": max_x - min_x,
                "height": max_y - min_y,
                "points": [Point(x=p[0], y=p[1]) for p in mask],
                "confidence": pred_confidence,
                "class": class_name,
                "class_id": class_id,
            }
        )

    def _convert_polygon_response_to_inference_format(
        self,
        sam3_response,
        class_names: List[Optional[str]],
        confidence: float,
        image_height: int,
        image_width: int,
    ) -> InstanceSegmentationInferenceResponse:
        predictions: List[InstanceSegmentationPrediction] = []

        for prompt_result in sam3_response.prompt_results:
            idx = prompt_result.prompt_index
            class_name = class_names[idx] if idx < len(class_names) else "foreground"
            if class_name is None:
                class_name = "foreground"

            for prediction in prompt_result.predictions:
                if prediction.confidence < confidence:
                    continue

                for mask in prediction.masks:
                    pred = self.build_polygon_prediction(
                        mask, prediction.confidence, class_name, idx
                    )
                    if pred:
                        predictions.append(pred)

        return InstanceSegmentationInferenceResponse(
            predictions=predictions,
            image=InferenceResponseImage(width=image_width, height=image_height),
        )

    def _convert_polygon_json_response_to_inference_format(
        self,
        resp_json: dict,
        class_names: List[Optional[str]],
        confidence: float,
        image_height: int,
        image_width: int,
    ) -> InstanceSegmentationInferenceResponse:
        predictions: List[InstanceSegmentationPrediction] = []

        for prompt_result in resp_json.get("prompt_results", []):
            idx = prompt_result.get("prompt_index", 0)
            class_name = class_names[idx] if idx < len(class_names) else "foreground"
            if class_name is None:
                class_name = "foreground"

            for prediction in prompt_result.get("predictions", []):
                pred_confidence = prediction.get("confidence", 0.0)
                if pred_confidence < confidence:
                    continue

                for mask in prediction.get("masks", []):
                    pred = self.build_polygon_prediction(
                        mask, pred_confidence, class_name, idx
                    )
                    if pred:
                        predictions.append(pred)

        return InstanceSegmentationInferenceResponse(
            predictions=predictions,
            image=InferenceResponseImage(width=image_width, height=image_height),
        )

    @staticmethod
    def decode_rle_masks(rle_list: np.ndarray) -> np.ndarray:
        masks = [mask_utils.decode(rle).astype(bool) for rle in rle_list]
        return np.array(masks)

    def _decode_and_cache_rle_masks(
        self,
        predictions: List[sv.Detections],
        *,
        use_compact_masks: bool = False,
    ) -> List[sv.Detections]:
        for detection in predictions:
            if (
                detection.mask is None
                and RLE_MASK_KEY_IN_SV_DETECTIONS in detection.data
            ):
                rle_masks = detection.data[RLE_MASK_KEY_IN_SV_DETECTIONS]
                # Filtered-to-empty predictions keep the RLE key with no rows
                # (and no image dimensions); the dense decode handles them.
                if use_compact_masks and len(rle_masks) > 0:
                    # Server boxes are computed from these RLE masks with an
                    # exclusive far edge, so the inclusive crop keeps every
                    # foreground pixel (plus at most a one-pixel margin). Take
                    # the canvas from the RLE itself: it may differ from the
                    # local image shape, which the dense decode tolerates.
                    image_shape = tuple(int(v) for v in rle_masks[0]["size"])
                    detection.mask = sv.CompactMask.from_coco_rle(
                        rles=list(rle_masks),
                        xyxy=detection.xyxy,
                        image_shape=image_shape,
                    )
                else:
                    detection.mask = self.decode_rle_masks(rle_masks)
        return predictions

    @staticmethod
    def _apply_class_mapping(
        result: BlockResult,
        class_mapping: Dict[str, str],
    ) -> BlockResult:
        """Remap prediction class names using the provided mapping."""
        for item in result:
            if not isinstance(item, dict) or "predictions" not in item:
                continue
            detections = item["predictions"]
            if (
                not isinstance(detections, sv.Detections)
                or "class_name" not in detections.data
            ):
                continue
            detections.data["class_name"] = np.array(
                [
                    class_mapping.get(name, name)
                    for name in detections.data["class_name"]
                ]
            )
        return result

    def _post_process_result(
        self,
        images: Batch[WorkflowImageData],
        predictions: List[sv.Detections],
        output_format: Literal["rle", "polygons"],
        use_compact_masks: bool = False,
    ) -> BlockResult:
        prediction_type = (
            "rle-instance-segmentation"
            if output_format == "rle"
            else "instance-segmentation"
        )
        predictions = attach_prediction_type_info_to_sv_detections_batch(
            predictions=predictions,
            prediction_type=prediction_type,
        )
        predictions = attach_parents_coordinates_to_batch_of_sv_detections(
            images=images,
            predictions=predictions,
        )
        if output_format == "rle":
            predictions = self._decode_and_cache_rle_masks(
                predictions, use_compact_masks=use_compact_masks
            )
        return [{"predictions": prediction} for prediction in predictions]
