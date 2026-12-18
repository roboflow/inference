"""FastPlateOCR license plate reader block (`roboflow_core/fast_plate_ocr@v1`).

Local execution keeps the crops in their original representation. Remote
execution sends the crops to the same reader over HTTP. Both paths use the
same output mapping and retain the crop and frame identifiers.
"""

from typing import Any, Dict, List, Literal, Optional, Type

from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.environment import (
    HOSTED_CORE_MODEL_URL,
    LOCAL_INFERENCE_API_URL,
    WORKFLOWS_REMOTE_API_KEY_TRANSPORT,
    WORKFLOWS_REMOTE_API_TARGET,
    WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_BATCH_SIZE,
    WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    IMAGE_KIND,
    LIST_OF_VALUES_KIND,
    PARENT_ID_KIND,
    PREDICTION_TYPE_KIND,
    STRING_KIND,
    ImageInputField,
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
    roboflow_platform_model,
)
from roboflow_workflows.prototypes.models_provider import ModelsProvider

from inference_sdk.http.client import wrap_errors
from inference_sdk.http.entities import ApiKeyTransport, InferenceConfiguration
from inference_sdk.http.utils.executors import RequestMethod, execute_requests_packages
from inference_sdk.http.utils.request_building import (
    ImagePlacement,
    prepare_requests_data,
)

MODEL_IDS = {
    "xs": "fast-plate-ocr/xs-v2-global",
    "s": "fast-plate-ocr/s-v2-global",
}
PREDICTION_TYPE = "ocr"

REGION_OUTPUT = "region"
REGION_CONFIDENCE_OUTPUT = "region_confidence"
CHARACTER_CONFIDENCES_OUTPUT = "character_confidences"

LONG_DESCRIPTION = """
Read the characters on cropped license plates with FastPlateOCR.

FastPlateOCR is a compact plate reader for Latin-alphabet plates. It expects one
plate per image, so place it after a plate detector and a Dynamic Crop block. It
reads every crop in a batch at once and keeps each read linked to its crop.

The block outputs the plate text by default. It can also output the predicted
country or territory (including an Unknown label), its confidence and the confidence of each
character slot. Character confidences cover every slot of the fixed-length plate,
including padding slots removed from the text.

The `xs` model is the smaller default (3.34 MB ONNX). The `s` model is 5.26 MB.
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "FastPlateOCR",
            "version": "v1",
            "short_description": "Read license plate text from plate crops with FastPlateOCR.",
            "long_description": LONG_DESCRIPTION,
            "license": "MIT",
            "block_type": "model",
            "search_keywords": [
                "ocr",
                "text",
                "license plate",
                "number plate",
                "anpr",
                "alpr",
                "fast-plate-ocr",
            ],
            "ui_manifest": {
                "section": "model",
                "icon": "far fa-text",
                "blockPriority": 11,
                "inDevelopment": False,
                "inference": True,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/fast_plate_ocr@v1"]
    name: str = Field(description="Unique name of step in workflows")
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    model_size: Literal["xs", "s"] = Field(
        default="xs",
        title="Model Size",
        description="Choose the XS (3.34 MB) or S (5.26 MB) global v2 model.",
        examples=["xs", "s"],
    )
    include_region: bool = Field(
        default=False,
        title="Include Predicted Country or Territory",
        description="Add a `region` output with the predicted country or territory. "
        "The model can also return Unknown.",
    )
    include_region_confidence: bool = Field(
        default=False,
        title="Include Region Confidence",
        description="Add a `region_confidence` output with the probability of "
        "the predicted region. Independent of `include_region`.",
    )
    include_character_confidences: bool = Field(
        default=False,
        title="Include Character Confidences",
        description="Add a `character_confidences` output with the confidence "
        "of each character slot, including padding slots.",
    )
    remove_pad_char: bool = Field(
        default=True,
        title="Remove Padding Characters",
        description="Strip trailing padding characters from the plate text.",
    )

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images"]

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            *_base_outputs(),
            *_optional_outputs(
                include_region=True,
                include_region_confidence=True,
                include_character_confidences=True,
            ),
        ]

    def get_actual_outputs(self) -> List[OutputDefinition]:
        outputs = [
            *_base_outputs(),
            *_optional_outputs(
                include_region=self.include_region,
                include_region_confidence=self.include_region_confidence,
                include_character_confidences=self.include_character_confidences,
            ),
        ]

        return outputs

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_supported_model_variants(cls) -> Optional[List[str]]:
        """Return the model ids that can satisfy this block.

        Returns:
            One model id per selectable model size.
        """
        return list(MODEL_IDS.values())

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        return [roboflow_platform_model(model_id=MODEL_IDS[self.model_size])]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.MODEL_INFERENCE]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )


class FastPlateOCRBlockV1(WorkflowBlock):
    def __init__(
        self,
        model_manager: ModelsProvider,
        api_key: Optional[str],
        step_execution_mode: StepExecutionMode,
    ):
        self._model_manager = model_manager
        self._api_key = api_key
        self._step_execution_mode = step_execution_mode

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return ["model_manager", "api_key", "step_execution_mode"]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        images: Batch[WorkflowImageData],
        model_size: str = "xs",
        include_region: bool = False,
        include_region_confidence: bool = False,
        include_character_confidences: bool = False,
        remove_pad_char: bool = True,
    ) -> BlockResult:
        if len(images) == 0:
            return []

        # The model reports region_prob only when both flags are set.
        model_id = MODEL_IDS[model_size]
        options = dict(
            return_region=include_region or include_region_confidence,
            return_confidence=include_character_confidences
            or include_region_confidence,
            remove_pad_char=remove_pad_char,
        )
        if self._step_execution_mode is StepExecutionMode.LOCAL:
            reads = self.run_locally(images, model_id, **options)
        elif self._step_execution_mode is StepExecutionMode.REMOTE:
            reads = self.run_remotely(images, model_id, **options)
        else:
            raise ValueError(
                f"Unknown step execution mode: {self._step_execution_mode}"
            )

        if len(reads) != len(images):
            raise RuntimeError(
                f"FastPlateOCR returned {len(reads)} reads for {len(images)} images."
            )

        results = [
            _build_result(
                read,
                image=image,
                include_region=include_region,
                include_region_confidence=include_region_confidence,
                include_character_confidences=include_character_confidences,
            )
            for read, image in zip(reads, images)
        ]

        return results

    def run_locally(
        self, images: Batch[WorkflowImageData], model_id: str, **options: bool
    ) -> List[dict]:
        self._model_manager.add_model(model_id=model_id, api_key=self._api_key)
        if all(image.is_tensor_materialised() for image in images):
            model_images = [image.tensor_image for image in images]
            input_color_format = "rgb"
        else:
            model_images = [image.numpy_image for image in images]
            input_color_format = "bgr"
        return self._model_manager.run_fast_plate_ocr(
            model_id=model_id,
            images=model_images,
            input_color_format=input_color_format,
            api_key=self._api_key,
            **options,
        )

    @wrap_errors
    def run_remotely(
        self, images: Batch[WorkflowImageData], model_id: str, **options: bool
    ) -> List[dict]:
        api_url = (
            HOSTED_CORE_MODEL_URL
            if WORKFLOWS_REMOTE_API_TARGET == "hosted"
            else LOCAL_INFERENCE_API_URL
        )
        config = InferenceConfiguration(
            api_key_transport=WORKFLOWS_REMOTE_API_KEY_TRANSPORT
        )
        payload = {**config.to_source_parameters(), "model_id": model_id, **options}
        headers = {}
        if config.api_key_transport is not ApiKeyTransport.HEADER:
            payload["api_key"] = self._api_key
        if config.api_key_transport is not ApiKeyTransport.LEGACY and self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        requests_data = prepare_requests_data(
            url=f"{api_url.rstrip('/')}/ocr/fast-plate-ocr",
            encoded_inference_inputs=[(image.base64_image, None) for image in images],
            headers=headers,
            parameters={
                **config.to_source_parameters(include_origin=True),
                **(config.to_billing_query_parameters() or {}),
            },
            payload=payload,
            max_batch_size=WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_BATCH_SIZE,
            image_placement=ImagePlacement.JSON,
        )
        responses = execute_requests_packages(
            requests_data=requests_data,
            request_method=RequestMethod.POST,
            max_concurrent_requests=WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
        )
        reads = []
        for batch, response in zip(requests_data, responses):
            batch_reads = response.json()
            if (
                not isinstance(batch_reads, list)
                or len(batch_reads) != batch.request_elements
            ):
                raise RuntimeError("FastPlateOCR expected one read per crop.")
            reads.extend(batch_reads)
        return reads


def _base_outputs() -> List[OutputDefinition]:
    return [
        OutputDefinition(name="result", kind=[STRING_KIND]),
        OutputDefinition(name="parent_id", kind=[PARENT_ID_KIND]),
        OutputDefinition(name="root_parent_id", kind=[PARENT_ID_KIND]),
        OutputDefinition(name="prediction_type", kind=[PREDICTION_TYPE_KIND]),
    ]


def _optional_outputs(
    *,
    include_region: bool,
    include_region_confidence: bool,
    include_character_confidences: bool,
) -> List[OutputDefinition]:
    outputs = []
    if include_region:
        outputs.append(OutputDefinition(name=REGION_OUTPUT, kind=[STRING_KIND]))
    if include_region_confidence:
        outputs.append(
            OutputDefinition(
                name=REGION_CONFIDENCE_OUTPUT, kind=[FLOAT_ZERO_TO_ONE_KIND]
            )
        )
    if include_character_confidences:
        outputs.append(
            OutputDefinition(
                name=CHARACTER_CONFIDENCES_OUTPUT, kind=[LIST_OF_VALUES_KIND]
            )
        )

    return outputs


def _build_result(
    read: Dict[str, Any],
    *,
    image: WorkflowImageData,
    include_region: bool,
    include_region_confidence: bool,
    include_character_confidences: bool,
) -> Dict[str, Any]:
    """Normalise one structured read into the block's output dict.

    Only enabled extras get a key, matching ``get_actual_outputs()``. A model
    without a region head reports ``None`` for an enabled region output.
    """
    result = {
        "result": str(read.get("result") or ""),
        "parent_id": image.parent_metadata.parent_id,
        "root_parent_id": image.workflow_root_ancestor_metadata.parent_id,
        "prediction_type": PREDICTION_TYPE,
    }
    if include_region:
        region = read.get("region")
        result[REGION_OUTPUT] = None if region is None else str(region)
    if include_region_confidence:
        region_prob = read.get("region_prob")
        result[REGION_CONFIDENCE_OUTPUT] = (
            None if region_prob is None else float(region_prob)
        )
    if include_character_confidences:
        result[CHARACTER_CONFIDENCES_OUTPUT] = _to_float_list(read.get("char_probs"))

    return result


def _to_float_list(values: Any) -> Optional[List[float]]:
    """Cast the per-slot probability list from ``recognize_plates`` to floats."""
    if values is None:
        return None

    floats = [float(value) for value in values]

    return floats
