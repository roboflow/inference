"""Anthropic Claude workflow block (v6).

Same surface as v5, plus ``on_selected_model_discontinuation``: a model
Anthropic retires stays a valid ``model_version`` value and is either run on
its successor from ``DISCONTINUED_MODEL_TRANSITIONS`` or rejected.

Like v5, it decodes the model answer inside the block: object-detection
and classification answers are turned into workflow ``predictions`` next to
the raw ``output`` string, so no separate "VLM as Detector" / "VLM as
Classifier" formatter step is needed.

The object-detection path is unchanged from v4 and follows the vlm-exam
benchmark contract for Claude models: images for that task are pre-resized to
the exact dimensions Claude's internal resize would produce (high-resolution
tier) and sent as lossless PNG, and the prompt asks for a JSON list of
``box_2d``/``label`` entries with ``[x_min, y_min, x_max, y_max]`` in absolute
pixel coordinates of the uploaded image - the shared ``xyxy_absolute``
coordinate contract - with the image placed before the text and no system
prompt.
"""

import base64
import json
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import anthropic
import cv2
import numpy as np
import requests
from anthropic import NOT_GIVEN
from pydantic import ConfigDict, Field, model_validator
from roboflow_workflows.core_steps.common.model_discontinuation import (
    MODEL_DISCONTINUATION_POLICIES_METADATA,
    MODEL_FIELD_DISCONTINUATION_NOTE,
    SUBSTITUTE_WITH_SUCCESSOR,
    ModelTransition,
    apply_model_transition,
    list_selectable_models,
    mark_discontinued_models,
    resolve_selector_fed_model,
)
from roboflow_workflows.core_steps.common.token_usage import (
    TOKEN_OUTPUT_DEFINITIONS,
    parse_responses_api_usage,
)
from roboflow_workflows.core_steps.common.utils import (
    compute_anthropic_upload_dimensions,
    run_in_parallel,
)
from roboflow_workflows.core_steps.common.vlm_decoding import (
    actual_vlm_prediction_outputs,
    build_object_detection_prompt,
    decode_vlm_output,
    describe_vlm_prediction_outputs,
)
from roboflow_workflows.core_steps.common.vlms import VLM_TASKS_METADATA
from roboflow_workflows.core_steps.models.foundation.anthropic_claude.model_capabilities import (
    build_thinking_config,
    resolve_temperature,
)
from roboflow_workflows.core_steps.models.foundation.anthropic_claude.segmentation import (
    SEGMENTATION_PROMPT,
    decode_claude_segmentations,
)
from roboflow_workflows.environment import (
    WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_KIND,
    IMAGE_KIND,
    INTEGER_KIND,
    LANGUAGE_MODEL_OUTPUT_KIND,
    LIST_OF_VALUES_KIND,
    ROBOFLOW_MANAGED_KEY,
    SECRET_KIND,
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
    AirGappedAvailability,
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
    is_workflow_selector,
    third_party_model,
)
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
)
from roboflow_workflows.utils.images import (
    downscale_image_keeping_aspect_ratio,
    encode_image_to_jpeg_bytes,
    load_image,
)

CLAUDE_MODELS = [
    {
        "id": "claude-opus-5-6",
        "name": "Claude Opus 5.6",
        "exact_version": "claude-opus-5-6",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-sonnet-5-6",
        "name": "Claude Sonnet 5.6",
        "exact_version": "claude-sonnet-5-6",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-fable-5-2",
        "name": "Claude Fable 5.2",
        "exact_version": "claude-fable-5-2",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-opus-5-5",
        "name": "Claude Opus 5.5",
        "exact_version": "claude-opus-5-5",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-sonnet-5-5",
        "name": "Claude Sonnet 5.5",
        "exact_version": "claude-sonnet-5-5",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-haiku-5-5",
        "name": "Claude Haiku 5.5",
        "exact_version": "claude-haiku-5-5",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-fable-5-1",
        "name": "Claude Fable 5.1",
        "exact_version": "claude-fable-5-1",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-fable-5",
        "name": "Claude Fable 5",
        "exact_version": "claude-fable-5",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-opus-5",
        "name": "Claude Opus 5",
        "exact_version": "claude-opus-5",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-sonnet-5",
        "name": "Claude Sonnet 5",
        "exact_version": "claude-sonnet-5",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-opus-4-8",
        "name": "Claude Opus 4.8",
        "exact_version": "claude-opus-4-8",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-opus-4-7",
        "name": "Claude Opus 4.7",
        "exact_version": "claude-opus-4-7",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-opus-4-6",
        "name": "Claude Opus 4.6",
        "exact_version": "claude-opus-4-6",
        "max_output_tokens": 128000,
    },
    {
        "id": "claude-sonnet-4-6",
        "name": "Claude Sonnet 4.6",
        "exact_version": "claude-sonnet-4-6",
        "max_output_tokens": 64000,
    },
    {
        "id": "claude-haiku-4-5",
        "name": "Claude Haiku 4.5",
        "exact_version": "claude-haiku-4-5-20251001",
        "max_output_tokens": 64000,
    },
    {
        "id": "claude-opus-4-5",
        "name": "Claude Opus 4.5",
        "exact_version": "claude-opus-4-5-20251101",
        "max_output_tokens": 64000,
    },
    {
        "id": "claude-sonnet-4",
        "name": "Claude Sonnet 4",
        "exact_version": "claude-sonnet-4-20250514",
        "max_output_tokens": 64000,
    },
    {
        "id": "claude-opus-4-1",
        "name": "Claude Opus 4.1",
        "exact_version": "claude-opus-4-1-20250805",
        "max_output_tokens": 32000,
    },
    {
        "id": "claude-opus-4",
        "name": "Claude Opus 4",
        "exact_version": "claude-opus-4-20250514",
        "max_output_tokens": 32000,
    },
]

MODEL_VERSION_IDS = [model["id"] for model in CLAUDE_MODELS]
EXACT_MODEL_VERSIONS = {model["id"]: model["exact_version"] for model in CLAUDE_MODELS}

MODEL_VERSION_METADATA = {
    model["id"]: {"name": model["name"]} for model in CLAUDE_MODELS
}

MODEL_PROVIDER_NAME = "Anthropic"

# How to retire a model in this block version (no new block version needed):
#   1. Pick a successor that is served, i.e. present in `CLAUDE_MODELS`. Add it
#      first if it is missing.
#   2. Delete the retired model from `CLAUDE_MODELS`.
#   3. Add `"<retired>": ModelTransition(successor="<successor>")` below. Keys are
#      the values `model_version` takes.
#   4. If the successor does not support a task the retired model supported,
#      add `adapt_parameters`. The function receives `task_type` only and can
#      only refuse it: raise ModelDiscontinuationError. The values it returns
#      are not used. To adapt another setting, first pass it to both
#      `apply_model_transition` calls and read the result back in `run()`.
#   5. Every entry must point at a served model. If an older entry points at the
#      model you are retiring now, repoint it and re-check its `adapt_parameters`.
#   6. If the retired model is a default (`default=`, default-model constants),
#      move the default to a served model in the same commit.
#   7. Run tests/unit_tests/core_steps/models/foundation/test_anthropic_claude_v6.py.
# Do not add models retired before this block version existed.
DISCONTINUED_MODEL_TRANSITIONS: Dict[str, ModelTransition] = {}

SELECTABLE_MODEL_VERSIONS = list_selectable_models(
    MODEL_VERSION_IDS, DISCONTINUED_MODEL_TRANSITIONS
)


# Discontinued models stay in the drop-down data, marked so the UI can hide them.
MODEL_VERSION_METADATA = mark_discontinued_models(
    MODEL_VERSION_METADATA, DISCONTINUED_MODEL_TRANSITIONS
)

MAX_OUTPUT_TOKENS = {model["id"]: model["max_output_tokens"] for model in CLAUDE_MODELS}
DEFAULT_MAX_OUTPUT_TOKENS = 64000

DETECTION_MAX_PNG_PAYLOAD_BYTES = 2_500_000
"""Largest PNG payload sent for object detection, before base64 growth.

Lossless PNG of a large photographic upload can exceed the request body
limits of the Roboflow proxy and Anthropic's per-image maximum. Above this
size the block re-encodes the image as JPEG (quality 95) at the same
resolution, which keeps the coordinate contract intact.
"""

DETECTION_JPEG_FALLBACK_QUALITY = 95

DETECTION_BOX_FORMAT = "xyxy_absolute"
"""Box coordinate contract requested from Claude for object detection.

Claude returns pixel coordinates of the image as uploaded, so both the prompt
and the decoder need the dimensions the upload path resized the image to (see
``compute_anthropic_upload_dimensions``).
"""

SEGMENTATION_MODEL_IDS = {"claude-opus-5-6", "claude-sonnet-5-6"}
ABSOLUTE_PIXEL_TASKS = {"object-detection", "instance-segmentation"}

SUPPORTED_TASK_TYPES_LIST = [
    "unconstrained",
    "ocr",
    "structured-answering",
    "classification",
    "multi-label-classification",
    "visual-question-answering",
    "caption",
    "detailed-caption",
    "object-detection",
    "instance-segmentation",
]
SUPPORTED_TASK_TYPES = set(SUPPORTED_TASK_TYPES_LIST)
RELEVANT_TASKS_METADATA = {
    k: v for k, v in VLM_TASKS_METADATA.items() if k in SUPPORTED_TASK_TYPES
}
RELEVANT_TASKS_METADATA["instance-segmentation"] = {
    **VLM_TASKS_METADATA["instance-segmentation"],
    "description": "Return one mask per visible object of the requested classes, "
    "preserving disconnected regions and holes.",
}
RELEVANT_TASKS_DOCS_DESCRIPTION = "\n\n".join(
    f"* **{v['name']}** (`{k}`) - {v['description']}"
    for k, v in RELEVANT_TASKS_METADATA.items()
)
LONG_DESCRIPTION = f"""
Ask a question to Anthropic Claude model with vision capabilities.

You can specify arbitrary text prompts or predefined ones, the block supports the following types of prompt:

{RELEVANT_TASKS_DOCS_DESCRIPTION}

The `object-detection` task asks Claude for a JSON list of
`{{"box_2d": [x_min, y_min, x_max, y_max], "label": ...}}` entries where
coordinates are absolute pixels of the uploaded image. The image is
pre-resized to the exact dimensions Claude's internal resize would produce
and sent as lossless PNG, matching the vlm-exam benchmark setup for Claude
models; the `max_image_size` parameter is not applied to this task.
Confidence scores are not requested, so decoded detections are assigned `1.0`.

Claude Opus 5.6 and Sonnet 5.6 also support `instance-segmentation`, which
uses the same image sizing as detection.

## Version Differences

This version (v6) adds `on_selected_model_discontinuation`. Anthropic retires
models over time. From this version on, a retired model stays a valid
`model_version` value, and the field decides what happens to it:
`substitute_with_successor` (default) runs the model that replaced it,
`raise_error` fails the step. Earlier versions drop a retired model from their
options, which breaks every workflow that selected it.

Like v5, this version decodes the model answer inside the block, adding
`predictions`, `error_status` and `inference_id` outputs next to the raw
`output` string:

* `predictions` holds object detections for `object-detection`,
RLE masks for `instance-segmentation` and a
classification prediction for the `classification` /
`multi-label-classification` tasks - the kind of the output follows the
selected task type.
* `predictions` is `None` for every other task (unconstrained prompting, OCR,
captioning, structured answering, visual question answering).
* `error_status` is `True` when the answer could not be decoded.
* `inference_id` is generated per image.

Separate `roboflow_core/vlm_as_detector@v2` and
`roboflow_core/vlm_as_classifier@v2` steps are no longer needed.

### API Key Options

This block supports two API key modes:

1. **Roboflow Managed API Key (Default)** - Use `rf_key:account` to proxy requests through Roboflow's API:
   * **Simplified setup** - no Anthropic API key required
   * **Secure** - your workflow API key is used for authentication
   * **Usage-based billing** - charged per token based on the model used

2. **Custom Anthropic API Key** - Provide your own Anthropic API key:
   * Full control over API usage
   * You pay Anthropic directly
"""

TaskType = Literal[tuple(SUPPORTED_TASK_TYPES_LIST)]

TASKS_REQUIRING_PROMPT = {
    "unconstrained",
    "visual-question-answering",
}

TASKS_REQUIRING_CLASSES = {
    "classification",
    "multi-label-classification",
    *ABSOLUTE_PIXEL_TASKS,
}

TASKS_REQUIRING_OUTPUT_STRUCTURE = {
    "structured-answering",
}


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Anthropic Claude",
            "version": "v6",
            "short_description": "Run Anthropic Claude model with vision capabilities.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": ["LMM", "VLM", "Claude", "Anthropic"],
            "is_vlm_block": True,
            "task_type_property": "task_type",
            "ui_manifest": {
                "section": "model",
                "icon": "far fa-a",
                "blockPriority": 5,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/anthropic_claude@v6"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    task_type: TaskType = Field(
        default="unconstrained",
        description="Task type to be performed by model. Value determines required parameters and output response.",
        json_schema_extra={
            "values_metadata": RELEVANT_TASKS_METADATA,
            "recommended_parsers": {
                "structured-answering": "roboflow_core/json_parser@v1",
            },
            "always_visible": True,
        },
    )
    prompt: Optional[Union[Selector(kind=[STRING_KIND]), str]] = Field(
        default=None,
        description="Text prompt to the Claude model",
        examples=["my prompt", "$inputs.prompt"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {"values": TASKS_REQUIRING_PROMPT, "required": True},
            },
            "multiline": True,
        },
    )
    output_structure: Optional[Dict[str, str]] = Field(
        default=None,
        description="Dictionary with structure of expected JSON response",
        examples=[{"my_key": "description"}, "$inputs.output_structure"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {
                    "values": TASKS_REQUIRING_OUTPUT_STRUCTURE,
                    "required": True,
                },
            },
        },
    )
    classes: Optional[Union[Selector(kind=[LIST_OF_VALUES_KIND]), List[str]]] = Field(
        default=None,
        description="List of classes to be used",
        examples=[["class-a", "class-b"], "$inputs.classes"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {
                    "values": TASKS_REQUIRING_CLASSES,
                    "required": True,
                },
            },
        },
    )
    api_key: Union[
        Selector(kind=[STRING_KIND, SECRET_KIND, ROBOFLOW_MANAGED_KEY]), str
    ] = Field(
        default="rf_key:account",
        description="Your Anthropic API key or 'rf_key:account' to use Roboflow's managed API key",
        examples=["rf_key:account", "xxx-xxx", "$inputs.anthropic_api_key"],
        private=True,
    )
    model_version: Union[
        Selector(kind=[STRING_KIND]),
        Literal[tuple(SELECTABLE_MODEL_VERSIONS)],
    ] = Field(
        default="claude-sonnet-5-5",
        description=f"Model to be used. {MODEL_FIELD_DISCONTINUATION_NOTE}",
        examples=[
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-haiku-5-5",
            "$inputs.claude_model",
        ],
        json_schema_extra={
            "values_metadata": MODEL_VERSION_METADATA,
        },
    )
    on_selected_model_discontinuation: Literal[
        tuple(MODEL_DISCONTINUATION_POLICIES_METADATA)
    ] = Field(
        default=SUBSTITUTE_WITH_SUCCESSOR,
        description="What the block does once Anthropic discontinues the selected "
        "`model_version`. `substitute_with_successor` runs the model that replaced it and "
        "adjusts settings that model does not accept. `raise_error` fails the step: at "
        "workflow compilation for a fixed value, at input validation for a value "
        "provided as workflow input, at execution for a value produced by another step.",
        examples=["substitute_with_successor", "raise_error"],
        json_schema_extra={
            "values_metadata": MODEL_DISCONTINUATION_POLICIES_METADATA,
        },
    )
    extended_thinking: Optional[bool] = Field(
        default=None,
        description="Enable extended thinking for deeper reasoning on complex tasks. "
        "Note: temperature cannot be used when extended thinking is enabled. Models that "
        "only support adaptive thinking (Claude Opus 4.7 and newer) ignore `thinking_budget_tokens`.",
    )
    thinking_budget_tokens: Optional[int] = Field(
        default=None,
        description="Maximum number of tokens for internal thinking when extended thinking is enabled. "
        "Higher values allow deeper reasoning but increase latency and cost. "
        "Must be less than max_tokens. Minimum: 1024. Ignored by models that only support "
        "adaptive thinking (Claude Opus 4.7 and newer).",
        ge=1024,
        json_schema_extra={
            "relevant_for": {
                "extended_thinking": {
                    "values": [True],
                    "required": False,
                },
            },
        },
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description="Maximum number of tokens the model can generate in its response.",
    )
    temperature: Optional[Union[float, Selector(kind=[FLOAT_KIND])]] = Field(
        default=None,
        description="Temperature to sample from the model - value in range 0.0-1.0, the higher - the more "
        'random / "creative" the generations are. Cannot be used when extended_thinking is enabled. '
        "Ignored by models that no longer accept sampling parameters (Claude Opus 4.7 and newer).",
        ge=0.0,
        le=1.0,
    )
    max_image_size: Union[int, Selector(kind=[INTEGER_KIND])] = Field(
        description="Maximum size of the image - if input has larger side, it will be downscaled, keeping aspect ratio. "
        "Object detection and instance segmentation use Claude's native resolution.",
        default=1024,
    )
    max_concurrent_requests: Optional[int] = Field(
        default=None,
        description="Number of concurrent requests that can be executed by block when batch of input images provided. "
        "If not given - block defaults to value configured globally in Workflows Execution Engine. "
        "Please restrict if you hit Anthropic API limits.",
    )

    @model_validator(mode="after")
    def validate(self) -> "BlockManifest":
        # Raises when the model is discontinued and may not be substituted.
        effective_model, _ = self._effective_model_and_parameters()
        if not is_workflow_selector(effective_model):
            _validate_segmentation_model(self.task_type, model_version=effective_model)

        if self.task_type in TASKS_REQUIRING_PROMPT and self.prompt is None:
            raise ValueError(
                f"`prompt` parameter required to be set for task `{self.task_type}`"
            )
        if self.task_type in TASKS_REQUIRING_CLASSES and self.classes is None:
            raise ValueError(
                f"`classes` parameter required to be set for task `{self.task_type}`"
            )
        if (
            self.task_type in TASKS_REQUIRING_OUTPUT_STRUCTURE
            and self.output_structure is None
        ):
            raise ValueError(
                f"`output_structure` parameter required to be set for task `{self.task_type}`"
            )
        if self.extended_thinking:
            if self.temperature is not None:
                raise ValueError(
                    "`temperature` cannot be used when `extended_thinking` is enabled"
                )
            budget_tokens = self.thinking_budget_tokens
            max_tokens = self.max_tokens
            if budget_tokens and max_tokens and budget_tokens >= max_tokens:
                raise ValueError(
                    f"`thinking_budget_tokens` ({budget_tokens}) must be less than `max_tokens` ({max_tokens})"
                )
        return self

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images"]

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            *cls._describe_raw_outputs(),
            *describe_vlm_prediction_outputs(SUPPORTED_TASK_TYPES_LIST),
        ]

    def get_actual_outputs(self) -> List[OutputDefinition]:
        return [
            *self._describe_raw_outputs(),
            *actual_vlm_prediction_outputs(self.task_type),
        ]

    @classmethod
    def _describe_raw_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(
                name="output", kind=[STRING_KIND, LANGUAGE_MODEL_OUTPUT_KIND]
            ),
            OutputDefinition(name="classes", kind=[LIST_OF_VALUES_KIND]),
            *TOKEN_OUTPUT_DEFINITIONS,
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.4.0,<2.0.0"

    def _effective_model_and_parameters(self) -> Tuple[Any, Dict[str, Any]]:
        """Model and settings the step runs with once discontinuation is applied."""
        parameters = {
            "task_type": self.task_type,
        }
        effective_model_and_parameters = apply_model_transition(
            self.model_version,
            parameters,
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=self.on_selected_model_discontinuation,
            provider_name=MODEL_PROVIDER_NAME,
        )

        return effective_model_and_parameters

    def _resolve_model_id(self, model_version: str) -> Optional[str]:
        """Exact Anthropic version of a model delivered by a selector, or ``None`` when
        the step will refuse it. Follows `DISCONTINUED_MODEL_TRANSITIONS`."""
        served_model = resolve_selector_fed_model(
            model_version,
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=self.on_selected_model_discontinuation,
        )
        if served_model is None:
            return None

        return EXACT_MODEL_VERSIONS.get(served_model, served_model)

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        if is_workflow_selector(self.model_version):
            # Selector returned verbatim; the attached resolver names the model
            # the substituted input value runs on.
            return [
                third_party_model(
                    provider="anthropic",
                    model_id=self.model_version,
                    model_id_resolver=self._resolve_model_id,
                )
            ]
        # A discontinued fixed value is reported as its successor.
        effective_model, _ = self._effective_model_and_parameters()

        return [
            third_party_model(
                provider="anthropic",
                model_id=EXACT_MODEL_VERSIONS.get(effective_model, effective_model),
            )
        ]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [
            WorkOperation.MODEL_INFERENCE,
            WorkOperation.EXTERNAL_REQUEST,
            WorkOperation.IMAGE_ENCODING,
        ]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )


class AnthropicClaudeBlockV6(WorkflowBlock):

    def __init__(
        self,
        api_key: Optional[str],
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        self._api_key = api_key
        self._platform_client = platform_client

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return ["api_key", "platform_client"]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.4.0,<2.0.0"

    def run(
        self,
        images: Batch[WorkflowImageData],
        task_type: TaskType,
        prompt: Optional[str],
        output_structure: Optional[Dict[str, str]],
        classes: Optional[List[str]],
        model_version: str,
        max_tokens: Optional[int],
        temperature: Optional[float],
        extended_thinking: Optional[bool],
        thinking_budget_tokens: Optional[int],
        max_image_size: int,
        max_concurrent_requests: Optional[int],
        api_key: str = "rf_key:account",
        on_selected_model_discontinuation: str = SUBSTITUTE_WITH_SUCCESSOR,
    ) -> BlockResult:
        model_version, _ = apply_model_transition(
            model_version,
            {"task_type": task_type},
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=on_selected_model_discontinuation,
            provider_name=MODEL_PROVIDER_NAME,
        )
        inference_images = [i.to_inference_format() for i in images]
        raw_outputs = run_claude_prompting(
            platform_client=self._platform_client,
            roboflow_api_key=self._api_key,
            images=inference_images,
            task_type=task_type,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            anthropic_api_key=api_key,
            model_version=model_version,
            max_tokens=max_tokens,
            temperature=temperature,
            extended_thinking=extended_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
            max_image_size=max_image_size,
            max_concurrent_requests=max_concurrent_requests,
        )
        results = []
        for image, (content, input_tokens, output_tokens) in zip(images, raw_outputs):
            inference_id = str(uuid4())
            upload_width, upload_height = detection_upload_dimensions(
                image=image, task_type=task_type
            )
            if task_type == "instance-segmentation":
                error_status, predictions = decode_claude_segmentations(
                    raw_output=content,
                    image=image,
                    classes=classes,
                    inference_id=inference_id,
                    upload_width=upload_width,
                    upload_height=upload_height,
                )
            else:
                error_status, predictions = decode_vlm_output(
                    task_type=task_type,
                    raw_output=content,
                    image=image,
                    classes=classes,
                    inference_id=inference_id,
                    box_format=DETECTION_BOX_FORMAT,
                    upload_width=upload_width,
                    upload_height=upload_height,
                )
            results.append(
                {
                    "output": content,
                    "classes": classes,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "predictions": predictions,
                    "error_status": error_status,
                    "inference_id": inference_id,
                }
            )
        return results


def detection_upload_dimensions(
    image: WorkflowImageData,
    task_type: TaskType,
) -> Tuple[Optional[int], Optional[int]]:
    """Resolve the dimensions the detection upload path resized an image to.

    Boxes and polygons use absolute pixels of the uploaded image, so decoding
    has to repeat the resize arithmetic ``encode_image_for_task`` applied.

    Args:
        image: Workflow image passed to the block.
        task_type: Task the block is configured to run.

    Returns:
        Tuple of the uploaded ``(width, height)``, or ``(None, None)`` for
        tasks that do not decode coordinates.
    """
    if task_type not in ABSOLUTE_PIXEL_TASKS:
        return None, None
    height, width = image.get_height_and_width()
    return compute_anthropic_upload_dimensions(width, height)


def _validate_segmentation_model(task_type: TaskType, *, model_version: str) -> None:
    if (
        task_type == "instance-segmentation"
        and model_version not in SEGMENTATION_MODEL_IDS
    ):
        raise ValueError("Instance segmentation requires Claude Opus 5.6 or Sonnet 5.6")


def run_claude_prompting(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    images: List[Dict[str, Any]],
    task_type: TaskType,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
    anthropic_api_key: str,
    model_version: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    extended_thinking: Optional[bool],
    thinking_budget_tokens: Optional[int],
    max_image_size: int,
    max_concurrent_requests: Optional[int],
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    if task_type not in PROMPT_BUILDERS:
        raise ValueError(f"Task type: {task_type} not supported.")
    _validate_segmentation_model(task_type, model_version=model_version)

    prompts = []
    for image in images:
        loaded_image, _ = load_image(image)
        base64_image, media_type, image_width, image_height = encode_image_for_task(
            loaded_image, task_type=task_type, max_image_size=max_image_size
        )
        generated_prompt = PROMPT_BUILDERS[task_type](
            base64_image=base64_image,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            image_width=image_width,
            image_height=image_height,
            media_type=media_type,
        )
        prompts.append(generated_prompt)
    return execute_claude_requests(
        platform_client=platform_client,
        roboflow_api_key=roboflow_api_key,
        anthropic_api_key=anthropic_api_key,
        prompts=prompts,
        model_version=model_version,
        max_tokens=max_tokens,
        temperature=temperature,
        extended_thinking=extended_thinking,
        thinking_budget_tokens=thinking_budget_tokens,
        max_concurrent_requests=max_concurrent_requests,
    )


def encode_image_for_task(
    image: np.ndarray, *, task_type: TaskType, max_image_size: int
) -> Tuple[str, str, int, int]:
    """Encode an image as base64 using task-appropriate preprocessing.

    Object detection and instance segmentation pre-resize the image to the exact
    dimensions Claude's internal resize would produce (high-resolution tier)
    and encodes it as lossless PNG, so pixel coordinates returned by the
    model map one-to-one onto the uploaded image - matching the vlm-exam
    benchmark setup the absolute-pixel contract was validated with. All other
    tasks downscale to ``max_image_size`` and send JPEG, as previous block
    versions did.

    Args:
        image: BGR image to be encoded.
        task_type: Task type determining the preprocessing applied.
        max_image_size: Maximum longest edge applied to non-detection tasks.

    Returns:
        Tuple of the base64-encoded image payload (without a data URL prefix),
        its media type, and the ``(width, height)`` of the encoded image.
    """
    if task_type in ABSOLUTE_PIXEL_TASKS:
        encoded_image = _resize_image_to_anthropic_upload_dimensions(image)
        image_bytes = _encode_image_to_png_bytes(encoded_image)
        media_type = "image/png"
        if len(image_bytes) > DETECTION_MAX_PNG_PAYLOAD_BYTES:
            image_bytes = _encode_image_to_jpeg_bytes_with_quality(
                encoded_image, quality=DETECTION_JPEG_FALLBACK_QUALITY
            )
            media_type = "image/jpeg"
    else:
        encoded_image = downscale_image_keeping_aspect_ratio(
            image=image, desired_size=(max_image_size, max_image_size)
        )
        image_bytes = encode_image_to_jpeg_bytes(encoded_image)
        media_type = "image/jpeg"

    base64_image = base64.b64encode(image_bytes).decode("ascii")
    encoded_height, encoded_width = encoded_image.shape[:2]

    return base64_image, media_type, encoded_width, encoded_height


def _resize_image_to_anthropic_upload_dimensions(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    target_width, target_height = compute_anthropic_upload_dimensions(width, height)
    if (target_width, target_height) == (width, height):
        return image

    return cv2.resize(
        image, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4
    )


def _encode_image_to_png_bytes(image: np.ndarray) -> bytes:
    _, encoded_image = cv2.imencode(".png", image)
    return encoded_image.tobytes()


def _encode_image_to_jpeg_bytes_with_quality(
    image: np.ndarray, *, quality: int
) -> bytes:
    _, encoded_image = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return encoded_image.tobytes()


def execute_claude_requests(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    anthropic_api_key: str,
    prompts: List[Tuple[Optional[str], List[dict]]],
    model_version: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    extended_thinking: Optional[bool],
    thinking_budget_tokens: Optional[int],
    max_concurrent_requests: Optional[int],
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    tasks = [
        partial(
            execute_claude_request,
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            anthropic_api_key=anthropic_api_key,
            system_prompt=prompt[0],
            messages=prompt[1],
            model_version=model_version,
            max_tokens=max_tokens,
            temperature=temperature,
            extended_thinking=extended_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        for prompt in prompts
    ]
    max_workers = (
        max_concurrent_requests
        or WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS
    )
    return run_in_parallel(
        tasks=tasks,
        max_workers=max_workers,
    )


def execute_claude_request(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    anthropic_api_key: str,
    system_prompt: Optional[str],
    messages: List[dict],
    model_version: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    extended_thinking: Optional[bool],
    thinking_budget_tokens: Optional[int],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Route to proxied or direct execution based on API key format."""
    if anthropic_api_key.startswith(("rf_key:account", "rf_key:user:")):
        return _execute_proxied_claude_request(
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            anthropic_api_key=anthropic_api_key,
            system_prompt=system_prompt,
            messages=messages,
            model_version=model_version,
            max_tokens=max_tokens,
            temperature=temperature,
            extended_thinking=extended_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
        )
    else:
        return _execute_direct_claude_request(
            anthropic_api_key=anthropic_api_key,
            system_prompt=system_prompt,
            messages=messages,
            model_version=model_version,
            max_tokens=max_tokens,
            temperature=temperature,
            extended_thinking=extended_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
        )


def _execute_proxied_claude_request(
    roboflow_api_key: str,
    platform_client: RoboflowPlatformClient,
    anthropic_api_key: str,
    system_prompt: Optional[str],
    messages: List[dict],
    model_version: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    extended_thinking: Optional[bool],
    thinking_budget_tokens: Optional[int],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute Claude request via Roboflow proxy."""
    model_max_output = MAX_OUTPUT_TOKENS.get(model_version, DEFAULT_MAX_OUTPUT_TOKENS)
    effective_max_tokens = max_tokens if max_tokens is not None else model_max_output

    payload = {
        "model": model_version,
        "anthropic_api_key": anthropic_api_key,
        "messages": messages,
        "max_tokens": effective_max_tokens,
    }

    if system_prompt is not None:
        payload["system"] = system_prompt

    temperature = resolve_temperature(
        temperature,
        model_version=model_version,
        extended_thinking=extended_thinking,
    )
    if temperature is not None:
        payload["temperature"] = temperature

    thinking = build_thinking_config(
        extended_thinking=extended_thinking,
        thinking_budget_tokens=thinking_budget_tokens,
        model_version=model_version,
        model_max_output=model_max_output,
    )
    if thinking is not None:
        payload["thinking"] = thinking

    endpoint = "apiproxy/anthropic"

    try:
        response_data = platform_client.post(
            endpoint=endpoint,
            api_key=roboflow_api_key,
            payload=payload,
        )
        text = _extract_claude_response_text(response_data)
        input_tokens, output_tokens = parse_responses_api_usage(
            response_data.get("usage")
        )
        return text, input_tokens, output_tokens
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to connect to Roboflow proxy: {e}") from e
    except (KeyError, IndexError) as e:
        raise RuntimeError(
            f"Invalid response structure from Roboflow proxy: {e}"
        ) from e


def _execute_direct_claude_request(
    anthropic_api_key: str,
    system_prompt: Optional[str],
    messages: List[dict],
    model_version: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    extended_thinking: Optional[bool],
    thinking_budget_tokens: Optional[int],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute Claude request directly to Anthropic API."""
    client = anthropic.Anthropic(api_key=anthropic_api_key)

    if system_prompt is None:
        system_prompt = NOT_GIVEN

    temperature = resolve_temperature(
        temperature,
        model_version=model_version,
        extended_thinking=extended_thinking,
    )
    if temperature is None:
        temperature = NOT_GIVEN

    model_max_output = MAX_OUTPUT_TOKENS.get(model_version, DEFAULT_MAX_OUTPUT_TOKENS)
    effective_max_tokens = max_tokens if max_tokens is not None else model_max_output

    request_params = {
        "system": system_prompt,
        "messages": messages,
        "max_tokens": effective_max_tokens,
        "model": EXACT_MODEL_VERSIONS.get(model_version, model_version),
        "temperature": temperature,
    }

    thinking = build_thinking_config(
        extended_thinking=extended_thinking,
        thinking_budget_tokens=thinking_budget_tokens,
        model_version=model_version,
        model_max_output=model_max_output,
    )
    if thinking is not None:
        request_params["thinking"] = thinking

    # Stream response to avoid max_tokens limitation
    with client.messages.stream(**request_params) as stream:
        result = stream.get_final_message()

    text = _validate_and_extract_direct_response(result)
    input_tokens, output_tokens = parse_responses_api_usage(
        getattr(result, "usage", None)
    )
    return text, input_tokens, output_tokens


def _validate_and_extract_direct_response(result) -> str:
    """Validate and extract text from direct Anthropic API response."""
    stop_reason = result.stop_reason

    if stop_reason == "max_tokens":
        raise ValueError(
            "Claude API stopped generation because the max_tokens limit was reached. "
            "Please increase the max_tokens parameter to allow for a complete response."
        )

    if stop_reason not in ["end_turn", "stop_sequence"]:
        raise ValueError(
            f"Claude API stopped generation with unexpected stop reason: {stop_reason}."
        )

    # Ignore thinking blocks and return text content
    for block in result.content:
        if block.type == "text":
            return block.text

    raise ValueError("Claude API returned no text content in response.")


def _extract_claude_response_text(response_data: dict) -> str:
    """Extract text content from Claude API response (proxied)."""
    stop_reason = response_data.get("stop_reason")

    if stop_reason == "max_tokens":
        raise ValueError(
            "Claude API stopped generation because the max_tokens limit was reached. "
            "Please increase the max_tokens parameter to allow for a complete response."
        )

    if stop_reason not in ["end_turn", "stop_sequence", None]:
        raise ValueError(
            f"Claude API stopped generation with unexpected stop reason: {stop_reason}."
        )

    content = response_data.get("content", [])
    if not content:
        raise ValueError("Claude API returned no content in response.")

    # Ignore thinking blocks and return text content
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            return block.get("text", "")

    raise ValueError("Claude API returned no text content in response.")


def prepare_unconstrained_prompt(
    base64_image: str,
    prompt: str,
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64_image,
                    },
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]
    return None, messages


def prepare_classification_prompt(
    base64_image: str,
    classes: List[str],
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    serialised_classes = ", ".join(classes)
    system_prompt = (
        "You act as single-class classification model. You must provide reasonable predictions. "
        "You are only allowed to produce JSON document. "
        'Expected structure of json: {"class_name": "class-name", "confidence": 0.4}. '
        "`class-name` must be one of the class names defined by user. You are only allowed to return "
        "single JSON document, even if there are potentially multiple classes. You are not allowed to "
        "return list."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64_image,
                    },
                },
                {
                    "type": "text",
                    "text": f"List of all classes to be recognised by model: {serialised_classes}",
                },
            ],
        }
    ]
    return system_prompt, messages


def prepare_multi_label_classification_prompt(
    base64_image: str,
    classes: List[str],
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    serialised_classes = ", ".join(classes)
    system_prompt = (
        "You act as multi-label classification model. You must provide reasonable predictions. "
        "You are only allowed to produce JSON document. "
        'Expected structure of json: {"predicted_classes": [{"class": "class-name-1", "confidence": 0.9}, '
        '{"class": "class-name-2", "confidence": 0.7}]}.'
        "`class-name-X` must be one of the class names defined by user and `confidence` is a float value "
        "in range 0.0-1.0 that represents how sure you are that the class is present in the image. "
        "Only return class names that are visible."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64_image,
                    },
                },
                {
                    "type": "text",
                    "text": f"List of all classes to be recognised by model: {serialised_classes}",
                },
            ],
        }
    ]
    return system_prompt, messages


def prepare_vqa_prompt(
    base64_image: str,
    prompt: str,
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    system_prompt = (
        "You act as Visual Question Answering model. Your task is to provide answer to question"
        "submitted by user. If this is open-question - answer with few sentences, for ABCD question, "
        "return only the indicator of the answer."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64_image,
                    },
                },
                {
                    "type": "text",
                    "text": f"Question: {prompt}",
                },
            ],
        }
    ]
    return system_prompt, messages


def prepare_ocr_prompt(
    base64_image: str,
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    system_prompt = (
        "You act as OCR model. Your task is to read text from the image and return it in "
        "paragraphs representing the structure of texts in the image. You should only return "
        "recognised text, nothing else."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64_image,
                    },
                },
            ],
        }
    ]
    return system_prompt, messages


def prepare_caption_prompt(
    base64_image: str,
    short_description: bool,
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    caption_detail_level = "Caption should be short."
    if not short_description:
        caption_detail_level = "Caption should be extensive."
    system_prompt = (
        f"You act as image caption model. Your task is to provide description of the image. "
        f"{caption_detail_level}"
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64_image,
                    },
                },
            ],
        }
    ]
    return system_prompt, messages


def prepare_structured_answering_prompt(
    base64_image: str,
    output_structure: Dict[str, str],
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    output_structure_serialised = json.dumps(output_structure, indent=4)
    system_prompt = (
        "You are supposed to produce responses in JSON. User is to provide you dictionary with "
        "keys and values. Each key must be present in your response. Values in user dictionary "
        "represent descriptions for JSON fields to be generated. Provide only JSON in response."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64_image,
                    },
                },
                {
                    "type": "text",
                    "text": f"Specification of requirements regarding output fields: \n"
                    f"{output_structure_serialised}",
                },
            ],
        }
    ]
    return system_prompt, messages


def prepare_object_detection_prompt(
    base64_image: str,
    classes: List[str],
    image_width: int,
    image_height: int,
    media_type: str = "image/png",
    **kwargs,
) -> Tuple[Optional[str], List[dict]]:
    """Build the absolute-pixel detection request used by Claude models.

    Matches the vlm-exam benchmark setup: the image placed before the text
    prompt, no system prompt, and coordinates requested as absolute pixels of
    the uploaded ``image_width`` x ``image_height`` image. The image is
    lossless PNG unless its payload exceeded the size limit, in which case
    it is JPEG at the same resolution.

    Args:
        base64_image: Base64-encoded image.
        classes: Class names the model may predict.
        image_width: Width of the uploaded image in pixels.
        image_height: Height of the uploaded image in pixels.
        media_type: Media type of the encoded image.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Tuple of the system prompt (``None``) and the request messages.
    """
    prompt_text = build_object_detection_prompt(
        box_format=DETECTION_BOX_FORMAT,
        classes=classes,
        upload_width=image_width,
        upload_height=image_height,
    )
    return _spatial_messages(
        base64_image, media_type=media_type, prompt_text=prompt_text
    )


def _prepare_instance_segmentation_prompt(
    base64_image: str,
    *,
    classes: List[str],
    image_width: int,
    image_height: int,
    media_type: str,
    **kwargs: Any,
) -> Tuple[None, List[dict]]:
    if not image_width or not image_height:
        raise ValueError("Instance segmentation requires the uploaded image dimensions")

    prompt_text = SEGMENTATION_PROMPT.format(
        class_list=", ".join(classes), width=image_width, height=image_height
    )
    return _spatial_messages(
        base64_image, media_type=media_type, prompt_text=prompt_text
    )


def _spatial_messages(
    base64_image: str, *, media_type: str, prompt_text: str
) -> Tuple[None, List[dict]]:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": base64_image,
                    },
                },
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        }
    ]
    return None, messages


PROMPT_BUILDERS = {
    "unconstrained": prepare_unconstrained_prompt,
    "ocr": prepare_ocr_prompt,
    "visual-question-answering": prepare_vqa_prompt,
    "caption": partial(prepare_caption_prompt, short_description=True),
    "detailed-caption": partial(prepare_caption_prompt, short_description=False),
    "classification": prepare_classification_prompt,
    "multi-label-classification": prepare_multi_label_classification_prompt,
    "structured-answering": prepare_structured_answering_prompt,
    "object-detection": prepare_object_detection_prompt,
    "instance-segmentation": _prepare_instance_segmentation_prompt,
}
