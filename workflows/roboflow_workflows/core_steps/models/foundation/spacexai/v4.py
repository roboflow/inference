"""SpaceXAI (Grok) workflow block, v4.

Same surface as ``spacexai@v3``, plus ``on_selected_model_discontinuation``:
a model xAI retires stays a valid ``model_version`` value and is either run
on its successor from ``DISCONTINUED_MODEL_SUCCESSORS`` or rejected.

Calls Grok vision models via xAI's OpenAI-compatible Responses API, either
directly with a user-provided xAI key or through Roboflow's ``apiproxy/xai``
managed-key proxy. Object-detection prompting uses the percent-of-image
``box_2d`` contract validated in the vlm-exam benchmark for Grok 4.5/4.6.

Like v3, the block decodes the model answer: ``predictions``,
``error_status`` and ``inference_id`` outputs sit next to the raw ``output``
string, so no separate "VLM as Detector" / "VLM as Classifier" step is needed.
"""

import base64
import json
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import cv2
import numpy as np
import requests
from openai import OpenAI
from pydantic import ConfigDict, Field, model_validator
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.reasoning import (
    attach_reasoning_levels,
    validate_reasoning_level,
)
from roboflow_workflows.core_steps.common.token_usage import (
    TOKEN_OUTPUT_DEFINITIONS,
    parse_responses_api_usage,
)
from roboflow_workflows.core_steps.common.utils import run_in_parallel
from roboflow_workflows.core_steps.common.vlm_decoding import (
    actual_vlm_prediction_outputs,
    build_object_detection_prompt,
    decode_vlm_output,
    describe_vlm_prediction_outputs,
)
from roboflow_workflows.core_steps.common.vlms import VLM_TASKS_METADATA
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
from roboflow_workflows.utils.images import encode_image_to_jpeg_bytes, load_image

logger = get_logger(__name__)

XAI_BASE_URL = "https://api.x.ai/v1"

# grok-4.5 `xhigh` excluded: xAI silently downgrades it to `high`.
# grok-4.7 was not re-benchmarked; it reuses the 4.5/4.6 detection prompt.
GROK_MODELS = [
    {
        "id": "grok-4.7",
        "name": "Grok 4.7",
        "reasoning_levels": ["low", "medium", "high", "xhigh"],
    },
    {
        "id": "grok-4.6",
        "name": "Grok 4.6",
        "reasoning_levels": ["low", "medium", "high", "xhigh"],
    },
    {
        "id": "grok-4.5",
        "name": "Grok 4.5",
        "reasoning_levels": ["low", "medium", "high"],
    },
]

MODEL_VERSION_IDS = [model["id"] for model in GROK_MODELS]

MODEL_REASONING_LEVELS = {
    model["id"]: model["reasoning_levels"] for model in GROK_MODELS
}

MODEL_VERSION_METADATA = attach_reasoning_levels(
    {model["id"]: {"name": model["name"]} for model in GROK_MODELS},
    MODEL_REASONING_LEVELS,
)

SUBSTITUTE_WITH_SUCCESSOR = "substitute_with_successor"
RAISE_ERROR = "raise_error"

MODEL_DISCONTINUATION_POLICIES_METADATA = {
    SUBSTITUTE_WITH_SUCCESSOR: {
        "name": "Substitute with successor",
        "description": "Run the successor model the block maps the discontinued model to",
    },
    RAISE_ERROR: {
        "name": "Raise error",
        "description": "Fail the step, so the model never changes without your decision",
    },
}

# Placeholder: xAI still serves every model this block version offers.
# When xAI retires one of them:
#   1. delete the model from `GROK_MODELS` above,
#   2. add `"<retired model>": "<successor model>"` below, using the same
#      values `model_version` takes.
# The retired value stays valid for `model_version`, so saved workflows keep
# compiling, and `on_selected_model_discontinuation` decides what the block
# does with it. A successor that is retired later gets its own entry: the chain
# is followed to the model still served. Do not add models retired before this
# block version existed - no workflow using this version can hold them.
DISCONTINUED_MODEL_SUCCESSORS: Dict[str, str] = {}

SELECTABLE_MODEL_VERSIONS = [*MODEL_VERSION_IDS, *DISCONTINUED_MODEL_SUCCESSORS]


def get_model_successor(model_version: str) -> str:
    """Follow the discontinuation chain to the model xAI still serves.

    Args:
        model_version: Value of `model_version` selected in the workflow.

    Returns:
        The last successor in ``DISCONTINUED_MODEL_SUCCESSORS``, or
        ``model_version`` itself when the model is not discontinued.
    """
    while model_version in DISCONTINUED_MODEL_SUCCESSORS:
        model_version = DISCONTINUED_MODEL_SUCCESSORS[model_version]

    return model_version


def resolve_model_version(
    model_version: str,
    *,
    on_selected_model_discontinuation: str,
) -> str:
    """Pick the model to call, applying the discontinuation policy.

    Args:
        model_version: Value of `model_version` selected in the workflow.
        on_selected_model_discontinuation: ``substitute_with_successor`` or
            ``raise_error``.

    Returns:
        ``model_version`` when xAI still serves it, otherwise its successor.

    Raises:
        ValueError: If the model is discontinued and the policy is ``raise_error``.
    """
    successor = get_model_successor(model_version)
    if successor == model_version:
        return model_version

    if on_selected_model_discontinuation == RAISE_ERROR:
        raise ValueError(
            f"Model `{model_version}` was discontinued by xAI. Select another "
            f"model (its successor is `{successor}`) or set "
            f"`on_selected_model_discontinuation` to `{SUBSTITUTE_WITH_SUCCESSOR}`."
        )

    logger.warning(
        "Model `%s` was discontinued by xAI; running its successor `%s`.",
        model_version,
        successor,
    )

    return successor


# Discontinued models stay in the drop-down data, marked so the UI can hide them.
MODEL_VERSION_METADATA = {
    **MODEL_VERSION_METADATA,
    **{
        model: {
            **MODEL_VERSION_METADATA.get(get_model_successor(model), {}),
            "name": f"{model} (discontinued)",
            "discontinued": True,
            "successor": get_model_successor(model),
        }
        for model in DISCONTINUED_MODEL_SUCCESSORS
    },
}

REASONING_EFFORT_VALUES = ["low", "medium", "high", "xhigh"]

# Grok grounds objects with `box_2d` percentages of image width and height
# - the shared `xyxy_percent` contract, whose prompt wording is the
# vlm-exam template this block was benchmarked with for Grok 4.5/4.6.
DETECTION_BOX_FORMAT = "xyxy_percent"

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
]
SUPPORTED_TASK_TYPES = set(SUPPORTED_TASK_TYPES_LIST)

RELEVANT_TASKS_METADATA = {
    k: v for k, v in VLM_TASKS_METADATA.items() if k in SUPPORTED_TASK_TYPES
}
RELEVANT_TASKS_DOCS_DESCRIPTION = "\n\n".join(
    f"* **{v['name']}** (`{k}`) - {v['description']}"
    for k, v in RELEVANT_TASKS_METADATA.items()
)

API_KEY_OPTIONS_DOCS = """### API Key Options

1. **Roboflow Managed API Key (Default)** - Use `rf_key:account` to proxy
   requests through Roboflow's API. Usage is billed against Roboflow credits.
2. **Custom xAI API Key** - Provide your own xAI API key and pay xAI directly.
"""

LONG_DESCRIPTION = f"""
Ask a question to SpaceXAI Grok models with vision capabilities.

You can specify arbitrary text prompts or predefined ones, the block supports
the following types of prompt:

{RELEVANT_TASKS_DOCS_DESCRIPTION}

The `object-detection` task asks Grok for a JSON list of
`{{"label": ..., "box_2d": [x_min, y_min, x_max, y_max]}}` entries where
coordinates are percentages of image width and height (floats 0-100).
Confidence scores are optional; when absent decoded detections are assigned
`1.0`.

Images for object detection are sent at original resolution as lossless PNG
with `detail: "high"`, matching the vlm-exam benchmark setup for Grok 4.5/4.6.
Grok 4.7 uses the same prompt and image handling.

## Version Differences

This version (v4) adds `on_selected_model_discontinuation`. xAI retires
models over time. From this version on, a retired model stays a valid
`model_version` value, and the field decides what happens to it:
`substitute_with_successor` (default) runs the model that replaced it,
`raise_error` fails the step. Earlier versions drop a retired model from their
options, which breaks every workflow that selected it.

Like v3, this version decodes the model answer inside the block, adding
`predictions`, `error_status` and `inference_id` outputs next to the raw
`output` string:

* `predictions` holds object detections for the `object-detection` task and a
classification prediction for the `classification` /
`multi-label-classification` tasks - the kind of the output follows the
selected task type.
* `predictions` is `None` for every other task (unconstrained prompting, OCR,
captioning, structured answering, visual question answering).
* `error_status` is `True` when the answer could not be decoded.
* `inference_id` is generated per image.

Separate `roboflow_core/vlm_as_detector@v2` and
`roboflow_core/vlm_as_classifier@v2` steps are no longer needed.

{API_KEY_OPTIONS_DOCS}"""

TaskType = Literal[tuple(SUPPORTED_TASK_TYPES_LIST)]

TASKS_REQUIRING_PROMPT = {
    "unconstrained",
    "visual-question-answering",
}

TASKS_REQUIRING_CLASSES = {
    "classification",
    "multi-label-classification",
    "object-detection",
}

TASKS_REQUIRING_OUTPUT_STRUCTURE = {
    "structured-answering",
}

ApiKeyType = Union[Selector(kind=[STRING_KIND, SECRET_KIND, ROBOFLOW_MANAGED_KEY]), str]
API_KEY_FIELD = Field(
    default="rf_key:account",
    description=(
        "Your xAI API key or 'rf_key:account' to use Roboflow's managed API key"
    ),
    examples=["rf_key:account", "xxx-xxx", "$inputs.xai_api_key"],
    private=True,
)


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "SpaceXAI",
            "version": "v4",
            "short_description": "Run SpaceXAI Grok models with vision capabilities.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": ["LMM", "VLM", "Grok", "xAI", "SpaceXAI"],
            "is_vlm_block": True,
            "task_type_property": "task_type",
            "ui_manifest": {
                "section": "model",
                "icon": "fal fa-rocket",
                "blockPriority": 5.1,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/spacexai@v4"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    task_type: TaskType = Field(
        default="unconstrained",
        description=(
            "Task type to be performed by model. Value determines required "
            "parameters and output response."
        ),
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
        description="Text prompt to the Grok model",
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
    api_key: ApiKeyType = API_KEY_FIELD
    model_version: Union[
        Selector(kind=[STRING_KIND]),
        Literal[tuple(SELECTABLE_MODEL_VERSIONS)],
    ] = Field(
        default="grok-4.6",
        description="Model to be used. A model the provider discontinues later "
        "stays accepted - see `on_selected_model_discontinuation`.",
        examples=["grok-4.7", "grok-4.6", "grok-4.5", "$inputs.grok_model"],
        json_schema_extra={
            "values_metadata": MODEL_VERSION_METADATA,
        },
    )
    on_selected_model_discontinuation: Literal[
        tuple(MODEL_DISCONTINUATION_POLICIES_METADATA)
    ] = Field(
        default=SUBSTITUTE_WITH_SUCCESSOR,
        description="What the block does once xAI discontinues the selected "
        "`model_version`. `substitute_with_successor` runs the model that replaced it. "
        "`raise_error` fails the step - at workflow compilation for a fixed value, at "
        "execution for a value provided as input.",
        examples=["substitute_with_successor", "raise_error"],
        json_schema_extra={
            "values_metadata": MODEL_DISCONTINUATION_POLICIES_METADATA,
        },
    )
    reasoning_effort: Optional[
        Union[
            Selector(kind=[STRING_KIND]),
            Literal[tuple(REASONING_EFFORT_VALUES)],
        ]
    ] = Field(
        default=None,
        description=(
            "Optional reasoning effort passed to xAI as "
            '`reasoning: {"effort": ...}`. Grok models default to "high" and '
            'cannot disable reasoning. "xhigh" is not supported by grok-4.5. '
            "With a direct xAI key, if the model rejects the `reasoning` "
            "parameter the request is retried without it, so the model falls "
            "back to its default effort."
        ),
        examples=["low", "high"],
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description=(
            "Maximum number of tokens the model can generate in its response. "
            "If not specified, the model will use its default limit. Minimum value is 16."
        ),
        ge=16,
    )
    temperature: Optional[Union[float, Selector(kind=[FLOAT_KIND])]] = Field(
        default=None,
        description=(
            "Temperature to sample from the model - value in range 0.0-2.0, the "
            'higher - the more random / "creative" the generations are.'
        ),
        ge=0.0,
        le=2.0,
    )
    max_concurrent_requests: Optional[int] = Field(
        default=None,
        description=(
            "Number of concurrent requests that can be executed by block when "
            "batch of input images provided. If not given - block defaults to "
            "value configured globally in Workflows Execution Engine. Please "
            "restrict if you hit xAI limits."
        ),
    )

    @model_validator(mode="after")
    def validate(self) -> "BlockManifest":
        if not is_workflow_selector(self.model_version):
            effective_model_version = resolve_model_version(
                self.model_version,
                on_selected_model_discontinuation=self.on_selected_model_discontinuation,
            )
            if effective_model_version != self.model_version:
                self.model_version = effective_model_version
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
        validate_reasoning_level(
            model=self.model_version,
            level=self.reasoning_effort,
            levels_by_model=MODEL_REASONING_LEVELS,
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
            *describe_vlm_prediction_outputs(),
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

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        # A fixed value was already resolved by `validate`; a selector is
        # resolved once the input value is substituted.
        return [
            third_party_model(
                provider="xai",
                model_id=self.model_version,
                model_id_resolver=get_model_successor,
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


class SpaceXAIBlockV4(WorkflowBlock):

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
        reasoning_effort: Optional[str],
        max_tokens: Optional[int],
        temperature: Optional[float],
        max_concurrent_requests: Optional[int],
        api_key: str,
        on_selected_model_discontinuation: str = SUBSTITUTE_WITH_SUCCESSOR,
    ) -> BlockResult:
        model_version = resolve_model_version(
            model_version,
            on_selected_model_discontinuation=on_selected_model_discontinuation,
        )
        inference_images = [i.to_inference_format() for i in images]
        raw_outputs = run_spacexai_prompting(
            platform_client=self._platform_client,
            roboflow_api_key=self._api_key,
            images=inference_images,
            task_type=task_type,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            xai_api_key=api_key,
            model_version=model_version,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            max_concurrent_requests=max_concurrent_requests,
        )
        results = []
        for image, (content, input_tokens, output_tokens) in zip(images, raw_outputs):
            inference_id = str(uuid4())
            error_status, predictions = decode_vlm_output(
                task_type=task_type,
                raw_output=content,
                image=image,
                classes=classes,
                inference_id=inference_id,
                box_format=DETECTION_BOX_FORMAT,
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


def run_spacexai_prompting(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    images: List[Dict[str, Any]],
    task_type: TaskType,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
    xai_api_key: str,
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
    max_concurrent_requests: Optional[int],
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Encode images, build per-task prompts and execute xAI requests.

    Args:
        roboflow_api_key: Roboflow API key for proxied execution.
        images: Input images in loadable form.
        task_type: Task determining preprocessing and prompt construction.
        prompt: Free-form text prompt for tasks that accept one.
        output_structure: Field descriptions for structured answering.
        classes: Class names for classification and detection tasks.
        xai_api_key: xAI API key or Roboflow-proxied ``rf_key:`` key.
        model_version: Grok model identifier.
        reasoning_effort: Optional reasoning effort.
        max_tokens: Maximum number of output tokens.
        temperature: Sampling temperature.
        max_concurrent_requests: Cap on concurrent xAI requests.

    Returns:
        Raw text outputs, one per input image.

    Raises:
        ValueError: If the task type has no registered prompt builder.
    """
    if task_type not in PROMPT_BUILDERS:
        raise ValueError(f"Task type: {task_type} not supported.")
    spacexai_prompts = []
    for image in images:
        loaded_image, _ = load_image(image)
        base64_image, image_width, image_height = encode_image_for_task(
            loaded_image, task_type=task_type
        )
        generated_prompt = PROMPT_BUILDERS[task_type](
            base64_image=base64_image,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            image_width=image_width,
            image_height=image_height,
        )
        spacexai_prompts.append(generated_prompt)
    return execute_spacexai_requests(
        platform_client=platform_client,
        roboflow_api_key=roboflow_api_key,
        xai_api_key=xai_api_key,
        spacexai_prompts=spacexai_prompts,
        model_version=model_version,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        temperature=temperature,
        max_concurrent_requests=max_concurrent_requests,
    )


def encode_image_for_task(
    image: np.ndarray, *, task_type: TaskType
) -> Tuple[str, int, int]:
    """Encode an image as base64 using task-appropriate preprocessing.

    The ``object-detection`` task sends the image unchanged, at original
    resolution, as lossless PNG — matching the vlm-exam benchmark setup the
    percent-coordinate contract was validated with. All other tasks send the
    image unchanged as JPEG.

    Args:
        image: BGR image to be encoded.
        task_type: Task type determining the encoding applied.

    Returns:
        Tuple of the base64-encoded image payload (without a data URL prefix)
        and the ``(width, height)`` of the encoded image.
    """
    if task_type == "object-detection":
        image_bytes = _encode_image_to_png_bytes(image)
    else:
        image_bytes = encode_image_to_jpeg_bytes(image)

    base64_image = base64.b64encode(image_bytes).decode("ascii")
    height, width = image.shape[:2]

    return base64_image, width, height


def _encode_image_to_png_bytes(image: np.ndarray) -> bytes:
    # OpenCV's default PNG compression (level 1) puts the large drone frames
    # in the detection benchmark over xAI's 25MB upload limit, so those
    # requests 400. Level 9 is still lossless and stays under the limit,
    # matching the benchmark's PIL encoder.
    _, encoded_image = cv2.imencode(
        ".png",
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 9],
    )
    return encoded_image.tobytes()


def execute_spacexai_requests(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    xai_api_key: str,
    spacexai_prompts: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
    max_concurrent_requests: Optional[int],
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Execute prepared xAI request payloads in parallel.

    Args:
        roboflow_api_key: Roboflow API key for proxied execution.
        xai_api_key: xAI API key or Roboflow-proxied ``rf_key:`` key.
        spacexai_prompts: Prompt payloads with ``input`` and optionally
            ``instructions`` keys.
        model_version: Grok model identifier.
        reasoning_effort: Optional reasoning effort.
        max_tokens: Maximum number of output tokens.
        temperature: Sampling temperature.
        max_concurrent_requests: Cap on concurrent requests.

    Returns:
        Raw text outputs in the order of the input prompts.
    """
    tasks = [
        partial(
            execute_spacexai_request,
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            xai_api_key=xai_api_key,
            instructions=prompt.get("instructions"),
            input_content=prompt["input"],
            model_version=model_version,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        for prompt in spacexai_prompts
    ]
    max_workers = (
        max_concurrent_requests
        or WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS
    )
    return run_in_parallel(
        tasks=tasks,
        max_workers=max_workers,
    )


def execute_spacexai_request(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    xai_api_key: str,
    instructions: Optional[str],
    input_content: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute a single xAI request, routing to direct or proxied mode.

    Args:
        roboflow_api_key: Roboflow API key, required for proxied execution.
        xai_api_key: xAI API key or Roboflow-proxied ``rf_key:`` key.
        instructions: Optional system instructions.
        input_content: ``input`` entries of the Responses API payload.
        model_version: Grok model identifier.
        reasoning_effort: Optional reasoning effort.
        max_tokens: Maximum number of output tokens.
        temperature: Sampling temperature.

    Returns:
        Raw text output of the model.
    """
    if xai_api_key.startswith(("rf_key:account", "rf_key:user:")):
        if not roboflow_api_key:
            raise ValueError(
                "Roboflow API key is required when using a Roboflow-managed xAI API key."
            )

        return _execute_proxied_spacexai_request(
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            xai_api_key=xai_api_key,
            instructions=instructions,
            input_content=input_content,
            model_version=model_version,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    return _execute_direct_spacexai_request(
        xai_api_key=xai_api_key,
        instructions=instructions,
        input_content=input_content,
        model_version=model_version,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def _execute_proxied_spacexai_request(
    roboflow_api_key: str,
    platform_client: RoboflowPlatformClient,
    xai_api_key: str,
    instructions: Optional[str],
    input_content: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute xAI request via Roboflow proxy."""
    payload = {
        "model": model_version,
        "input": input_content,
        "xai_api_key": xai_api_key,
        "store": False,
    }

    if instructions is not None:
        payload["instructions"] = instructions

    if max_tokens is not None:
        payload["max_output_tokens"] = max_tokens

    if temperature is not None:
        payload["temperature"] = temperature

    validate_reasoning_level(
        model=model_version,
        level=reasoning_effort,
        levels_by_model=MODEL_REASONING_LEVELS,
    )
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}

    try:
        response_data = platform_client.post(
            endpoint="apiproxy/xai",
            api_key=roboflow_api_key,
            payload=payload,
        )
        text = _extract_output_text(response_data)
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


def _is_unsupported_reasoning_error(error: Exception) -> bool:
    message = str(error).lower()
    return "reasoning" in message and (
        "unsupported" in message
        or "not supported" in message
        or "unknown" in message
        or "invalid" in message
    )


def _execute_direct_spacexai_request(
    xai_api_key: str,
    instructions: Optional[str],
    input_content: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute xAI request directly against api.x.ai."""
    client = OpenAI(base_url=XAI_BASE_URL, api_key=xai_api_key)

    request_params: Dict[str, Any] = {
        "model": model_version,
        "input": input_content,
        # xAI rejects responses exceeding its server-side storage limit;
        # we never retrieve stored responses, so disable storage entirely.
        "store": False,
    }

    if instructions is not None:
        request_params["instructions"] = instructions

    if max_tokens is not None:
        request_params["max_output_tokens"] = max_tokens

    if temperature is not None:
        request_params["temperature"] = temperature

    validate_reasoning_level(
        model=model_version,
        level=reasoning_effort,
        levels_by_model=MODEL_REASONING_LEVELS,
    )
    if reasoning_effort is not None:
        request_params["reasoning"] = {"effort": reasoning_effort}

    try:
        response = client.responses.create(**request_params)
    except Exception as error:
        if reasoning_effort is None or not _is_unsupported_reasoning_error(error):
            raise
        request_params.pop("reasoning", None)
        response = client.responses.create(**request_params)

    status = response.status
    if status == "failed":
        error_message = "Unknown error"
        if response.error:
            error_message = f"{response.error.code}: {response.error.message}"
        raise ValueError(f"xAI API request failed: {error_message}")

    if status == "cancelled":
        raise ValueError("xAI API request was cancelled.")

    if status == "incomplete":
        reason = "Unknown reason"
        if response.incomplete_details:
            reason = response.incomplete_details.reason
        if reason == "max_output_tokens":
            raise ValueError(
                "xAI API stopped generation because the max_tokens limit was reached. "
                "Please increase the max_tokens parameter to allow for a complete response."
            )
        raise ValueError(f"xAI API returned an incomplete response. Reason: {reason}")

    if status not in ["completed", "in_progress", "queued"]:
        raise ValueError(f"xAI API returned unexpected status: {status}")

    output_text = response.output_text
    if not output_text:
        raise ValueError("xAI API returned no text content in response.")

    input_tokens, output_tokens = parse_responses_api_usage(
        getattr(response, "usage", None)
    )
    return output_text, input_tokens, output_tokens


def _extract_output_text(response_data: dict) -> str:
    """Extract output text from xAI / OpenAI Responses API response."""
    status = response_data.get("status")

    if status == "failed":
        error = response_data.get("error", {})
        error_message = (
            f"{error.get('code', 'Unknown')}: {error.get('message', 'Unknown error')}"
        )
        raise ValueError(f"xAI API request failed: {error_message}")

    if status == "cancelled":
        raise ValueError("xAI API request was cancelled.")

    if status == "incomplete":
        incomplete_details = response_data.get("incomplete_details", {})
        reason = incomplete_details.get("reason", "Unknown reason")
        if reason == "max_output_tokens":
            raise ValueError(
                "xAI API stopped generation because the max_tokens limit was reached. "
                "Please increase the max_tokens parameter to allow for a complete response."
            )
        raise ValueError(f"xAI API returned an incomplete response. Reason: {reason}")

    if status not in ["completed", "in_progress", "queued", None]:
        raise ValueError(f"xAI API returned unexpected status: {status}")

    output_items = response_data.get("output", [])
    texts = []
    for item in output_items:
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    texts.append(content.get("text", ""))

    output_text = "".join(texts)
    if not output_text:
        raise ValueError("xAI API returned no text content in response.")

    return output_text


def _image_content(base64_image: str, *, media_type: str, detail: str = "auto") -> dict:
    return {
        "type": "input_image",
        "image_url": f"data:{media_type};base64,{base64_image}",
        "detail": detail,
    }


def prepare_unconstrained_prompt(
    base64_image: str,
    prompt: str,
    **kwargs,
) -> dict:
    """Build a request forwarding the user's prompt without instructions."""
    return {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    _image_content(base64_image, media_type="image/jpeg"),
                ],
            }
        ],
    }


def prepare_classification_prompt(
    base64_image: str,
    classes: List[str],
    **kwargs,
) -> dict:
    """Build a single-label classification request."""
    serialised_classes = ", ".join(classes)
    return {
        "instructions": (
            "You act as single-class classification model. You must provide reasonable predictions. "
            "You are only allowed to produce JSON document in Markdown ```json [...]``` markers. "
            'Expected structure of json: {"class_name": "class-name", "confidence": 0.4}. '
            "`class-name` must be one of the class names defined by user. You are only allowed to return "
            "single JSON document, even if there are potentially multiple classes. You are not allowed to return list."
        ),
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"List of all classes to be recognised by model: {serialised_classes}",
                    },
                    _image_content(base64_image, media_type="image/jpeg"),
                ],
            }
        ],
    }


def prepare_multi_label_classification_prompt(
    base64_image: str,
    classes: List[str],
    **kwargs,
) -> dict:
    """Build a multi-label classification request."""
    serialised_classes = ", ".join(classes)
    return {
        "instructions": (
            "You act as multi-label classification model. You must provide reasonable predictions. "
            "You are only allowed to produce JSON document in Markdown ```json``` markers. "
            'Expected structure of json: {"predicted_classes": [{"class": "class-name-1", "confidence": 0.9}, '
            '{"class": "class-name-2", "confidence": 0.7}]}. '
            "`class-name-X` must be one of the class names defined by user and `confidence` is a float value in range "
            "0.0-1.0 that represent how sure you are that the class is present in the image. Only return class names "
            "that are visible."
        ),
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"List of all classes to be recognised by model: {serialised_classes}",
                    },
                    _image_content(base64_image, media_type="image/jpeg"),
                ],
            }
        ],
    }


def prepare_vqa_prompt(
    base64_image: str,
    prompt: str,
    **kwargs,
) -> dict:
    """Build a visual-question-answering request."""
    return {
        "instructions": (
            "You act as Visual Question Answering model. Your task is to provide answer to question "
            "submitted by user. If this is open-question - answer with few sentences, for ABCD question, "
            "return only the indicator of the answer."
        ),
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"Question: {prompt}"},
                    _image_content(base64_image, media_type="image/jpeg"),
                ],
            }
        ],
    }


def prepare_ocr_prompt(
    base64_image: str,
    **kwargs,
) -> dict:
    """Build an OCR request returning recognised text as paragraphs."""
    return {
        "instructions": (
            "You act as OCR model. Your task is to read text from the image and return it in "
            "paragraphs representing the structure of texts in the image. You should only return "
            "recognised text, nothing else."
        ),
        "input": [
            {
                "role": "user",
                "content": [
                    _image_content(base64_image, media_type="image/jpeg"),
                ],
            }
        ],
    }


def prepare_caption_prompt(
    base64_image: str,
    short_description: bool,
    **kwargs,
) -> dict:
    """Build an image captioning request."""
    caption_detail_level = "Caption should be short."
    if not short_description:
        caption_detail_level = "Caption should be extensive."
    return {
        "instructions": (
            f"You act as image caption model. Your task is to provide description of the image. "
            f"{caption_detail_level}"
        ),
        "input": [
            {
                "role": "user",
                "content": [
                    _image_content(base64_image, media_type="image/jpeg"),
                ],
            }
        ],
    }


def prepare_structured_answering_prompt(
    base64_image: str,
    output_structure: Dict[str, str],
    **kwargs,
) -> dict:
    """Build a structured-answering request producing user-defined JSON."""
    output_structure_serialised = json.dumps(output_structure, indent=4)
    return {
        "instructions": (
            "You are supposed to produce responses in JSON wrapped in Markdown markers: "
            "```json\nyour-response\n```. User is to provide you dictionary with keys and values. "
            "Each key must be present in your response. Values in user dictionary represent "
            "descriptions for JSON fields to be generated. Provide only JSON Markdown in response."
        ),
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Specification of requirements regarding output fields: \n"
                        f"{output_structure_serialised}",
                    },
                    _image_content(base64_image, media_type="image/jpeg"),
                ],
            }
        ],
    }


def prepare_object_detection_prompt(
    base64_image: str,
    classes: List[str],
    **kwargs,
) -> dict:
    """Build the percent-format detection request used by Grok 4.5/4.6.

    Args:
        base64_image: Base64-encoded PNG image.
        classes: Class names the model may predict.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with an ``input`` key containing the detection prompt
        and a high-detail PNG image.
    """
    prompt_text = build_object_detection_prompt(
        box_format=DETECTION_BOX_FORMAT,
        classes=classes,
    )
    return {
        "input": [
            {
                "role": "user",
                "content": [
                    _image_content(base64_image, media_type="image/png", detail="high"),
                    {"type": "input_text", "text": prompt_text},
                ],
            }
        ],
    }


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
}
