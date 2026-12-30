"""Mistral AI vision-language block, v3.

Supports Mistral Large 4, Mistral 5 Nano and Mistral 5 Flash. The
``on_selected_model_discontinuation`` policy chooses whether to substitute a
successor or reject a model OpenRouter stops serving.

OpenRouter receives one user message with the image before the instruction
text. Reasoning defaults depend on the model. Detection uses ``box_2d``
coordinates in ``[x_min, y_min, x_max, y_max]`` order on a 0-999 grid. The
block decodes detection and classification results alongside the raw output.
"""

import base64
import json
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import cv2
import numpy as np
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
from roboflow_workflows.core_steps.common.openrouter import (
    PRIVACY_LEVEL_LITERAL,
    PRIVACY_LEVEL_METADATA,
    RELEVANT_TASKS_METADATA,
    SUPPORTED_TASK_TYPES_LIST,
    OpenRouterBlockManifestMixin,
    OpenRouterWorkflowBlockBase,
    validate_task_type_required_fields,
)
from roboflow_workflows.core_steps.common.reasoning import (
    attach_reasoning_levels,
    build_openrouter_reasoning_config,
    validate_reasoning_level,
)
from roboflow_workflows.core_steps.common.token_usage import TOKEN_OUTPUT_DEFINITIONS
from roboflow_workflows.core_steps.common.utils import scale_dimensions_to_max_edge
from roboflow_workflows.core_steps.common.vlm_decoding import (
    actual_vlm_prediction_outputs,
    build_object_detection_prompt,
    decode_vlm_output,
    describe_vlm_prediction_outputs,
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
    WorkflowBlockManifest,
    is_workflow_selector,
    third_party_model,
)
from roboflow_workflows.utils.images import encode_image_to_jpeg_bytes

# Detection and classification answers are decoded in-block, so only
# `structured-answering` still points at a downstream parser.
RECOMMENDED_PARSERS = {
    "structured-answering": "roboflow_core/json_parser@v1",
}

# vlm-exam benchmarked Mistral Large 4 with the shared xyxy / 0-1000 prompt;
# Mistral's documented convention is 0-999, so the block uses the 0-999
# sibling of that format for both the prompt and the coordinate conversion.
DETECTION_BOX_FORMAT = "xyxy_0_999"

# OpenRouter forwards low and medium as high for Mistral Large 4. Keep
# the lower default on Nano and Flash, where high can make detection slow.
REASONING_EFFORT_OPTIONS = ["low", "high", "max"]
ReasoningEffort = Literal[tuple(REASONING_EFFORT_OPTIONS)]

REASONING_EFFORT_METADATA = {
    "low": {
        "name": "Low",
        "description": "Default for Mistral 5 Nano and Flash.",
    },
    "high": {
        "name": "High",
        "description": "Default for Mistral Large 4. Also available on Nano and Flash.",
    },
    "max": {
        "name": "Max",
        "description": (
            "Request maximum reasoning effort on Mistral 5 Nano or Flash. "
            "Complex tasks can exhaust the managed token limit before answering."
        ),
    },
}

MODEL_VARIANTS: Dict[str, Dict[str, Any]] = {
    "Mistral Large 4": {
        "model_id": "mistralai/mistral-large-4-0",
        "reasoning_levels": ["high"],
        "default_reasoning_effort": "high",
        "supports_temperature": True,
    },
    "Mistral 5 Nano": {
        "model_id": "mistralai/mistral-5-nano",
        "reasoning_levels": ["low", "high", "max"],
        "default_reasoning_effort": "low",
        "supports_temperature": False,
    },
    "Mistral 5 Flash": {
        "model_id": "mistralai/mistral-5-flash",
        "reasoning_levels": ["low", "high", "max"],
        "default_reasoning_effort": "low",
        "supports_temperature": False,
    },
}

MODEL_IDS = {label: variant["model_id"] for label, variant in MODEL_VARIANTS.items()}

MODEL_PROVIDER_NAME = "OpenRouter"

# How to retire a model in this block version (no new block version needed):
#   1. Pick a successor that is served, i.e. present in `MODEL_VARIANTS`. Add it
#      first if it is missing.
#   2. Delete the retired model from `MODEL_VARIANTS`.
#   3. Add `"<retired>": ModelTransition(successor="<successor>")` below. Keys are
#      the values `model_version` takes.
#   4. If the successor rejects a setting the retired model accepted, add
#      `adapt_parameters`. The function receives `task_type` and `reasoning_effort`.
#      It may change `reasoning_effort`. A task can only be refused: raise
#      ModelDiscontinuationError; a changed `task_type` is ignored. The test
#      suite tells you when this is needed.
#   5. Every entry must point at a served model. If an older entry points at the
#      model you are retiring now, repoint it and re-check its `adapt_parameters`.
#   6. If the retired model is a default (`default=`, default-model constants),
#      move the default to a served model in the same commit.
#   7. Run tests/unit_tests/core_steps/models/foundation/test_mistral_vlm_v3.py.
# Do not add models retired before this block version existed.
DISCONTINUED_MODEL_TRANSITIONS: Dict[str, ModelTransition] = {}

SELECTABLE_MODEL_VERSIONS = list_selectable_models(
    MODEL_VARIANTS, DISCONTINUED_MODEL_TRANSITIONS
)


ModelVersion = Literal[tuple(SELECTABLE_MODEL_VERSIONS)]
DEFAULT_MODEL_VERSION = "Mistral Large 4"

TaskType = Literal[tuple(SUPPORTED_TASK_TYPES_LIST)]

MODEL_REASONING_LEVELS = {
    label: variant["reasoning_levels"] for label, variant in MODEL_VARIANTS.items()
}

MODEL_VERSION_METADATA = attach_reasoning_levels(
    {label: {"name": label} for label in MODEL_VARIANTS},
    MODEL_REASONING_LEVELS,
)

# Discontinued models stay in the drop-down data, marked so the UI can hide them.
MODEL_VERSION_METADATA = mark_discontinued_models(
    MODEL_VERSION_METADATA, DISCONTINUED_MODEL_TRANSITIONS
)

OPENROUTER_MAX_BASE64_BYTES = 9_500_000
OPENROUTER_JPEG_QUALITY = 90

_TASK_CLASSIFICATION = (
    "You act as single-class classification model. You must provide reasonable "
    "predictions. You are only allowed to produce JSON document in Markdown "
    "```json [...]``` markers. Expected structure of json: "
    '{"class_name": "class-name", "confidence": 0.4}. `class-name` must be one '
    "of the class names defined by user. You are only allowed to return single "
    "JSON document, even if there are potentially multiple classes. You are not "
    "allowed to return list. You cannot discuss the result, you are only "
    "allowed to return JSON document."
)

_TASK_MULTI_LABEL = (
    "You act as multi-label classification model. You must provide reasonable "
    "predictions. You are only allowed to produce JSON document in Markdown "
    '```json``` markers. Expected structure of json: {"predicted_classes": '
    '[{"class": "class-name-1", "confidence": 0.9}, {"class": "class-name-2", '
    '"confidence": 0.7}]}. `class-name-X` must be one of the class names '
    "defined by user and `confidence` is a float value in range 0.0-1.0 that "
    "represent how sure you are that the class is present in the image. Only "
    "return class names that are visible. You cannot discuss the result, you "
    "are only allowed to return JSON document."
)

_TASK_VQA = (
    "You act as Visual Question Answering model. Your task is to provide "
    "answer to question submitted by user. If this is open-question - answer "
    "with few sentences, for ABCD question, return only the indicator of "
    "the answer."
)

_TASK_OCR = (
    "You act as OCR model. Your task is to read text from the image and "
    "return it in paragraphs representing the structure of texts in the "
    "image. You should only return recognised text, nothing else."
)

_TASK_STRUCTURED = (
    "You are supposed to produce responses in JSON wrapped in Markdown "
    "markers: ```json\nyour-response\n```. User is to provide you "
    "dictionary with keys and values. Each key must be present in your "
    "response. Values in user dictionary represent descriptions for JSON "
    "fields to be generated. Provide only JSON Markdown in response."
)


def encode_image_for_mistral_openrouter(numpy_image: np.ndarray) -> str:
    """Encode a BGR image as base64 JPEG under the OpenRouter payload cap.

    Encodes at fixed JPEG quality and, when the base64 payload exceeds
    ``OPENROUTER_MAX_BASE64_BYTES``, iteratively downscales the longest
    edge by 10% until it fits. Detection coordinates are normalized to
    0-999, so downscaling does not affect decoding.

    Args:
        numpy_image: Image in BGR channel order.

    Returns:
        Base64-encoded JPEG payload.
    """
    working = numpy_image
    while True:
        jpeg_bytes = encode_image_to_jpeg_bytes(
            working, jpeg_quality=OPENROUTER_JPEG_QUALITY
        )
        base64_image = base64.b64encode(jpeg_bytes).decode("ascii")
        if len(base64_image) <= OPENROUTER_MAX_BASE64_BYTES:
            return base64_image

        height, width = working.shape[:2]
        if max(height, width) <= 1:
            return base64_image

        target_max_edge = max(int(max(height, width) * 0.9), 1)
        target_width, target_height = scale_dimensions_to_max_edge(
            width, height, target_max_edge
        )
        working = cv2.resize(
            working, (target_width, target_height), interpolation=cv2.INTER_AREA
        )


def _user_message(base64_image: str, text: str) -> List[dict]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}",
                    },
                },
                {"type": "text", "text": text},
            ],
        }
    ]


def _prepare_unconstrained_prompt(base64_image: str, prompt: str, **_) -> List[dict]:
    return _user_message(base64_image=base64_image, text=prompt)


def _prepare_ocr_prompt(base64_image: str, **_) -> List[dict]:
    return _user_message(base64_image=base64_image, text=_TASK_OCR)


def _prepare_vqa_prompt(base64_image: str, prompt: str, **_) -> List[dict]:
    return _user_message(
        base64_image=base64_image, text=f"{_TASK_VQA}\n\nQuestion: {prompt}"
    )


def _prepare_caption_prompt(
    base64_image: str, short_description: bool, **_
) -> List[dict]:
    detail = (
        "Caption should be short."
        if short_description
        else "Caption should be extensive."
    )
    text = (
        "You act as image caption model. Your task is to provide "
        f"description of the image. {detail}"
    )
    return _user_message(base64_image=base64_image, text=text)


def _prepare_classification_prompt(
    base64_image: str, classes: List[str], **_
) -> List[dict]:
    text = (
        f"{_TASK_CLASSIFICATION}\n\n"
        f"List of all classes to be recognised by model: {', '.join(classes)}"
    )
    return _user_message(base64_image=base64_image, text=text)


def _prepare_multi_label_classification_prompt(
    base64_image: str, classes: List[str], **_
) -> List[dict]:
    text = (
        f"{_TASK_MULTI_LABEL}\n\n"
        f"List of all classes to be recognised by model: {', '.join(classes)}"
    )
    return _user_message(base64_image=base64_image, text=text)


def _prepare_structured_answering_prompt(
    base64_image: str, output_structure: Dict[str, str], **_
) -> List[dict]:
    text = (
        f"{_TASK_STRUCTURED}\n\n"
        "Specification of requirements regarding output fields: \n"
        f"{json.dumps(output_structure, indent=4)}"
    )
    return _user_message(base64_image=base64_image, text=text)


def _prepare_object_detection_prompt(
    base64_image: str, classes: List[str], **_
) -> List[dict]:
    text = build_object_detection_prompt(
        box_format=DETECTION_BOX_FORMAT, classes=classes
    )
    return _user_message(base64_image=base64_image, text=text)


PROMPT_BUILDERS = {
    "unconstrained": _prepare_unconstrained_prompt,
    "ocr": _prepare_ocr_prompt,
    "visual-question-answering": _prepare_vqa_prompt,
    "caption": lambda **kwargs: _prepare_caption_prompt(
        short_description=True, **kwargs
    ),
    "detailed-caption": lambda **kwargs: _prepare_caption_prompt(
        short_description=False, **kwargs
    ),
    "classification": _prepare_classification_prompt,
    "multi-label-classification": _prepare_multi_label_classification_prompt,
    "structured-answering": _prepare_structured_answering_prompt,
    "object-detection": _prepare_object_detection_prompt,
}


def build_mistral_openrouter_prompts(
    images: List[np.ndarray],
    task_type: str,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
) -> List[List[dict]]:
    """Build one OpenRouter ``messages`` array per input image.

    Every task sends a single user message with the image part first and
    the instruction text second, with no system role, matching the
    vlm-exam Mistral request contract.

    Args:
        images: BGR numpy images.
        task_type: One of the supported VLM task types.
        prompt: User prompt for unconstrained / VQA tasks.
        output_structure: Output spec for structured-answering.
        classes: Class list for classification / detection tasks.

    Returns:
        List of ``messages`` arrays, one per image.

    Raises:
        ValueError: If the task type is not supported.
    """
    if task_type not in PROMPT_BUILDERS:
        raise ValueError(f"Task type: {task_type} not supported.")

    builder = PROMPT_BUILDERS[task_type]
    built: List[List[dict]] = []
    for image in images:
        built.append(
            builder(
                base64_image=encode_image_for_mistral_openrouter(numpy_image=image),
                prompt=prompt,
                output_structure=output_structure,
                classes=classes,
            )
        )

    return built


RELEVANT_TASKS_DOCS_DESCRIPTION = "\n\n".join(
    f"* **{v['name']}** (`{k}`) - {v['description']}"
    for k, v in RELEVANT_TASKS_METADATA.items()
)

LONG_DESCRIPTION = f"""
Run Mistral AI vision-language models via [OpenRouter](https://openrouter.ai/).

Choose Mistral Large 4 (default), Mistral 5 Nano or Mistral 5 Flash.

Choose a task below or supply your own prompt.

{RELEVANT_TASKS_DOCS_DESCRIPTION}

Object detection asks for a JSON list of `box_2d` / `label` entries with
`[x_min, y_min, x_max, y_max]` integer coordinates normalized to 0-999, the
convention Mistral documents for its models, and decodes them on the same
0-999 grid.

The block returns the raw answer in `output` alongside these fields.

* `predictions` holds object detections for the `object-detection` task and a
classification prediction for the `classification` /
`multi-label-classification` tasks - the kind of the output follows the
selected task type.
* `predictions` is `None` for every other task (unconstrained prompting, OCR,
captioning, structured answering, visual question answering).
* `error_status` is `True` when the answer could not be decoded.
* `inference_id` is generated per image.

Every request sends the image before the instruction text in a single user
message. Leave `reasoning_effort` unset to use the block default for the
selected model.

* Mistral Large 4 accepts only `high` in this block. OpenRouter forwards
  `low` and `medium` as `high` for this model. When upgrading a v1 or v2
  workflow, remove `reasoning_effort` or set it to `high`.
* Mistral 5 Nano and Flash support `low` (default), `high` and `max`. Leave
  `temperature` unset. For object detection on busy images, `high` and
  `max` can take long enough for a managed request to fail.

With `max_tokens` unset, your own OpenRouter key uses the model's output
limit. The Roboflow proxy caps managed requests at 16,384 tokens.
Reasoning and the final answer share that budget. If `max` leaves no room
for an answer on a busy image, try `low` or `high`, or use your own key
with a larger token budget.

If OpenRouter retires a model, `on_selected_model_discontinuation` controls
what happens. The default `substitute_with_successor` runs the replacement
model. Choose `raise_error` to fail the step instead.

By default the block uses the Roboflow-managed OpenRouter key and bills
your Roboflow credits. Paste your own `sk-or-...` key to call OpenRouter
directly.
"""


def _validate_model_settings(
    model: str,
    *,
    reasoning_effort: Optional[str],
    temperature: Optional[float],
) -> None:
    """Validate fixed settings and repeat the checks after selectors resolve."""
    validate_reasoning_level(
        model=model,
        level=reasoning_effort,
        levels_by_model=MODEL_REASONING_LEVELS,
    )

    if temperature is None:
        return
    variant = MODEL_VARIANTS.get(model)
    if variant and not variant["supports_temperature"]:
        raise ValueError(
            f"{model} does not support temperature on OpenRouter. Leave it unset."
        )
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature must be between 0.0 and 2.0.")


class BlockManifest(OpenRouterBlockManifestMixin):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Mistral AI",
            "version": "v3",
            "short_description": "Run Mistral AI vision models via OpenRouter.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": [
                "LMM",
                "VLM",
                "Mistral",
                "Mistral Large",
                "Mistral 5 Nano",
                "Mistral 5 Flash",
                "Mistral AI",
                "OpenRouter",
            ],
            "is_vlm_block": True,
            "task_type_property": "task_type",
            "ui_manifest": {
                "section": "model",
                "icon": "fal fa-atom",
                "blockPriority": 5.57,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/mistral_vlm@v3"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    model_version: Union[Selector(kind=[STRING_KIND]), ModelVersion] = Field(
        default=DEFAULT_MODEL_VERSION,
        description=(
            "Mistral AI model to run. Clear temperature before switching to Nano "
            "or Flash. Clear low or max reasoning effort before switching to "
            f"Large 4. {MODEL_FIELD_DISCONTINUATION_NOTE}"
        ),
        examples=[DEFAULT_MODEL_VERSION, "Mistral 5 Nano", "Mistral 5 Flash"],
        json_schema_extra={
            "values_metadata": MODEL_VERSION_METADATA,
        },
    )
    on_selected_model_discontinuation: Literal[
        tuple(MODEL_DISCONTINUATION_POLICIES_METADATA)
    ] = Field(
        default=SUBSTITUTE_WITH_SUCCESSOR,
        description="What the block does once OpenRouter discontinues the selected "
        "`model_version`. `substitute_with_successor` runs the model that replaced it and "
        "adjusts settings that model does not accept. `raise_error` fails the step: at "
        "workflow compilation for a fixed value, at input validation for a value "
        "provided as workflow input, at execution for a value produced by another step.",
        examples=["substitute_with_successor", "raise_error"],
        json_schema_extra={
            "values_metadata": MODEL_DISCONTINUATION_POLICIES_METADATA,
        },
    )
    task_type: TaskType = Field(
        default="unconstrained",
        description=(
            "Task type to be performed by model. Value determines required "
            "parameters and output response."
        ),
        json_schema_extra={
            "values_metadata": RELEVANT_TASKS_METADATA,
            "recommended_parsers": RECOMMENDED_PARSERS,
            "always_visible": True,
        },
    )
    prompt: Optional[Union[Selector(kind=[STRING_KIND]), str]] = Field(
        default=None,
        description="Text prompt to send to the model.",
        examples=["my prompt", "$inputs.prompt"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {
                    "values": ["unconstrained", "visual-question-answering"],
                    "required": True,
                },
            },
            "multiline": True,
        },
    )
    output_structure: Optional[Dict[str, str]] = Field(
        default=None,
        description="Dictionary with structure of expected JSON response.",
        examples=[{"my_key": "description"}, "$inputs.output_structure"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {"values": ["structured-answering"], "required": True},
            },
        },
    )
    classes: Optional[Union[Selector(kind=[LIST_OF_VALUES_KIND]), List[str]]] = Field(
        default=None,
        description="List of classes to be used.",
        examples=[["class-a", "class-b"], "$inputs.classes"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {
                    "values": [
                        "classification",
                        "multi-label-classification",
                        "object-detection",
                    ],
                    "required": True,
                },
            },
        },
    )
    reasoning_effort: Optional[ReasoningEffort] = Field(
        default=None,
        description=(
            "Mistral Large 4 accepts only high. Mistral 5 Nano and Flash "
            "accept low (default), high and max. Leave unset to use the "
            "default for the selected model."
        ),
        json_schema_extra={
            "values_metadata": REASONING_EFFORT_METADATA,
            "relevant_for": {
                "model_version": {
                    "values": [
                        model
                        for model, levels in MODEL_REASONING_LEVELS.items()
                        if len(levels) > 1
                    ],
                    "required": False,
                },
            },
        },
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description=(
            "Maximum number of tokens the model can generate in its response. "
            "If not specified, the model's own limit applies with your own "
            "OpenRouter key and 16384 (the Roboflow proxy maximum) with the "
            "managed key. Leave room for both reasoning tokens and the "
            "final answer, or the answer may come back empty."
        ),
        gt=1,
    )
    temperature: Optional[Union[float, Selector(kind=[FLOAT_KIND])]] = Field(
        default=None,
        description=(
            "Sampling temperature for Mistral Large 4, from 0.0 to 2.0. "
            "Leave unset for the provider default or when using Mistral 5."
        ),
        json_schema_extra={
            "relevant_for": {
                "model_version": {
                    "values": [
                        model
                        for model, variant in MODEL_VARIANTS.items()
                        if variant["supports_temperature"]
                    ],
                    "required": False,
                },
            },
        },
    )
    api_key: Union[
        Selector(kind=[STRING_KIND, SECRET_KIND, ROBOFLOW_MANAGED_KEY]), str
    ] = Field(
        default="rf_key:account",
        description=(
            "OpenRouter API key. Defaults to Roboflow's managed key. Provide "
            "your own `sk-or-...` key to call OpenRouter directly without "
            "Roboflow billing."
        ),
        examples=["rf_key:account", "sk-or-...", "$inputs.openrouter_api_key"],
        private=True,
    )
    privacy_level: PRIVACY_LEVEL_LITERAL = Field(
        default="deny",
        description=(
            "Provider privacy filter. Stricter levels reduce the pool of "
            "providers and may increase per-call cost on the managed key."
        ),
        json_schema_extra={"values_metadata": PRIVACY_LEVEL_METADATA},
    )

    @model_validator(mode="after")
    def validate(self) -> "BlockManifest":
        effective_model, effective_parameters = self._effective_model_and_parameters()
        validate_task_type_required_fields(
            task_type=self.task_type,
            prompt=self.prompt,
            classes=self.classes,
            output_structure=self.output_structure,
        )
        # The engine validates input selectors independently. A temperature
        # selector may still resolve to None when run() receives both inputs.
        _validate_model_settings(
            effective_model,
            reasoning_effort=effective_parameters["reasoning_effort"],
            temperature=(
                None if is_workflow_selector(self.temperature) else self.temperature
            ),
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
            OutputDefinition(
                name="thinking",
                kind=[STRING_KIND],
                description=(
                    "Reasoning trace from the model when OpenRouter returns "
                    "one. Empty string otherwise."
                ),
            ),
            *TOKEN_OUTPUT_DEFINITIONS,
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def _effective_model_and_parameters(self) -> Tuple[Any, Dict[str, Any]]:
        """Model and settings the step runs with once discontinuation is applied."""
        parameters = {
            "task_type": self.task_type,
            "reasoning_effort": self.reasoning_effort,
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
        """OpenRouter slug of a model delivered by a selector, or ``None`` when
        the step will refuse it. Follows `DISCONTINUED_MODEL_TRANSITIONS`."""
        served_model = resolve_selector_fed_model(
            model_version,
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=self.on_selected_model_discontinuation,
        )
        if served_model is None:
            return None

        return MODEL_IDS.get(served_model)

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        if is_workflow_selector(self.model_version):
            return [
                third_party_model(
                    provider="openrouter",
                    model_id=self.model_version,
                    model_id_resolver=self._resolve_model_id,
                )
            ]
        # A discontinued fixed value is reported as its successor.
        effective_model, _ = self._effective_model_and_parameters()

        return [
            third_party_model(
                provider="openrouter",
                model_id=MODEL_IDS[effective_model],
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


class MistralVlmBlockV3(OpenRouterWorkflowBlockBase):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def run(
        self,
        images: Batch[WorkflowImageData],
        model_version: str,
        task_type: str,
        prompt: Optional[str],
        output_structure: Optional[Dict[str, str]],
        classes: Optional[List[str]],
        reasoning_effort: Optional[str],
        api_key: str,
        privacy_level: str,
        max_tokens: Optional[int],
        temperature: Optional[float],
        max_concurrent_requests: Optional[int],
        on_selected_model_discontinuation: str = SUBSTITUTE_WITH_SUCCESSOR,
    ) -> BlockResult:
        model_version, transitioned_parameters = apply_model_transition(
            model_version,
            {"task_type": task_type, "reasoning_effort": reasoning_effort},
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=on_selected_model_discontinuation,
            provider_name=MODEL_PROVIDER_NAME,
        )
        reasoning_effort = transitioned_parameters["reasoning_effort"]
        variant = MODEL_VARIANTS.get(model_version)
        if variant is None:
            raise ValueError(
                f"Unknown Mistral AI model '{model_version}'. "
                f"Pick one of: {list(MODEL_VARIANTS)}"
            )
        # Choose the default only once a selector or substitution has resolved.
        if reasoning_effort is None:
            reasoning_effort = variant["default_reasoning_effort"]
        # Input validation coerces a manifest copy. The original workflow
        # parameter can still arrive here as a numeric string.
        if temperature is not None:
            temperature = float(temperature)
        _validate_model_settings(
            model_version, reasoning_effort=reasoning_effort, temperature=temperature
        )

        prompts = build_mistral_openrouter_prompts(
            images=[image.numpy_image for image in images],
            task_type=task_type,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
        )
        results = self.execute_openrouter_batch_with_usage(
            openrouter_api_key=api_key,
            model=variant["model_id"],
            prompts=prompts,
            max_tokens=max_tokens,
            temperature=temperature,
            privacy_level=privacy_level,
            max_concurrent_requests=max_concurrent_requests,
            reasoning=build_openrouter_reasoning_config(reasoning_effort),
        )

        outputs = []
        for image, result in zip(images, results):
            inference_id = str(uuid4())
            error_status, predictions = decode_vlm_output(
                task_type=task_type,
                raw_output=result.content,
                image=image,
                classes=classes,
                inference_id=inference_id,
                box_format=DETECTION_BOX_FORMAT,
            )
            outputs.append(
                {
                    "output": result.content,
                    "classes": classes,
                    "thinking": result.reasoning_trace,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "predictions": predictions,
                    "error_status": error_status,
                    "inference_id": inference_id,
                }
            )

        return outputs
