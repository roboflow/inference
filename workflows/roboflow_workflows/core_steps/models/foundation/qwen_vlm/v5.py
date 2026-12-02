"""Unified Qwen-VL workflow block, v5.

Same surface as ``qwen_vlm@v4``, plus
``on_selected_model_discontinuation``: a model OpenRouter stops serving stays
a valid ``openrouter_model_version`` value and is either run on its
successor from ``DISCONTINUED_MODEL_SUCCESSORS`` or rejected.
The native backend is not affected.

Like v4, the block decodes the model
answer: ``predictions``, ``error_status`` and ``inference_id`` outputs sit
next to the raw ``output`` string on both backends, so no separate
"VLM as Detector" / "VLM as Classifier" step is needed.

v3 kept the surface of ``qwen_vlm@v2`` (``backend`` = "Native (Roboflow)"
or "OpenRouter", combined ``model_version`` pickers, the shared VLM
``task_type`` set) but the OpenRouter path no longer relies on the generic
prompt builders from ``common.openrouter``. Instead it uses the contract
that performed best for Qwen models in the vlm-exam benchmarks:

* **object-detection** asks for a bare JSON list of ``box_2d``/``label``
  entries with ``[x_min, y_min, x_max, y_max]`` integer coordinates
  normalized to 0-1000 — Qwen's native grounding convention, the shared
  ``xyxy_0_1000`` box format. Both backends emit this same contract: the
  native path replaces v1's ad-hoc ``x_min``/0.0-1.0 detection prompt with
  the benchmarked template.
* every task sends a single user message with the **image before the
  text** and no system role, matching how the benchmarks prompt Qwen.
* requests carry an explicit OpenRouter ``reasoning`` config: disabled by
  default (Qwen models default to extended reasoning, which bloats latency
  and can truncate answers), always-on for models that require it.
* uploads are JPEG-encoded with iterative downscaling so the base64
  payload stays under Alibaba DashScope's data-URI limit.
* ``temperature`` is not sent unless the user sets it.

The native backend is carried over from v1 except for the
object-detection prompt, which is unified on the benchmarked template.
"""

import base64
import json
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import cv2
import numpy as np
from pydantic import ConfigDict, Field, field_validator, model_validator
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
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
from roboflow_workflows.environment import (
    HOSTED_CORE_MODEL_URL,
    LOCAL_INFERENCE_API_URL,
    WORKFLOWS_REMOTE_API_TARGET,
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
    ROBOFLOW_MODEL_ID_KIND,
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
    roboflow_platform_model,
    third_party_model,
)
from roboflow_workflows.prototypes.models_provider import ModelsProvider
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
)
from roboflow_workflows.utils.images import encode_image_to_jpeg_bytes

from inference_sdk import InferenceHTTPClient

# ---------------------------------------------------------------------------
# Model variants
# ---------------------------------------------------------------------------
# Each entry is ``"<friendly label>": {"backend": "native" | "openrouter",
# "model_id": <id used by the chosen backend>, ...}``.
#
# - Native model_ids are Roboflow inference model IDs (e.g. ``qwen3_5-2b``).
# - OpenRouter model_ids are OpenRouter slugs (e.g. ``qwen/qwen3.7-plus``).
#   ``reasoning_required`` marks models that reject
#   ``reasoning: {"enabled": false}`` and must always receive an effort.

logger = get_logger(__name__)

MODEL_VARIANTS: Dict[str, Dict[str, Any]] = {
    # Native — models that run on Roboflow infrastructure.
    "Qwen 2.5 VL 7B": {
        "backend": "native",
        "model_id": "qwen25-vl-7b",
    },
    "Qwen 3 VL 2B": {
        "backend": "native",
        "model_id": "qwen3vl-2b-instruct",
    },
    "Qwen 3.5 VL 0.8B": {
        "backend": "native",
        "model_id": "qwen3_5-0.8b",
    },
    "Qwen 3.5 VL 2B": {
        "backend": "native",
        "model_id": "qwen3_5-2b",
    },
    "Qwen 3.8 VL 27B": {
        "backend": "native",
        "model_id": "qwen3_8-27b",
    },
    # OpenRouter — image-capable hosted Qwen chat models.
    "Qwen 4 Max": {
        "backend": "openrouter",
        "model_id": "qwen/qwen4-max",
        "reasoning_levels": ["none", "low", "high", "xhigh"],
    },
    "Qwen 3.8 Max": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.8-max",
        "reasoning_required": True,
    },
    "Qwen 3.8 Flash": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.8-flash",
    },
    "Qwen 3.7 Plus": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.7-plus",
    },
    "Qwen 3.7 Flash": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.7-flash",
    },
    "Qwen 3.8 27B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.8-27b",
    },
    "Qwen 3.6 Plus": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.6-plus",
    },
    "Qwen 3.6 Flash": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.6-flash",
    },
    "Qwen 3.6 27B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.6-27b",
    },
    "Qwen 3.6 35B A3B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.6-35b-a3b",
    },
    "Qwen 3.5 Plus": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-plus-20260420",
    },
    "Qwen 3.5 Plus 02-15": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-plus-02-15",
    },
    "Qwen 3.5 Flash": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-flash-02-23",
    },
    "Qwen 3.5 9B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-9b",
    },
    "Qwen 3.5 27B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-27b",
    },
    "Qwen 3.5 35B A3B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-35b-a3b",
    },
    "Qwen 3.5 122B A10B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-122b-a10b",
    },
    "Qwen 3.5 397B A17B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3.5-397b-a17b",
    },
    "Qwen 3 VL 8B Instruct": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3-vl-8b-instruct",
    },
    "Qwen 3 VL 8B Thinking": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3-vl-8b-thinking",
        "reasoning_required": True,
    },
    "Qwen 3 VL 30B A3B Instruct": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3-vl-30b-a3b-instruct",
    },
    "Qwen 3 VL 30B A3B Thinking": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3-vl-30b-a3b-thinking",
        "reasoning_required": True,
    },
    "Qwen 3 VL 32B Instruct": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3-vl-32b-instruct",
    },
    "Qwen 3 VL 235B A22B": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3-vl-235b-a22b-instruct",
    },
    "Qwen 3 VL 235B A22B Thinking": {
        "backend": "openrouter",
        "model_id": "qwen/qwen3-vl-235b-a22b-thinking",
        "reasoning_required": True,
    },
}

ModelVersion = Literal[tuple(MODEL_VARIANTS.keys())]
TaskType = Literal[tuple(SUPPORTED_TASK_TYPES_LIST)]
Backend = Literal["native", "openrouter"]

# Sentinel value the native dropdown exposes alongside the pre-trained variants
# so the user can opt into picking a fine-tuned workspace model.
FINE_TUNED_NATIVE_LABEL = "Fine-tuned model"
DEFAULT_NATIVE_MODEL_VERSION = "Qwen 3.5 VL 2B"
DEFAULT_OPENROUTER_MODEL_VERSION = "Qwen 3.7 Plus"

# Per-backend variant lists, derived from MODEL_VARIANTS so the two stay in sync.
NATIVE_VARIANT_LABELS = [
    label for label, v in MODEL_VARIANTS.items() if v["backend"] == "native"
]
OPENROUTER_VARIANT_LABELS = [
    label for label, v in MODEL_VARIANTS.items() if v["backend"] == "openrouter"
]
NATIVE_DROPDOWN_LABELS = NATIVE_VARIANT_LABELS + [FINE_TUNED_NATIVE_LABEL]
NativeModelVersion = Literal[tuple(NATIVE_DROPDOWN_LABELS)]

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

# Placeholder: OpenRouter still serves every model this block version offers.
# When OpenRouter retires one of them:
#   1. delete the model from `MODEL_VARIANTS` above,
#   2. add `"<retired model>": "<successor model>"` below, using the same
#      values `openrouter_model_version` takes.
# The retired value stays valid for `openrouter_model_version`, so saved workflows keep
# compiling, and `on_selected_model_discontinuation` decides what the block
# does with it. A successor that is retired later gets its own entry: the chain
# is followed to the model still served. Do not add models retired before this
# block version existed - no workflow using this version can hold them.
DISCONTINUED_MODEL_SUCCESSORS: Dict[str, str] = {}

SELECTABLE_MODEL_VERSIONS = [*OPENROUTER_VARIANT_LABELS, *DISCONTINUED_MODEL_SUCCESSORS]


def get_model_successor(model_version: str) -> str:
    """Follow the discontinuation chain to the model OpenRouter still serves.

    Args:
        model_version: Value of `openrouter_model_version` selected in the workflow.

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
        model_version: Value of `openrouter_model_version` selected in the workflow.
        on_selected_model_discontinuation: ``substitute_with_successor`` or
            ``raise_error``.

    Returns:
        ``model_version`` when OpenRouter still serves it, otherwise its successor.

    Raises:
        ValueError: If the model is discontinued and the policy is ``raise_error``.
    """
    successor = get_model_successor(model_version)
    if successor == model_version:
        return model_version

    if on_selected_model_discontinuation == RAISE_ERROR:
        raise ValueError(
            f"Model `{model_version}` was discontinued by OpenRouter. Select another "
            f"model (its successor is `{successor}`) or set "
            f"`on_selected_model_discontinuation` to `{SUBSTITUTE_WITH_SUCCESSOR}`."
        )

    logger.warning(
        "Model `%s` was discontinued by OpenRouter; running its successor `%s`.",
        model_version,
        successor,
    )

    return successor


OpenRouterModelVersion = Literal[tuple(SELECTABLE_MODEL_VERSIONS)]

# Native model_id values that the unified block knows how to run directly,
# plus the Roboflow pretrains registry name used by the legacy qwen3-vl block
# so users can pick fine-tuned Qwen3 checkpoints from their workspace.
NATIVE_MODEL_IDS = [
    v["model_id"] for v in MODEL_VARIANTS.values() if v["backend"] == "native"
]
NATIVE_SUPPORTED_VARIANTS = NATIVE_MODEL_IDS + ["qwen-pretrains/2"]

# Native dropdown entries whose underlying checkpoints expose Qwen3.5-VL's
# `enable_thinking` mode (reasoning tokens emitted ahead of the answer).
# Fine-tuned workspace checkpoints derive from the qwen-pretrains/2 family,
# which is the qwen3.5-2b base — so include the sentinel here too.
NATIVE_THINKING_MODEL_VERSIONS = [
    "Qwen 3.5 VL 2B",
    "Qwen 3.8 VL 27B",
    FINE_TUNED_NATIVE_LABEL,
]

# ---------------------------------------------------------------------------
# OpenRouter reasoning control
# ---------------------------------------------------------------------------

REASONING_EFFORT_OPTIONS = ["none", "low", "medium", "high", "xhigh"]
ReasoningEffort = Literal[tuple(REASONING_EFFORT_OPTIONS)]

REASONING_EFFORT_METADATA = {
    "none": {
        "name": "Disabled (recommended)",
        "description": (
            "Turns extended reasoning off. Qwen models default to extended "
            "reasoning on OpenRouter, which bloats latency and can consume "
            "the whole token budget before a visible answer is produced. "
            "Models that require reasoning (Qwen 3.8 Max and the Qwen 3 VL "
            "Thinking variants) fall back to low effort instead."
        ),
    },
    "low": {
        "name": "Low",
        "description": "Small reasoning budget before answering.",
    },
    "medium": {
        "name": "Medium",
        "description": "Moderate reasoning budget before answering.",
    },
    "high": {
        "name": "High",
        "description": (
            "Large reasoning budget. Slowest and most expensive; consider "
            "raising `max_tokens` so reasoning does not crowd out the answer."
        ),
    },
    "xhigh": {
        "name": "Extra high",
        "description": (
            "Largest reasoning budget. Only Qwen 4 Max supports it; raise "
            "`max_tokens` so reasoning does not crowd out the answer."
        ),
    },
}

OPENROUTER_DEFAULT_REASONING_LEVELS = ["none", "low", "medium", "high"]

# OpenRouter variants default to the set above; native variants have no effort
# knob. A row overrides with `reasoning_levels`.
MODEL_REASONING_LEVELS = {
    label: variant.get(
        "reasoning_levels",
        (
            OPENROUTER_DEFAULT_REASONING_LEVELS
            if variant["backend"] == "openrouter"
            else []
        ),
    )
    for label, variant in MODEL_VARIANTS.items()
}

OPENROUTER_MODEL_VERSION_METADATA = attach_reasoning_levels(
    {label: {"name": label} for label in OPENROUTER_VARIANT_LABELS},
    MODEL_REASONING_LEVELS,
)

# Discontinued models stay in the drop-down data, marked so the UI can hide them.
OPENROUTER_MODEL_VERSION_METADATA = {
    **OPENROUTER_MODEL_VERSION_METADATA,
    **{
        model: {
            **OPENROUTER_MODEL_VERSION_METADATA.get(get_model_successor(model), {}),
            "name": f"{model} (discontinued)",
            "discontinued": True,
            "successor": get_model_successor(model),
        }
        for model in DISCONTINUED_MODEL_SUCCESSORS
    },
}

# Fallback effort applied when reasoning is disabled by the user but the
# selected model rejects `reasoning: {"enabled": false}`.
REASONING_REQUIRED_FALLBACK_EFFORT = "low"

# Default completion budget when max_tokens is unset.
QWEN_OPENROUTER_DEFAULT_MAX_TOKENS = 2048


def build_reasoning_config(
    reasoning_effort: str,
    *,
    reasoning_required: bool,
) -> dict:
    """Translate the block's reasoning effort into OpenRouter's config object.

    Mirrors the vlm-exam benchmark behavior: reasoning is explicitly
    disabled unless an effort is requested, except for models that require
    reasoning and reject ``enabled: false`` — those always receive an
    effort (falling back to low when the user disabled reasoning).

    Args:
        reasoning_effort: One of ``REASONING_EFFORT_OPTIONS``.
        reasoning_required: True when the target model rejects
            ``reasoning: {"enabled": false}``.

    Returns:
        OpenRouter ``reasoning`` payload object.
    """
    if reasoning_required:
        if reasoning_effort == "none":
            return {"effort": REASONING_REQUIRED_FALLBACK_EFFORT}
        return {"effort": reasoning_effort}
    if reasoning_effort == "none":
        return {"enabled": False}
    return {"effort": reasoning_effort}


# ---------------------------------------------------------------------------
# OpenRouter image encoding
# ---------------------------------------------------------------------------

# Safety cap below Alibaba DashScope's 10,485,760-byte data-URI limit —
# DashScope backs the Qwen API-tier models on OpenRouter and rejects larger
# payloads outright.
OPENROUTER_MAX_BASE64_BYTES = 9_500_000
OPENROUTER_JPEG_QUALITY = 90


def encode_image_for_qwen_openrouter(numpy_image: np.ndarray) -> str:
    """Encode a BGR image as base64 JPEG under the OpenRouter payload cap.

    Encodes at fixed JPEG quality and, when the base64 payload exceeds
    ``OPENROUTER_MAX_BASE64_BYTES``, iteratively downscales the longest
    edge by 10% until it fits. Detection coordinates are normalized to
    0-1000, so downscaling does not affect parsing.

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


# ---------------------------------------------------------------------------
# OpenRouter prompt building (Qwen-specific)
# ---------------------------------------------------------------------------
# Every task sends a single user message with the image part FIRST and the
# instruction text second, with no system role — the structure used for
# Qwen models in the vlm-exam benchmarks. Output-format contracts for
# non-detection tasks stay identical to the generic builders, so both the
# in-block classification decoding and `json_parser@v1` keep working.

# Qwen grounds objects with `box_2d` integers normalized to 0-1000 - the
# shared `xyxy_0_1000` contract, whose prompt wording is the vlm-exam
# xyxy_normalized_0_to_1000 template pinned for every Qwen model in the
# benchmark configs. Both backends use it.
DETECTION_BOX_FORMAT = "xyxy_0_1000"

# Detection and classification answers are decoded in-block now, so only
# `structured-answering` still points at a downstream parser.
RECOMMENDED_PARSERS = {
    "structured-answering": "roboflow_core/json_parser@v1",
}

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


def _prepare_qwen_user_message(base64_image: str, text: str) -> List[dict]:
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
    return _prepare_qwen_user_message(base64_image=base64_image, text=prompt)


def _prepare_ocr_prompt(base64_image: str, **_) -> List[dict]:
    return _prepare_qwen_user_message(base64_image=base64_image, text=_TASK_OCR)


def _prepare_vqa_prompt(base64_image: str, prompt: str, **_) -> List[dict]:
    text = f"{_TASK_VQA}\n\nQuestion: {prompt}"

    return _prepare_qwen_user_message(base64_image=base64_image, text=text)


def _prepare_caption_prompt(
    base64_image: str, short_description: bool, **_
) -> List[dict]:
    caption_detail_level = (
        "Caption should be short."
        if short_description
        else "Caption should be extensive."
    )
    text = (
        "You act as image caption model. Your task is to provide "
        f"description of the image. {caption_detail_level}"
    )

    return _prepare_qwen_user_message(base64_image=base64_image, text=text)


def _prepare_classification_prompt(
    base64_image: str, classes: List[str], **_
) -> List[dict]:
    serialised_classes = ", ".join(classes)
    text = (
        f"{_TASK_CLASSIFICATION}\n\n"
        f"List of all classes to be recognised by model: {serialised_classes}"
    )

    return _prepare_qwen_user_message(base64_image=base64_image, text=text)


def _prepare_multi_label_classification_prompt(
    base64_image: str, classes: List[str], **_
) -> List[dict]:
    serialised_classes = ", ".join(classes)
    text = (
        f"{_TASK_MULTI_LABEL}\n\n"
        f"List of all classes to be recognised by model: {serialised_classes}"
    )

    return _prepare_qwen_user_message(base64_image=base64_image, text=text)


def _prepare_structured_answering_prompt(
    base64_image: str, output_structure: Dict[str, str], **_
) -> List[dict]:
    output_structure_serialised = json.dumps(output_structure, indent=4)
    text = (
        f"{_TASK_STRUCTURED}\n\n"
        "Specification of requirements regarding output fields: \n"
        f"{output_structure_serialised}"
    )

    return _prepare_qwen_user_message(base64_image=base64_image, text=text)


def _prepare_object_detection_prompt(
    base64_image: str, classes: List[str], **_
) -> List[dict]:
    text = build_object_detection_prompt(
        box_format=DETECTION_BOX_FORMAT,
        classes=classes,
    )

    return _prepare_qwen_user_message(base64_image=base64_image, text=text)


QWEN_PROMPT_BUILDERS = {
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


def build_qwen_openrouter_prompts(
    images: List[np.ndarray],
    task_type: str,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
) -> List[List[dict]]:
    """Build one OpenRouter ``messages`` array per input image, Qwen-style.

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
    if task_type not in QWEN_PROMPT_BUILDERS:
        raise ValueError(f"Task type: {task_type} not supported.")

    builder = QWEN_PROMPT_BUILDERS[task_type]
    built: List[List[dict]] = []
    for image in images:
        base64_image = encode_image_for_qwen_openrouter(numpy_image=image)
        built.append(
            builder(
                base64_image=base64_image,
                prompt=prompt,
                output_structure=output_structure,
                classes=classes,
            )
        )

    return built


# ---------------------------------------------------------------------------
# Native prompt building (carried over from v1, except object-detection)
# ---------------------------------------------------------------------------
# The native Qwen API takes a single ``prompt`` string and the image
# separately (via LMMInferenceRequest). It uses the ``<system_prompt>``
# separator convention from the legacy native qwen blocks. Object detection
# uses the same benchmarked box_2d/0-1000 template as the OpenRouter path so
# both backends share one output contract.

_DEFAULT_UNCONSTRAINED_SYSTEM_PROMPT = (
    "You are a Qwen vision-language model that can answer questions " "about any image."
)


def _coerce_native_response(response: Any) -> Tuple[str, str]:
    """Normalize a native Qwen prediction.response into (output, thinking).

    When ``enable_thinking`` is on, some Qwen variants return a
    ``{"thinking": "...", "answer": "..."}`` dict; split that into the two
    output fields. For string responses, return them as-is with an empty
    thinking trace. For any other non-string type, JSON-serialize so
    in-block decoding and ``json_parser@v1`` still get a string they can
    parse.
    """
    if isinstance(response, str):
        return response, ""
    if isinstance(response, dict):
        thinking = response.get("thinking")
        answer = response.get("answer")
        if isinstance(answer, str) and answer:
            return answer, thinking if isinstance(thinking, str) else ""
        return json.dumps(response), ""
    if response is None:
        return "", ""
    return json.dumps(response, default=str), ""


def _build_native_prompt(
    task_type: str,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
) -> str:
    """Build the single-string prompt for the native Qwen API (LMMInferenceRequest).

    Returns ``user_text + "<system_prompt>" + system_text`` per the legacy
    native qwen convention. The system half is fully derived from
    ``task_type`` — for unconstrained we identity-prime as Qwen-VL, for
    every other task we use a task-tuned system prompt whose output format
    is contractually tied to the in-block decoding and to
    ``json_parser@v1``.
    """
    if task_type == "unconstrained":
        # Manifest validation guarantees `prompt` is non-None for unconstrained,
        # so no fallback default is needed. Identity-prime the model as Qwen-VL
        # to match the legacy v1 native qwen blocks (some Qwen variants are
        # sensitive to identity priming).
        user_text = prompt or ""
        system_text = _DEFAULT_UNCONSTRAINED_SYSTEM_PROMPT
    elif task_type == "ocr":
        user_text = "Extract the text from this image."
        system_text = _TASK_OCR
    elif task_type == "visual-question-answering":
        user_text = f"Question: {prompt}" if prompt else "Describe this image."
        system_text = _TASK_VQA
    elif task_type == "caption":
        user_text = "Caption this image."
        system_text = (
            "You act as image caption model. Your task is to provide "
            "description of the image. Caption should be short."
        )
    elif task_type == "detailed-caption":
        user_text = "Describe this image in detail."
        system_text = (
            "You act as image caption model. Your task is to provide "
            "description of the image. Caption should be extensive."
        )
    elif task_type == "classification":
        cls_str = ", ".join(classes or [])
        user_text = f"List of all classes to be recognised by model: {cls_str}"
        system_text = _TASK_CLASSIFICATION
    elif task_type == "multi-label-classification":
        cls_str = ", ".join(classes or [])
        user_text = f"List of all classes to be recognised by model: {cls_str}"
        system_text = _TASK_MULTI_LABEL
    elif task_type == "object-detection":
        # Same benchmarked box_2d/0-1000 contract as the OpenRouter path, so
        # both backends decode with the shared `xyxy_0_1000` format. Sent
        # as user text with an empty system half — the model server falls
        # back to its default system prompt, which is the closest native
        # equivalent of the benchmark's single-user-message structure.
        user_text = build_object_detection_prompt(
            box_format=DETECTION_BOX_FORMAT,
            classes=classes or [],
        )
        system_text = ""
    elif task_type == "structured-answering":
        spec = json.dumps(output_structure or {}, indent=4)
        user_text = f"Specification of requirements regarding output fields: \n{spec}"
        system_text = _TASK_STRUCTURED
    else:
        raise ValueError(f"Task type: {task_type} not supported.")
    return user_text + "<system_prompt>" + system_text


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

RELEVANT_TASKS_DOCS_DESCRIPTION = "\n\n".join(
    f"* **{v['name']}** (`{k}`) - {v['description']}"
    for k, v in RELEVANT_TASKS_METADATA.items()
)

LONG_DESCRIPTION = f"""
Run any Qwen vision-language model — natively on Roboflow infrastructure or via OpenRouter.

You can specify arbitrary text prompts or predefined ones, the block supports the following types of prompt:

{RELEVANT_TASKS_DOCS_DESCRIPTION}

#### 🆕 What's new in v2

The block uses Qwen-tuned inference plumbing validated by benchmarks:

* **Object detection** prompts for Qwen's native grounding format on **both backends**:
  a JSON list of `box_2d`/`label` entries with `[x_min, y_min, x_max, y_max]` integer
  coordinates normalized to 0-1000.
* Every request sends the image **before** the instruction text in a single user
  message, matching how Qwen models are trained.
* **Reasoning control**: Qwen models default to extended reasoning on OpenRouter,
  which bloats latency and can consume the whole token budget. v2 disables it by
  default and exposes a `reasoning_effort` knob. Qwen 3.8 Max and the Qwen 3 VL
  Thinking variants require reasoning and fall back to low effort when disabled.
  Qwen 4 Max adds an `xhigh` effort and does not offer `medium`.
* Uploads are downscaled automatically when they would exceed the Qwen provider
  payload limit. `max_tokens` defaults to 2048 on both backends; raise it
  explicitly (e.g. 8192) when you need a longer answer.

#### 🛠️ Backend selection

* **Native (Roboflow)** — small Qwen-VL models (0.8B–7B) run on the same infrastructure as
  your other Roboflow models. Lower latency. Recommended for tasks
  like OCR, captioning, and visual question answering.

* **OpenRouter** — hosted Qwen vision models reached via
  [OpenRouter](https://openrouter.ai/). Defaults to a Roboflow-managed API key and
  bills your Roboflow credits. Paste your own `sk-or-...` key in the `api_key`
  field to bypass Roboflow billing. Recommended for structured tasks that benefit
  from larger models (classification, object-detection, structured-answering).

The `model_version` dropdown lists every supported variant; each is bound to one backend.
A validator catches mismatches between your selected backend and model.

#### 🔒 Privacy filter (OpenRouter only)

* **No data collection** *(default)* – providers may not train on your inputs.
* **Allow data collection** – broader provider pool.
* **Zero data retention** – strictest, restricts to providers that retain nothing.

## Version Differences

This version (v5) adds `on_selected_model_discontinuation`. OpenRouter retires
models over time. From this version on, a retired model stays a valid
`openrouter_model_version` value, and the field decides what happens to it:
`substitute_with_successor` (default) runs the model that replaced it,
`raise_error` fails the step. Earlier versions drop a retired model from their
options, which breaks every workflow that selected it.

The field applies to the OpenRouter backend only.

Like v4, this version decodes the model answer inside the block, adding
`predictions`, `error_status` and `inference_id` outputs next to the raw
`output` string, on both backends:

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
"""


class BlockManifest(OpenRouterBlockManifestMixin):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Qwen",
            "version": "v5",
            "short_description": "Run any Qwen vision model — natively or via OpenRouter.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": [
                "Qwen",
                "qwen-vl",
                "qwen3.5",
                "qwen3.7",
                "qwen3.8",
                "qwen4",
                "VLM",
                "Alibaba",
                "OpenRouter",
            ],
            "is_vlm_block": True,
            "task_type_property": "task_type",
            "ui_manifest": {
                "section": "model",
                "icon": "fal fa-atom",
                "blockPriority": 5.5,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/qwen_vlm@v5"]

    images: Selector(kind=[IMAGE_KIND]) = ImageInputField

    backend: Backend = Field(
        default="native",
        description=(
            "Where to run inference. Native = Roboflow infrastructure. "
            "OpenRouter = large hosted Qwen models via OpenRouter."
        ),
        json_schema_extra={
            "values_metadata": {
                "native": {
                    "name": "Native (Roboflow)",
                    "description": (
                        "Runs locally on the inference server, or remotely "
                        "via Roboflow Hosted Inference. Smaller models, "
                        "lower latency."
                    ),
                },
                "openrouter": {
                    "name": "OpenRouter",
                    "description": (
                        "Routes to large hosted Qwen models via OpenRouter. "
                        "Defaults to a Roboflow-managed key (billed in "
                        "credits)."
                    ),
                },
            },
            "always_visible": True,
        },
    )

    # Native model picker: friendly-name dropdown listing the built-in
    # pre-trained variants AND a `Fine-tuned model` sentinel entry that,
    # when selected, reveals the `fine_tuned_model_id` field below.
    model_version: Union[Selector(kind=[STRING_KIND]), NativeModelVersion] = Field(
        default=DEFAULT_NATIVE_MODEL_VERSION,
        description=(
            "Native Qwen-VL variant. Pick a pre-trained model or "
            f"`{FINE_TUNED_NATIVE_LABEL}` to use a Qwen3 fine-tune from your "
            "workspace."
        ),
        examples=[DEFAULT_NATIVE_MODEL_VERSION, FINE_TUNED_NATIVE_LABEL],
        json_schema_extra={
            "relevant_for": {
                "backend": {"values": ["native"], "required": True},
            },
        },
    )

    # Fine-tuned native picker: Roboflow model-id selector so the UI
    # surfaces the user's workspace Qwen3 fine-tunes (qwen-pretrains/2
    # family). Gated solely on `model_version=FINE_TUNED_NATIVE_LABEL` —
    # the UI honors only one `relevant_for` key. The companion
    # `model_validator` below resets `model_version` back to a pre-trained
    # variant when the user switches to OpenRouter, which makes the gate
    # condition false on revalidation and hides this field as well.
    fine_tuned_model_id: Optional[
        Union[Selector(kind=[ROBOFLOW_MODEL_ID_KIND, STRING_KIND]), str]
    ] = Field(
        default=None,
        description=(
            "Fine-tuned Qwen3-VL model from your workspace, in "
            "`workspace/version` form."
        ),
        examples=["your-workspace/3", "$inputs.qwen_finetune"],
        json_schema_extra={
            "relevant_for": {
                "model_version": {
                    "values": [FINE_TUNED_NATIVE_LABEL],
                    "required": True,
                },
            },
        },
    )

    openrouter_model_version: Union[
        Selector(kind=[STRING_KIND]), OpenRouterModelVersion
    ] = Field(
        default=DEFAULT_OPENROUTER_MODEL_VERSION,
        description=(
            "OpenRouter-hosted Qwen vision variant. The roster is every "
            "current image-capable Qwen chat model except Qwen 2.5 VL."
        ),
        examples=[DEFAULT_OPENROUTER_MODEL_VERSION, "Qwen 3.8 Max"],
        json_schema_extra={
            "values_metadata": OPENROUTER_MODEL_VERSION_METADATA,
            "relevant_for": {
                "backend": {"values": ["openrouter"], "required": True},
            },
        },
    )

    on_selected_model_discontinuation: Literal[
        tuple(MODEL_DISCONTINUATION_POLICIES_METADATA)
    ] = Field(
        default=SUBSTITUTE_WITH_SUCCESSOR,
        description="What the block does once OpenRouter discontinues the selected "
        "`openrouter_model_version`. `substitute_with_successor` runs the model that replaced it. "
        "`raise_error` fails the step - at workflow compilation for a fixed value, at "
        "execution for a value provided as input.",
        examples=["substitute_with_successor", "raise_error"],
        json_schema_extra={
            "values_metadata": MODEL_DISCONTINUATION_POLICIES_METADATA,
            "relevant_for": {
                "backend": {"values": ["openrouter"], "required": False},
            },
        },
    )

    task_type: TaskType = Field(
        default="unconstrained",
        description="Task type to be performed by model. Value determines required parameters and output response.",
        json_schema_extra={
            "values_metadata": RELEVANT_TASKS_METADATA,
            "recommended_parsers": RECOMMENDED_PARSERS,
            "always_visible": True,
        },
    )

    prompt: Optional[Union[Selector(kind=[STRING_KIND]), str]] = Field(
        default=None,
        description="Text prompt to the Qwen model",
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
    enable_thinking: bool = Field(
        default=False,
        description=(
            "Enable native Qwen reasoning mode, where the model emits "
            "thinking tokens before its answer. The reasoning trace is "
            "returned in the `thinking` output. Supported by Qwen 3.8 VL 27B, "
            "Qwen 3.5 VL 2B, and Qwen3-VL fine-tunes derived from it; "
            "ignored elsewhere."
        ),
        json_schema_extra={
            "relevant_for": {
                "model_version": {
                    "values": NATIVE_THINKING_MODEL_VERSIONS,
                    "required": False,
                },
            },
        },
    )
    reasoning_effort: ReasoningEffort = Field(
        default="none",
        description=(
            "Extended-reasoning budget for OpenRouter-hosted Qwen models. "
            "Disabled by default: Qwen models default to extended reasoning, "
            "which bloats latency and can consume the whole token budget "
            "before a visible answer is produced. Models that require "
            "reasoning (Qwen 3.8 Max) fall back to low effort when disabled. "
            "Qwen 4 Max supports none, low, high and xhigh. "
            "Only used when backend=openrouter."
        ),
        json_schema_extra={
            "values_metadata": REASONING_EFFORT_METADATA,
            "relevant_for": {"backend": {"values": ["openrouter"], "required": False}},
        },
    )
    output_structure: Optional[Dict[str, str]] = Field(
        default=None,
        description="Dictionary with structure of expected JSON response",
        examples=[{"my_key": "description"}, "$inputs.output_structure"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {"values": ["structured-answering"], "required": True},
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

    # --- Override inherited OpenRouter fields with relevant_for=openrouter ---
    api_key: Union[
        Selector(kind=[STRING_KIND, SECRET_KIND, ROBOFLOW_MANAGED_KEY]), str
    ] = Field(
        default="rf_key:account",
        description=(
            "OpenRouter API key (only used when backend=openrouter). Defaults "
            "to Roboflow's managed key. Provide your own `sk-or-...` key to "
            "call OpenRouter directly without Roboflow billing."
        ),
        examples=["rf_key:account", "sk-or-...", "$inputs.openrouter_api_key"],
        json_schema_extra={
            "private": True,
            "relevant_for": {"backend": {"values": ["openrouter"], "required": False}},
        },
    )
    privacy_level: PRIVACY_LEVEL_LITERAL = Field(
        default="deny",
        description=(
            "Provider privacy filter (only used when backend=openrouter). "
            "Stricter levels reduce the pool of providers and may increase "
            "per-call cost on the managed key."
        ),
        json_schema_extra={
            "values_metadata": PRIVACY_LEVEL_METADATA,
            "relevant_for": {"backend": {"values": ["openrouter"], "required": False}},
        },
    )
    max_tokens: Optional[int] = Field(
        default=QWEN_OPENROUTER_DEFAULT_MAX_TOKENS,
        description=(
            "Maximum number of tokens the model can generate in its response. "
            f"Defaults to {QWEN_OPENROUTER_DEFAULT_MAX_TOKENS} on both backends. "
            "Raise it explicitly (e.g. 8192) when a task needs a longer answer. "
            "Billing is based on tokens actually generated, not on this limit."
        ),
        gt=1,
    )
    temperature: Optional[Union[float, Selector(kind=[FLOAT_KIND])]] = Field(
        default=None,
        description=(
            "Sampling temperature (only used when backend=openrouter). "
            "Left unset by default so the provider's per-model default "
            "applies — this matches how the models were benchmarked. "
            'Range 0.0-2.0 — higher = more random / "creative" generations.'
        ),
        json_schema_extra={
            "relevant_for": {"backend": {"values": ["openrouter"], "required": False}},
        },
    )
    max_concurrent_requests: Optional[int] = Field(
        default=None,
        description=(
            "Maximum number of OpenRouter requests to run in parallel for a "
            "batch of images (only used when backend=openrouter). The native "
            "backend processes images sequentially. If unset, falls back to "
            "the global Workflows Execution Engine default. Restrict this if "
            "you hit OpenRouter rate limits."
        ),
        json_schema_extra={
            "relevant_for": {"backend": {"values": ["openrouter"], "required": False}},
        },
    )

    @model_validator(mode="after")
    def validate(self) -> "BlockManifest":
        # Re-coupling step for the OpenRouter backend: when the user
        # switches `backend` away from `native`, the native `model_version`
        # dropdown is hidden but its underlying value persists. If that
        # stale value is `FINE_TUNED_NATIVE_LABEL`, the `fine_tuned_model_id`
        # field — gated solely on `model_version=FINE_TUNED_NATIVE_LABEL`
        # — keeps showing in the UI. Resetting `model_version` here makes
        # the gate condition false on the next revalidation pass, so the
        # selector hides itself for the OpenRouter flow.
        if (
            self.backend == "openrouter"
            and self.model_version == FINE_TUNED_NATIVE_LABEL
        ):
            self.model_version = DEFAULT_NATIVE_MODEL_VERSION
        validate_task_type_required_fields(
            task_type=self.task_type,
            prompt=self.prompt,
            classes=self.classes,
            output_structure=self.output_structure,
        )
        if (
            self.backend == "native"
            and self.model_version == FINE_TUNED_NATIVE_LABEL
            and not self.fine_tuned_model_id
        ):
            raise ValueError(
                "`fine_tuned_model_id` is required when `model_version="
                f"'{FINE_TUNED_NATIVE_LABEL}'`. Pick a fine-tuned Qwen3 model "
                "from your workspace."
            )
        if self.backend == "openrouter":
            if not is_workflow_selector(self.openrouter_model_version):
                effective_model_version = resolve_model_version(
                    self.openrouter_model_version,
                    on_selected_model_discontinuation=self.on_selected_model_discontinuation,
                )
                if effective_model_version != self.openrouter_model_version:
                    self.openrouter_model_version = effective_model_version
            validate_reasoning_level(
                model=self.openrouter_model_version,
                level=self.reasoning_effort,
                levels_by_model=MODEL_REASONING_LEVELS,
            )
        return self

    @field_validator("temperature")
    @classmethod
    def validate_temperature(
        cls, value: Optional[Union[str, float]]
    ) -> Optional[Union[str, float]]:
        if value is None or isinstance(value, str):
            return value
        if value < 0.0 or value > 2.0:
            raise ValueError(
                "'temperature' parameter required to be in range [0.0, 2.0]"
            )
        return value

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
                    "Reasoning trace emitted by the model: populated on the "
                    "native backend when `enable_thinking` is on, and on the "
                    "OpenRouter backend when the model performs extended "
                    "reasoning (see `reasoning_effort`). Empty string "
                    "otherwise."
                ),
            ),
            *TOKEN_OUTPUT_DEFINITIONS,
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_supported_model_variants(cls) -> Optional[List[str]]:
        """Tell the UI which native model_ids (and fine-tune families) this
        block can run, so the workspace model picker shows Qwen3 fine-tunes.
        """
        return NATIVE_SUPPORTED_VARIANTS

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        # Mirrors the model-id resolution performed in `run()`.
        if self.backend == "openrouter":
            if is_workflow_selector(self.openrouter_model_version):
                # Friendly-label selector returned verbatim; the attached
                # resolver performs the MODEL_VARIANTS lookup once the input
                # value is substituted.
                return [
                    third_party_model(
                        provider="openrouter",
                        model_id=self.openrouter_model_version,
                        model_id_resolver=lambda label: MODEL_VARIANTS[
                            get_model_successor(label)
                        ]["model_id"],
                    )
                ]
            return [
                third_party_model(
                    provider="openrouter",
                    model_id=MODEL_VARIANTS[self.openrouter_model_version]["model_id"],
                )
            ]
        if self.model_version == FINE_TUNED_NATIVE_LABEL:
            if not self.fine_tuned_model_id:
                return []
            return [roboflow_platform_model(model_id=self.fine_tuned_model_id)]
        if is_workflow_selector(self.model_version):
            # Friendly-label selector returned verbatim; the attached resolver
            # performs the MODEL_VARIANTS lookup once the input value is
            # substituted. The fine-tuned sentinel label is valid at runtime
            # but its final id depends on `fine_tuned_model_id` — statically
            # unresolvable, so the resolver returns None and pre-loading
            # skips (execution resolves it).
            return [
                roboflow_platform_model(
                    model_id=self.model_version,
                    model_id_resolver=lambda label: (
                        MODEL_VARIANTS[label]["model_id"]
                        if label in MODEL_VARIANTS
                        else None
                    ),
                )
            ]
        return [
            roboflow_platform_model(
                model_id=MODEL_VARIANTS[self.model_version]["model_id"]
            )
        ]

    def discover_work_operations(self) -> List[WorkOperation]:
        if self.backend == "openrouter":
            return [
                WorkOperation.MODEL_INFERENCE,
                WorkOperation.EXTERNAL_REQUEST,
                WorkOperation.IMAGE_ENCODING,
            ]
        return [WorkOperation.MODEL_INFERENCE]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )


# ---------------------------------------------------------------------------
# Block class
# ---------------------------------------------------------------------------


class QwenVlmBlockV5(OpenRouterWorkflowBlockBase):
    """Unified Qwen-VL block v4. Inherits OpenRouter routing/execution from
    base, uses Qwen-specific prompt building on the OpenRouter path, keeps
    the native local/remote dispatch from v1, and decodes detection and
    classification answers in-block on both backends.
    """

    def __init__(
        self,
        model_manager: ModelsProvider,
        api_key: Optional[str],
        step_execution_mode: StepExecutionMode,
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        super().__init__(
            model_manager=model_manager,
            api_key=api_key,
            platform_client=platform_client,
        )
        self._step_execution_mode = step_execution_mode

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return ["model_manager", "api_key", "step_execution_mode", "platform_client"]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def run(
        self,
        images: Batch[WorkflowImageData],
        backend: str,
        model_version: str,
        fine_tuned_model_id: Optional[str],
        openrouter_model_version: str,
        task_type: str,
        prompt: Optional[str],
        enable_thinking: bool,
        reasoning_effort: str,
        output_structure: Optional[Dict[str, str]],
        classes: Optional[List[str]],
        api_key: str,
        privacy_level: str,
        max_tokens: Optional[int],
        temperature: Optional[float],
        max_concurrent_requests: Optional[int],
        on_selected_model_discontinuation: str = SUBSTITUTE_WITH_SUCCESSOR,
    ) -> BlockResult:
        if backend == "native":
            if model_version == FINE_TUNED_NATIVE_LABEL:
                if not fine_tuned_model_id:
                    raise ValueError(
                        "`fine_tuned_model_id` is required when "
                        f"`model_version='{FINE_TUNED_NATIVE_LABEL}'`."
                    )
                model_id = fine_tuned_model_id
            else:
                variant = MODEL_VARIANTS.get(model_version)
                if variant is None or variant["backend"] != "native":
                    raise ValueError(
                        f"Unknown pre-trained Qwen variant '{model_version}'. "
                        f"Pick one of: {NATIVE_VARIANT_LABELS} or "
                        f"'{FINE_TUNED_NATIVE_LABEL}'."
                    )
                model_id = variant["model_id"]
        elif backend == "openrouter":
            openrouter_model_version = resolve_model_version(
                openrouter_model_version,
                on_selected_model_discontinuation=on_selected_model_discontinuation,
            )
            variant = MODEL_VARIANTS.get(openrouter_model_version)
            if variant is None or variant["backend"] != "openrouter":
                raise ValueError(
                    f"Unknown OpenRouter Qwen variant "
                    f"'{openrouter_model_version}'. Pick one of: "
                    f"{OPENROUTER_VARIANT_LABELS}"
                )
            model_id = variant["model_id"]
        else:
            raise ValueError(f"Unknown backend: {backend}")

        if backend == "openrouter":
            prompts = build_qwen_openrouter_prompts(
                images=[i.numpy_image for i in images],
                task_type=task_type,
                prompt=prompt,
                output_structure=output_structure,
                classes=classes,
            )
            validate_reasoning_level(
                model=openrouter_model_version,
                level=reasoning_effort,
                levels_by_model=MODEL_REASONING_LEVELS,
            )
            reasoning = build_reasoning_config(
                reasoning_effort,
                reasoning_required=variant.get("reasoning_required", False),
            )
            results = self.execute_openrouter_batch_with_usage(
                openrouter_api_key=api_key,
                model=model_id,
                prompts=prompts,
                max_tokens=(
                    max_tokens
                    if max_tokens is not None
                    else QWEN_OPENROUTER_DEFAULT_MAX_TOKENS
                ),
                temperature=temperature,
                privacy_level=privacy_level,
                max_concurrent_requests=max_concurrent_requests,
                reasoning=reasoning,
            )
            openrouter_outputs = []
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
                openrouter_outputs.append(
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
            return openrouter_outputs

        # `enable_thinking` is only meaningful on supported native variants
        # (and qwen3-vl fine-tunes derived from them). Silently ignore on
        # other native checkpoints so the field stays harmless if it's left
        # toggled on after a model switch.
        supports_thinking = model_version in NATIVE_THINKING_MODEL_VERSIONS
        native_outputs = self._run_native(
            images=images,
            model_id=model_id,
            task_type=task_type,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            enable_thinking=enable_thinking and supports_thinking,
            max_tokens=max_tokens,
        )
        results = []
        for image, native_output in zip(images, native_outputs):
            inference_id = str(uuid4())
            error_status, predictions = decode_vlm_output(
                task_type=task_type,
                raw_output=native_output["output"],
                image=image,
                classes=classes,
                inference_id=inference_id,
                box_format=DETECTION_BOX_FORMAT,
            )
            results.append(
                {
                    "output": native_output["output"],
                    "classes": classes,
                    "thinking": native_output["thinking"],
                    "input_tokens": None,
                    "output_tokens": None,
                    "predictions": predictions,
                    "error_status": error_status,
                    "inference_id": inference_id,
                }
            )
        return results

    # ----------------------- Native dispatch -----------------------

    def _run_native(
        self,
        images: Batch[WorkflowImageData],
        model_id: str,
        task_type: str,
        prompt: Optional[str],
        output_structure: Optional[Dict[str, str]],
        classes: Optional[List[str]],
        enable_thinking: bool,
        max_tokens: Optional[int],
    ) -> List[Dict[str, str]]:
        combined_prompt = _build_native_prompt(
            task_type=task_type,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
        )
        if self._step_execution_mode == StepExecutionMode.LOCAL:
            return self._run_native_locally(
                images=images,
                model_id=model_id,
                combined_prompt=combined_prompt,
                enable_thinking=enable_thinking,
                max_new_tokens=max_tokens,
            )
        if self._step_execution_mode == StepExecutionMode.REMOTE:
            return self._run_native_remotely(
                images=images,
                model_id=model_id,
                combined_prompt=combined_prompt,
                enable_thinking=enable_thinking,
                max_new_tokens=max_tokens,
            )
        raise ValueError(f"Unknown step_execution_mode: {self._step_execution_mode}")

    def _run_native_locally(
        self,
        images: Batch[WorkflowImageData],
        model_id: str,
        combined_prompt: str,
        enable_thinking: bool,
        max_new_tokens: Optional[int],
    ) -> List[Dict[str, str]]:
        inference_images = [
            i.to_inference_format(numpy_preferred=False) for i in images
        ]
        self._model_manager.add_model(model_id=model_id, api_key=self._roboflow_api_key)
        outputs: List[Dict[str, str]] = []
        for image in inference_images:
            prediction = self._model_manager.run_lmm(
                model_id=model_id,
                image=image,
                prompt=combined_prompt,
                api_key=self._roboflow_api_key,
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
            )
            output, thinking = _coerce_native_response(prediction["response"])
            outputs.append({"output": output, "thinking": thinking})
        return outputs

    def _run_native_remotely(
        self,
        images: Batch[WorkflowImageData],
        model_id: str,
        combined_prompt: str,
        enable_thinking: bool,
        max_new_tokens: Optional[int],
    ) -> List[Dict[str, str]]:
        api_url = (
            LOCAL_INFERENCE_API_URL
            if WORKFLOWS_REMOTE_API_TARGET != "hosted"
            else HOSTED_CORE_MODEL_URL
        )
        client = InferenceHTTPClient(api_url=api_url, api_key=self._roboflow_api_key)
        if WORKFLOWS_REMOTE_API_TARGET == "hosted":
            client.select_api_v0()
        outputs: List[Dict[str, str]] = []
        for image in images:
            kwargs: Dict[str, Any] = dict(
                inference_input=image.base64_image,
                model_id=model_id,
                prompt=combined_prompt,
                model_id_in_path=True,
                enable_thinking=enable_thinking,
            )
            if max_new_tokens is not None:
                kwargs["max_new_tokens"] = max_new_tokens
            result = client.infer_lmm(**kwargs)
            response_text = result.get("response", result)
            output, thinking = _coerce_native_response(response_text)
            outputs.append({"output": output, "thinking": thinking})
        return outputs
