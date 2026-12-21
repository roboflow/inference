"""Google Gemini workflow block (v8).

Same surface as v7, plus the ``oriented-object-detection`` task and its
``class_heading`` input. ``on_selected_model_discontinuation`` is v7's: a model
Google retires stays a valid ``model_version`` value and is either run on
its successor from ``DISCONTINUED_MODEL_TRANSITIONS`` or rejected.

Like v6, it decodes the model answer inside the block: object-detection,
oriented-object-detection, instance-segmentation, keypoint-detection and
classification answers are turned into workflow ``predictions`` next to the raw
``output`` string, so no separate "VLM as Detector" / "VLM as Classifier"
formatter step is needed.

The object-detection contract is the one v5 introduced: Gemini is asked for its
native ``box_2d`` boxes as ``[y_min, x_min, y_max, x_max]`` integers
normalized to 0-1000 - the shared ``yxyx_0_1000`` coordinate contract.

The ``oriented-object-detection`` task asks for one rotated rectangle per object
(centre, size and angle, in absolute pixels of the uploaded image) under a
response schema, and decodes it into native oriented ``predictions`` (see
``vlm_decoding/oriented_detection``). The image goes up as JPEG built from the
pixels the workflow already holds, so the upload and the frame the boxes are
mapped onto are the same image.
"""

import base64
import copy
import io
import json
import re
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import requests
from PIL import Image
from pydantic import ConfigDict, Field, field_validator, model_validator
from requests import Response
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
from roboflow_workflows.core_steps.common.reasoning import (
    attach_reasoning_levels,
    models_supporting_reasoning,
    validate_reasoning_level,
)
from roboflow_workflows.core_steps.common.token_usage import (
    TOKEN_OUTPUT_DEFINITIONS,
    parse_gemini_usage_metadata,
)
from roboflow_workflows.core_steps.common.utils import run_in_parallel
from roboflow_workflows.core_steps.common.vlm_decoding import (
    actual_vlm_prediction_outputs,
    build_object_detection_prompt,
    decode_vlm_output,
    describe_vlm_prediction_outputs,
)
from roboflow_workflows.core_steps.common.vlm_decoding.argon_segmentation import (
    ARGON_SEGMENTATION_PROMPT,
    ARGON_SEGMENTATION_SCHEMA,
    decode_argon_segmentations,
)
from roboflow_workflows.core_steps.common.vlm_decoding.keypoint_detection import (
    KEYPOINT_DETECTION_TASK,
    KEYPOINT_SCHEMA_DESCRIPTION,
    KEYPOINT_SCHEMA_EXAMPLE,
    OCCLUDED_KEYPOINT_CONFIDENCE,
    VISIBLE_KEYPOINT_CONFIDENCE,
    KeypointSchema,
    KeypointSkeleton,
    build_keypoint_detection_prompt,
    build_keypoint_response_schema,
    decode_keypoint_detections,
    resolve_keypoint_skeletons,
)
from roboflow_workflows.core_steps.common.vlm_decoding.oriented_detection import (
    CLASS_HEADING_DESCRIPTION,
    CLASS_HEADING_EXAMPLE,
    ORIENTED_OBJECT_DETECTION_TASK,
    build_oriented_detection_prompt,
    build_oriented_response_schema,
    decode_oriented_detections,
    resolve_class_heading,
)
from roboflow_workflows.core_steps.common.vlm_reference_examples import (
    MAX_REFERENCE_EXAMPLES,
    REFERENCE_EXAMPLES_DESCRIPTION_WITH_ORIENTED,
    REFERENCE_EXAMPLES_EXAMPLE,
    REFERENCE_EXAMPLES_TASKS_WITH_ORIENTED,
    SHARED_REFERENCE_PARTS_CACHE,
    TARGET_IMAGE_INTRO,
    OrientedReferenceExamples,
    ReferencePartsCache,
    gemini_reference_parts_for,
    validate_reference_examples,
    with_reference_parts,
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
    BOOLEAN_KIND,
    DICTIONARY_KIND,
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

GOOGLE_API_KEY_PATTERN = re.compile(r"key=(.[^&]*)")
GOOGLE_API_KEY_VALUE_GROUP = 1
MIN_KEY_LENGTH_TO_REVEAL_PREFIX = 8

MODEL_ALIASES = {
    "gemini-2.5-pro-preview-06-05": "gemini-2.5-pro",
    "gemini-2.5-pro-preview-05-06": "gemini-2.5-pro",
    "gemini-2.5-pro-preview-03-25": "gemini-2.5-pro",
    # roboflow-workflows 0.8.2 shipped Helium under an id Google does not serve.
    "gemini-4-helium": "gemini-helium",
}


def resolve_model_alias(model_version: Any) -> Any:
    """Return the served model id for an alias and any other value unchanged.

    The manifest validator sees fixed values only. `run()` calls this too, for
    a value delivered by a selector.
    """
    if isinstance(model_version, str):
        return MODEL_ALIASES.get(model_version, model_version)
    return model_version


# 3.7-flash probed 2026-08-25 and 3.8-flash probed 2026-09-02: API rejects
# `minimal`. 2.5 pages contradict (`thinking_level` vs `thinking_budget` only);
# we keep 2.5 unsupported.
GEMINI_MODELS = [
    {
        "id": "gemini-helium",
        "name": "Gemini 4 Helium",
        "thinking_levels": ["low", "medium", "high", "xhigh", "max"],
        "supports_native_code_execution": False,
    },
    {
        "id": "gemini-4-hydrogen",
        "name": "Gemini 4 Hydrogen",
        "thinking_levels": ["low", "medium", "high", "xhigh", "max"],
        "supports_native_code_execution": False,
    },
    {
        "id": "gemini-4-carbon",
        "name": "Gemini 4 Carbon",
        "thinking_levels": ["low", "medium", "high", "xhigh", "max"],
        "supports_native_code_execution": False,
    },
    {
        "id": "gemini-4-neon",
        "name": "Gemini 4 Neon",
        "thinking_levels": ["low", "medium", "high", "xhigh", "max"],
        "supports_native_code_execution": False,
    },
    {
        "id": "gemini-4-argon",
        "name": "Gemini 4 Argon",
        "thinking_levels": ["low", "high"],
        "supports_native_code_execution": False,
    },
    {
        "id": "gemini-3.8-flash",
        "name": "Gemini 3.8 Flash",
        "thinking_levels": ["low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-3.7-flash",
        "name": "Gemini 3.7 Flash",
        "thinking_levels": ["low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-3.6-flash",
        "name": "Gemini 3.6 Flash",
        "thinking_levels": ["minimal", "low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-3.5-flash",
        "name": "Gemini 3.5 Flash",
        "thinking_levels": ["minimal", "low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-3.5-flash-lite",
        "name": "Gemini 3.5 Flash-Lite",
        "thinking_levels": ["minimal", "low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-3.1-pro-preview",
        "name": "Gemini 3.1 Pro",
        "thinking_levels": ["low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-3.1-flash-lite",
        "name": "Gemini 3.1 Flash-Lite",
        "thinking_levels": ["minimal", "low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-3-flash-preview",
        "name": "Gemini 3 Flash",
        "thinking_levels": ["minimal", "low", "medium", "high"],
        "supports_native_code_execution": True,
    },
    {
        "id": "gemini-2.5-pro",
        "name": "Gemini 2.5 Pro",
        "thinking_levels": [],
        "supports_native_code_execution": False,
    },
    {
        "id": "gemini-2.5-flash",
        "name": "Gemini 2.5 Flash",
        "thinking_levels": [],
        "supports_native_code_execution": False,
    },
    {
        "id": "gemini-2.5-flash-lite",
        "name": "Gemini 2.5 Flash-Lite",
        "thinking_levels": [],
        "supports_native_code_execution": False,
    },
]

SEGMENTATION_MODEL_IDS = {
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-4-neon",
}

MODEL_VERSION_IDS = [model["id"] for model in GEMINI_MODELS]

MODEL_THINKING_LEVELS = {
    model["id"]: model["thinking_levels"] for model in GEMINI_MODELS
}

MODEL_VERSION_METADATA = attach_reasoning_levels(
    {model["id"]: {"name": model["name"]} for model in GEMINI_MODELS},
    MODEL_THINKING_LEVELS,
)

MODEL_PROVIDER_NAME = "Google"

# How to retire a model in this block version (no new block version needed):
#   1. Pick a successor that is served, i.e. present in `GEMINI_MODELS`. Add it
#      first if it is missing.
#   2. Delete the retired model from `GEMINI_MODELS`.
#   3. Add `"<retired>": ModelTransition(successor="<successor>")` below. Keys are
#      the values `model_version` takes.
#   4. If the successor rejects a setting the retired model accepted, add
#      `adapt_parameters`. The function receives `task_type` and `thinking_level`.
#      It may change `thinking_level`. A task can only be refused: raise
#      ModelDiscontinuationError; a changed `task_type` is ignored. The test
#      suite tells you when this is needed.
#   5. Every entry must point at a served model. If an older entry points at the
#      model you are retiring now, repoint it and re-check its `adapt_parameters`.
#   6. If the retired model is a default (`default=`, default-model constants),
#      move the default to a served model in the same commit.
#   7. Run tests/unit_tests/core_steps/models/foundation/test_google_gemini_v7.py.
# Do not add models retired before this block version existed.
DISCONTINUED_MODEL_TRANSITIONS: Dict[str, ModelTransition] = {}

SELECTABLE_MODEL_VERSIONS = list_selectable_models(
    MODEL_VERSION_IDS, DISCONTINUED_MODEL_TRANSITIONS
)


# Discontinued models stay in the drop-down data, marked so the UI can hide them.
MODEL_VERSION_METADATA = mark_discontinued_models(
    MODEL_VERSION_METADATA, DISCONTINUED_MODEL_TRANSITIONS
)

MODELS_SUPPORTING_THINKING_LEVEL = models_supporting_reasoning(MODEL_THINKING_LEVELS)

MODELS_SUPPORTING_NATIVE_CODE_EXECUTION = [
    model["id"] for model in GEMINI_MODELS if model["supports_native_code_execution"]
]

MODELS_NOT_SUPPORTING_THINKING_LEVEL = [
    model["id"] for model in GEMINI_MODELS if not model["thinking_levels"]
]

THINKING_LEVEL_VALUES = ["minimal", "low", "medium", "high", "xhigh", "max"]

DETECTION_BOX_FORMAT = "yxyx_0_1000"
"""Box coordinate contract requested from Gemini for object detection.

Gemini is trained to localize with ``box_2d`` boxes as [y_min, x_min, y_max,
x_max] integers normalized to 0-1000; the contract is resolution independent,
so decoding needs no upload dimensions.
"""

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
    ORIENTED_OBJECT_DETECTION_TASK,
    "instance-segmentation",
    KEYPOINT_DETECTION_TASK,
]
SUPPORTED_TASK_TYPES = set(SUPPORTED_TASK_TYPES_LIST)

RELEVANT_TASKS_METADATA = {
    k: v for k, v in VLM_TASKS_METADATA.items() if k in SUPPORTED_TASK_TYPES
}
RELEVANT_TASKS_METADATA["object-detection"] = {
    "name": "Object Detection",
    "description": "Model detects bounding boxes for the provided classes, "
    "returning a Gemini-native `box_2d` JSON list (y_min, x_min, y_max, x_max "
    "integers normalized to 0-1000), decoded into predictions by the block.",
}
RELEVANT_TASKS_METADATA["instance-segmentation"] = {
    "name": "Instance Segmentation",
    "description": "Gemini 4 Argon, Gemini 4 Carbon, Gemini 4 Helium and Gemini 4 Hydrogen only: predict masks with detached components and holes, decoded to RLE predictions.",
}
RELEVANT_TASKS_DOCS_DESCRIPTION = "\n\n".join(
    f"* **{v['name']}** (`{k}`) - {v['description']}"
    for k, v in RELEVANT_TASKS_METADATA.items()
)

LONG_DESCRIPTION = f"""
Ask a question to Google's Gemini model with vision capabilities.

You can specify arbitrary text prompts or predefined ones, the block supports the following types of prompt:

{RELEVANT_TASKS_DOCS_DESCRIPTION}

## Version Differences

This version (v8) adds the `oriented-object-detection` task, its `class_heading`
input and the `obb` of an annotation in `reference_examples`. Everything else
behaves as in v7. A workflow that does not need the task can stay on v7, whose
manifest lists none of these.

v7 added `on_selected_model_discontinuation`. Google retires models over time.
From v7 on, a retired model stays a valid `model_version` value, and the field
decides what happens to it: `substitute_with_successor` (default) runs the model
that replaced it, `raise_error` fails the step. Versions before v7 drop a retired
model from their options, which breaks every workflow that selected it.

Instance segmentation is available for supported Gemini 4 models. It uses lossless PNG
images up to 1600 pixels on the long edge and normalized YX polygons with
detached components and holes. Predictions use RLE masks; bounding boxes are
derived from the masks. Other Gemini models reject this task.

Keypoint detection takes the skeleton of every class in `keypoint_schema`: its
keypoint names, the edges between them and, optionally, where each keypoint sits
on a reference instance. Its edges are 0-based indices into the keypoint names,
while Keypoint Visualization numbers keypoints from 1 in its `edges`, so add 1 to
each index to draw the skeleton with that block. A response schema has Gemini
return each instance's `box_2d` and one `[y, x]` point per keypoint, normalized
to 0-1000, or null for a keypoint outside the image. Predictions are keypoint
detections: a keypoint the model sees gets confidence
{VISIBLE_KEYPOINT_CONFIDENCE}, one it marks occluded (hidden, its position
estimated) {OCCLUDED_KEYPOINT_CONFIDENCE}, and one it could not place is left
out.

Oriented object detection asks for one rotated rectangle per instance of the
provided classes. A response schema has Gemini return each instance's `cx`, `cy`,
`length`, `width` and `angle_deg`, in pixels of the uploaded image (the original
image, sent as JPEG): `length` is the size along the main axis, `width` the size
across it and `angle_deg` the clockwise direction of the main axis (0 points
right, 90 points down). `class_heading` says which classes have a front: for those
the main axis points toward the front and the angle covers the full circle, for
the others it follows the long axis. Predictions are native oriented detections
(`oriented_object_detection_prediction`, the kind of the native oriented model
block) with `class_heading` completed for every class. Like the other
absolute-coordinate formats they carry no confidence scores (`1.0` is assigned).

Like v6, this version decodes the model answer inside the block, adding
`predictions`, `error_status` and `inference_id` outputs next to the raw
`output` string:

* `predictions` holds object detections for `object-detection`, native oriented
detections for `oriented-object-detection`, RLE instance
masks for `instance-segmentation`, keypoint detections for `keypoint-detection`,
and a classification prediction for `classification` /
`multi-label-classification` tasks - the kind of the output follows the
selected task type.
* `predictions` is `None` for every other task (unconstrained prompting, OCR,
captioning, structured answering, visual question answering).
* `error_status` is `True` when the answer could not be decoded.
* `inference_id` is generated per image.

Separate `roboflow_core/vlm_as_detector@v2` and
`roboflow_core/vlm_as_classifier@v2` steps are no longer needed.

### Reference examples

For `object-detection`, `keypoint-detection` and `oriented-object-detection`,
`reference_examples` takes up to {MAX_REFERENCE_EXAMPLES} labeled example images.
The block draws each example's
boxes and labels on the image (longest edge 1024 pixels) and sends the examples
before the image to label, so Gemini sees what each class looks like and how
tightly it is boxed. Box every object of the listed classes in each example. The
examples go with every image, so they add input tokens to each request; they come
first, so the provider can cache them across a batch. Without examples the request
is unchanged.

For `keypoint-detection`, each annotation also lists its `keypoints` by name, and
the block draws each instance's skeleton over its box: the edges, a filled dot for
a visible keypoint and a hollow ring for an occluded one, each numbered by its
position in the class skeleton. The text before the images maps the numbers to the
keypoint names, so Gemini sees where each keypoint goes. Leave out the keypoints an
instance does not show.

For `oriented-object-detection`, each annotation gives its box as `obb` instead of
`x`, `y`, `width` and `height`: the native `[center x, center y, width, height,
angle]` of an oriented prediction, in pixels of the example, with the angle in
radians clockwise from +x and the width along the heading. The boxes are drawn
rotated, and a triangle on the front edge marks the objects of the classes with a
front (`class_heading`).

A selector can provide the whole list, such as `$inputs.reference_examples`, but
selectors inside an example are not resolved: to build the examples from a step's
predictions, that step has to output the list in this format.

### API Key Options

This block supports two API key modes:

1. **Roboflow Managed API Key (Default)** - Use `rf_key:account` to proxy requests through Roboflow's API:
   * **Simplified setup** - no Google AI API key required
   * **Secure** - your workflow API key is used for authentication
   * **Usage-based billing** - charged per token based on the model used

2. **Custom Google AI API Key** - Provide your own Google AI API key:
   * Full control over API usage
   * You pay Google directly

**WARNING!**

This block makes use of `/v1beta` API of Google Gemini model - the implementation may change
in the future, without guarantee of backward compatibility.
"""

TaskType = Literal[tuple(SUPPORTED_TASK_TYPES_LIST)]

TASKS_REQUIRING_PROMPT = {
    "unconstrained",
    "visual-question-answering",
}

TASKS_REQUIRING_CLASSES = {
    "classification",
    "multi-label-classification",
    "object-detection",
    ORIENTED_OBJECT_DETECTION_TASK,
    "instance-segmentation",
    KEYPOINT_DETECTION_TASK,
}

TASKS_REQUIRING_KEYPOINT_SCHEMA = {
    KEYPOINT_DETECTION_TASK,
}

TASKS_SUPPORTING_CLASS_HEADING = {
    ORIENTED_OBJECT_DETECTION_TASK,
}

TASKS_REQUIRING_OUTPUT_STRUCTURE = {
    "structured-answering",
}


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Google Gemini",
            "version": "v8",
            "short_description": "Run Google's Gemini model with vision capabilities.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": ["LMM", "VLM", "Gemini", "Google"],
            "is_vlm_block": True,
            "task_type_property": "task_type",
            "ui_manifest": {
                "section": "model",
                "icon": "fa-brands fa-google",
                "blockPriority": 5,
                "popular": True,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/google_gemini@v8"]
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
        description="Text prompt to the Gemini model",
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
    keypoint_schema: Optional[
        Union[Selector(kind=[DICTIONARY_KIND]), KeypointSchema]
    ] = Field(
        default=None,
        description=KEYPOINT_SCHEMA_DESCRIPTION,
        examples=[KEYPOINT_SCHEMA_EXAMPLE, "$inputs.keypoint_schema"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {
                    "values": TASKS_REQUIRING_KEYPOINT_SCHEMA,
                    "required": True,
                },
            },
        },
    )
    class_heading: Optional[
        Union[Selector(kind=[DICTIONARY_KIND]), Dict[str, bool]]
    ] = Field(
        default=None,
        description=CLASS_HEADING_DESCRIPTION,
        examples=[CLASS_HEADING_EXAMPLE, "$inputs.class_heading"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {
                    "values": TASKS_SUPPORTING_CLASS_HEADING,
                    "required": False,
                },
            },
        },
    )
    reference_examples: Optional[
        Union[Selector(kind=[LIST_OF_VALUES_KIND]), OrientedReferenceExamples]
    ] = Field(
        default=None,
        description=REFERENCE_EXAMPLES_DESCRIPTION_WITH_ORIENTED,
        examples=[REFERENCE_EXAMPLES_EXAMPLE, "$inputs.reference_examples"],
        json_schema_extra={
            "relevant_for": {
                "task_type": {
                    "values": set(REFERENCE_EXAMPLES_TASKS_WITH_ORIENTED),
                    "required": False,
                },
            },
        },
    )
    api_key: Union[
        Selector(kind=[STRING_KIND, SECRET_KIND, ROBOFLOW_MANAGED_KEY]), str
    ] = Field(
        default="rf_key:account",
        description="Your Google AI API key or 'rf_key:account' to use Roboflow's managed API key",
        examples=["rf_key:account", "xxx-xxx", "$inputs.google_api_key"],
        private=True,
    )
    model_version: Union[
        Selector(kind=[STRING_KIND]),
        Literal[tuple(SELECTABLE_MODEL_VERSIONS)],
    ] = Field(
        default="gemini-3.1-pro-preview",
        description=f"Model to be used. {MODEL_FIELD_DISCONTINUATION_NOTE}",
        examples=["gemini-3.1-pro-preview", "$inputs.gemini_model"],
        json_schema_extra={
            "values_metadata": MODEL_VERSION_METADATA,
        },
    )
    on_selected_model_discontinuation: Literal[
        tuple(MODEL_DISCONTINUATION_POLICIES_METADATA)
    ] = Field(
        default=SUBSTITUTE_WITH_SUCCESSOR,
        description="What the block does once Google discontinues the selected "
        "`model_version`. `substitute_with_successor` runs the model that replaced it and "
        "adjusts settings that model does not accept. `raise_error` fails the step: at "
        "workflow compilation for a fixed value, at input validation for a value "
        "provided as workflow input, at execution for a value produced by another step.",
        examples=["substitute_with_successor", "raise_error"],
        json_schema_extra={
            "values_metadata": MODEL_DISCONTINUATION_POLICIES_METADATA,
        },
    )
    thinking_level: Optional[
        Union[
            Selector(kind=[STRING_KIND]),
            Literal[tuple(THINKING_LEVEL_VALUES)],
        ]
    ] = Field(
        default=None,
        description="Controls the depth of internal reasoning. Higher levels allow more "
        "reasoning at the cost of latency and tokens. Supported values differ per "
        "model (see the model dropdown). When unset, the Google API default for "
        "the selected model is used. Not supported by the Gemini 2.5 series.",
        json_schema_extra={
            "relevant_for": {
                "model_version": {
                    "values": MODELS_SUPPORTING_THINKING_LEVEL,
                    "required": False,
                },
            },
        },
    )
    temperature: Optional[Union[float, Selector(kind=[FLOAT_KIND])]] = Field(
        default=None,
        description="Temperature to sample from the model - value in range 0.0-2.0, the higher - the more "
        'random / "creative" the generations are.',
        ge=0.0,
        le=2.0,
        json_schema_extra={
            "relevant_for": {
                "model_version": {
                    "values": MODELS_NOT_SUPPORTING_THINKING_LEVEL,
                    "required": False,
                },
            },
        },
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description="Maximum number of tokens the model can generate in it's response. "
        "If not specified, the model will use its default limit.",
    )
    google_code_execution: Optional[Union[bool, Selector(kind=[BOOLEAN_KIND])]] = Field(
        default=False,
        description="Enable native code execution for the Gemini model.",
        json_schema_extra={
            "relevant_for": {
                "model_version": {
                    "values": MODELS_SUPPORTING_NATIVE_CODE_EXECUTION,
                    "required": False,
                },
            },
        },
    )
    max_concurrent_requests: Optional[int] = Field(
        default=None,
        description="Number of concurrent requests that can be executed by block when batch of input images provided. "
        "If not given - block defaults to value configured globally in Workflows Execution Engine. "
        "Please restrict if you hit Google Gemini API limits.",
    )

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @field_validator("model_version", mode="before")
    @classmethod
    def validate_model_version(cls, value):
        return resolve_model_alias(value)

    @model_validator(mode="after")
    def validate(self) -> "BlockManifest":
        effective_model, effective_parameters = self._effective_model_and_parameters()
        if (
            self.task_type == "instance-segmentation"
            and effective_model not in SEGMENTATION_MODEL_IDS
            and not is_workflow_selector(effective_model)
        ):
            raise ValueError("Instance segmentation is not supported for this model")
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
        if (
            self.task_type in TASKS_REQUIRING_KEYPOINT_SCHEMA
            and self.keypoint_schema is None
        ):
            raise ValueError(
                f"`keypoint_schema` parameter required to be set for task `{self.task_type}`"
            )
        keypoint_skeletons = None
        if self.task_type in TASKS_REQUIRING_KEYPOINT_SCHEMA and isinstance(
            self.keypoint_schema, dict
        ):
            keypoint_skeletons = resolve_keypoint_skeletons(
                self.keypoint_schema,
                classes=self.classes if isinstance(self.classes, list) else None,
            )
        if (
            self.task_type in TASKS_REQUIRING_KEYPOINT_SCHEMA
            and self.google_code_execution is True
        ):
            raise ValueError(
                f"`google_code_execution` is not supported for task `{self.task_type}`, "
                "whose answer follows a JSON response schema"
            )
        if isinstance(self.reference_examples, list):
            validate_reference_examples(
                self.reference_examples,
                task_type=self.task_type,
                labels=self.classes if isinstance(self.classes, list) else None,
                keypoint_skeletons=keypoint_skeletons,
                with_oriented=True,
            )
        if self.task_type == ORIENTED_OBJECT_DETECTION_TASK:
            if self.google_code_execution is True:
                raise ValueError(
                    f"`google_code_execution` is not supported for task "
                    f"`{self.task_type}`, whose answer follows a JSON response schema"
                )
            if isinstance(self.class_heading, dict):
                resolve_class_heading(
                    self.class_heading,
                    labels=self.classes if isinstance(self.classes, list) else [],
                )
        validate_reasoning_level(
            model=effective_model,
            level=effective_parameters["thinking_level"],
            levels_by_model=MODEL_THINKING_LEVELS,
            parameter="thinking_level",
        )
        return self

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
            "thinking_level": self.thinking_level,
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
        """Provider id of a model delivered by a selector, or ``None`` when
        the step will refuse it. Follows `DISCONTINUED_MODEL_TRANSITIONS`."""
        served_model = resolve_selector_fed_model(
            resolve_model_alias(model_version),
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=self.on_selected_model_discontinuation,
        )
        if served_model is None:
            return None

        return served_model

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        if is_workflow_selector(self.model_version):
            # Selector returned verbatim; the attached resolver names the model
            # the substituted input value runs on.
            return [
                third_party_model(
                    provider="google",
                    model_id=self.model_version,
                    model_id_resolver=self._resolve_model_id,
                )
            ]
        # A discontinued fixed value is reported as its successor.
        effective_model, _ = self._effective_model_and_parameters()

        return [third_party_model(provider="google", model_id=effective_model)]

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


class GoogleGeminiBlockV8(WorkflowBlock):

    def __init__(
        self,
        api_key: Optional[str],
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        self._api_key = api_key
        self._platform_client = platform_client
        self._reference_parts_cache = SHARED_REFERENCE_PARTS_CACHE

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
        thinking_level: Optional[str],
        google_code_execution: Optional[bool],
        max_concurrent_requests: Optional[int],
        api_key: str = "rf_key:account",
        reference_examples: Optional[List[Any]] = None,
        keypoint_schema: Optional[Dict[str, Any]] = None,
        on_selected_model_discontinuation: str = SUBSTITUTE_WITH_SUCCESSOR,
        class_heading: Optional[Dict[str, bool]] = None,
    ) -> BlockResult:
        model_version, transitioned_parameters = apply_model_transition(
            resolve_model_alias(model_version),
            {"task_type": task_type, "thinking_level": thinking_level},
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=on_selected_model_discontinuation,
            provider_name=MODEL_PROVIDER_NAME,
        )
        thinking_level = transitioned_parameters["thinking_level"]
        oriented_class_heading = None
        if task_type == ORIENTED_OBJECT_DETECTION_TASK:
            if classes is None:
                raise ValueError(
                    "`classes` must be provided for oriented-object-detection"
                )
            oriented_class_heading = resolve_class_heading(
                class_heading, labels=classes
            )
        # A URL is fetched again when the request is built, and the answer can
        # differ from the pixels the workflow validated. Oriented boxes are mapped
        # onto the workflow's pixels, so the upload is built from those pixels.
        inference_images = [
            i.to_inference_format(
                numpy_preferred=task_type == ORIENTED_OBJECT_DETECTION_TASK
            )
            for i in images
        ]
        keypoint_skeletons = (
            resolve_keypoint_skeletons(keypoint_schema, classes=classes)
            if task_type in TASKS_REQUIRING_KEYPOINT_SCHEMA
            else None
        )
        raw_outputs = run_gemini_prompting(
            platform_client=self._platform_client,
            roboflow_api_key=self._api_key,
            images=inference_images,
            task_type=task_type,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            google_api_key=api_key,
            model_version=model_version,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            google_code_execution=google_code_execution,
            max_concurrent_requests=max_concurrent_requests,
            reference_examples=reference_examples,
            reference_parts_cache=self._reference_parts_cache,
            keypoint_schema=keypoint_skeletons,
            class_heading=oriented_class_heading,
        )
        results = []
        for image, (content, input_tokens, output_tokens) in zip(images, raw_outputs):
            inference_id = str(uuid4())
            if task_type == "instance-segmentation":
                error_status, predictions = decode_argon_segmentations(
                    content,
                    image=image,
                    classes=classes,
                    inference_id=inference_id,
                )
            elif task_type == KEYPOINT_DETECTION_TASK:
                error_status, predictions = decode_keypoint_detections(
                    content,
                    image=image,
                    skeletons=keypoint_skeletons,
                    classes=classes,
                    inference_id=inference_id,
                )
            elif task_type == ORIENTED_OBJECT_DETECTION_TASK:
                # The JPEG that went up is these pixels at their own size.
                upload_height, upload_width = image.numpy_image.shape[:2]
                error_status, predictions = decode_oriented_detections(
                    content,
                    image=image,
                    labels=classes,
                    class_heading=oriented_class_heading,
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


def run_gemini_prompting(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    images: List[Dict[str, Any]],
    task_type: TaskType,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
    google_api_key: str,
    model_version: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    thinking_level: Optional[str],
    google_code_execution: Optional[bool],
    max_concurrent_requests: Optional[int],
    reference_examples: Optional[List[Any]] = None,
    reference_parts_cache: Optional[ReferencePartsCache] = None,
    keypoint_schema: Optional[Dict[str, Any]] = None,
    class_heading: Optional[Dict[str, bool]] = None,
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    if task_type not in PROMPT_BUILDERS:
        raise ValueError(f"Task type: {task_type} not supported.")
    if (
        task_type == "instance-segmentation"
        and model_version not in SEGMENTATION_MODEL_IDS
    ):
        raise ValueError("Instance segmentation is not supported for this model")
    if task_type == "instance-segmentation" and google_code_execution:
        raise ValueError(
            "Code execution is not supported with segmentation JSON output"
        )
    if task_type == ORIENTED_OBJECT_DETECTION_TASK and google_code_execution:
        raise ValueError(
            "Code execution is not supported with oriented detection JSON output"
        )
    if task_type == KEYPOINT_DETECTION_TASK and google_code_execution:
        raise ValueError("Code execution is not supported with keypoint JSON output")
    keypoint_skeletons = (
        resolve_keypoint_skeletons(keypoint_schema, classes=classes)
        if task_type in TASKS_REQUIRING_KEYPOINT_SCHEMA
        else None
    )
    reference_parts = []
    if reference_examples:
        validate_reference_examples(
            reference_examples,
            task_type=task_type,
            labels=classes,
            keypoint_skeletons=keypoint_skeletons,
            with_oriented=True,
        )
        reference_parts = gemini_reference_parts_for(
            reference_examples,
            labels=classes,
            task_type=task_type,
            class_heading=class_heading,
            cache=reference_parts_cache,
            keypoint_skeletons=keypoint_skeletons,
            with_oriented=True,
        )

    gemini_prompts = []
    for image in images:
        loaded_image, _ = load_image(image)
        if task_type == "instance-segmentation":
            uploaded = Image.fromarray(loaded_image[:, :, ::-1])
            uploaded.thumbnail((1600, 1600))
            buffer = io.BytesIO()
            uploaded.save(buffer, format="PNG")
            base64_image = base64.b64encode(buffer.getvalue()).decode("ascii")
        else:
            base64_image = base64.b64encode(
                encode_image_to_jpeg_bytes(loaded_image)
            ).decode("ascii")
        generated_prompt = PROMPT_BUILDERS[task_type](
            base64_image=base64_image,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            model_version=model_version,
            temperature=temperature,
            thinking_level=thinking_level,
            max_tokens=max_tokens,
            keypoint_skeletons=keypoint_skeletons,
            class_heading=class_heading,
            image_width=loaded_image.shape[1],
            image_height=loaded_image.shape[0],
        )
        if reference_parts:
            generated_prompt["contents"]["parts"] = with_reference_parts(
                generated_prompt["contents"]["parts"],
                reference_parts=reference_parts,
                target_intro={"text": TARGET_IMAGE_INTRO},
                is_image_part=lambda part: "inline_data" in part,
            )

        if (
            google_code_execution
            and model_version in MODELS_SUPPORTING_NATIVE_CODE_EXECUTION
        ):
            generated_prompt["tools"] = [{"code_execution": {}}]

        gemini_prompts.append(generated_prompt)
    return execute_gemini_requests(
        platform_client=platform_client,
        roboflow_api_key=roboflow_api_key,
        google_api_key=google_api_key,
        gemini_prompts=gemini_prompts,
        model_version=model_version,
        max_concurrent_requests=max_concurrent_requests,
    )


def execute_gemini_requests(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    google_api_key: str,
    gemini_prompts: List[dict],
    model_version: str,
    max_concurrent_requests: Optional[int],
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    tasks = [
        partial(
            execute_gemini_request,
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            google_api_key=google_api_key,
            prompt=prompt,
            model_version=model_version,
        )
        for prompt in gemini_prompts
    ]
    max_workers = (
        max_concurrent_requests
        or WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS
    )
    return run_in_parallel(
        tasks=tasks,
        max_workers=max_workers,
    )


def execute_gemini_request(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    google_api_key: str,
    prompt: dict,
    model_version: str,
) -> Tuple[str, Optional[int], Optional[int]]:
    """Route to proxied or direct execution based on API key format."""
    if google_api_key.startswith(("rf_key:account", "rf_key:user:")):
        return _execute_proxied_gemini_request(
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            google_api_key=google_api_key,
            prompt=prompt,
            model_version=model_version,
        )
    else:
        return _execute_direct_gemini_request(
            google_api_key=google_api_key,
            prompt=prompt,
            model_version=model_version,
        )


def _execute_proxied_gemini_request(
    roboflow_api_key: str,
    platform_client: RoboflowPlatformClient,
    google_api_key: str,
    prompt: dict,
    model_version: str,
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute Gemini request via Roboflow proxy."""
    payload = {
        "model": model_version,
        "google_api_key": google_api_key,
        **prompt,  # Contains contents, generationConfig, systemInstruction
    }

    endpoint = "apiproxy/gemini"

    try:
        response_data = platform_client.post(
            endpoint=endpoint,
            api_key=roboflow_api_key,
            payload=payload,
        )
        text = _extract_gemini_response_text(response_data)
        input_tokens, output_tokens = parse_gemini_usage_metadata(
            response_data.get("usageMetadata")
        )
        return text, input_tokens, output_tokens
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to connect to Roboflow proxy: {e}") from e
    except (KeyError, IndexError) as e:
        raise RuntimeError(
            f"Invalid response structure from Roboflow proxy: {e}"
        ) from e


def _execute_direct_gemini_request(
    google_api_key: str,
    prompt: dict,
    model_version: str,
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute Gemini request directly to Google API."""
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_version}:generateContent",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": google_api_key,
        },
        json=prompt,
        timeout=120,
    )
    response_data = response.json()
    google_api_key_safe_raise_for_status(response=response)
    text = _extract_gemini_response_text(response_data)
    input_tokens, output_tokens = parse_gemini_usage_metadata(
        response_data.get("usageMetadata")
    )
    return text, input_tokens, output_tokens


def _extract_gemini_response_text(response_data: dict) -> str:
    """Extract text content from Gemini API response."""
    if "candidates" not in response_data or not response_data["candidates"]:
        raise ValueError("Gemini API returned no response candidates.")

    candidate = response_data["candidates"][0]
    finish_reason = candidate.get("finishReason", "FINISH_REASON_UNSPECIFIED")

    if finish_reason == "MAX_TOKENS":
        raise ValueError(
            "Gemini API stopped generation because the max_tokens limit was reached. "
            "Please increase the max_tokens parameter to allow for a complete response."
        )

    # Check for values different than natural stop or unspecified
    if finish_reason not in ["STOP", "FINISH_REASON_UNSPECIFIED"]:
        raise ValueError(
            f"Gemini API stopped generation with finish reason: {finish_reason}."
        )

    try:
        parts = candidate["content"]["parts"]
        # If code execution is enabled there will be multiple parts (with "executableCode" and "inlineData" fields)
        for part in parts:
            if "text" in part:
                return part["text"]

        # Fallback if no parts are recognized
        return parts[0]["text"]

    except (KeyError, IndexError, TypeError):
        raise ValueError("Unable to parse Gemini API response.")


def prepare_unconstrained_prompt(
    base64_image: str,
    prompt: str,
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    return {
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": prompt,
                },
            ],
            "role": "user",
        },
        "generationConfig": prepare_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            model_version=model_version,
        ),
    }


def prepare_classification_prompt(
    base64_image: str,
    classes: List[str],
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    serialised_classes = ", ".join(classes)
    return {
        "systemInstruction": {
            "role": "system",
            "parts": [
                {
                    "text": "You act as single-class classification model. You must provide reasonable predictions. "
                    "You are only allowed to produce JSON document. "
                    'Expected structure of json: {"class_name": "class-name", "confidence": 0.4}. '
                    "`class-name` must be one of the class names defined by user. You are only allowed to return "
                    "single JSON document, even if there are potentially multiple classes. You are not allowed to "
                    "return list.",
                }
            ],
        },
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": f"List of all classes to be recognised by model: {serialised_classes}",
                },
            ],
            "role": "user",
        },
        "generationConfig": prepare_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            model_version=model_version,
            response_mime_type="application/json",
        ),
    }


def prepare_multi_label_classification_prompt(
    base64_image: str,
    classes: List[str],
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    serialised_classes = ", ".join(classes)
    return {
        "systemInstruction": {
            "role": "system",
            "parts": [
                {
                    "text": "You act as multi-label classification model. You must provide reasonable predictions. "
                    "You are only allowed to produce JSON document. "
                    'Expected structure of json: {"predicted_classes": [{"class": "class-name-1", "confidence": 0.9}, '
                    '{"class": "class-name-2", "confidence": 0.7}]}. '
                    "`class-name-X` must be one of the class names defined by user and `confidence` is a float value "
                    "in range 0.0-1.0 that represents how sure you are that the class is present in the image. "
                    "Only return class names that are visible.",
                }
            ],
        },
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": f"List of all classes to be recognised by model: {serialised_classes}",
                },
            ],
            "role": "user",
        },
        "generationConfig": prepare_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            model_version=model_version,
            response_mime_type="application/json",
        ),
    }


def prepare_vqa_prompt(
    base64_image: str,
    prompt: str,
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    return {
        "systemInstruction": {
            "role": "system",
            "parts": [
                {
                    "text": "You act as Visual Question Answering model. Your task is to provide answer to question"
                    "submitted by user. If this is open-question - answer with few sentences, for ABCD question, "
                    "return only the indicator of the answer.",
                }
            ],
        },
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": f"Question: {prompt}",
                },
            ],
            "role": "user",
        },
        "generationConfig": prepare_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            model_version=model_version,
        ),
    }


def prepare_ocr_prompt(
    base64_image: str,
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    return {
        "systemInstruction": {
            "role": "system",
            "parts": [
                {
                    "text": "You act as OCR model. Your task is to read text from the image and return it in "
                    "paragraphs representing the structure of texts in the image. You should only return "
                    "recognised text, nothing else.",
                }
            ],
        },
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": f"Read the text",
                },
            ],
            "role": "user",
        },
        "generationConfig": prepare_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            model_version=model_version,
        ),
    }


def prepare_caption_prompt(
    base64_image: str,
    short_description: bool,
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    caption_detail_level = "Caption should be short."
    if not short_description:
        caption_detail_level = "Caption should be extensive."
    return {
        "systemInstruction": {
            "role": "system",
            "parts": [
                {
                    "text": f"You act as image caption model. Your task is to provide description of the image. "
                    f"{caption_detail_level}",
                }
            ],
        },
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": f"Caption the image",
                },
            ],
            "role": "user",
        },
        "generationConfig": prepare_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            model_version=model_version,
        ),
    }


def prepare_structured_answering_prompt(
    base64_image: str,
    output_structure: Dict[str, str],
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    output_structure_serialised = json.dumps(output_structure, indent=4)
    return {
        "systemInstruction": {
            "role": "system",
            "parts": [
                {
                    "text": "You are supposed to produce responses in JSON. User is to provide you dictionary with "
                    "keys and values. Each key must be present in your response. Values in user dictionary "
                    "represent descriptions for JSON fields to be generated. Provide only JSON in response.",
                }
            ],
        },
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": f"Specification of requirements regarding output fields: \n"
                    f"{output_structure_serialised}",
                },
            ],
            "role": "user",
        },
        "generationConfig": prepare_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
            model_version=model_version,
            response_mime_type="application/json",
        ),
    }


def prepare_object_detection_prompt(
    base64_image: str,
    classes: List[str],
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    # Gemini is trained to localize with `box_2d` boxes as [y_min, x_min,
    # y_max, x_max] integers normalized to 0-1000. Requesting any other
    # coordinate convention (e.g. 0.0-1.0 floats) measurably degrades box
    # quality and yields mixed pixel/normalized outputs.
    prompt_text = build_object_detection_prompt(
        box_format=DETECTION_BOX_FORMAT,
        classes=classes,
    )
    generation_config = prepare_generation_config(
        max_tokens=max_tokens,
        temperature=temperature,
        thinking_level=thinking_level,
        model_version=model_version,
        response_mime_type="application/json",
    )
    generation_config["response_schema"] = {
        "type": "ARRAY",
        "items": {
            "type": "OBJECT",
            "properties": {
                "box_2d": {
                    "type": "ARRAY",
                    "items": {
                        "type": "INTEGER",
                        "minimum": 0,
                        "maximum": 1000,
                    },
                    "minItems": 4,
                    "maxItems": 4,
                },
                "label": {
                    "type": "STRING",
                    "enum": classes,
                },
            },
            "required": ["box_2d", "label"],
            "propertyOrdering": ["box_2d", "label"],
        },
    }
    return {
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": prompt_text,
                },
            ],
            "role": "user",
        },
        "generationConfig": generation_config,
    }


def prepare_instance_segmentation_prompt(
    base64_image: str,
    classes: List[str],
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    """Build a structured request for components and holes.

    Args:
        base64_image (str): Lossless PNG image encoded as base64.
        classes (List[str]): Allowed instance labels.
        model_version (str): A model in SEGMENTATION_MODEL_IDS.
        temperature (Optional[float]): Sampling temperature.
        thinking_level (Optional[str]): Model reasoning level.
        max_tokens (Optional[int]): Output token budget.
        **kwargs: Unused shared prompt-builder arguments.

    Returns:
        dict: Gemini generateContent payload with a constrained mask schema.

    Raises:
        ValueError: If model or classes do not support segmentation.
    """
    if model_version not in SEGMENTATION_MODEL_IDS or not classes:
        raise ValueError("Segmentation requires a supported model and classes")

    config = prepare_generation_config(
        max_tokens=max_tokens,
        temperature=temperature,
        thinking_level=thinking_level,
        model_version=model_version,
        response_mime_type="application/json",
    )
    if temperature is not None:
        config["temperature"] = temperature
    config["response_schema"] = copy.deepcopy(ARGON_SEGMENTATION_SCHEMA)
    payload = {
        "contents": {
            "role": "user",
            "parts": [
                {"inline_data": {"mime_type": "image/png", "data": base64_image}},
                {
                    "text": ARGON_SEGMENTATION_PROMPT.format(
                        class_list=", ".join(classes)
                    )
                },
            ],
        },
        "generationConfig": config,
    }
    return payload


def prepare_keypoint_detection_prompt(
    base64_image: str,
    keypoint_skeletons: Dict[str, KeypointSkeleton],
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    """Build a keypoint request whose answer a response schema constrains.

    Args:
        base64_image (str): JPEG image encoded as base64.
        keypoint_skeletons (Dict[str, KeypointSkeleton]): The skeleton of each class
            to detect, as ``resolve_keypoint_skeletons`` returns them.
        model_version (str): Gemini model to run.
        temperature (Optional[float]): Sampling temperature.
        thinking_level (Optional[str]): Model reasoning level.
        max_tokens (Optional[int]): Output token budget.
        **kwargs: Unused shared prompt-builder arguments.

    Returns:
        dict: Gemini generateContent payload with one list of instances per class in
            its response schema.

    Raises:
        ValueError: If no skeleton is given.
    """
    if not keypoint_skeletons:
        raise ValueError("Keypoint detection requires the skeleton of each class")

    generation_config = prepare_generation_config(
        max_tokens=max_tokens,
        temperature=temperature,
        thinking_level=thinking_level,
        model_version=model_version,
        response_mime_type="application/json",
    )
    generation_config["response_schema"] = build_keypoint_response_schema(
        keypoint_skeletons
    )
    payload = {
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": build_keypoint_detection_prompt(keypoint_skeletons),
                },
            ],
            "role": "user",
        },
        "generationConfig": generation_config,
    }

    return payload


def prepare_oriented_object_detection_prompt(
    base64_image: str,
    classes: List[str],
    class_heading: Dict[str, bool],
    image_width: int,
    image_height: int,
    model_version: str,
    temperature: Optional[float],
    thinking_level: Optional[str],
    max_tokens: Optional[int],
    **kwargs,
) -> dict:
    """Build an oriented-detection request whose answer a response schema constrains.

    Args:
        base64_image (str): JPEG image encoded as base64, at its original size.
        classes (List[str]): Class labels to detect.
        class_heading (Dict[str, bool]): Whether each class has a front.
        image_width (int): Width of the encoded image in pixels.
        image_height (int): Height of the encoded image in pixels.
        model_version (str): Gemini model to run.
        temperature (Optional[float]): Sampling temperature.
        thinking_level (Optional[str]): Model reasoning level.
        max_tokens (Optional[int]): Output token budget.
        **kwargs: Unused shared prompt-builder arguments.

    Returns:
        dict: Gemini generateContent payload.
    """
    prompt_text = build_oriented_detection_prompt(
        classes,
        class_heading=class_heading,
        upload_width=image_width,
        upload_height=image_height,
    )
    generation_config = prepare_generation_config(
        max_tokens=max_tokens,
        temperature=temperature,
        thinking_level=thinking_level,
        model_version=model_version,
        response_mime_type="application/json",
    )
    generation_config["response_schema"] = build_oriented_response_schema(classes)
    payload = {
        "contents": {
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64_image,
                    }
                },
                {
                    "text": prompt_text,
                },
            ],
            "role": "user",
        },
        "generationConfig": generation_config,
    }

    return payload


def prepare_generation_config(
    max_tokens: Optional[int],
    temperature: Optional[float],
    thinking_level: Optional[str],
    model_version: str,
    response_mime_type: str = "text/plain",
) -> dict:
    result = {
        "response_mime_type": response_mime_type,
        "candidate_count": 1,
    }

    if max_tokens is not None:
        result["max_output_tokens"] = max_tokens

    validate_reasoning_level(
        model=model_version,
        level=thinking_level,
        levels_by_model=MODEL_THINKING_LEVELS,
        parameter="thinking_level",
    )
    supports_thinking_level = model_version in MODELS_SUPPORTING_THINKING_LEVEL

    if thinking_level is not None and supports_thinking_level:
        result["thinking_config"] = {"thinking_level": thinking_level}

    if temperature is not None and not supports_thinking_level:
        result["temperature"] = temperature

    return result


def google_api_key_safe_raise_for_status(response: Response) -> None:
    request_is_successful = response.status_code < 400
    if request_is_successful:
        return None
    response.url = GOOGLE_API_KEY_PATTERN.sub(deduct_api_key, response.url)
    response.raise_for_status()


def deduct_api_key(match: re.Match) -> str:
    key_value = match.group(GOOGLE_API_KEY_VALUE_GROUP)
    if len(key_value) < MIN_KEY_LENGTH_TO_REVEAL_PREFIX:
        return f"key=***"
    key_prefix = key_value[:2]
    key_postfix = key_value[-2:]
    return f"key={key_prefix}***{key_postfix}"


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
    "instance-segmentation": prepare_instance_segmentation_prompt,
    ORIENTED_OBJECT_DETECTION_TASK: prepare_oriented_object_detection_prompt,
    KEYPOINT_DETECTION_TASK: prepare_keypoint_detection_prompt,
}
