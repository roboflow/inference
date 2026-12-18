"""OpenAI workflow block (v9).

Same surface as v8, plus the ``oriented-object-detection`` task and its
``class_heading`` input. ``on_selected_model_discontinuation`` is v8's: a model
OpenAI retires stays a valid ``model_version`` value and is either run on
its successor from ``DISCONTINUED_MODEL_TRANSITIONS`` or rejected.

Like v7, it decodes the model answer inside the block: object-detection
and classification answers are turned into workflow ``predictions`` next to
the raw ``output`` string, so no separate "VLM as Detector" / "VLM as
Classifier" formatter step is needed.

The per-model detection prompt styles are the ones v6 used; each style maps
onto one of the shared box coordinate contracts (see
``DETECTION_BOX_FORMATS_BY_STYLE``), which is what decoding keys off.

Supports the ``instance-segmentation`` task: one absolute-pixel polygon per
instance, enforced via structured outputs and decoded into RLE-masked
``predictions`` (no dense mask is built - see ``vlm_decoding/segmentation``).
The image is sent at its original resolution for this task - pre-downscaling
the upload measurably hurt mask quality on GPT-6 Astra, the model the task
defaults to.

Supports the ``keypoint-detection`` task: each instance's box and one absolute-pixel
point per keypoint of its class skeleton (``keypoint_schema``), enforced via
structured outputs and decoded into keypoint ``predictions`` (see
``vlm_decoding/keypoint_detection``). Like segmentation, it sends the image at
its original resolution and defaults to GPT-6 Astra.

Supports the ``oriented-object-detection`` task: one rotated rectangle per object
(centre, size and angle, in absolute pixels of the uploaded image), enforced via
structured outputs and decoded into native oriented ``predictions`` (see
``vlm_decoding/oriented_detection``). Like ``object-detection`` it uploads the
downscaled lossless PNG, built from the pixels the workflow already holds, so the
upload and the frame the boxes are mapped onto are the same image.
"""

import base64
import json
from copy import deepcopy
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import cv2
import numpy as np
import requests
from openai import OpenAI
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
from roboflow_workflows.core_steps.common.reasoning import (
    attach_reasoning_levels,
    models_supporting_reasoning,
    validate_reasoning_level,
)
from roboflow_workflows.core_steps.common.token_usage import (
    TOKEN_OUTPUT_DEFINITIONS,
    parse_responses_api_usage,
)
from roboflow_workflows.core_steps.common.utils import (
    DETECTION_MAX_EDGE_PIXELS,
    run_in_parallel,
    scale_dimensions_to_max_edge,
)
from roboflow_workflows.core_steps.common.vlm_decoding import (
    actual_vlm_prediction_outputs,
    build_instance_segmentation_prompt,
    build_object_detection_prompt,
    decode_vlm_output,
    describe_vlm_prediction_outputs,
)
from roboflow_workflows.core_steps.common.vlm_decoding.keypoint_detection import (
    ABSOLUTE_XY,
    KEYPOINT_DETECTION_TASK,
    KEYPOINT_SCHEMA_DESCRIPTION,
    KEYPOINT_SCHEMA_EXAMPLE,
    OCCLUDED_KEYPOINT_CONFIDENCE,
    VISIBLE_KEYPOINT_CONFIDENCE,
    KeypointSchema,
    KeypointSkeleton,
    build_absolute_keypoint_json_schema,
    build_keypoint_detection_prompt,
    decode_keypoint_detections,
    resolve_keypoint_skeletons,
)
from roboflow_workflows.core_steps.common.vlm_decoding.oriented_detection import (
    CLASS_HEADING_DESCRIPTION,
    CLASS_HEADING_EXAMPLE,
    ORIENTED_OBJECT_DETECTION_TASK,
    build_oriented_detection_prompt,
    build_oriented_json_schema,
    decode_oriented_detections,
    resolve_class_heading,
)
from roboflow_workflows.core_steps.common.vlm_reference_examples import (
    MAX_CROPS_PER_LABEL,
    MAX_REFERENCE_EXAMPLES,
    REFERENCE_EXAMPLES_DESCRIPTION_WITH_ORIENTED,
    REFERENCE_EXAMPLES_EXAMPLE,
    REFERENCE_EXAMPLES_TASKS_WITH_ORIENTED,
    SHARED_REFERENCE_PARTS_CACHE,
    TARGET_IMAGE_INTRO,
    OrientedReferenceExamples,
    ReferencePartsCache,
    openai_reference_parts_for,
    validate_reference_examples,
    with_reference_parts,
)
from roboflow_workflows.core_steps.common.vlms import VLM_TASKS_METADATA
from roboflow_workflows.environment import (
    WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
)
from roboflow_workflows.errors import ModelDiscontinuationError
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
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

# Detection prompt styles (selected per model based on a 17-model x 10-format
# x 100-image benchmark; see the object-detection prompt builders below):
# - "structured-absolute": absolute pixel box_2d enforced via structured
#   outputs (json_schema). Best for gpt-5.2 and newer generations; the default
#   for unknown/future models.
# - "normalized-legacy": v4-style normalized 0.0-1.0 dict. Best for the
#   gpt-5.1/gpt-5 generation, whose vision pipelines resize internally.
# - "plain-absolute": absolute pixel box_2d requested via free-text JSON.
#   Safest for gpt-4.x/4o and nano-tier models, which regress under
#   structured outputs.
STRUCTURED_ABSOLUTE_STYLE = "structured-absolute"
NORMALIZED_LEGACY_STYLE = "normalized-legacy"
PLAIN_ABSOLUTE_STYLE = "plain-absolute"

# GPT-5.6 Terra/Luna assumed to match Sol's `max` (docs describe the set family-wide).
OPENAI_MODELS = [
    {
        "id": "gpt-6.3-astra",
        "name": "GPT-6.3 Astra",
        "reasoning_effort_values": ["low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-6.2-astra",
        "name": "GPT-6.2 Astra",
        "reasoning_effort_values": ["low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-6.2-sol",
        "name": "GPT-6.2 Sol",
        "reasoning_effort_values": ["low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-6.1-terra",
        "name": "GPT-6.1 Terra",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-6.1-sol",
        "name": "GPT-6.1 Sol",
        "reasoning_effort_values": ["low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-6-astra",
        "name": "GPT-6 Astra",
        "reasoning_effort_values": ["low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-6-sol",
        "name": "GPT-6 Sol",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-6-luna",
        "name": "GPT-6 Luna",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.6-sol",
        "name": "GPT-5.6 Sol",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.6-terra",
        "name": "GPT-5.6 Terra",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.6-luna",
        "name": "GPT-5.6 Luna",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.5",
        "name": "GPT-5.5",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.4",
        "name": "GPT-5.4",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.4-mini",
        "name": "GPT-5.4 mini",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.4-nano",
        "name": "GPT-5.4 nano",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh"],
        "detection_prompt_style": PLAIN_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.2",
        "name": "GPT-5.2",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh"],
        "detection_prompt_style": STRUCTURED_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-5.1",
        "name": "GPT-5.1",
        "reasoning_effort_values": ["none", "low", "medium", "high"],
        "detection_prompt_style": NORMALIZED_LEGACY_STYLE,
    },
    {
        "id": "gpt-5-mini",
        "name": "GPT-5 mini",
        "reasoning_effort_values": ["minimal", "low", "medium", "high"],
        "detection_prompt_style": NORMALIZED_LEGACY_STYLE,
    },
    {
        "id": "gpt-5-nano",
        "name": "GPT-5 nano",
        "reasoning_effort_values": ["minimal", "low", "medium", "high"],
        "detection_prompt_style": NORMALIZED_LEGACY_STYLE,
    },
    {
        "id": "gpt-4.1",
        "name": "GPT-4.1",
        "reasoning_effort_values": [],
        "detection_prompt_style": PLAIN_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-4.1-mini",
        "name": "GPT-4.1 mini",
        "reasoning_effort_values": [],
        "detection_prompt_style": PLAIN_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-4.1-nano",
        "name": "GPT-4.1 nano",
        "reasoning_effort_values": [],
        "detection_prompt_style": PLAIN_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-4o",
        "name": "GPT-4o",
        "reasoning_effort_values": [],
        "detection_prompt_style": PLAIN_ABSOLUTE_STYLE,
    },
    {
        "id": "gpt-4o-mini",
        "name": "GPT-4o mini",
        "reasoning_effort_values": [],
        "detection_prompt_style": PLAIN_ABSOLUTE_STYLE,
    },
]

MODEL_VERSION_IDS = [model["id"] for model in OPENAI_MODELS]

MODEL_REASONING_EFFORT_VALUES = {
    model["id"]: model["reasoning_effort_values"] for model in OPENAI_MODELS
}

MODEL_VERSION_METADATA = attach_reasoning_levels(
    {model["id"]: {"name": model["name"]} for model in OPENAI_MODELS},
    MODEL_REASONING_EFFORT_VALUES,
)

MODEL_PROVIDER_NAME = "OpenAI"


def _adapt_gpt_5_parameters_to_gpt_5_1(parameters: Dict[str, Any]) -> Dict[str, Any]:
    # gpt-5 accepted reasoning_effort minimal / low / medium / high and used
    # "medium" when none was sent. gpt-5.1 accepts none / low / medium / high
    # and uses "none" when none was sent.
    if "reasoning_effort" not in parameters:
        # The value comes from a selector and is not known yet. Do not use
        # `.get()` here: it cannot tell this case from an unset setting.
        return parameters

    reasoning_effort = parameters["reasoning_effort"]
    if reasoning_effort is None:
        # Unset meant "medium" on gpt-5. Send it, or the step stops reasoning.
        return {**parameters, "reasoning_effort": "medium"}

    if reasoning_effort == "minimal":
        # "low" is the lowest effort of gpt-5.1 that still reasons.
        return {**parameters, "reasoning_effort": "low"}

    if reasoning_effort in ("xhigh", "max"):
        # Neither model accepts these; gpt-5 rejected them as well.
        raise ModelDiscontinuationError(
            "Model `gpt-5` was discontinued by OpenAI. Its successor `gpt-5.1` "
            f"does not support reasoning_effort {reasoning_effort!r}, and neither "
            "did `gpt-5`. Use one of 'none', 'low', 'medium', 'high'."
        )

    return parameters


# How to retire a model in this block version (no new block version needed):
#   1. Pick a successor that is served, i.e. present in `OPENAI_MODELS`. Add it
#      first if it is missing.
#   2. Delete the retired model from `OPENAI_MODELS`.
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
#   7. Run tests/unit_tests/core_steps/models/foundation/test_openai_v8.py.
# Do not add models retired before this block version existed.
DISCONTINUED_MODEL_TRANSITIONS: Dict[str, ModelTransition] = {
    "gpt-5": ModelTransition(
        successor="gpt-5.1", adapt_parameters=_adapt_gpt_5_parameters_to_gpt_5_1
    ),
}

SELECTABLE_MODEL_VERSIONS = list_selectable_models(
    MODEL_VERSION_IDS, DISCONTINUED_MODEL_TRANSITIONS
)


# Discontinued models stay in the drop-down data, marked so the UI can hide them.
MODEL_VERSION_METADATA = mark_discontinued_models(
    MODEL_VERSION_METADATA, DISCONTINUED_MODEL_TRANSITIONS
)

MODELS_SUPPORTING_REASONING_EFFORT = models_supporting_reasoning(
    MODEL_REASONING_EFFORT_VALUES
)

MODELS_NOT_SUPPORTING_REASONING_EFFORT = [
    model["id"] for model in OPENAI_MODELS if not model["reasoning_effort_values"]
]

REASONING_EFFORT_VALUES = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]

MODEL_DETECTION_PROMPT_STYLES = {
    model["id"]: model["detection_prompt_style"] for model in OPENAI_MODELS
}


ABSOLUTE_BOX_FORMAT = "xyxy_absolute"
NORMALIZED_BOX_FORMAT = "named_normalized"

DETECTION_BOX_FORMATS_BY_STYLE = {
    STRUCTURED_ABSOLUTE_STYLE: ABSOLUTE_BOX_FORMAT,
    PLAIN_ABSOLUTE_STYLE: ABSOLUTE_BOX_FORMAT,
    NORMALIZED_LEGACY_STYLE: NORMALIZED_BOX_FORMAT,
}
"""Shared box coordinate contract produced by each prompt style.

Both absolute styles ask for pixel coordinates of the uploaded image and
differ only in whether structured outputs are enforced, so they decode
identically; the legacy style asks for 0.0-1.0 named fields.
"""


def get_detection_prompt_style(model_version: str) -> str:
    """Resolve the object-detection prompt style for a model.

    Unknown (future) models default to the structured-absolute contract, which
    matches the behavior of the newest generations in the registry.

    Args:
        model_version: OpenAI model identifier, e.g. ``gpt-5.6-sol``.

    Returns:
        One of ``STRUCTURED_ABSOLUTE_STYLE``, ``NORMALIZED_LEGACY_STYLE`` or
        ``PLAIN_ABSOLUTE_STYLE``.
    """
    return MODEL_DETECTION_PROMPT_STYLES.get(model_version, STRUCTURED_ABSOLUTE_STYLE)


def get_detection_box_format(model_version: str) -> str:
    """Resolve the box coordinate contract a model's detection prompt asks for.

    Args:
        model_version: OpenAI model identifier, e.g. ``gpt-5.6-sol``.

    Returns:
        Name of the registered box format used to decode the answer.
    """
    return DETECTION_BOX_FORMATS_BY_STYLE[get_detection_prompt_style(model_version)]


STRUCTURED_OBJECT_DETECTION_PROMPT_TEMPLATE = (
    "Detect all objects in this image. "
    'Output JSON with the key "detections" holding a list where each entry '
    'contains the 2D bounding box in the key "box_2d" and the text label '
    'in the key "label". '
    'The "box_2d" value must be [x_min, y_min, x_max, y_max]: the '
    "top-left and bottom-right corners in absolute pixel coordinates "
    "of the {width}x{height} pixel image. "
    "Only use these labels: {class_list}"
)

NORMALIZED_OBJECT_DETECTION_INSTRUCTIONS = (
    "You act as object-detection model. You must provide reasonable predictions. "
    "You are only allowed to produce JSON document. "
    'Expected structure of json: {"detections": [{"x_min": 0.1, "y_min": 0.2, '
    '"x_max": 0.3, "y_max": 0.4, "class_name": "my-class-X", "confidence": 0.7}]}. '
    "`my-class-X` must be one of the class names defined by user. All coordinates "
    "must be in range 0.0-1.0, representing percentage of image dimensions. "
    "`confidence` is a value in range 0.0-1.0 representing your confidence in "
    "prediction. You should detect all instances of classes provided by user."
)

STRUCTURED_OBJECT_DETECTION_OUTPUT_FORMAT = {
    "format": {
        "type": "json_schema",
        "name": "detections",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "detections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "box_2d": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "minItems": 4,
                                "maxItems": 4,
                            },
                        },
                        "required": ["label", "box_2d"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["detections"],
            "additionalProperties": False,
        },
    }
}

INSTANCE_SEGMENTATION_TASK = "instance-segmentation"

INSTANCE_SEGMENTATION_DEFAULT_MODEL = "gpt-6-astra"
"""Model the segmentation task runs on when the manifest names none.

Picked from a polygon-format sweep on the vlm-exam mask ground truth: Astra
traces instances well enough to be useful (0.85 mask AP@50 on the
scoreable images), which the older generations were not benchmarked for.
"""

STRUCTURED_INSTANCE_SEGMENTATION_OUTPUT_FORMAT = {
    "format": {
        "type": "json_schema",
        "name": "segmentations",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "segmentations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "polygon": {
                                "type": "array",
                                "items": {"type": "integer"},
                            },
                        },
                        "required": ["label", "polygon"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["segmentations"],
            "additionalProperties": False,
        },
    }
}
"""Structured-output schema for the segmentation prompt.

The polygon is a flat integer list; its length is left unconstrained because
strict mode cannot express "even and at least six", so short or odd lists are
rejected at decode time instead.
"""

KEYPOINT_DETECTION_DEFAULT_MODEL = "gpt-6-astra"
"""Model the keypoint task runs on when the manifest names none.

The keypoint prompt was benchmarked on GPT-6 Astra and GPT-6.1 Sol, and Astra is
the segmentation default too. The block-wide default asks for normalized boxes
and was never tried on absolute-pixel points.
"""

TASK_DEFAULT_MODELS = {
    INSTANCE_SEGMENTATION_TASK: INSTANCE_SEGMENTATION_DEFAULT_MODEL,
    KEYPOINT_DETECTION_TASK: KEYPOINT_DETECTION_DEFAULT_MODEL,
}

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
    INSTANCE_SEGMENTATION_TASK,
    KEYPOINT_DETECTION_TASK,
]
SUPPORTED_TASK_TYPES = set(SUPPORTED_TASK_TYPES_LIST)

RELEVANT_TASKS_METADATA = {
    k: v for k, v in VLM_TASKS_METADATA.items() if k in SUPPORTED_TASK_TYPES
}
RELEVANT_TASKS_DOCS_DESCRIPTION = "\n\n".join(
    f"* **{v['name']}** (`{k}`) - {v['description']}"
    for k, v in RELEVANT_TASKS_METADATA.items()
)

LONG_DESCRIPTION = f"""
Ask a question to OpenAI's GPT models with vision capabilities (including GPT-5 and GPT-4o).

You can specify arbitrary text prompts or predefined ones, the block supports the following types of prompt:

{RELEVANT_TASKS_DOCS_DESCRIPTION}

The `object-detection` task uses a per-model prompt contract selected from a
large-scale benchmark; the block decodes every one of them into predictions:

* Most models (GPT-5.2 and newer, plus unknown/future models) return
`{{"detections": [...]}}` with `box_2d` boxes in `[x_min, y_min, x_max, y_max]`
format (absolute pixel coordinates of the uploaded image) and a `label` key,
enforced via structured outputs.
* GPT-5.1/GPT-5 generation models return the legacy normalized dict
(`x_min`/`y_min`/`x_max`/`y_max` in 0.0-1.0 with `class_name` and `confidence`).
* GPT-4.x/GPT-4o and nano-tier models return a plain JSON list of `box_2d`
entries in absolute pixel coordinates.

The absolute-coordinate formats do not provide confidence scores, so decoded
detections are assigned a confidence of `1.0` and downstream confidence
filtering is not meaningful for these formats.

Images are downscaled so that their longest edge does not exceed
{DETECTION_MAX_EDGE_PIXELS}px and are sent as lossless PNG for this task.

For object detection and instance segmentation, optional `output_classes`
separate the stable output vocabulary from the visual prompts in `classes`.
The two lists are paired by position. Structured-output models constrain the
returned label to `output_classes`, and decoded predictions use those stable
labels. Omitting `output_classes` preserves the original `classes` contract.

For `object-detection`, `keypoint-detection` and `oriented-object-detection`,
`reference_examples` takes up to {MAX_REFERENCE_EXAMPLES} labeled example images.
The block cuts up to
{MAX_CROPS_PER_LABEL} crops per label from the examples' boxes (largest first) and
sends them, grouped by label, before the image to label, so the model sees what
each label looks like. Box labels are the output labels: `output_classes` when set,
`classes` otherwise. The crops go with every image, so they add input tokens to
each request; they come first, so the provider can cache them across a batch.
Without examples the request is unchanged.

For `keypoint-detection`, each annotation also lists its `keypoints` by name, and
each crop shows its instance's box and skeleton: the edges, a filled dot for a
visible keypoint and a hollow ring for an occluded one, each numbered by its
position in the class skeleton. The text before the crops maps the numbers to the
keypoint names, so the model sees where each keypoint goes. Leave out the
keypoints an instance does not show.

For `oriented-object-detection`, each annotation gives its box as `obb` instead of
`x`, `y`, `width` and `height`: the native `[center x, center y, width, height,
angle]` of an oriented prediction, in pixels of the example, with the angle in
radians clockwise from +x and the width along the heading. Each crop follows the
rotation of its box and is turned upright: the front of a class with a front
(`class_heading`, keyed by the output labels) is on the right, and the long side of
any other class is horizontal.

A selector can provide the whole list, such as `$inputs.reference_examples`, but
selectors inside an example are not resolved: to build the examples from a step's
predictions, that step has to output the list in this format.

The `instance-segmentation` task asks for one outline polygon per instance of
the requested classes - a flat `[x1, y1, x2, y2, ...]` vertex list in absolute
pixel coordinates of the uploaded image, enforced via structured outputs - and
decodes it into RLE-masked predictions (`rle_instance_segmentation_prediction`,
also declared as `instance_segmentation_prediction`; consumers decode the RLE
lazily, so no dense mask is held however many instances come back).
The image is sent at its original resolution as JPEG for this task, since
downscaling the upload measurably hurt mask quality. Unless a `model_version`
is set explicitly, this task runs on `{INSTANCE_SEGMENTATION_DEFAULT_MODEL}`,
the model it was benchmarked with. Like the absolute-coordinate detection
formats, it provides no confidence scores (`1.0` is assigned).

The `keypoint-detection` task takes the skeleton of every class in
`keypoint_schema`: its keypoint names, the edges between them and, optionally,
where each keypoint sits on a reference instance. Its edges are 0-based indices
into the keypoint names, while Keypoint Visualization numbers keypoints from 1
in its `edges`, so add 1 to each index to draw the skeleton with that block.
Structured outputs have the model return each instance's `box_2d` and one
`{{"x": int, "y": int, "occluded": bool}}` point per keypoint, in absolute pixel
coordinates of the uploaded image, or null for a keypoint outside the image.
Predictions are keypoint detections: a keypoint the model sees gets confidence
{VISIBLE_KEYPOINT_CONFIDENCE}, one it marks occluded (hidden, its position
estimated) {OCCLUDED_KEYPOINT_CONFIDENCE}, and one it could not place is left
out. As for `instance-segmentation`, the image is sent at its
original resolution as JPEG with the `image_detail` hint, and an unset
`model_version` runs `{KEYPOINT_DETECTION_DEFAULT_MODEL}`.

The `oriented-object-detection` task asks for one rotated rectangle per instance
of the requested classes: `cx`, `cy`, `length`, `width` and `angle_deg`, in
absolute pixel coordinates of the uploaded image, enforced via structured
outputs. `length` is the size along the main axis, `width` the size across it and
`angle_deg` the clockwise direction of the main axis (0 points right, 90 points
down). `class_heading` says which classes have a front: for those the main axis
points toward the front and the angle covers the full circle, for the others it
follows the long axis. Predictions are native oriented detections
(`oriented_object_detection_prediction`, the kind of the native oriented model
block) with `class_heading` completed for every class. The image is downscaled
and sent as lossless PNG like `object-detection`, `output_classes` apply, and no
confidence scores are provided (`1.0` is assigned).

## Version Differences

This version (v9) adds the `oriented-object-detection` task, its `class_heading`
input and the `obb` of an annotation in `reference_examples`. Everything else
behaves as in v8. A workflow that does not need the task can stay on v8, whose
manifest lists none of these.

v8 added `on_selected_model_discontinuation`. OpenAI retires models over time.
From v8 on, a retired model stays a valid `model_version` value, and the field
decides what happens to it: `substitute_with_successor` (default) runs the model
that replaced it, `raise_error` fails the step. Versions before v8 drop a retired
model from their options, which breaks every workflow that selected it.

Like v7, this version decodes the model answer inside the block, adding
`predictions`, `error_status` and `inference_id` outputs next to the raw
`output` string:

* `predictions` holds object detections for the `object-detection` task,
native oriented detections for the `oriented-object-detection` task,
RLE-masked detections for the `instance-segmentation` task, keypoint detections
for the `keypoint-detection` task and a classification prediction for the
`classification` / `multi-label-classification` tasks - the kind of the output
follows the selected task type.
* `predictions` is `None` for every other task (unconstrained prompting, OCR,
captioning, structured answering, visual question answering).
* `error_status` is `True` when the answer could not be decoded.
* `inference_id` is generated per image.

Separate `roboflow_core/vlm_as_detector@v2` and
`roboflow_core/vlm_as_classifier@v2` steps are no longer needed.

Provide your OpenAI API key or set the value to ``rf_key:account`` (or
``rf_key:user:<id>``) to proxy requests through Roboflow's API.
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
    INSTANCE_SEGMENTATION_TASK,
    KEYPOINT_DETECTION_TASK,
}

TASKS_REQUIRING_KEYPOINT_SCHEMA = {
    KEYPOINT_DETECTION_TASK,
}

TASKS_REQUIRING_OUTPUT_STRUCTURE = {
    "structured-answering",
}

TASKS_SUPPORTING_OUTPUT_CLASSES = {
    "object-detection",
    ORIENTED_OBJECT_DETECTION_TASK,
    INSTANCE_SEGMENTATION_TASK,
}

TASKS_SUPPORTING_CLASS_HEADING = {
    ORIENTED_OBJECT_DETECTION_TASK,
}


def validate_output_classes(
    classes: Optional[List[str]], output_classes: Optional[List[str]]
) -> Optional[List[str]]:
    """Validate and resolve the labels used by model output and decoding."""
    if output_classes is None:
        return classes
    if classes is None or len(classes) != len(output_classes):
        raise ValueError("`output_classes` must have the same length as `classes`")
    if any(not isinstance(label, str) or not label.strip() for label in output_classes):
        raise ValueError("`output_classes` must contain non-empty strings")
    return output_classes


def serialise_detection_classes(
    classes: List[str], output_classes: Optional[List[str]]
) -> Tuple[str, str]:
    """Return the output vocabulary and optional prompt-to-label context."""
    resolved_output_classes = validate_output_classes(classes, output_classes)
    if resolved_output_classes is None:
        raise ValueError("`classes` must be provided for detection tasks")
    serialised_classes = ", ".join(resolved_output_classes)
    if output_classes is None:
        return serialised_classes, ""
    descriptions = [
        {"label": label, "description": description}
        for description, label in zip(classes, output_classes)
    ]
    return (
        serialised_classes,
        ". Use these visual descriptions to identify each label: "
        f"{json.dumps(descriptions, ensure_ascii=False)}. "
        "Return the label, never its description.",
    )


def constrain_output_labels(output_format: dict, output_classes: List[str]) -> dict:
    """Copy a structured-output schema and constrain its label vocabulary."""
    constrained = deepcopy(output_format)
    schema = constrained["format"]["schema"]
    collection_name = constrained["format"]["name"]
    label_schema = schema["properties"][collection_name]["items"]["properties"]["label"]
    label_schema["enum"] = list(dict.fromkeys(output_classes))
    return constrained


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "OpenAI",
            "version": "v9",
            "short_description": "Run OpenAI's GPT models with vision capabilities.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": ["LMM", "VLM", "ChatGPT", "GPT", "OpenAI"],
            "is_vlm_block": True,
            "task_type_property": "task_type",
            "ui_manifest": {
                "section": "model",
                "icon": "fal fa-atom",
                "blockPriority": 5,
                "popular": True,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/open_ai@v9"]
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
        description="Text prompt to the OpenAI model",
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
    output_classes: Optional[Union[Selector(kind=[LIST_OF_VALUES_KIND]), List[str]]] = (
        Field(
            default=None,
            description=(
                "Optional stable output labels paired by position with `classes`. "
                "When set for detection or segmentation, `classes` remain the visual "
                "prompts while model output and decoded predictions use these labels."
            ),
            examples=[["cat", "dog"], "$inputs.output_classes"],
            json_schema_extra={
                "relevant_for": {
                    "task_type": {
                        "values": TASKS_SUPPORTING_OUTPUT_CLASSES,
                        "required": False,
                    },
                },
            },
        )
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
        description="Your OpenAI API key",
        examples=["xxx-xxx", "$inputs.openai_api_key"],
        private=True,
    )
    model_version: Union[
        Selector(kind=[STRING_KIND]),
        Literal[tuple(SELECTABLE_MODEL_VERSIONS)],
    ] = Field(
        default="gpt-5.1",
        description=f"Model to be used. {MODEL_FIELD_DISCONTINUATION_NOTE}",
        examples=["gpt-6.1-sol", "gpt-6-sol", "gpt-5.1", "$inputs.openai_model"],
        json_schema_extra={
            "values_metadata": MODEL_VERSION_METADATA,
        },
    )
    on_selected_model_discontinuation: Literal[
        tuple(MODEL_DISCONTINUATION_POLICIES_METADATA)
    ] = Field(
        default=SUBSTITUTE_WITH_SUCCESSOR,
        description="What the block does once OpenAI discontinues the selected "
        "`model_version`. `substitute_with_successor` runs the model that replaced it and "
        "adjusts settings that model does not accept. `raise_error` fails the step: at "
        "workflow compilation for a fixed value, at input validation for a value "
        "provided as workflow input, at execution for a value produced by another step.",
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
        description="Controls reasoning. Reducing can result in faster responses and fewer tokens. "
        "Supported values differ per model (see the model dropdown): the GPT-5.6 family "
        "supports 'none' through 'max' (default 'medium'), GPT-5.5/5.4/5.2 support 'none' "
        "through 'xhigh', GPT-5.1 supports 'none' through 'high' (default 'none'), and "
        "GPT-5 models support 'minimal' through 'high' (default 'medium'). "
        "When unset, the OpenAI default for the selected model is used.",
        json_schema_extra={
            "relevant_for": {
                "model_version": {
                    "values": MODELS_SUPPORTING_REASONING_EFFORT,
                    "required": False,
                },
            },
        },
    )
    image_detail: Union[
        Selector(kind=[STRING_KIND]), Literal["auto", "high", "low"]
    ] = Field(
        default="auto",
        description="Indicates the image's quality, with 'high' suggesting it is of high resolution and should be processed or displayed with high fidelity. "
        "Not applied to the `object-detection` task, which always sends the image without the detail hint. "
        "For `instance-segmentation`, 'high' is worth the tokens on images with small objects.",
        examples=["auto", "high", "low"],
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description="Maximum number of tokens the model can generate in its response. "
        "If not specified, the model will use its default limit. Minimum value is 16.",
        ge=16,
    )
    temperature: Optional[Union[float, Selector(kind=[FLOAT_KIND])]] = Field(
        default=None,
        description="Temperature to sample from the model - value in range 0.0-2.0, the higher - the more "
        'random / "creative" the generations are.',
        ge=0.0,
        le=2.0,
    )
    service_tier: Optional[
        Union[
            Selector(kind=[STRING_KIND]),
            Literal["auto", "default", "flex", "priority", "ultrafast"],
        ]
    ] = Field(
        default=None,
        description="OpenAI processing tier for the request: 'flex' is slower and cheaper, "
        "'priority' and 'ultrafast' are faster and cost more. When unset, OpenAI's default tier "
        "is used. With a Roboflow-managed key (`rf_key:`), Roboflow decides which tiers the "
        "workspace may use.",
        examples=["flex", "$inputs.service_tier"],
    )
    max_concurrent_requests: Optional[int] = Field(
        default=None,
        description="Number of concurrent requests that can be executed by block when batch of input images provided. "
        "If not given - block defaults to value configured globally in Workflows Execution Engine. "
        "Please restrict if you hit OpenAI limits.",
    )

    @model_validator(mode="after")
    def validate(self) -> "BlockManifest":
        if (
            self.task_type in TASK_DEFAULT_MODELS
            and "model_version" not in self.model_fields_set
        ):
            # The block-wide default predates the task and was never
            # benchmarked for it; only an omitted `model_version` is
            # overridden, an explicit choice (a literal or a selector) is
            # always honoured.
            self.model_version = TASK_DEFAULT_MODELS[self.task_type]
        effective_model, effective_parameters = self._effective_model_and_parameters()
        if self.task_type in TASKS_REQUIRING_PROMPT and self.prompt is None:
            raise ValueError(
                f"`prompt` parameter required to be set for task `{self.task_type}`"
            )
        if self.task_type in TASKS_REQUIRING_CLASSES and self.classes is None:
            raise ValueError(
                f"`classes` parameter required to be set for task `{self.task_type}`"
            )
        if self.output_classes is not None:
            if self.task_type not in TASKS_SUPPORTING_OUTPUT_CLASSES:
                raise ValueError(
                    "`output_classes` is only supported for object-detection, "
                    "oriented-object-detection and instance-segmentation"
                )
            if isinstance(self.classes, list) and isinstance(self.output_classes, list):
                validate_output_classes(self.classes, self.output_classes)
        if self.task_type == ORIENTED_OBJECT_DETECTION_TASK and isinstance(
            self.class_heading, dict
        ):
            resolve_class_heading(
                self.class_heading,
                labels=self.classes if isinstance(self.classes, list) else [],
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
        if isinstance(self.reference_examples, list):
            if isinstance(self.output_classes, list):
                labels = self.output_classes
            elif self.output_classes is None and isinstance(self.classes, list):
                labels = self.classes
            else:
                labels = None
            validate_reference_examples(
                self.reference_examples,
                task_type=self.task_type,
                labels=labels,
                keypoint_skeletons=keypoint_skeletons,
                with_oriented=True,
            )
        validate_reasoning_level(
            model=effective_model,
            level=effective_parameters["reasoning_effort"],
            levels_by_model=MODEL_REASONING_EFFORT_VALUES,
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
            *describe_vlm_prediction_outputs(SUPPORTED_TASK_TYPES),
        ]

    def get_actual_outputs(self) -> List[OutputDefinition]:
        return [
            *self._describe_raw_outputs(),
            *actual_vlm_prediction_outputs(self.task_type, SUPPORTED_TASK_TYPES),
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
        """Provider id of a model delivered by a selector, or ``None`` when
        the step will refuse it. Follows `DISCONTINUED_MODEL_TRANSITIONS`."""
        served_model = resolve_selector_fed_model(
            model_version,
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
                    provider="openai",
                    model_id=self.model_version,
                    model_id_resolver=self._resolve_model_id,
                )
            ]
        # A discontinued fixed value is reported as its successor.
        effective_model, _ = self._effective_model_and_parameters()

        return [third_party_model(provider="openai", model_id=effective_model)]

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


class OpenAIBlockV9(WorkflowBlock):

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
        reasoning_effort: Optional[str],
        image_detail: Literal["low", "high", "auto"],
        max_tokens: Optional[int],
        temperature: Optional[float],
        max_concurrent_requests: Optional[int],
        output_classes: Optional[List[str]] = None,
        api_key: str = "rf_key:account",
        service_tier: Optional[str] = None,
        reference_examples: Optional[List[Any]] = None,
        keypoint_schema: Optional[Dict[str, Any]] = None,
        on_selected_model_discontinuation: str = SUBSTITUTE_WITH_SUCCESSOR,
        class_heading: Optional[Dict[str, bool]] = None,
    ) -> BlockResult:
        model_version, transitioned_parameters = apply_model_transition(
            model_version,
            {"task_type": task_type, "reasoning_effort": reasoning_effort},
            transitions=DISCONTINUED_MODEL_TRANSITIONS,
            policy=on_selected_model_discontinuation,
            provider_name=MODEL_PROVIDER_NAME,
        )
        reasoning_effort = transitioned_parameters["reasoning_effort"]
        resolved_output_classes = validate_output_classes(classes, output_classes)
        keypoint_skeletons = (
            resolve_keypoint_skeletons(keypoint_schema, classes=classes)
            if task_type in TASKS_REQUIRING_KEYPOINT_SCHEMA
            else None
        )
        oriented_class_heading = None
        if task_type == ORIENTED_OBJECT_DETECTION_TASK:
            if resolved_output_classes is None:
                raise ValueError(
                    "`classes` must be provided for oriented-object-detection"
                )
            oriented_class_heading = resolve_class_heading(
                class_heading, labels=resolved_output_classes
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
        raw_outputs = run_openai_prompting(
            platform_client=self._platform_client,
            roboflow_api_key=self._api_key,
            images=inference_images,
            task_type=task_type,
            prompt=prompt,
            output_structure=output_structure,
            classes=classes,
            output_classes=output_classes,
            openai_api_key=api_key,
            model_version=model_version,
            reasoning_effort=reasoning_effort,
            image_detail=image_detail,
            max_tokens=max_tokens,
            temperature=temperature,
            max_concurrent_requests=max_concurrent_requests,
            service_tier=service_tier,
            reference_examples=reference_examples,
            reference_parts_cache=self._reference_parts_cache,
            keypoint_schema=keypoint_skeletons,
            class_heading=oriented_class_heading,
        )
        box_format = get_detection_box_format(model_version)
        results = []
        for image, (content, input_tokens, output_tokens) in zip(images, raw_outputs):
            inference_id = str(uuid4())
            upload_width, upload_height = detection_upload_dimensions(
                image=image, task_type=task_type, box_format=box_format
            )
            if task_type == KEYPOINT_DETECTION_TASK:
                error_status, predictions = decode_keypoint_detections(
                    content,
                    image=image,
                    skeletons=keypoint_skeletons,
                    classes=classes,
                    inference_id=inference_id,
                    coordinates=ABSOLUTE_XY,
                    upload_width=upload_width,
                    upload_height=upload_height,
                )
            elif task_type == ORIENTED_OBJECT_DETECTION_TASK:
                error_status, predictions = decode_oriented_detections(
                    content,
                    image=image,
                    labels=resolved_output_classes,
                    class_heading=oriented_class_heading,
                    upload_width=upload_width,
                    upload_height=upload_height,
                )
            else:
                error_status, predictions = decode_vlm_output(
                    task_type=task_type,
                    raw_output=content,
                    image=image,
                    classes=resolved_output_classes,
                    inference_id=inference_id,
                    box_format=box_format,
                    upload_width=upload_width,
                    upload_height=upload_height,
                )
            results.append(
                {
                    "output": content,
                    "classes": resolved_output_classes,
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
    box_format: str,
) -> Tuple[Optional[int], Optional[int]]:
    """Resolve the dimensions the upload path sent an image at.

    The absolute-pixel contracts return coordinates of the uploaded image, so
    decoding has to repeat what ``encode_image_for_task`` did: the detection
    downscale (also used by oriented detection, whatever the box format), or
    nothing for segmentation and keypoints, which upload the original. The
    normalized detection contract is resolution independent and needs nothing.

    Args:
        image: Workflow image passed to the block.
        task_type: Task the block is configured to run.
        box_format: Box coordinate contract requested from the model.

    Returns:
        Tuple of the uploaded ``(width, height)``, or ``(None, None)`` when
        the format does not need them.
    """
    if task_type in (INSTANCE_SEGMENTATION_TASK, KEYPOINT_DETECTION_TASK):
        height, width = image.get_height_and_width()
        return width, height
    if task_type == ORIENTED_OBJECT_DETECTION_TASK:
        height, width = image.get_height_and_width()
        return scale_dimensions_to_max_edge(width, height, DETECTION_MAX_EDGE_PIXELS)
    if task_type != "object-detection" or box_format != ABSOLUTE_BOX_FORMAT:
        return None, None
    height, width = image.get_height_and_width()
    return scale_dimensions_to_max_edge(width, height, DETECTION_MAX_EDGE_PIXELS)


def run_openai_prompting(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    images: List[Dict[str, Any]],
    task_type: TaskType,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
    output_classes: Optional[List[str]],
    openai_api_key: str,
    model_version: str,
    reasoning_effort: Optional[str],
    image_detail: Literal["auto", "high", "low"],
    max_tokens: Optional[int],
    temperature: Optional[float],
    max_concurrent_requests: Optional[int],
    service_tier: Optional[str] = None,
    reference_examples: Optional[List[Any]] = None,
    reference_parts_cache: Optional[ReferencePartsCache] = None,
    keypoint_schema: Optional[Dict[str, Any]] = None,
    class_heading: Optional[Dict[str, bool]] = None,
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Encode images, build per-task prompts and execute OpenAI requests.

    Each image is preprocessed according to the task type (see
    ``encode_image_for_task``), turned into a request payload by the prompt
    builder registered for the task in ``PROMPT_BUILDERS`` and executed via
    ``execute_openai_requests``. With ``reference_examples``, crops of the
    examples go before the target image in every detection request.

    Args:
        roboflow_api_key: Roboflow API key, required only for proxied
            execution with an ``rf_key:`` OpenAI key.
        images: Input images in loadable form.
        task_type: Task determining preprocessing and prompt construction.
        prompt: Free-form text prompt for tasks that accept one.
        output_structure: Field descriptions for structured answering.
        classes: Class names or visual prompts for classification and detection tasks.
        output_classes: Optional stable detection labels paired with ``classes``.
        openai_api_key: OpenAI API key or Roboflow-proxied ``rf_key:`` key.
        model_version: OpenAI model identifier.
        reasoning_effort: Reasoning effort for models that support it.
        image_detail: Requested image detail level.
        max_tokens: Maximum number of output tokens.
        temperature: Sampling temperature.
        max_concurrent_requests: Cap on concurrent OpenAI requests.
        service_tier: OpenAI service tier, omitted from the request when ``None``.
        reference_examples: Optional labeled example images for object, keypoint
            or oriented object detection, in the format
            ``validate_reference_examples`` accepts.
        reference_parts_cache: Keeps the parts built for the examples, the
            process-wide cache for the block; without one they load on every call.
        keypoint_schema: The skeleton of each class, for the keypoint task.
        class_heading: Whether each class has a front, for the oriented
            detection task.

    Returns:
        ``(output_text, input_tokens, output_tokens)`` tuples, one per input
        image; token counts are ``None`` when the provider omits usage data.

    Raises:
        ValueError: If the task type has no registered prompt builder, the
            reference examples are invalid for the task or the labels, or a
            class of the keypoint task has no skeleton.
    """
    if task_type not in PROMPT_BUILDERS:
        raise ValueError(f"Task type: {task_type} not supported.")
    keypoint_skeletons = (
        resolve_keypoint_skeletons(keypoint_schema, classes=classes)
        if task_type in TASKS_REQUIRING_KEYPOINT_SCHEMA
        else None
    )
    reference_parts = []
    if reference_examples:
        labels = validate_output_classes(classes, output_classes)
        validate_reference_examples(
            reference_examples,
            task_type=task_type,
            labels=labels,
            keypoint_skeletons=keypoint_skeletons,
            with_oriented=True,
        )
        reference_parts = openai_reference_parts_for(
            reference_examples,
            labels=labels,
            task_type=task_type,
            class_heading=class_heading,
            cache=reference_parts_cache,
            keypoint_skeletons=keypoint_skeletons,
            with_oriented=True,
        )

    openai_prompts = []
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
            output_classes=output_classes,
            image_detail=image_detail,
            image_width=image_width,
            image_height=image_height,
            model_version=model_version,
            keypoint_skeletons=keypoint_skeletons,
            class_heading=class_heading,
        )
        if reference_parts:
            message = generated_prompt["input"][0]
            message["content"] = with_reference_parts(
                message["content"],
                reference_parts=reference_parts,
                target_intro={"type": "input_text", "text": TARGET_IMAGE_INTRO},
                is_image_part=lambda part: part.get("type") == "input_image",
            )
        openai_prompts.append(generated_prompt)
    return execute_openai_requests(
        platform_client=platform_client,
        roboflow_api_key=roboflow_api_key,
        openai_api_key=openai_api_key,
        openai_prompts=openai_prompts,
        model_version=model_version,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        temperature=temperature,
        max_concurrent_requests=max_concurrent_requests,
        service_tier=service_tier,
    )


def encode_image_for_task(
    image: np.ndarray, *, task_type: TaskType
) -> Tuple[str, int, int]:
    """Encode an image as base64 using task-appropriate preprocessing.

    The `object-detection` and `oriented-object-detection` tasks mirror the
    preprocessing used for detection benchmarks: the image is downscaled so its
    longest edge does not exceed ``DETECTION_MAX_EDGE_PIXELS`` (aspect ratio
    preserved, never upscaled) and encoded as lossless PNG. All other tasks -
    `instance-segmentation` and `keypoint-detection` deliberately included, see
    the module docstring - send the image unchanged as JPEG.

    Args:
        image: BGR image to be encoded.
        task_type: Task type determining the preprocessing applied.

    Returns:
        Tuple of the base64-encoded image payload (without a data URL prefix)
        and the ``(width, height)`` of the encoded image.
    """
    if task_type in ("object-detection", ORIENTED_OBJECT_DETECTION_TASK):
        encoded_image = _downscale_image_to_max_edge(
            image, max_edge=DETECTION_MAX_EDGE_PIXELS
        )
        image_bytes = _encode_image_to_png_bytes(encoded_image)
    else:
        encoded_image = image
        image_bytes = encode_image_to_jpeg_bytes(encoded_image)

    base64_image = base64.b64encode(image_bytes).decode("ascii")
    encoded_height, encoded_width = encoded_image.shape[:2]

    return base64_image, encoded_width, encoded_height


def _downscale_image_to_max_edge(image: np.ndarray, *, max_edge: int) -> np.ndarray:
    height, width = image.shape[:2]
    target_width, target_height = scale_dimensions_to_max_edge(width, height, max_edge)
    if (target_width, target_height) == (width, height):
        return image

    resized_image = cv2.resize(
        image, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4
    )

    return resized_image


def _encode_image_to_png_bytes(image: np.ndarray) -> bytes:
    _, encoded_image = cv2.imencode(".png", image)
    return encoded_image.tobytes()


def execute_openai_requests(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    openai_api_key: str,
    openai_prompts: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
    max_concurrent_requests: Optional[int],
    service_tier: Optional[str] = None,
) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Execute prepared OpenAI request payloads in parallel.

    Args:
        roboflow_api_key: Roboflow API key for proxied execution.
        openai_api_key: OpenAI API key or Roboflow-proxied ``rf_key:`` key.
        openai_prompts: Prompt payloads with ``input`` and optionally
            ``instructions`` and ``text`` (structured-output format) keys.
        model_version: OpenAI model identifier.
        reasoning_effort: Reasoning effort for models that support it.
        max_tokens: Maximum number of output tokens.
        temperature: Sampling temperature.
        max_concurrent_requests: Cap on concurrent requests; defaults to
            ``WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS``.
        service_tier: OpenAI service tier, omitted from the request when ``None``.

    Returns:
        ``(output_text, input_tokens, output_tokens)`` tuples in the order of
        the input prompts.
    """
    tasks = [
        partial(
            execute_openai_request,
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            openai_api_key=openai_api_key,
            instructions=prompt.get("instructions"),
            input_content=prompt["input"],
            text_format=prompt.get("text"),
            model_version=model_version,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            service_tier=service_tier,
        )
        for prompt in openai_prompts
    ]
    max_workers = (
        max_concurrent_requests
        or WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS
    )
    return run_in_parallel(
        tasks=tasks,
        max_workers=max_workers,
    )


def _execute_proxied_openai_request(
    roboflow_api_key: str,
    platform_client: RoboflowPlatformClient,
    openai_api_key: str,
    instructions: Optional[str],
    input_content: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
    text_format: Optional[dict] = None,
    service_tier: Optional[str] = None,
) -> Tuple[str, Optional[int], Optional[int]]:
    """Executes OpenAI request via Roboflow proxy."""
    payload = {
        "model": model_version,
        "input": input_content,
        "openai_api_key": openai_api_key,
    }

    if instructions is not None:
        payload["instructions"] = instructions

    if text_format is not None:
        payload["text"] = text_format

    if max_tokens is not None:
        payload["max_output_tokens"] = max_tokens

    if temperature is not None:
        payload["temperature"] = temperature

    if service_tier is not None:
        payload["service_tier"] = service_tier

    validate_reasoning_level(
        model=model_version,
        level=reasoning_effort,
        levels_by_model=MODEL_REASONING_EFFORT_VALUES,
    )
    if (
        reasoning_effort is not None
        and model_version in MODELS_SUPPORTING_REASONING_EFFORT
    ):
        payload["reasoning"] = {"effort": reasoning_effort}

    endpoint = "apiproxy/openai/v2"

    try:
        # Use the Roboflow API post function (this ensures proper auth headers used based on invocation context)
        response_data = platform_client.post(
            endpoint=endpoint,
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


def _extract_output_text(response_data: dict) -> str:
    """Extract output text from OpenAI Responses API response."""
    status = response_data.get("status")

    if status == "failed":
        error = response_data.get("error", {})
        error_message = (
            f"{error.get('code', 'Unknown')}: {error.get('message', 'Unknown error')}"
        )
        raise ValueError(f"OpenAI API request failed: {error_message}")

    if status == "cancelled":
        raise ValueError("OpenAI API request was cancelled.")

    if status == "incomplete":
        incomplete_details = response_data.get("incomplete_details", {})
        reason = incomplete_details.get("reason", "Unknown reason")
        if reason == "max_output_tokens":
            raise ValueError(
                "OpenAI API stopped generation because the max_tokens limit was reached. "
                "Please increase the max_tokens parameter to allow for a complete response."
            )
        raise ValueError(
            f"OpenAI API returned an incomplete response. Reason: {reason}"
        )

    if status not in ["completed", "in_progress", "queued", None]:
        raise ValueError(f"OpenAI API returned unexpected status: {status}")

    # Extract text from output items
    output_items = response_data.get("output", [])
    texts = []
    for item in output_items:
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    texts.append(content.get("text", ""))

    output_text = "".join(texts)
    if not output_text:
        raise ValueError("OpenAI API returned no text content in response.")

    return output_text


def _execute_direct_openai_request(
    openai_api_key: str,
    instructions: Optional[str],
    input_content: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
    text_format: Optional[dict] = None,
    service_tier: Optional[str] = None,
) -> Tuple[str, Optional[int], Optional[int]]:
    """Executes OpenAI request directly."""
    client = _get_openai_client(openai_api_key)

    request_params = {
        "model": model_version,
        "input": input_content,
    }

    if instructions is not None:
        request_params["instructions"] = instructions

    if text_format is not None:
        request_params["text"] = text_format

    if max_tokens is not None:
        request_params["max_output_tokens"] = max_tokens

    if temperature is not None:
        request_params["temperature"] = temperature

    if service_tier is not None:
        request_params["service_tier"] = service_tier

    validate_reasoning_level(
        model=model_version,
        level=reasoning_effort,
        levels_by_model=MODEL_REASONING_EFFORT_VALUES,
    )
    if (
        reasoning_effort is not None
        and model_version in MODELS_SUPPORTING_REASONING_EFFORT
    ):
        request_params["reasoning"] = {"effort": reasoning_effort}

    response = client.responses.create(**request_params)

    status = response.status
    if status == "failed":
        error_message = "Unknown error"
        if response.error:
            error_message = f"{response.error.code}: {response.error.message}"
        raise ValueError(f"OpenAI API request failed: {error_message}")

    if status == "cancelled":
        raise ValueError("OpenAI API request was cancelled.")

    if status == "incomplete":
        reason = "Unknown reason"
        if response.incomplete_details:
            reason = response.incomplete_details.reason
        if reason == "max_output_tokens":
            raise ValueError(
                "OpenAI API stopped generation because the max_tokens limit was reached. "
                "Please increase the max_tokens parameter to allow for a complete response."
            )
        raise ValueError(
            f"OpenAI API returned an incomplete response. Reason: {reason}"
        )

    if status not in ["completed", "in_progress", "queued"]:
        raise ValueError(f"OpenAI API returned unexpected status: {status}")

    output_text = response.output_text
    if not output_text:
        raise ValueError("OpenAI API returned no text content in response.")

    input_tokens, output_tokens = parse_responses_api_usage(
        getattr(response, "usage", None)
    )
    return output_text, input_tokens, output_tokens


def execute_openai_request(
    roboflow_api_key: Optional[str],
    platform_client: RoboflowPlatformClient,
    openai_api_key: str,
    instructions: Optional[str],
    input_content: List[dict],
    model_version: str,
    reasoning_effort: Optional[str],
    max_tokens: Optional[int],
    temperature: Optional[float],
    text_format: Optional[dict] = None,
    service_tier: Optional[str] = None,
) -> Tuple[str, Optional[int], Optional[int]]:
    """Execute a single OpenAI request, routing to direct or proxied mode.

    Requests are proxied through Roboflow when the OpenAI key is a Roboflow
    managed ``rf_key:`` key; otherwise the OpenAI API is called directly.

    Args:
        roboflow_api_key: Roboflow API key, required for proxied execution.
        openai_api_key: OpenAI API key or Roboflow-proxied ``rf_key:`` key.
        instructions: Optional system instructions.
        input_content: ``input`` entries of the Responses API payload.
        model_version: OpenAI model identifier.
        reasoning_effort: Reasoning effort for models that support it.
        max_tokens: Maximum number of output tokens.
        temperature: Sampling temperature.
        text_format: Optional structured-output ``text`` payload forwarded
            with the request.
        service_tier: OpenAI service tier, omitted from the request when ``None``.

    Returns:
        Tuple of the raw text output and the input/output token counts
        (``None`` when the provider omits usage data).
    """
    if openai_api_key.startswith(("rf_key:account", "rf_key:user:")):
        if not roboflow_api_key:
            raise ValueError(
                "Roboflow API key is required when using a Roboflow-managed OpenAI API key."
            )

        return _execute_proxied_openai_request(
            platform_client=platform_client,
            roboflow_api_key=roboflow_api_key,
            openai_api_key=openai_api_key,
            instructions=instructions,
            input_content=input_content,
            model_version=model_version,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            text_format=text_format,
            service_tier=service_tier,
        )
    else:
        return _execute_direct_openai_request(
            openai_api_key=openai_api_key,
            instructions=instructions,
            input_content=input_content,
            model_version=model_version,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            text_format=text_format,
            service_tier=service_tier,
        )


def prepare_unconstrained_prompt(
    base64_image: str,
    prompt: str,
    image_detail: str,
    **kwargs,
) -> dict:
    """Build a request forwarding the user's prompt without instructions.

    Args:
        base64_image: Base64-encoded JPEG image.
        prompt: Free-form user prompt.
        image_detail: Requested image detail level.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with an ``input`` key.
    """
    return {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                ],
            }
        ],
    }


def prepare_classification_prompt(
    base64_image: str,
    classes: List[str],
    image_detail: str,
    **kwargs,
) -> dict:
    """Build a single-label classification request.

    Args:
        base64_image: Base64-encoded JPEG image.
        classes: Class names the model may predict.
        image_detail: Requested image detail level.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``instructions`` and ``input`` keys.
    """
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
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                ],
            }
        ],
    }


def prepare_multi_label_classification_prompt(
    base64_image: str,
    classes: List[str],
    image_detail: str,
    **kwargs,
) -> dict:
    """Build a multi-label classification request.

    Args:
        base64_image: Base64-encoded JPEG image.
        classes: Class names the model may predict.
        image_detail: Requested image detail level.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``instructions`` and ``input`` keys.
    """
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
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                ],
            }
        ],
    }


def prepare_vqa_prompt(
    base64_image: str,
    prompt: str,
    image_detail: str,
    **kwargs,
) -> dict:
    """Build a visual-question-answering request.

    Args:
        base64_image: Base64-encoded JPEG image.
        prompt: Question to be answered.
        image_detail: Requested image detail level.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``instructions`` and ``input`` keys.
    """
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
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                ],
            }
        ],
    }


def prepare_ocr_prompt(
    base64_image: str,
    image_detail: str,
    **kwargs,
) -> dict:
    """Build an OCR request returning recognised text as paragraphs.

    Args:
        base64_image: Base64-encoded JPEG image.
        image_detail: Requested image detail level.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``instructions`` and ``input`` keys.
    """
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
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                ],
            }
        ],
    }


def prepare_caption_prompt(
    base64_image: str,
    image_detail: str,
    short_description: bool,
    **kwargs,
) -> dict:
    """Build an image captioning request.

    Args:
        base64_image: Base64-encoded JPEG image.
        image_detail: Requested image detail level.
        short_description: Whether to request a short caption instead of an
            extensive one.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``instructions`` and ``input`` keys.
    """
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
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                ],
            }
        ],
    }


def prepare_structured_answering_prompt(
    base64_image: str,
    output_structure: Dict[str, str],
    image_detail: str,
    **kwargs,
) -> dict:
    """Build a structured-answering request producing user-defined JSON.

    Args:
        base64_image: Base64-encoded JPEG image.
        output_structure: Mapping of output field names to descriptions of
            the values the model should generate.
        image_detail: Requested image detail level.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``instructions`` and ``input`` keys.
    """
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
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                ],
            }
        ],
    }


def prepare_object_detection_prompt(
    base64_image: str,
    classes: List[str],
    image_width: int,
    image_height: int,
    model_version: str = "",
    output_classes: Optional[List[str]] = None,
    **kwargs,
) -> dict:
    """Build the detection request using the model's preferred prompt style.

    All styles share the same preprocessing (max-edge downscale, lossless
    PNG); they differ only in the coordinate contract and whether structured
    outputs are enforced:

    - structured-absolute: absolute pixel ``box_2d`` entries wrapped in a
      ``{"detections": [...]}`` object enforced via a JSON schema in the
      returned ``text`` key,
    - plain-absolute: a bare JSON list of absolute pixel ``box_2d`` entries,
    - normalized-legacy: the v4-style ``{"detections": [{"x_min": ...}]}``
      dict with coordinates normalized to 0.0-1.0.

    Args:
        base64_image: Base64-encoded PNG of the (possibly downscaled) image.
        classes: Visual prompts describing the classes to detect.
        image_width: Width of the encoded image in pixels.
        image_height: Height of the encoded image in pixels.
        model_version: OpenAI model identifier used to resolve the style.
        output_classes: Optional stable labels paired by position with ``classes``.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with an ``input`` key and, depending on the style,
        ``instructions`` and a structured-output ``text`` key.
    """
    serialised_classes, descriptions = serialise_detection_classes(
        classes, output_classes
    )
    style = get_detection_prompt_style(model_version)
    if style == NORMALIZED_LEGACY_STYLE:
        return {
            "instructions": NORMALIZED_OBJECT_DETECTION_INSTRUCTIONS,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "List of all classes to be recognised by model: "
                                f"{serialised_classes}{descriptions}"
                            ),
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{base64_image}",
                        },
                    ],
                }
            ],
        }
    if style == STRUCTURED_ABSOLUTE_STYLE:
        prompt_text = (
            STRUCTURED_OBJECT_DETECTION_PROMPT_TEMPLATE.format(
                width=image_width,
                height=image_height,
                class_list=serialised_classes,
            )
            + descriptions
        )
    else:
        resolved_output_classes = validate_output_classes(classes, output_classes)
        if resolved_output_classes is None:
            raise ValueError("`classes` must be provided for object-detection")
        prompt_text = (
            build_object_detection_prompt(
                box_format=ABSOLUTE_BOX_FORMAT,
                classes=resolved_output_classes,
                upload_width=image_width,
                upload_height=image_height,
            )
            + descriptions
        )
    prompt: dict = {
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{base64_image}",
                    },
                    {"type": "input_text", "text": prompt_text},
                ],
            }
        ],
    }
    if style == STRUCTURED_ABSOLUTE_STYLE:
        prompt["text"] = (
            STRUCTURED_OBJECT_DETECTION_OUTPUT_FORMAT
            if output_classes is None
            else constrain_output_labels(
                STRUCTURED_OBJECT_DETECTION_OUTPUT_FORMAT, output_classes
            )
        )
    return prompt


def prepare_instance_segmentation_prompt(
    base64_image: str,
    classes: List[str],
    image_width: int,
    image_height: int,
    image_detail: str,
    output_classes: Optional[List[str]] = None,
    **kwargs,
) -> dict:
    """Build the instance-segmentation request.

    One contract for every model: the shared absolute-pixel polygon prompt
    (``build_instance_segmentation_prompt``) with the ``{"segmentations":
    [...]}`` wrapper enforced via structured outputs. The image is the
    original-resolution JPEG, so the prompted frame is the original frame.

    Args:
        base64_image: Base64-encoded JPEG of the original image.
        classes: Visual prompts describing the classes to segment.
        image_width: Width of the encoded image in pixels.
        image_height: Height of the encoded image in pixels.
        image_detail: Requested image detail level.
        output_classes: Optional stable labels paired by position with ``classes``.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``input`` and structured-output ``text`` keys.
    """
    resolved_output_classes = validate_output_classes(classes, output_classes)
    if resolved_output_classes is None:
        raise ValueError("`classes` must be provided for instance-segmentation")
    _, descriptions = serialise_detection_classes(classes, output_classes)
    prompt_text = (
        build_instance_segmentation_prompt(
            classes=resolved_output_classes,
            upload_width=image_width,
            upload_height=image_height,
        )
        + descriptions
    )
    return {
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                    {"type": "input_text", "text": prompt_text},
                ],
            }
        ],
        "text": (
            STRUCTURED_INSTANCE_SEGMENTATION_OUTPUT_FORMAT
            if output_classes is None
            else constrain_output_labels(
                STRUCTURED_INSTANCE_SEGMENTATION_OUTPUT_FORMAT, output_classes
            )
        ),
    }


def prepare_keypoint_detection_prompt(
    base64_image: str,
    keypoint_skeletons: Dict[str, KeypointSkeleton],
    image_width: int,
    image_height: int,
    image_detail: str,
    **kwargs,
) -> dict:
    """Build the keypoint request, whose answer strict structured outputs constrain.

    One contract for every model: absolute pixel coordinates of the uploaded
    image, which is the original-resolution JPEG, as for segmentation.

    Args:
        base64_image: Base64-encoded JPEG of the original image.
        keypoint_skeletons: The skeleton of each class to detect, as
            ``resolve_keypoint_skeletons`` returns them.
        image_width: Width of the encoded image in pixels.
        image_height: Height of the encoded image in pixels.
        image_detail: Requested image detail level.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``input`` and structured-output ``text`` keys.

    Raises:
        ValueError: If no skeleton is given.
    """
    if not keypoint_skeletons:
        raise ValueError("Keypoint detection requires the skeleton of each class")

    prompt_text = build_keypoint_detection_prompt(
        keypoint_skeletons,
        coordinates=ABSOLUTE_XY,
        upload_width=image_width,
        upload_height=image_height,
    )

    return {
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": image_detail,
                    },
                    {"type": "input_text", "text": prompt_text},
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "keypoints",
                "strict": True,
                "schema": build_absolute_keypoint_json_schema(keypoint_skeletons),
            }
        },
    }


def prepare_oriented_object_detection_prompt(
    base64_image: str,
    classes: List[str],
    image_width: int,
    image_height: int,
    image_detail: str,
    class_heading: Dict[str, bool],
    output_classes: Optional[List[str]] = None,
    **kwargs,
) -> dict:
    """Build the oriented-object-detection request.

    One contract for every model: the shared absolute-pixel rectangle prompt
    (``build_oriented_detection_prompt``) with the ``{"oriented_detections":
    [...]}`` wrapper enforced via structured outputs, and ``label`` constrained
    to the output labels. The image is the downscaled lossless PNG the
    detection task uploads, so the prompted frame is the encoded frame.

    Args:
        base64_image: Base64-encoded PNG of the (possibly downscaled) image.
        classes: Visual prompts describing the classes to detect.
        image_width: Width of the encoded image in pixels.
        image_height: Height of the encoded image in pixels.
        image_detail: Requested image detail level.
        class_heading: Whether each output label has a front, as
            ``resolve_class_heading`` returns it.
        output_classes: Optional stable labels paired by position with ``classes``.
        **kwargs: Ignored builder arguments shared across task types.

    Returns:
        Request payload with ``input`` and structured-output ``text`` keys.
    """
    resolved_output_classes = validate_output_classes(classes, output_classes)
    if resolved_output_classes is None:
        raise ValueError("`classes` must be provided for oriented-object-detection")
    _, descriptions = serialise_detection_classes(classes, output_classes)
    prompt_text = (
        build_oriented_detection_prompt(
            resolved_output_classes,
            class_heading=class_heading,
            upload_width=image_width,
            upload_height=image_height,
        )
        + descriptions
    )
    return {
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{base64_image}",
                        "detail": image_detail,
                    },
                    {"type": "input_text", "text": prompt_text},
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "oriented_detections",
                "strict": True,
                "schema": build_oriented_json_schema(resolved_output_classes),
            }
        },
    }


def _get_openai_client(api_key: str):
    client = _openai_client_cache.get(api_key)
    if client is None:
        client = OpenAI(api_key=api_key)
        _openai_client_cache[api_key] = client
    return client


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
    ORIENTED_OBJECT_DETECTION_TASK: prepare_oriented_object_detection_prompt,
    INSTANCE_SEGMENTATION_TASK: prepare_instance_segmentation_prompt,
    KEYPOINT_DETECTION_TASK: prepare_keypoint_detection_prompt,
}

_openai_client_cache = {}
