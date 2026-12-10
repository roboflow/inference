"""Google Gemini Segmentation Map workflow block (v1).

Gemini's image models, such as Nano Banana 3, can answer with an image. This
block sends one request per class and reads each image that comes back as an
instance map with the decoder in ``decoder.py``: black is the background, and
each other color one instance, which becomes one RLE mask.

The block sends no instructions of its own: the prompt is an input, with a
``{class_name}`` placeholder filled once per class.
"""

import base64
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type, Union
from uuid import uuid4

import cv2
import numpy as np
import requests
import supervision as sv
from PIL import Image
from pycocotools import mask as mask_utils
from pydantic import ConfigDict, Field, field_validator
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.token_usage import (
    TOKEN_OUTPUT_DEFINITIONS,
    as_optional_int,
    parse_gemini_usage_metadata,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
    run_in_parallel,
    scale_dimensions_to_max_edge,
)
from roboflow_workflows.core_steps.common.vlm_decoding.tensor_native import (
    to_tensor_native_predictions,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini_segmentation_map.decoder import (
    decode_instance_masks,
)
from roboflow_workflows.execution_engine.constants import (
    DETECTION_ID_KEY,
    IMAGE_DIMENSIONS_KEY,
    INFERENCE_ID_KEY,
    PREDICTION_TYPE_KEY,
    RLE_MASK_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    IMAGE_KIND,
    INFERENCE_ID_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    INTEGER_KIND,
    LIST_OF_VALUES_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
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
from roboflow_workflows.prototypes.platform_errors import (
    RoboflowAPIConnectionError,
    RoboflowAPIUnsuccessfulRequestError,
)
from roboflow_workflows.utils.images import encode_image_to_jpeg_bytes
from supervision.config import CLASS_NAME_DATA_FIELD

logger = get_logger(__name__)

CLASS_NAME_PLACEHOLDER = "{class_name}"
MODEL_VERSION_METADATA = {"gemini-nano-banana-3": {"name": "Nano Banana 3"}}
MODEL_PROVIDER = "google"

PROXY_ENDPOINT = "apiproxy/gemini"
GOOGLE_GENERATE_CONTENT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
# Keys of the Roboflow-managed path, the ones google_gemini sends to the proxy.
MANAGED_KEY_PREFIXES = ("rf_key:account", "rf_key:user:")
# A drawing takes longer than a text answer, so Google gets 300 seconds, not the
# 120 the text-answering Gemini blocks wait.
DIRECT_REQUEST_TIMEOUT_SECONDS = 300

# An answer with neither a drawing nor a reply in words gets this many tries.
ATTEMPTS = 2
# A request that fails on its way gets one more try when Google or the proxy
# answers with one of these, or with no answer at all. Failing the step at once
# would make a caller retry the whole image, asking again for the classes
# already drawn and billed. A 504 gets none: it already waited out a timeout.
RETRIED_HTTP_STATUSES = (500, 502, 503)
# Finish reasons of an answer the model ended on its own.
NORMAL_FINISH_REASONS = (None, "STOP", "FINISH_REASON_UNSPECIFIED")
# Requests one image sends at the same time; a class past it waits for a free one.
MAX_PARALLEL_CLASSES = 10
# The longest side of the image sent. The model sees no finer detail than the
# 2K drawing it answers with, so a bigger image only makes the request heavier.
MAX_SENT_SIDE = 2048
SENT_JPEG_QUALITY = 95
# The decoder finds the colors of a drawing scaled to this longest side, then
# draws each instance's mask at the drawing's own size.
DECODER_WORKING_SIDE = 1024
PREDICTION_TYPE = "rle-instance-segmentation"

LONG_DESCRIPTION = f"""
Segment instances with a Gemini image model, such as Nano Banana 3, that answers
with a drawing.

For each class in `classes`, the block sends the image and `prompt`, with every
`{CLASS_NAME_PLACEHOLDER}` in the prompt replaced by the class, in a request of
its own; one image's requests run in parallel.

The block reads the image an answer carries as an instance map: black is the
background, and each other color one instance. Each instance becomes a mask,
returned as RLE instance segmentation at the image's size. The block adds no
instructions of its own: `prompt` alone decides what the model is asked. The
model gives no score: every mask has confidence 1.0, and its `class_id` is the
position of its class in `classes`, a class listed twice being asked for and
counted once.

The block keeps the prompt and the model's words to itself: no output, error
message or log line of the block contains them.

### Answers without a drawing

* An answer in words, with no drawing, that the model ended normally gives that
class no masks. It is not an error.
* An answer with neither a drawing nor words (Google's content filter blocked
it, or the model stopped early) is asked for once more. If the second answer has
no drawing either, the class gets no masks and `error_status` is `True`; the
other classes keep theirs.
* A request that fails on its way (no answer, or a 500, 502 or 503 status) is
sent once more. Any other failure fails the step.

### Request settings

The image is sent as a JPEG, its longest side scaled down to at most
{MAX_SENT_SIDE} pixels. `image_size` sets the size of the drawing the model
answers with, `thinking_level` how much it reasons before drawing.

### Token usage

`input_tokens`, `output_tokens` and `image_output_tokens` add up all of an
image's requests, second tries included. Google prices drawn images apart from
text, so `output_tokens` counts the text and thinking tokens and
`image_output_tokens` the drawings'.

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


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Google Gemini Segmentation Map",
            "version": "v1",
            "short_description": "Segment instances with a Gemini image model that "
            "draws a segmentation map.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": [
                "Gemini",
                "Google",
                "Nano Banana",
                "segmentation",
                "LMM",
                "VLM",
            ],
            "ui_manifest": {
                "section": "model",
                "icon": "fa-brands fa-google",
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/google_gemini_segmentation_map@v1"]
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    classes: Union[Selector(kind=[LIST_OF_VALUES_KIND]), List[str]] = Field(
        description="Classes to segment. Each class is a request of its own, and "
        "its masks get the class's name.",
        examples=[["person", "car"], "$inputs.classes"],
    )
    prompt: Union[Selector(kind=[STRING_KIND]), str] = Field(
        description=f"Text sent with the image for each class, every "
        f"`{CLASS_NAME_PLACEHOLDER}` in it replaced by the class. It must "
        f"contain `{CLASS_NAME_PLACEHOLDER}`; the block checks when it runs.",
        examples=["$inputs.prompt"],
        json_schema_extra={"multiline": True},
    )
    model_version: Literal[tuple(MODEL_VERSION_METADATA)] = Field(
        default="gemini-nano-banana-3",
        description="Gemini image model that draws the segmentation maps.",
        examples=["gemini-nano-banana-3"],
        json_schema_extra={"values_metadata": MODEL_VERSION_METADATA},
    )
    image_size: Literal["1K", "2K"] = Field(
        default="2K",
        description="Size of the drawing the model answers with.",
        examples=["2K"],
    )
    thinking_level: Literal["minimal", "high"] = Field(
        default="high",
        description="How much the model reasons before it draws.",
        examples=["high"],
    )
    api_key: Union[
        Selector(kind=[STRING_KIND, SECRET_KIND, ROBOFLOW_MANAGED_KEY]), str
    ] = Field(
        default="rf_key:account",
        description="Your Google AI API key or 'rf_key:account' to use Roboflow's managed API key",
        examples=["rf_key:account", "xxx-xxx", "$inputs.google_api_key"],
        private=True,
    )

    @field_validator("classes")
    @classmethod
    def validate_classes(cls, value: Any) -> Any:
        if not is_workflow_selector(value):
            validate_class_names(value)

        return value

    # The prompt is checked only at run time: a validation error of the manifest
    # would quote the prompt it rejected.

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images"]

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            # RLE first: it is what the block emits. The dense kind lets steps
            # declared on it connect; they decode the masks when they need them.
            OutputDefinition(
                name="predictions",
                kind=[
                    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    INSTANCE_SEGMENTATION_PREDICTION_KIND,
                ],
            ),
            OutputDefinition(name="error_status", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="inference_id", kind=[INFERENCE_ID_KIND]),
            *TOKEN_OUTPUT_DEFINITIONS,
            OutputDefinition(name="image_output_tokens", kind=[INTEGER_KIND]),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.4.0,<2.0.0"

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        return [third_party_model(provider=MODEL_PROVIDER, model_id=self.model_version)]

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


def validate_class_names(classes: List[Any]) -> List[str]:
    """Check the classes a step segments and return their names.

    Args:
        classes (List[Any]): Classes given to the step, in order.

    Returns:
        List[str]: The class names, stripped, each one once, in their first
            order.

    Raises:
        ValueError: If ``classes`` is not a list, has no class, or has a blank
            one.
    """
    # A text would otherwise be read one letter at a time, a request per letter.
    if not isinstance(classes, (list, tuple)):
        raise ValueError("Google Gemini Segmentation Map needs its classes in a list")

    class_names = [str(class_name).strip() for class_name in classes]
    if not class_names or not all(class_names):
        raise ValueError(
            "Google Gemini Segmentation Map needs at least one class, and no blank one"
        )

    unique_class_names = list(dict.fromkeys(class_names))

    return unique_class_names


def validate_prompt_template(prompt: Any) -> None:
    """Check that a prompt names where each request's class goes.

    Args:
        prompt (Any): Prompt given to the step.

    Raises:
        ValueError: If the prompt is not text or lacks ``{class_name}``.
    """
    if not isinstance(prompt, str) or CLASS_NAME_PLACEHOLDER not in prompt:
        raise ValueError(
            f"Google Gemini Segmentation Map needs a prompt with "
            f"{CLASS_NAME_PLACEHOLDER} where the class goes"
        )


@dataclass
class _Usage:
    """Token counts; None where no answer reported one."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    image_output_tokens: Optional[int] = None

    def add(self, other: "_Usage") -> None:
        self.input_tokens = _add_counts(self.input_tokens, other.input_tokens)
        self.output_tokens = _add_counts(self.output_tokens, other.output_tokens)
        self.image_output_tokens = _add_counts(
            self.image_output_tokens, other.image_output_tokens
        )


@dataclass
class _Answer:
    """What one class's request came back with."""

    drawing: Optional[bytes]
    # Only whether the answer had words: the block keeps none of them.
    has_words: bool
    finish_reason: Optional[str]
    usage: _Usage = field(default_factory=_Usage)

    @property
    def replied_in_words(self) -> bool:
        return (
            self.drawing is None
            and self.has_words
            and self.finish_reason in NORMAL_FINISH_REASONS
        )


class GoogleGeminiSegmentationMapBlockV1(WorkflowBlock):
    """Segment instances with a Gemini image model that draws a segmentation map.

    Each class is a request of its own, an image's requests run in parallel, and
    each drawing becomes one RLE mask per instance. ``LONG_DESCRIPTION`` says which
    answers the block decodes and what it does with the others.
    """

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

    def run(
        self,
        images: Batch[WorkflowImageData],
        classes: List[str],
        prompt: str,
        model_version: str,
        image_size: str,
        thinking_level: str,
        api_key: str = "rf_key:account",
    ) -> BlockResult:
        """Segment the instances of every class in each image.

        Args:
            images (Batch[WorkflowImageData]): Images to segment.
            classes (List[str]): Classes to segment, a request each.
            prompt (str): Text sent with each image, with ``{class_name}`` where
                each request's class goes.
            model_version (str): Gemini image model that draws the maps.
            image_size (str): Size of the drawing the model answers with.
            thinking_level (str): How much the model reasons before it draws.
            api_key (str): A Google AI API key, or ``rf_key:account`` to send the
                requests through Roboflow's API.

        Returns:
            BlockResult: One result per image, with ``predictions`` (RLE instance
                segmentation), ``error_status``, ``inference_id`` and the token
                counts.

        Raises:
            ValueError: If ``classes`` has no class or a blank one, or ``prompt``
                lacks ``{class_name}``. The message does not quote the prompt.
            RoboflowAPIUnsuccessfulRequestError: If a request through Roboflow's
                API fails with a status that gets no retry, or fails twice.
            requests.exceptions.RequestException: If a request with a Google AI
                API key fails with a status that gets no retry, or fails twice.
        """
        class_names = validate_class_names(classes or [])
        validate_prompt_template(prompt)

        results = [
            self._segment(
                image,
                class_names=class_names,
                prompt=prompt,
                model_version=model_version,
                image_size=image_size,
                thinking_level=thinking_level,
                google_api_key=api_key,
            )
            for image in images
        ]

        return results

    def _segment(
        self,
        image: WorkflowImageData,
        *,
        class_names: List[str],
        prompt: str,
        model_version: str,
        image_size: str,
        thinking_level: str,
        google_api_key: str,
    ) -> Dict[str, Any]:
        image_part = _image_part(image.numpy_image)
        tasks = [
            partial(
                self._ask,
                _generate_content_request(
                    prompt.replace(CLASS_NAME_PLACEHOLDER, class_name),
                    image_part=image_part,
                    image_size=image_size,
                    thinking_level=thinking_level,
                ),
                model_version=model_version,
                google_api_key=google_api_key,
            )
            for class_name in class_names
        ]
        answers = run_in_parallel(
            tasks=tasks, max_workers=min(len(tasks), MAX_PARALLEL_CLASSES)
        )

        height, width = image.numpy_image.shape[:2]
        usage = _Usage()
        masks = []
        error_status = False
        # One drawing at a time, so only one drawing's masks are ever held at the
        # image's size.
        for class_id, (class_name, answer) in enumerate(zip(class_names, answers)):
            usage.add(answer.usage)
            if answer.drawing is not None:
                masks.extend(
                    (class_id, class_name, rle)
                    for rle in _instance_rles(
                        answer.drawing, height=height, width=width
                    )
                )
            elif not answer.replied_in_words:
                error_status = True
                logger.warning(
                    "Gemini drew nothing for class %r in %s tries (finish reason %s); "
                    "the image keeps its other classes",
                    class_name,
                    ATTEMPTS,
                    answer.finish_reason,
                )

        inference_id = str(uuid4())
        predictions = _build_predictions(
            masks,
            image=image,
            height=height,
            width=width,
            class_names=class_names,
            inference_id=inference_id,
        )

        return {
            "predictions": predictions,
            "error_status": error_status,
            "inference_id": inference_id,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "image_output_tokens": usage.image_output_tokens,
        }

    def _ask(
        self, request: dict, *, model_version: str, google_api_key: str
    ) -> _Answer:
        usage = _Usage()
        for _ in range(ATTEMPTS):
            response = self._send(
                request, model_version=model_version, google_api_key=google_api_key
            )
            usage.add(_parse_usage(response.get("usageMetadata")))
            answer = _read_answer(response)
            if answer.drawing is not None or answer.replied_in_words:
                break

        answer.usage = usage

        return answer

    def _send(self, request: dict, *, model_version: str, google_api_key: str) -> dict:
        if google_api_key.startswith(MANAGED_KEY_PREFIXES):
            send = partial(
                self._platform_client.post,
                endpoint=PROXY_ENDPOINT,
                api_key=self._api_key,
                payload={
                    "model": model_version,
                    "google_api_key": google_api_key,
                    **request,
                },
            )
        else:
            send = partial(
                _post_to_google,
                request,
                model_version=model_version,
                google_api_key=google_api_key,
            )

        response = _send_with_one_retry(send)

        return response


def _generate_content_request(
    prompt: str, *, image_part: dict, image_size: str, thinking_level: str
) -> dict:
    return {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}, image_part],
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"imageSize": image_size},
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }


def _image_part(image: np.ndarray) -> dict:
    height, width = image.shape[:2]
    sent_width, sent_height = scale_dimensions_to_max_edge(
        width=width, height=height, max_edge=MAX_SENT_SIDE
    )
    if (sent_width, sent_height) != (width, height):
        image = cv2.resize(
            image, (sent_width, sent_height), interpolation=cv2.INTER_AREA
        )

    jpeg = encode_image_to_jpeg_bytes(image, jpeg_quality=SENT_JPEG_QUALITY)
    data = base64.b64encode(jpeg).decode("ascii")
    image_part = {"inline_data": {"mime_type": "image/jpeg", "data": data}}

    return image_part


def _post_to_google(request: dict, *, model_version: str, google_api_key: str) -> dict:
    response = requests.post(
        GOOGLE_GENERATE_CONTENT_URL.format(model=model_version),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": google_api_key,
        },
        json=request,
        timeout=DIRECT_REQUEST_TIMEOUT_SECONDS,
    )
    # The key travels in a header, so the URL of an HTTPError carries none.
    response.raise_for_status()
    response_data = response.json()

    return response_data


def _send_with_one_retry(send: Callable[[], dict]) -> dict:
    try:
        response = send()
    except Exception as error:
        if not _failed_on_its_way(error):
            raise
        logger.warning(
            "The Gemini request failed (%s); sending it once more",
            _http_status(error) or "no answer",
        )
    else:
        return response

    # Outside the handler, so a second failure is not chained to the first.
    response = send()

    return response


def _failed_on_its_way(error: Exception) -> bool:
    """Whether a request got no answer, or one of the retried statuses."""
    if isinstance(error, requests.exceptions.Timeout):
        return False
    if isinstance(
        error, (RoboflowAPIConnectionError, requests.exceptions.ConnectionError)
    ):
        return True
    if not isinstance(
        error, (RoboflowAPIUnsuccessfulRequestError, requests.exceptions.HTTPError)
    ):
        return False

    status = _http_status(error)

    return status in RETRIED_HTTP_STATUSES


def _http_status(error: BaseException) -> Optional[int]:
    """The status of the HTTP answer behind a failed request, if one came back."""
    for candidate in (error, error.__cause__):
        status = getattr(getattr(candidate, "response", None), "status_code", None)
        if isinstance(status, int):
            return status

    return None


def _read_answer(response: dict) -> _Answer:
    """The drawing (image bytes or None), whether it had words, the finish reason."""
    candidates = response.get("candidates") or []
    if not candidates:
        block_reason = (response.get("promptFeedback") or {}).get("blockReason")
        blocked = _Answer(drawing=None, has_words=False, finish_reason=block_reason)

        return blocked

    candidate = candidates[0]
    # Thinking can come with drafts of its own; only the answer counts.
    parts = [
        part
        for part in (candidate.get("content") or {}).get("parts") or []
        if isinstance(part, dict) and not part.get("thought")
    ]
    has_words = any(
        isinstance(part.get("text"), str) and part["text"].strip() for part in parts
    )
    drawings = [
        inline_data
        for inline_data in (
            part.get("inlineData") or part.get("inline_data") for part in parts
        )
        if isinstance(inline_data, dict)
        and str(
            inline_data.get("mimeType") or inline_data.get("mime_type") or ""
        ).startswith("image/")
        and inline_data.get("data")
    ]
    drawing = base64.b64decode(drawings[-1]["data"]) if drawings else None

    answer = _Answer(
        drawing=drawing,
        has_words=has_words,
        finish_reason=candidate.get("finishReason"),
    )

    return answer


def _parse_usage(usage_metadata: Any) -> _Usage:
    input_tokens, output_tokens = parse_gemini_usage_metadata(usage_metadata)
    if not isinstance(usage_metadata, dict):
        text_usage = _Usage(input_tokens=input_tokens, output_tokens=output_tokens)

        return text_usage

    # The drawing is counted in candidatesTokenCount, by modality in the details.
    image_output_tokens = sum(
        as_optional_int(detail.get("tokenCount")) or 0
        for detail in usage_metadata.get("candidatesTokensDetails") or []
        if isinstance(detail, dict) and detail.get("modality") == "IMAGE"
    )
    if output_tokens is not None:
        output_tokens = max(output_tokens - image_output_tokens, 0)

    usage = _Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        image_output_tokens=image_output_tokens,
    )

    return usage


def _add_counts(first: Optional[int], second: Optional[int]) -> Optional[int]:
    if first is None:
        return second
    if second is None:
        return first

    return first + second


def _instance_rles(drawing: bytes, *, height: int, width: int) -> List[dict]:
    """One COCO RLE per instance of a drawing, at the image's size."""
    with Image.open(BytesIO(drawing)) as answer:
        colors = np.asarray(answer.convert("RGB"))
    instance_map, instances = decode_instance_masks(
        colors, bg_color=(0, 0, 0), max_working_side=DECODER_WORKING_SIDE
    )
    if not instances:
        return []

    if instance_map.shape != (height, width):
        instance_map = np.asarray(
            Image.fromarray(instance_map.astype(np.int32)).resize(
                (width, height), Image.Resampling.NEAREST
            )
        )

    rles = []
    for instance in instances:
        mask = instance_map == instance["id"]
        if not mask.any():
            continue
        rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("utf-8")
        rles.append(rle)

    return rles


def _build_predictions(
    masks: List[Tuple[int, str, dict]],
    *,
    image: WorkflowImageData,
    height: int,
    width: int,
    class_names: List[str],
    inference_id: str,
) -> Any:
    count = len(masks)
    xyxy = []
    for _, _, rle in masks:
        x, y, w, h = mask_utils.toBbox(rle)
        xyxy.append([x, y, x + w, y + h])

    data = {
        CLASS_NAME_DATA_FIELD: (
            np.array([class_name for _, class_name, _ in masks])
            if count
            else np.empty(0)
        ),
        IMAGE_DIMENSIONS_KEY: np.array([[height, width]] * count),
        INFERENCE_ID_KEY: np.array([inference_id] * count),
        DETECTION_ID_KEY: np.array([str(uuid4()) for _ in range(count)]),
        PREDICTION_TYPE_KEY: np.array([PREDICTION_TYPE] * count),
        RLE_MASK_KEY_IN_SV_DETECTIONS: np.array(
            [rle for _, _, rle in masks], dtype=object
        ),
    }
    detections = sv.Detections(
        xyxy=np.array(xyxy, dtype=float) if count else np.empty((0, 4)),
        # The model gives no score: every mask it draws is kept.
        confidence=np.ones(count) if count else np.empty(0),
        class_id=(
            np.array([class_id for class_id, _, _ in masks]).astype(int)
            if count
            else np.empty(0)
        ),
        mask=None,
        tracker_id=None,
        data=data,
    )
    if count == 0:
        # Per-row data is empty, so keep the frame size where
        # `empty_detections_with_image_metadata` keeps it.
        detections.metadata[IMAGE_DIMENSIONS_KEY] = [height, width]

    detections = attach_parents_coordinates_to_sv_detections(
        detections=detections, image=image
    )
    predictions = to_tensor_native_predictions(
        predictions=detections,
        image=image,
        classes=class_names,
        inference_id=inference_id,
    )

    return predictions
