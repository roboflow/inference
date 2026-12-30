"""Request helpers shared by Google Gemma and xAI.

The blocks own their model tables and request loops::

    google_gemma@v4 (OpenRouterBlockBase, the request loop of openrouter@v3)
      model label ──▶ OpenRouter slug; openrouter@v3 task messages
      api_key rf_key:* ─▶ platform proxy;  sk-or-.. ─▶ OpenRouter directly
      answer ──▶ decode_vlm_output(named_normalized) ──▶ predictions

    spacexai@v3 (xAI Responses API)
      task ──▶ JPEG, detail "auto"
      object-detection ──▶ lossless PNG at full size, detail "high", image first
      api_key rf_key:* ─▶ platform_client.post("apiproxy/xai", payload)
      xAI key          ─▶ OpenAI(base_url=xai_base_url).responses.create(store=False)
      a direct error naming the reasoning config ─▶ retried once without it, as V1
      answer ──▶ decode_vlm_output(xyxy_percent) ──▶ predictions

Differences from V1:

* A failed request raises ``ChatRequestError`` with the keys scrubbed and no
  chained exception. V1 raised the vendor's exception, whose text may contain
  the key.
* ``max_concurrent_requests`` must be at least 1; the host supplies the default.
  After a failure, requests not yet started are skipped.
* ``inference_id`` is a hex UUID, as in every V2 block; V1 used the dashed form.
* Predictions are native V2 carriers; see ``decoding``.
"""

import base64
import json
import logging
from typing import Any, Dict, List, Mapping, Optional
import cv2

# spacexai/v3.py calls compatible_vendors.OpenAI at call time; tests patch it here.
from openai import OpenAI  # noqa: F401
from roboflow_workflows.v2.blocks.models.vision_language_models.chat import (
    ChatAnswer,
    ChatPrompt,
    ChatRequestError,
    EncodedImage,
    encode_image,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.decoding import (
    build_object_detection_prompt,
)
from roboflow_workflows.v2.blocks.models.vision_language_models._shared.openai import (
    CAPTION_INSTRUCTIONS,
    CLASS_LIST_TEXT,
    CLASSIFICATION_INSTRUCTIONS,
    MULTI_LABEL_INSTRUCTIONS,
    OCR_INSTRUCTIONS,
    STRUCTURED_ANSWERING_INSTRUCTIONS,
    VQA_INSTRUCTIONS,
    read_responses_answer,
    responses_fields,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.openrouter.v3 import (
    DETECTION_TASK,
)
from roboflow_workflows.v2.data.image import ImageData

logger = logging.getLogger(__name__)

XAI_DETECTION_BOX_FORMAT = "xyxy_percent"

XAI_PNG_COMPRESSION = 9

_XAI_REASONING_REJECTION_MARKERS = (
    "unsupported",
    "not supported",
    "unknown",
    "invalid",
)


def model_slug(label: str, *, models: Mapping[str, str]) -> str:
    """Return the provider slug of a model label, as V1 maps it.

    Args:
        label: The label chosen in ``model_version``.
        models: Label to slug table of the block.

    Returns:
        The slug.

    Raises:
        ValueError: When the model label is unknown.
    """
    slug = models.get(label)
    if slug is None:
        raise ValueError(
            f"Invalid model name: '{label}'. Please use one of {list(models)}."
        )

    return slug


def xai_task_request(
    task_type: str,
    *,
    image: ImageData,
    prompt: Optional[str],
    output_structure: Optional[Dict[str, str]],
    classes: Optional[List[str]],
) -> Dict[str, Any]:
    """Build V1 spacexai@v3's Responses API ``input`` and ``instructions``.

    Object detection uploads a lossless PNG at full size with ``detail``
    ``"high"`` and the image before the percent-box prompt. Every other task
    uploads a JPEG with ``detail`` ``"auto"`` and V1's OpenAI instructions.

    Args:
        task_type: One of ``OPENROUTER_TASKS`` (the same nine tasks).
        image: The image to ask about.
        prompt: Prompt or question.
        output_structure: Fields of a structured answer.
        classes: Class names.

    Returns:
        ``{"input": [...]}``, with ``"instructions"`` when the task has them.

    Raises:
        ValueError: On an unknown task.
    """
    if task_type == DETECTION_TASK:
        text = build_object_detection_prompt(XAI_DETECTION_BOX_FORMAT, classes=classes)
        chat_prompt = ChatPrompt(None, text, image_first=True)
        fields = responses_fields(chat_prompt, lossless_png(image), detail="high")
        return fields

    class_text = CLASS_LIST_TEXT.format(class_list=", ".join(classes or []))
    prompts = {
        "unconstrained": lambda: ChatPrompt(None, prompt),
        "ocr": lambda: ChatPrompt(OCR_INSTRUCTIONS, None),
        "visual-question-answering": lambda: ChatPrompt(
            VQA_INSTRUCTIONS, f"Question: {prompt}"
        ),
        "caption": lambda: ChatPrompt(
            CAPTION_INSTRUCTIONS.format(length="short"), None
        ),
        "detailed-caption": lambda: ChatPrompt(
            CAPTION_INSTRUCTIONS.format(length="extensive"), None
        ),
        "classification": lambda: ChatPrompt(CLASSIFICATION_INSTRUCTIONS, class_text),
        "multi-label-classification": lambda: ChatPrompt(
            MULTI_LABEL_INSTRUCTIONS, class_text
        ),
        "structured-answering": lambda: ChatPrompt(
            STRUCTURED_ANSWERING_INSTRUCTIONS,
            "Specification of requirements regarding output fields: \n"
            + json.dumps(output_structure, indent=4),
        ),
    }
    if task_type not in prompts:
        raise ValueError(f"Task type: {task_type} not supported.")

    fields = responses_fields(prompts[task_type](), encode_image(image), detail="auto")

    return fields


def lossless_png(image: ImageData) -> EncodedImage:
    """Encode an image as V1 spacexai@v3 uploads detections: PNG, level 9.

    ``chat.encode_image`` writes PNG at OpenCV's default level, which V1
    spacexai@v3 avoided; the pixels are the same, the file is smaller.

    Args:
        image: RGB or single-channel image.

    Returns:
        The encoded image at its own size.

    Raises:
        ValueError: When OpenCV cannot encode the image.
    """
    pixels = image.to_numpy_bgr()
    encoded, data = cv2.imencode(
        ".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, XAI_PNG_COMPRESSION]
    )
    if not encoded:
        raise ValueError(f"OpenCV could not encode an image of shape {pixels.shape}")

    height, width = pixels.shape[:2]
    upload = EncodedImage(
        base64=base64.b64encode(data.tobytes()).decode("ascii"),
        media_type="image/png",
        size_wh=(width, height),
    )

    return upload


def read_xai_answer(data: Dict[str, Any]) -> ChatAnswer:
    """Read an xAI Responses API result with V1 spacexai@v3's messages.

    V1's xAI reader is V1's OpenAI reader with "xAI API" in its messages, so
    this reuses ``read_responses_answer`` and renames the API.

    Args:
        data: The response as a JSON dictionary.

    Returns:
        The concatenated ``output_text`` parts and token usage.

    Raises:
        ChatRequestError: On unexpected stops or missing text in a complete response.
    """
    try:
        answer = read_responses_answer(data)
    except ChatRequestError as error:
        message = str(error).replace("OpenAI API", "xAI API", 1)
    else:
        return answer

    raise ChatRequestError(message)


def rejects_reasoning(error: Exception) -> bool:
    """Whether an xAI error rejected the request's reasoning config (V1 rule).

    Args:
        error: The direct request's exception.

    Returns:
        ``True`` when a 4xx message names ``reasoning`` and a rejection marker.
    """
    status = getattr(error, "status_code", None)
    if not isinstance(status, int) or not 400 <= status < 500:
        return False

    message = str(error).lower()
    rejected = "reasoning" in message and any(
        marker in message for marker in _XAI_REASONING_REJECTION_MARKERS
    )

    return rejected
