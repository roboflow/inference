"""Multipart form image extraction (one or more images + scalar fields)."""

from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import Request, Response
from starlette.exceptions import HTTPException

try:
    from python_multipart.exceptions import MultipartParseError
except ImportError:
    from multipart.exceptions import MultipartParseError

from inference_server.errors import error_response
from inference_server.framework.input_parsers.image_limits import too_many_images

logger = logging.getLogger(__name__)


async def extract_multipart(
    request: Request,
) -> tuple[list[bytes], dict, Optional[Response]]:
    """Read multipart form. Returns (images, extra_params, error_response_or_None).

    Recognized fields:
      - `image` (file part, repeated for batch) — collected into images list
      - `inputs` (string, JSON object) — merged into extra_params; text that
        is not valid JSON is logged and ignored, valid JSON that is not an
        object returns a 400
      - any other string field — added to extra_params; a repeated field
        becomes a list of its values

    A body that is not valid multipart form data returns a 400, and more
    `image` parts than the image limit returns the limit error. A body over
    the size limit raises `PayloadTooLargeError`.
    """
    try:
        form = await request.form()
    except (HTTPException, MultipartParseError):
        return (
            [],
            {},
            error_response(
                400,
                "INVALID_MULTIPART",
                "request body is not valid multipart form data",
            ),
        )
    images: list[bytes] = []
    extra_params: dict = {}
    text_values: dict[str, list[str]] = {}
    for key, value in form.multi_items():
        if key == "image":
            # Checked before the read so an over-long part list is refused
            # without buffering every part.
            limit_error = too_many_images(len(images) + 1)
            if limit_error is not None:
                return [], {}, limit_error
            images.append(await value.read())
        elif key == "inputs" and isinstance(value, str):
            try:
                inputs = json.loads(value)
            except json.JSONDecodeError:
                logger.warning("multipart: invalid JSON in 'inputs' form field")
                continue
            if not isinstance(inputs, dict):
                return (
                    [],
                    {},
                    error_response(400, "INVALID_INPUTS", "'inputs' must be an object"),
                )
            extra_params.update(inputs)
        elif isinstance(value, str):
            repeated = text_values.setdefault(key, [])
            repeated.append(value)
            extra_params[key] = repeated[0] if len(repeated) == 1 else list(repeated)
    # Zero image parts is legal at this layer: params-only requests carry
    # inputs without a payload. Each handler-family parser enforces its own
    # image requirement.
    return images, extra_params, None
