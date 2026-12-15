from __future__ import annotations

import hashlib

from fastapi import Request, Response
from starlette.requests import ClientDisconnect

from inference_model_manager.hash_namespacing import namespace_client_hash_ids
from inference_server.errors import error_response
from inference_server.framework.entities import CommonRequestParams, InputParseError
from inference_server.framework.input_parsers import (
    extract_images_and_params,
    fetch_images_from_urls,
)
from inference_server.framework.input_parsers.image_check import looks_like_image
from inference_server.framework.input_parsers.image_limits import too_many_images


async def parse_interactive_instance_segmentation_input(
    request: Request, common: CommonRequestParams
) -> dict:
    image_urls = [
        u
        for u in request.query_params.getlist("image")
        if u.startswith(("http://", "https://"))
    ]

    extra_params: dict = {}
    if image_urls:
        images, err = await fetch_images_from_urls(image_urls)
        if err is not None:
            raise InputParseError(err)
    else:
        try:
            images, body_params, err = await extract_images_and_params(
                request, require_image=False
            )
        except ClientDisconnect:
            raise InputParseError(Response(status_code=499))
        if err is not None:
            raise InputParseError(err)
        extra_params.update(body_params)

    merged = dict(common.extra)
    merged.update(extra_params)

    if not images and not merged.get("image_hashes"):
        raise InputParseError(
            error_response(400, "EMPTY_BODY", "no image data provided")
        )

    for i, img in enumerate(images):
        if not looks_like_image(img):
            raise InputParseError(
                error_response(
                    415,
                    "UNSUPPORTED_FORMAT",
                    f"image[{i}] is not a recognized image format",
                )
            )

    client_hashes = merged.get("image_hashes")
    if client_hashes is not None and not (
        isinstance(client_hashes, str)
        or (
            isinstance(client_hashes, list)
            and all(isinstance(h, str) for h in client_hashes)
        )
    ):
        raise InputParseError(
            error_response(
                400,
                "INVALID_IMAGE_HASHES",
                "'image_hashes' must be a string or a list of strings",
            )
        )
    if isinstance(client_hashes, list):
        limit_error = too_many_images(len(client_hashes))
        if limit_error is not None:
            raise InputParseError(limit_error)
    if client_hashes is None and images:
        client_hashes = [hashlib.sha256(img).hexdigest() for img in images]

    if client_hashes is not None:
        merged["image_hashes"] = namespace_client_hash_ids(
            client_hashes, common.api_key
        )

    return {"images": images, "params": merged}
