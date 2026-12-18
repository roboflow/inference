from __future__ import annotations

from typing import Any

from fastapi import Request, Response
from starlette.requests import ClientDisconnect

from inference_server.errors import error_response
from inference_server.framework.entities import CommonRequestParams, InputParseError
from inference_server.framework.input_parsers import (
    extract_images_and_params,
    fetch_images_from_urls,
)
from inference_server.framework.input_parsers.image_check import looks_like_image
from inference_server.handlers.object_detection.input_parser import (
    parse_object_detection_input,
)


def _collect_classes(query_list: list[str], body_value: Any) -> list[str]:
    if query_list:
        return query_list
    if body_value is None:
        return []
    if isinstance(body_value, list):
        return [str(v) for v in body_value]
    return [str(body_value)]


async def parse_open_vocabulary_object_detection_input(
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
            images, body_params, err = await extract_images_and_params(request)
        except ClientDisconnect:
            raise InputParseError(Response(status_code=499))
        if err is not None:
            raise InputParseError(err)
        extra_params.update(body_params)

    if not images:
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

    classes = _collect_classes(
        request.query_params.getlist("classes"),
        extra_params.pop("classes", None),
    )
    if not classes:
        raise InputParseError(
            error_response(400, "MISSING_PARAM", "required param missing: classes")
        )

    merged = dict(common.extra)
    merged.pop("classes", None)
    merged.update(extra_params)
    merged["classes"] = classes
    common.extra["classes"] = classes
    return {"images": images, "params": merged}


def _is_url_reference(example: Any) -> bool:
    if not isinstance(example, dict):
        return False

    image = example.get("image")

    return isinstance(image, str) and image.startswith(("http://", "https://"))


async def parse_open_vocabulary_few_shot_input(
    request: Request, common: CommonRequestParams
) -> dict:
    input_data = await parse_object_detection_input(request, common)
    params = input_data["params"]
    examples = params.get("reference_examples")
    if not isinstance(examples, list):
        return input_data

    url_positions = [i for i, ex in enumerate(examples) if _is_url_reference(ex)]
    if not url_positions:
        return input_data

    fetched, err = await fetch_images_from_urls(
        [examples[i]["image"] for i in url_positions]
    )
    if err is not None:
        raise InputParseError(err)

    resolved = list(examples)
    for position, data in zip(url_positions, fetched):
        resolved[position] = {**examples[position], "image": data}
    params["reference_examples"] = resolved

    return input_data
