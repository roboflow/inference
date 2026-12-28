from __future__ import annotations

from typing import Any

from inference_server.framework.entities import ServerHooks
from inference_server.framework.fanout import gather_bounded

_PER_IMAGE_PROMPTS = ("point_coordinates", "point_labels", "boxes", "mask_input")


def _per_image_params(params: dict, count: int) -> list[dict]:
    hashes = params.get("image_hashes")
    per_call_params = []
    for i in range(count):
        call_params = dict(params)
        if hashes is not None:
            call_params["image_hashes"] = [hashes[i]]
        for key in _PER_IMAGE_PROMPTS:
            value = params.get(key)
            if isinstance(value, list) and len(value) == count:
                call_params[key] = [value[i]]
        per_call_params.append(call_params)
    return per_call_params


async def handle_interactive_instance_segmentation(
    action: str,
    input_data: dict,
    proxy: Any,
    hooks: ServerHooks,
):
    images: list[bytes] = input_data["images"]
    params: dict = input_data["params"]
    common = hooks.common
    dispatch_action = action if action and action != "infer" else None

    if not images:
        return await proxy.infer(
            model_id=common.model_id,
            image=b"",
            action=dispatch_action,
            params=params,
            request=hooks.request,
        )

    if len(images) == 1:
        return await proxy.infer(
            model_id=common.model_id,
            image=images[0],
            action=dispatch_action,
            params=params,
            request=hooks.request,
        )

    hashes = params.get("image_hashes")
    if hashes is not None and not (
        isinstance(hashes, list) and len(hashes) == len(images)
    ):
        raise ValueError("image_hashes count must match the number of images")

    return await gather_bounded(
        *(
            proxy.infer(
                model_id=common.model_id,
                image=img,
                action=dispatch_action,
                params=call_params,
                request=hooks.request,
            )
            for img, call_params in zip(images, _per_image_params(params, len(images)))
        )
    )
