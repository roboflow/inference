from __future__ import annotations

import math
from typing import Any, Optional

from inference_server.framework.entities import ServerHooks
from inference_server.framework.fanout import gather_bounded


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _flatten(embedding) -> list[float]:
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    while isinstance(embedding, list) and len(embedding) == 1 and isinstance(embedding[0], list):
        embedding = embedding[0]
    return embedding


def _image_vectors(result: Any) -> Any:
    """Return the vectors of an `embed_images` result.

    Models that describe their embedding space, such as the pretrained image
    embedding models, return the vectors with their `embedding_info`.
    """
    if isinstance(result, dict) and "embeddings" in result:
        vectors = result["embeddings"]

        return vectors

    return result


async def _embed_image(
    proxy, common, hooks, image: bytes, *, params: Optional[dict] = None
):
    result = await proxy.infer(
        model_id=common.model_id,
        image=image,
        action="embed_images",
        params=params or {},
        request=hooks.request,
    )

    return result


async def _embed_texts(proxy, common, hooks, texts: list[str]):
    return await proxy.infer(
        model_id=common.model_id,
        image=None,
        action="embed_text",
        params={"texts": texts},
        request=hooks.request,
    )


async def handle_embeddings(
    action: str,
    input_data: dict,
    proxy: Any,
    hooks: ServerHooks,
):
    """Embed images or texts, or compare them, for the native embedding routes.

    Args:
        action: `embed_images`, `embed_text` or `compare`.
        input_data: Parsed request images and params.
        proxy: Model manager gateway.
        hooks: The request and its common parameters.

    Returns:
        One `embed_images` result per image (a single one for one image), the
        text embeddings, or a `roboflow-comparison-v1` result.
    """
    images: list[bytes] = input_data["images"]
    params: dict = input_data["params"]
    common = hooks.common

    if action == "embed_images":
        if len(images) == 1:
            prediction = await _embed_image(
                proxy, common, hooks, images[0], params=params
            )

            return prediction

        predictions = await gather_bounded(
            *(
                _embed_image(proxy, common, hooks, img, params=params)
                for img in images
            )
        )

        return predictions

    if action == "embed_text":
        return await _embed_texts(proxy, common, hooks, params["texts"])

    subject_text = params.get("subject_text")
    prompt_texts = params.get("prompt_texts") or []
    if isinstance(prompt_texts, str):
        prompt_texts = [prompt_texts]

    if subject_text:
        subject_emb = _flatten(await _embed_texts(proxy, common, hooks, [subject_text]))
        prompt_images = images
    else:
        subject_result = await _embed_image(proxy, common, hooks, images[0])
        subject_emb = _flatten(_image_vectors(subject_result))
        prompt_images = images[1:]

    prompt_embs = []
    if prompt_images:
        prompt_embs.extend(
            _flatten(_image_vectors(e))
            for e in await gather_bounded(
                *(_embed_image(proxy, common, hooks, img) for img in prompt_images)
            )
        )
    if prompt_texts:
        text_embs = await _embed_texts(proxy, common, hooks, prompt_texts)
        if hasattr(text_embs, "tolist"):
            text_embs = text_embs.tolist()
        prompt_embs.extend(_flatten([e]) for e in text_embs)

    return {
        "type": "roboflow-comparison-v1",
        "similarity": [_cosine(subject_emb, p) for p in prompt_embs],
    }
