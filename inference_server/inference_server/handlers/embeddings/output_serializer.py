from __future__ import annotations

from typing import Any

from fastapi import Response

from inference_model_manager.serializers_typed import (
    serialize_embeddings,
    serialize_image_embeddings,
)
from inference_server.framework.entities import CommonRequestParams
from inference_server.serializers import serialize_json


def _serialize_embedding_prediction(prediction: Any) -> dict:
    # Models that describe their embedding space, such as the pretrained image
    # embedding models, answer as their model-manager action declares.
    if isinstance(prediction, dict) and "embedding_info" in prediction:
        typed = serialize_image_embeddings(prediction, None)

        return typed

    typed = serialize_embeddings(prediction, None)

    return typed


def serialize_embeddings_response(prediction: Any, common: CommonRequestParams) -> Response:
    if isinstance(prediction, dict) and prediction.get("type") == "roboflow-comparison-v1":
        typed = [prediction]
    else:
        items = prediction if isinstance(prediction, list) else [prediction]
        typed = [_serialize_embedding_prediction(prediction=p) for p in items]
    envelope = {
        "type": "roboflow-inference-server-response-v1",
        "model_info": {"model_id": common.model_id, "task": "embedding"},
        "usage": {},
        "predictions": typed,
    }
    return Response(
        content=serialize_json(envelope),
        media_type="application/json",
    )
