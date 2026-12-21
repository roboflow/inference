from __future__ import annotations

from typing import Any

from fastapi import Response

from inference_model_manager.serializers_typed import serialize_depth_compact
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_proxy import NO_CLASS_NAMES
from inference_server.serializers import serialize_json


def _serialize_one(prediction: Any, style: str) -> Any:
    proxy = NO_CLASS_NAMES
    return serialize_depth_compact(prediction, proxy)


def serialize_depth(prediction: Any, common: CommonRequestParams) -> Response:
    items = prediction if isinstance(prediction, list) else [prediction]
    style = common.response_style
    typed = [_serialize_one(p, style) for p in items]
    envelope = {
        "type": "roboflow-inference-server-response-v1",
        "model_info": {"model_id": common.model_id, "task": "depth-estimation"},
        "usage": {},
        "predictions": typed,
    }
    return Response(
        content=serialize_json(envelope),
        media_type="application/json",
    )
