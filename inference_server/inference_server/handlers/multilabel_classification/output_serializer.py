from __future__ import annotations

from typing import Any

from fastapi import Response

from inference_model_manager.serializers_typed import (
    serialize_multilabel_classification_compact,
)
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_proxy import (
    ModelProxy,
    loaded_model_proxy,
    uses_loaded_class_names,
)
from inference_server.serializers import serialize_json


def _serialize_one(prediction: Any, style: str, proxy: ModelProxy) -> Any:
    # Rich style intentionally falls back to compact: the rich classification
    # serializer reads `class_id`, multilabel predictions expose `class_ids`.
    return serialize_multilabel_classification_compact(prediction, proxy)


@uses_loaded_class_names
def serialize_multilabel_classification(
    prediction: Any, common: CommonRequestParams
) -> Response:
    items = prediction if isinstance(prediction, list) else [prediction]
    style = common.response_style
    proxy = loaded_model_proxy(common)
    typed = [_serialize_one(p, style, proxy) for p in items]
    envelope = {
        "type": "roboflow-inference-server-response-v1",
        "model_info": {
            "model_id": common.model_id,
            "task": "multi-label-classification",
        },
        "usage": {},
        "predictions": typed,
    }
    return Response(
        content=serialize_json(envelope),
        media_type="application/json",
    )
