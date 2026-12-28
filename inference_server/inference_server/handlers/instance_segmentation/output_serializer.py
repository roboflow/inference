from __future__ import annotations

from typing import Any

from fastapi import Response

from inference_model_manager.serializers_typed import (
    serialize_instance_segmentation_compact,
    serialize_instance_segmentation_rich,
)
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_proxy import (
    ModelProxy,
    loaded_model_proxy,
    uses_loaded_class_names,
)
from inference_server.serializers import serialize_json


def _serialize_one(prediction: Any, style: str, proxy: ModelProxy) -> Any:
    serializer = (
        serialize_instance_segmentation_rich
        if style == "rich"
        else serialize_instance_segmentation_compact
    )
    return serializer(prediction, proxy)


@uses_loaded_class_names
def serialize_instance_segmentation(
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
            "task": "instance-segmentation",
        },
        "usage": {},
        "predictions": typed,
    }
    return Response(
        content=serialize_json(envelope),
        media_type="application/json",
    )
