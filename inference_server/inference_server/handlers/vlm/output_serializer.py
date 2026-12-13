from __future__ import annotations

from typing import Any

from fastapi import Response

from inference_model_manager.serializers_typed import (
    serialize_detections_compact,
    serialize_detections_rich,
    serialize_embeddings,
    serialize_instance_segmentation_compact,
    serialize_keypoints_compact,
    serialize_text,
)
from inference_server.errors import error_response
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_proxy import NO_CLASS_NAMES
from inference_server.serializers import serialize_json


def _serialize_text_one(prediction: Any) -> Any:
    proxy = NO_CLASS_NAMES
    return serialize_text(prediction, proxy)


def _serialize_detections_one(prediction: Any, style: str) -> Any:
    proxy = NO_CLASS_NAMES
    while isinstance(prediction, list) and len(prediction) == 1:
        prediction = prediction[0]
    if hasattr(prediction, "xy") and not hasattr(prediction, "xyxy"):
        return serialize_keypoints_compact(prediction, proxy)
    if hasattr(prediction, "mask") and hasattr(prediction, "xyxy"):
        return serialize_instance_segmentation_compact(prediction, proxy)
    serializer = (
        serialize_detections_rich if style == "rich" else serialize_detections_compact
    )
    return serializer(prediction, proxy)


def _envelope(predictions: list, common: CommonRequestParams) -> Response:
    envelope = {
        "type": "roboflow-inference-server-response-v1",
        "model_info": {"model_id": common.model_id, "task": "vlm"},
        "usage": {},
        "predictions": predictions,
    }
    return Response(
        content=serialize_json(envelope),
        media_type="application/json",
    )


def serialize_vlm_text(prediction: Any, common: CommonRequestParams) -> Response:
    items = prediction if isinstance(prediction, list) else [prediction]
    typed = [_serialize_text_one(p) for p in items]
    return _envelope(typed, common)


def serialize_vlm_detections(prediction: Any, common: CommonRequestParams) -> Response:
    items = prediction if isinstance(prediction, list) else [prediction]
    style = common.response_style
    typed = [_serialize_detections_one(p, style) for p in items]
    return _envelope(typed, common)


def _serialize_document_one(prediction: Any, style: str) -> Any:
    while isinstance(prediction, list) and len(prediction) == 1:
        prediction = prediction[0]
    typed = _serialize_detections_one(prediction, style)
    metadata = getattr(prediction, "bboxes_metadata", None) or []
    texts = [box.get("class_name") for box in metadata]
    if style == "rich":
        for detection, text in zip(typed["detections"], texts):
            detection["text"] = text
    else:
        typed["texts"] = texts

    return typed


def serialize_vlm_document(prediction: Any, common: CommonRequestParams) -> Response:
    items = prediction if isinstance(prediction, list) else [prediction]
    style = common.response_style
    typed = [_serialize_document_one(p, style) for p in items]
    return _envelope(typed, common)


def _contains_opaque_encoding(prediction: Any) -> bool:
    if isinstance(prediction, (list, tuple)):
        if prediction and isinstance(prediction[0], (int, float)):
            return False
        return any(_contains_opaque_encoding(p) for p in prediction)
    return hasattr(prediction, "moondream_encoded_image")


def serialize_vlm_embeddings(prediction: Any, common: CommonRequestParams) -> Response:
    if _contains_opaque_encoding(prediction):
        return error_response(
            501,
            "NOT_IMPLEMENTED",
            "image encodings of this model are internal state and cannot be returned over HTTP",
        )
    items = prediction if isinstance(prediction, list) else [prediction]
    proxy = NO_CLASS_NAMES
    typed = [serialize_embeddings(p, proxy) for p in items]
    return _envelope(typed, common)


serialize_vlm = serialize_vlm_text
