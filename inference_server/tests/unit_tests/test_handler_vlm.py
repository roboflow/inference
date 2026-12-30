from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
from fastapi import Request
from PIL import Image

from inference_server.framework.dispatch import handle_model_inference_request
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_stat import ModelStat
from inference_server.framework.registry import DYNAMIC_MODELS_HANDLERS
from inference_server.handlers.vlm.handler import handle_vlm
from inference_server.handlers.vlm.input_parser import parse_vlm_input
from inference_server.handlers.vlm.introspection import (
    get_vlm_detections_prompt_interface,
    get_vlm_keypoints_image_only_interface,
    get_vlm_segmentation_prompt_interface,
)
from inference_server.handlers.vlm.output_serializer import (
    serialize_vlm_detections,
    serialize_vlm_embeddings,
)


def _common() -> CommonRequestParams:
    return CommonRequestParams(model_id="acme/1", api_key="")


def test_segment_phrase_and_ground_phrase_bind_prompt_input_and_detections_output():
    for action, interface_provider in (
        ("segment_phrase", get_vlm_segmentation_prompt_interface),
        ("ground_phrase", get_vlm_detections_prompt_interface),
    ):
        desc = DYNAMIC_MODELS_HANDLERS[("vlm", action)]
        assert desc.input_parser is parse_vlm_input, action
        assert desc.handler is handle_vlm, action
        assert desc.output_serializer is serialize_vlm_detections, action
        assert desc.interface_provider is interface_provider, action


def test_mask_bearing_prediction_serializes_as_instance_segmentation():
    pred = SimpleNamespace(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.9]),
        mask=torch.ones(1, 2, 2, dtype=torch.uint8),
    )
    resp = serialize_vlm_detections([pred], _common())
    body = json.loads(resp.body)
    assert len(body["predictions"]) == 1
    p = body["predictions"][0]
    assert p["type"] == "roboflow-instance-segmentation-compact-v1"
    assert p["xyxy"] == [[1.0, 2.0, 3.0, 4.0]]
    assert p["mask"] == [[[1, 1], [1, 1]]]


def test_mask_free_prediction_still_serializes_as_object_detection():
    pred = SimpleNamespace(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([0.9]),
    )
    resp = serialize_vlm_detections([pred], _common())
    body = json.loads(resp.body)
    p = body["predictions"][0]
    assert p["type"] == "roboflow-object-detection-compact-v1"
    assert p["xyxy"] == [[1.0, 2.0, 3.0, 4.0]]


def test_multi_image_point_prediction_serializes_keypoints_per_image():
    def _points(x: float) -> SimpleNamespace:
        return SimpleNamespace(
            xy=torch.tensor([[x, x]]),
            class_id=torch.tensor([0]),
            confidence=torch.tensor([0.9]),
        )

    resp = serialize_vlm_detections([[_points(1.0)], [_points(2.0)]], _common())
    body = json.loads(resp.body)
    assert len(body["predictions"]) == 2
    for i, p in enumerate(body["predictions"]):
        assert p["type"] == "roboflow-keypoints-compact-v1"
        assert p["xy"] == [[float(i + 1), float(i + 1)]]


def test_point_interface_advertises_classes_and_keypoints_output():
    interface = get_vlm_keypoints_image_only_interface()
    assert interface.task == "vlm"
    assert interface.params["images"] == {"type": "image", "required": True}
    assert interface.params["classes"] == {"type": "list[str]", "required": True}
    assert "max_new_tokens" in interface.params
    assert interface.output_schema == {"type": "roboflow-keypoints-compact-v1"}


def test_point_registration_uses_keypoints_interface():
    desc = DYNAMIC_MODELS_HANDLERS[("vlm", "point")]
    assert desc.interface_provider is get_vlm_keypoints_image_only_interface
    assert desc.output_serializer is serialize_vlm_detections


def test_region_actions_advertise_the_region_input_the_model_takes():
    from inference_model_manager.dispatch import discover_actions_by_mro

    florence = discover_actions_by_mro(["Florence2HF"])
    for action in ("classify_region", "caption_region", "ocr_region"):
        params = DYNAMIC_MODELS_HANDLERS[("vlm", action)].interface_provider().params
        assert params == florence[action]["params"], action
        assert params["xyxy"]["required"] is True, action
        assert "prompt" not in params, action


def test_parse_document_answers_with_detections():
    desc = DYNAMIC_MODELS_HANDLERS[("vlm", "parse_document")]
    pred = SimpleNamespace(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        class_id=torch.tensor([0]),
        confidence=torch.tensor([1.0]),
    )

    body = json.loads(desc.output_serializer([pred], _common()).body)

    expected_type = "roboflow-object-detection-compact-v1"
    assert body["predictions"][0]["type"] == expected_type
    assert body["predictions"][0]["xyxy"] == [[1.0, 2.0, 3.0, 4.0]]
    assert desc.interface_provider().output_schema == {"type": expected_type}


def _document(texts):
    return SimpleNamespace(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
        class_id=torch.tensor([0, 0]),
        confidence=torch.tensor([1.0, 1.0]),
        bboxes_metadata=[{"class_name": text} for text in texts],
    )


def test_parse_document_keeps_the_text_of_each_box():
    desc = DYNAMIC_MODELS_HANDLERS[("vlm", "parse_document")]

    body = json.loads(
        desc.output_serializer([_document(["INVOICE", "Total: 42"])], _common()).body
    )

    prediction = body["predictions"][0]
    assert prediction["xyxy"] == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    assert prediction["texts"] == ["INVOICE", "Total: 42"]


def test_parse_document_rich_response_names_each_box_text():
    desc = DYNAMIC_MODELS_HANDLERS[("vlm", "parse_document")]
    common = CommonRequestParams(model_id="acme/1", api_key="", response_style="rich")

    body = json.loads(
        desc.output_serializer([_document(["INVOICE", "Total: 42"])], common).body
    )

    detections = body["predictions"][0]["detections"]
    assert [d["text"] for d in detections] == ["INVOICE", "Total: 42"]


class _EncodedImage:
    def __init__(self) -> None:
        self.moondream_encoded_image = torch.zeros(4)
        self.image_dimensions = SimpleNamespace(height=2, width=2)


def test_encode_actions_bind_the_embeddings_serializer():
    for action in ("encode", "encode_images"):
        desc = DYNAMIC_MODELS_HANDLERS[("vlm", action)]
        assert desc.output_serializer is serialize_vlm_embeddings, action


def test_opaque_encoded_image_is_refused_not_dumped():
    for prediction in ([_EncodedImage()], [[_EncodedImage()], [_EncodedImage()]]):
        resp = serialize_vlm_embeddings(prediction, _common())
        assert resp.status_code == 501
        body = json.loads(resp.body)
        assert body["error_code"] == "NOT_IMPLEMENTED"
        assert "moondream_encoded_image" not in resp.body.decode()


def test_vlm_embedding_vectors_still_serialize():
    resp = serialize_vlm_embeddings([torch.tensor([0.5, 1.5])], _common())
    assert resp.status_code == 200
    body = json.loads(resp.body)
    assert body["predictions"][0]["type"] == "roboflow-embeddings-compact-v1"
    assert body["predictions"][0]["embeddings"] == [0.5, 1.5]


class _NoIterArray(np.ndarray):
    def __iter__(self):
        raise AssertionError("embedding array was iterated")


def test_large_embedding_array_is_not_scanned_element_wise():
    vector = np.zeros(100_000, dtype=np.float32).view(_NoIterArray)
    resp = serialize_vlm_embeddings([vector], _common())
    assert resp.status_code == 200


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _v2_request(query: bytes, body: bytes, content_type: bytes) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v2/models/infer",
        "query_string": query,
        "headers": [
            (b"authorization", b"Bearer k1"),
            (b"content-type", content_type),
        ],
    }
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


async def _prompt_with(query: bytes, body: bytes, content_type: bytes):
    proxy = MagicMock()
    proxy.ensure_loaded = AsyncMock(return_value=("model_ready",))
    proxy.infer = AsyncMock(return_value=["a cat"])
    with patch(
        "inference_server.framework.dispatch.stat_model_details_while_checking_auth",
        new=AsyncMock(return_value=ModelStat("vlm", "prompt")),
    ):
        response = await handle_model_inference_request(
            _v2_request(
                b"model_id=acme/1&action=prompt&prompt=hi&" + query, body, content_type
            ),
            proxy,
        )
    return response, proxy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value, expected", [(b"false", False), (b"0", False), (b"true", True)]
)
async def test_prompt_query_preprocessing_flags_are_booleans(value, expected):
    response, proxy = await _prompt_with(
        b"disable_preproc_grayscale=" + value, _jpeg(), b"image/jpeg"
    )

    assert response.status_code == 200, response.body
    assert (
        proxy.infer.await_args.kwargs["params"]["disable_preproc_grayscale"] is expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("value, expected", [(False, False), (True, True)])
async def test_prompt_json_preprocessing_flags_are_booleans(value, expected):
    body = json.dumps(
        {
            "inputs": {
                "image": {
                    "type": "base64",
                    "value": base64.b64encode(_jpeg()).decode(),
                },
                "disable_preproc_static_crop": value,
            }
        }
    ).encode()

    response, proxy = await _prompt_with(b"", body, b"application/json")

    assert response.status_code == 200, response.body
    assert (
        proxy.infer.await_args.kwargs["params"]["disable_preproc_static_crop"]
        is expected
    )


@pytest.mark.asyncio
async def test_prompt_rejects_an_invalid_preprocessing_flag():
    response, proxy = await _prompt_with(
        b"disable_preproc_contrast=maybe", _jpeg(), b"image/jpeg"
    )

    assert response.status_code == 400
    assert b"INVALID_PARAM" in response.body
    proxy.infer.assert_not_awaited()
