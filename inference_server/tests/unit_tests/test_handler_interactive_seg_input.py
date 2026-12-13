"""Hash-only (image-less) input parsing for interactive instance segmentation."""

from __future__ import annotations

import hashlib
import json
from unittest.mock import patch

import pytest

from inference_model_manager.hash_namespacing import (
    namespace_client_hash_id,
    namespace_client_hash_ids,
    tenant_namespace,
)
from inference_server.framework.entities import CommonRequestParams, InputParseError
from inference_server.handlers.interactive_instance_segmentation.input_parser import (
    parse_interactive_instance_segmentation_input,
)
from inference_server.handlers.object_detection.input_parser import (
    parse_object_detection_input,
)


class _FormData(dict):
    def multi_items(self):
        for k, v in self.items():
            yield k, v


class _MultiFormData:
    def __init__(self, items):
        self._items = items

    def multi_items(self):
        for k, v in self._items:
            yield k, v


class _QueryParams(dict):
    def getlist(self, key):
        return []


class _FilePart:
    def __init__(self, data):
        self._data = data

    async def read(self):
        return self._data


class _Req:
    def __init__(self, form_data):
        self.headers = {"content-type": "multipart/form-data; boundary=x"}
        self._form_data = form_data
        self.query_params = _QueryParams()

    async def form(self):
        return self._form_data


def _common() -> CommonRequestParams:
    return CommonRequestParams(model_id="sam3/sam3_final", api_key="k")


@pytest.mark.asyncio
async def test_hash_only_multipart_is_accepted():
    req = _Req(_FormData({"inputs": json.dumps({"image_hashes": ["h1"]})}))
    out = await parse_interactive_instance_segmentation_input(req, _common())
    assert out["images"] == []
    assert out["params"]["image_hashes"] == [namespace_client_hash_id("h1", "k")]


@pytest.mark.asyncio
async def test_client_hashes_are_namespaced_per_tenant():
    req_a = _Req(_FormData({"inputs": json.dumps({"image_hashes": ["h1"]})}))
    req_b = _Req(_FormData({"inputs": json.dumps({"image_hashes": ["h1"]})}))

    out_a = await parse_interactive_instance_segmentation_input(
        req_a, CommonRequestParams(model_id="sam3/sam3_final", api_key="key-a")
    )
    out_b = await parse_interactive_instance_segmentation_input(
        req_b, CommonRequestParams(model_id="sam3/sam3_final", api_key="key-b")
    )

    assert out_a["params"]["image_hashes"] != out_b["params"]["image_hashes"]
    assert out_a["params"]["image_hashes"] == [f"{tenant_namespace('key-a')}:h1"]
    assert out_b["params"]["image_hashes"] == [f"{tenant_namespace('key-b')}:h1"]


@pytest.mark.asyncio
async def test_string_shaped_client_hash_is_namespaced():
    req = _Req(_FormData({"inputs": json.dumps({"image_hashes": "h1"})}))
    out = await parse_interactive_instance_segmentation_input(req, _common())
    assert out["params"]["image_hashes"] == namespace_client_hash_id("h1", "k")


@pytest.mark.asyncio
async def test_empty_string_client_hash_with_image_is_namespaced():
    req = _Req(
        _FormData(
            {
                "image": _FilePart(b"\x93NUMPY" + b"\x00" * 16),
                "inputs": json.dumps({"image_hashes": ""}),
            }
        )
    )
    out = await parse_interactive_instance_segmentation_input(req, _common())
    assert len(out["images"]) == 1
    assert out["params"]["image_hashes"] == namespace_client_hash_id("", "k")


@pytest.mark.asyncio
async def test_generated_hash_for_single_image_when_key_absent():
    img = b"\x93NUMPY" + b"\x00" * 16
    req = _Req(_FormData({"image": _FilePart(img)}))
    out = await parse_interactive_instance_segmentation_input(req, _common())
    expected = namespace_client_hash_id(hashlib.sha256(img).hexdigest(), "k")
    assert out["params"]["image_hashes"] == [expected]


@pytest.mark.asyncio
async def test_generated_hash_for_single_image_when_key_is_none():
    img = b"\x93NUMPY" + b"\x00" * 16
    req = _Req(
        _FormData(
            {
                "image": _FilePart(img),
                "inputs": json.dumps({"image_hashes": None}),
            }
        )
    )
    out = await parse_interactive_instance_segmentation_input(req, _common())
    expected = namespace_client_hash_id(hashlib.sha256(img).hexdigest(), "k")
    assert out["params"]["image_hashes"] == [expected]


@pytest.mark.asyncio
async def test_generated_hashes_for_two_images():
    img_a = b"\x93NUMPY" + b"\x00" * 16
    img_b = b"\x93NUMPY" + b"\x01" * 16
    req = _Req(
        _MultiFormData([("image", _FilePart(img_a)), ("image", _FilePart(img_b))])
    )
    out = await parse_interactive_instance_segmentation_input(req, _common())
    expected = namespace_client_hash_ids(
        [hashlib.sha256(img_a).hexdigest(), hashlib.sha256(img_b).hexdigest()], "k"
    )
    assert out["params"]["image_hashes"] == expected


@pytest.mark.asyncio
async def test_generated_hash_differs_per_tenant_for_same_image():
    img = b"\x93NUMPY" + b"\x00" * 16
    req_a = _Req(_FormData({"image": _FilePart(img)}))
    req_b = _Req(_FormData({"image": _FilePart(img)}))

    out_a = await parse_interactive_instance_segmentation_input(
        req_a, CommonRequestParams(model_id="sam3/sam3_final", api_key="key-a")
    )
    out_b = await parse_interactive_instance_segmentation_input(
        req_b, CommonRequestParams(model_id="sam3/sam3_final", api_key="key-b")
    )

    assert out_a["params"]["image_hashes"] != out_b["params"]["image_hashes"]


@pytest.mark.asyncio
async def test_no_image_and_no_hashes_still_400():
    req = _Req(_FormData({"inputs": json.dumps({"point_labels": [[1]]})}))
    with pytest.raises(InputParseError) as exc_info:
        await parse_interactive_instance_segmentation_input(req, _common())
    assert exc_info.value.response.status_code == 400


from unittest.mock import AsyncMock, MagicMock

from inference_server.framework.entities import ServerHooks
from inference_server.handlers.interactive_instance_segmentation.handler import (
    handle_interactive_instance_segmentation,
)


@pytest.mark.asyncio
async def test_empty_images_issues_single_empty_payload_infer():
    proxy = MagicMock()
    proxy.infer = AsyncMock(return_value={"ok": True})
    common = _common()
    result = await handle_interactive_instance_segmentation(
        "segment_with_visual_prompts",
        {"images": [], "params": {"image_hashes": ["h1"]}},
        proxy,
        ServerHooks(request=None, common=common),
    )
    assert result == {"ok": True}
    proxy.infer.assert_awaited_once()
    kwargs = proxy.infer.await_args.kwargs
    assert kwargs["image"] == b""
    assert kwargs["action"] == "segment_with_visual_prompts"
    assert kwargs["params"]["image_hashes"] == ["h1"]


@pytest.mark.asyncio
async def test_two_images_with_two_hashes_send_one_hash_each():
    proxy = MagicMock()
    proxy.infer = AsyncMock(side_effect=[{"a": True}, {"b": True}])
    common = _common()
    result = await handle_interactive_instance_segmentation(
        "segment_with_visual_prompts",
        {"images": [b"img-a", b"img-b"], "params": {"image_hashes": ["h1", "h2"]}},
        proxy,
        ServerHooks(request=None, common=common),
    )
    assert result == [{"a": True}, {"b": True}]
    assert proxy.infer.await_count == 2
    for call in proxy.infer.await_args_list:
        assert len(call.kwargs["params"]["image_hashes"]) == 1
    sent_hashes = sorted(
        call.kwargs["params"]["image_hashes"][0]
        for call in proxy.infer.await_args_list
    )
    assert sent_hashes == ["h1", "h2"]


@pytest.mark.asyncio
async def test_two_images_with_mismatched_hash_count_is_rejected():
    proxy = MagicMock()
    proxy.infer = AsyncMock(return_value={"ok": True})
    common = _common()
    with pytest.raises(ValueError):
        await handle_interactive_instance_segmentation(
            "segment_with_visual_prompts",
            {"images": [b"img-a", b"img-b"], "params": {"image_hashes": ["h1"]}},
            proxy,
            ServerHooks(request=None, common=common),
        )
    assert proxy.infer.await_count == 0


@pytest.mark.asyncio
async def test_two_images_with_string_hash_is_rejected():
    proxy = MagicMock()
    proxy.infer = AsyncMock(return_value={"ok": True})
    common = _common()
    with pytest.raises(ValueError):
        await handle_interactive_instance_segmentation(
            "segment_with_visual_prompts",
            {"images": [b"img-a", b"img-b"], "params": {"image_hashes": "h1"}},
            proxy,
            ServerHooks(request=None, common=common),
        )
    assert proxy.infer.await_count == 0


from dataclasses import dataclass
from typing import Tuple

import torch

from inference_server.handlers.interactive_instance_segmentation.output_serializer import (
    serialize_sam_embeddings,
)


@dataclass(frozen=True)
class _FakeSAMEmbeddings:
    image_hash: str
    image_size_hw: Tuple[int, int]
    embeddings: torch.Tensor


def test_sam_embed_dataclass_labeled_sam_embeddings_v1():
    emb = _FakeSAMEmbeddings(
        image_hash="abc123",
        image_size_hw=(480, 640),
        embeddings=torch.zeros(1, 4),
    )
    resp = serialize_sam_embeddings(emb, _common())
    body = json.loads(resp.body)
    assert len(body["predictions"]) == 1
    p = body["predictions"][0]
    assert p["type"] == "roboflow-sam-embeddings-v1"
    assert p["data"]["image_hash"] == "abc123"
    assert p["data"]["image_size_hw"] == [480, 640]
    assert p["data"]["embeddings"] == [[0.0, 0.0, 0.0, 0.0]]


def test_plain_tensor_embeddings_keep_compact_label():
    resp = serialize_sam_embeddings(torch.zeros(1, 4), _common())
    body = json.loads(resp.body)
    p = body["predictions"][0]
    assert p["type"] == "roboflow-embeddings-compact-v1"
    assert p["embeddings"] == [[0.0, 0.0, 0.0, 0.0]]


def test_sam_embed_response_strips_own_tenant_namespace():
    emb = _FakeSAMEmbeddings(
        image_hash=namespace_client_hash_id("h1", "k"),
        image_size_hw=(480, 640),
        embeddings=torch.zeros(1, 4),
    )
    resp = serialize_sam_embeddings(emb, _common())
    body = json.loads(resp.body)
    assert body["predictions"][0]["data"]["image_hash"] == "h1"


def test_sam3_text_segmentation_response_serializes_scalar_scores():
    from inference_server.handlers.interactive_instance_segmentation.output_serializer import (
        serialize_sam_segmentation,
    )

    prediction = [
        [{"prompt_index": 0, "masks": [], "scores": [torch.tensor(0.75)]}],
    ]

    resp = serialize_sam_segmentation(prediction, _common())

    body = json.loads(resp.body)
    (image_result,) = body["predictions"]
    assert image_result["type"] == "roboflow-generic-v1"
    assert image_result["data"] == [{"prompt_index": 0, "masks": [], "scores": [0.75]}]


class _JsonReq:
    def __init__(self, body):
        self.headers = {"content-type": "application/json"}
        self._body = body
        self.query_params = _QueryParams()

    async def json(self):
        return self._body


def _hooks() -> ServerHooks:
    return ServerHooks(request=None, common=_common())


@pytest.mark.asyncio
async def test_two_images_with_different_prompts_send_each_its_own_prompts():
    proxy = MagicMock()
    proxy.infer = AsyncMock(return_value=[{"ok": True}])
    params = {
        "image_hashes": ["h1", "h2"],
        "point_coordinates": [[[1, 1]], [[2, 2]]],
        "point_labels": [[1], [0]],
        "boxes": [[0, 0, 5, 5], [1, 1, 6, 6]],
        "mask_input": [[[0.1]], [[0.2]]],
        "multi_mask_output": False,
    }
    await handle_interactive_instance_segmentation(
        "segment_with_visual_prompts",
        {"images": [b"img-a", b"img-b"], "params": params},
        proxy,
        _hooks(),
    )
    sent = {
        call.kwargs["image"]: call.kwargs["params"]
        for call in proxy.infer.await_args_list
    }
    assert sent[b"img-a"] == {
        "image_hashes": ["h1"],
        "point_coordinates": [[[1, 1]]],
        "point_labels": [[1]],
        "boxes": [[0, 0, 5, 5]],
        "mask_input": [[[0.1]]],
        "multi_mask_output": False,
    }
    assert sent[b"img-b"] == {
        "image_hashes": ["h2"],
        "point_coordinates": [[[2, 2]]],
        "point_labels": [[0]],
        "boxes": [[1, 1, 6, 6]],
        "mask_input": [[[0.2]]],
        "multi_mask_output": False,
    }


@pytest.mark.asyncio
async def test_prompts_shared_by_every_image_reach_every_call_unchanged():
    proxy = MagicMock()
    proxy.infer = AsyncMock(return_value=[{"ok": True}])
    params = {
        "image_hashes": ["h1", "h2"],
        "point_coordinates": [[[1, 1]]],
        "prompts": [{"text": "cat"}, {"text": "dog"}],
    }
    await handle_interactive_instance_segmentation(
        "segment_with_visual_prompts",
        {"images": [b"img-a", b"img-b"], "params": params},
        proxy,
        _hooks(),
    )
    for call in proxy.infer.await_args_list:
        assert call.kwargs["params"]["point_coordinates"] == [[[1, 1]]]
        assert call.kwargs["params"]["prompts"] == [{"text": "cat"}, {"text": "dog"}]


@pytest.mark.asyncio
async def test_hash_only_request_is_one_model_call_with_all_hashes_and_prompts():
    proxy = MagicMock()
    proxy.infer = AsyncMock(return_value=["pred-h1", "pred-h2"])
    params = {
        "image_hashes": ["h1", "h2"],
        "point_coordinates": [[[1, 1]], [[2, 2]]],
        "point_labels": [[1], [0]],
    }
    result = await handle_interactive_instance_segmentation(
        "segment_with_visual_prompts",
        {"images": [], "params": dict(params)},
        proxy,
        _hooks(),
    )
    assert result == ["pred-h1", "pred-h2"]
    proxy.infer.assert_awaited_once()
    assert proxy.infer.await_args.kwargs["image"] == b""
    assert proxy.infer.await_args.kwargs["params"] == params


@pytest.mark.asyncio
async def test_hash_only_request_with_a_repeated_hash_is_one_model_call():
    proxy = MagicMock()
    proxy.infer = AsyncMock(return_value=["pred-a", "pred-b"])
    params = {"image_hashes": ["h", "h"], "enforce_mask_input": True}
    result = await handle_interactive_instance_segmentation(
        "segment",
        {"images": [], "params": dict(params)},
        proxy,
        _hooks(),
    )
    assert result == ["pred-a", "pred-b"]
    proxy.infer.assert_awaited_once()
    assert proxy.infer.await_args.kwargs["params"] == params


@pytest.mark.asyncio
async def test_hash_only_request_above_the_cap_gets_the_image_cap_error():
    image_req = _Req(
        _MultiFormData([("image", _FilePart(b"\x93NUMPY" + b"\x00" * 16))] * 4)
    )
    hash_req = _Req(
        _FormData({"inputs": json.dumps({"image_hashes": ["h1", "h2", "h3", "h4"]})})
    )
    with patch("inference_server.configuration.MAX_IMAGES_PER_REQUEST", 3):
        with pytest.raises(InputParseError) as image_exc:
            await parse_interactive_instance_segmentation_input(image_req, _common())
        with pytest.raises(InputParseError) as hash_exc:
            await parse_interactive_instance_segmentation_input(hash_req, _common())
    assert hash_exc.value.response.status_code == 400
    assert json.loads(hash_exc.value.response.body)["error_code"] == "TOO_MANY_IMAGES"
    assert hash_exc.value.response.body == image_exc.value.response.body


@pytest.mark.asyncio
async def test_hash_only_request_at_the_cap_is_accepted():
    req = _Req(_FormData({"inputs": json.dumps({"image_hashes": ["h1", "h2", "h3"]})}))
    with patch("inference_server.configuration.MAX_IMAGES_PER_REQUEST", 3):
        out = await parse_interactive_instance_segmentation_input(req, _common())
    assert len(out["params"]["image_hashes"]) == 3


@pytest.mark.asyncio
async def test_hash_only_json_request_is_accepted():
    req = _JsonReq({"inputs": {"image_hashes": ["h1"], "point_labels": [[1]]}})
    out = await parse_interactive_instance_segmentation_input(req, _common())
    assert out["images"] == []
    assert out["params"]["image_hashes"] == [namespace_client_hash_id("h1", "k")]
    assert out["params"]["point_labels"] == [[1]]


@pytest.mark.asyncio
async def test_json_request_without_image_or_hashes_is_still_400():
    req = _JsonReq({"inputs": {"point_labels": [[1]]}})
    with pytest.raises(InputParseError) as exc_info:
        await parse_interactive_instance_segmentation_input(req, _common())
    assert exc_info.value.response.status_code == 400


@pytest.mark.asyncio
async def test_hash_only_json_request_is_still_400_for_a_task_that_needs_an_image():
    req = _JsonReq({"inputs": {"image_hashes": ["h1"]}})
    with pytest.raises(InputParseError) as exc_info:
        await parse_object_detection_input(
            req, CommonRequestParams(model_id="acme/1", api_key="k")
        )
    assert exc_info.value.response.status_code == 400
    assert json.loads(exc_info.value.response.body)["error_code"] == "MISSING_IMAGE"
