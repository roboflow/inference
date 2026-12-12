from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from fastapi import Request, Response

from inference_models import Detections
from inference_server.framework.dispatch import (
    decode_common_request_params,
    handle_model_inference_request,
)
from inference_server.framework.model_stat import ModelStat
from inference_server.handlers.open_vocabulary_object_detection.input_parser import (
    parse_open_vocabulary_object_detection_input,
)
from inference_server.handlers.open_vocabulary_object_detection.output_serializer import (
    serialize_open_vocabulary_object_detection,
)
from tests.unit_tests.url_fetch_support import (
    REDIRECT_CHAIN,
    _configure,
    _jpeg,
    _Session,
)

_JPEG = bytes(
    [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46]
    + [0x00] * 12
    + [0xFF, 0xD9]
)


def _request(query: bytes, content_type: bytes, body: bytes) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v2/models/infer",
        "query_string": query,
        "headers": [(b"content-type", content_type)],
    }
    state = {"sent": False}

    async def recv():
        if state["sent"]:
            return {"type": "http.disconnect"}
        state["sent"] = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, recv)


def _detections() -> Detections:
    return Detections(
        xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
        class_id=torch.tensor([0, 1]),
        confidence=torch.tensor([0.9, 0.8]),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, content_type, body",
    [
        (
            b"model_id=m&classes=cat&classes=dog",
            b"application/octet-stream",
            _JPEG,
        ),
        (
            b"model_id=m",
            b"application/json",
            json.dumps(
                {
                    "inputs": {
                        "image": {
                            "type": "base64",
                            "value": "/9j/4AAQSkZJRgAAAAAAAAAAAAAAAP/Z",
                        },
                        "classes": ["cat", "dog"],
                    }
                }
            ).encode(),
        ),
    ],
)
async def test_response_labels_follow_the_classes_the_model_received(
    query, content_type, body
):
    request = _request(query, content_type, body)
    common = decode_common_request_params(request)

    parsed = await parse_open_vocabulary_object_detection_input(request, common)
    response = serialize_open_vocabulary_object_detection([_detections()], common)

    assert parsed["params"]["classes"] == ["cat", "dog"]
    assert json.loads(response.body)["predictions"][0]["class_names"] == ["cat", "dog"]


_REFERENCE_URL = "https://example.com/ref.jpg"
_INTERNAL_URL = "https://internal.example.com/ref.jpg"
_BOXES = [{"x": 1, "y": 1, "w": 2, "h": 2, "cls": "cat"}]


def _few_shot_request(reference_image, image_url=None) -> Request:
    query = b"model_id=m&action=infer_with_reference_examples"
    if image_url is not None:
        query += b"&image=" + image_url.encode()
    body = json.dumps(
        {
            "inputs": {
                "image": {
                    "type": "base64",
                    "value": base64.b64encode(_jpeg()).decode(),
                },
                "reference_examples": [{"image": reference_image, "boxes": _BOXES}],
            }
        }
    ).encode()

    return _request(query, b"application/json", body)


def _proxy():
    proxy = MagicMock()
    proxy.ensure_loaded = AsyncMock(return_value=("model_ready",))
    proxy.infer = AsyncMock(return_value=_detections())

    return proxy


async def _dispatch(request: Request, proxy) -> Response:
    with patch(
        "inference_server.framework.dispatch.stat_model_details_while_checking_auth",
        new=AsyncMock(
            return_value=ModelStat("open-vocabulary-object-detection", "infer")
        ),
    ):
        response = await handle_model_inference_request(request, proxy)

    return response


@pytest.mark.asyncio
async def test_few_shot_reference_url_at_non_global_address_is_refused_like_an_image_url(
    monkeypatch,
):
    session = _Session()
    _configure(
        monkeypatch,
        session=session,
        addresses={"internal.example.com": ("10.0.0.5",)},
    )
    proxy = _proxy()

    refused_reference = await _dispatch(_few_shot_request(_INTERNAL_URL), proxy)
    refused_image = await _dispatch(
        _few_shot_request(_REFERENCE_URL, image_url=_INTERNAL_URL), proxy
    )

    assert refused_reference.status_code == refused_image.status_code == 403
    assert refused_reference.body == refused_image.body
    assert session.requested == []
    proxy.infer.assert_not_awaited()


@pytest.mark.asyncio
async def test_few_shot_reference_url_beyond_the_redirect_limit_is_refused(
    monkeypatch,
):
    session = _Session(redirects=REDIRECT_CHAIN)
    _configure(monkeypatch, session=session, max_redirects=2)
    proxy = _proxy()

    response = await _dispatch(_few_shot_request("https://example.com/0"), proxy)

    assert response.status_code == 502
    assert json.loads(response.body)["error_code"] == "URL_FETCH_FAILED"
    assert session.requested == [f"https://example.com/{i}" for i in range(3)]
    proxy.infer.assert_not_awaited()


@pytest.mark.asyncio
async def test_few_shot_reference_url_is_fetched_once_and_the_model_gets_its_bytes(
    monkeypatch,
):
    session = _Session()
    _configure(monkeypatch, session=session)
    proxy = _proxy()

    response = await _dispatch(_few_shot_request(_REFERENCE_URL), proxy)

    assert response.status_code == 200, response.body
    assert session.requested == [_REFERENCE_URL]
    params = proxy.infer.await_args.kwargs["params"]
    assert params["reference_examples"] == [{"image": _jpeg(), "boxes": _BOXES}]


@pytest.mark.asyncio
async def test_few_shot_inline_reference_image_reaches_the_model_unchanged(
    monkeypatch,
):
    session = _Session()
    _configure(monkeypatch, session=session)
    proxy = _proxy()
    inline = base64.b64encode(_jpeg()).decode()

    response = await _dispatch(_few_shot_request(inline), proxy)

    assert response.status_code == 200, response.body
    assert session.requested == []
    params = proxy.infer.await_args.kwargs["params"]
    assert params["reference_examples"] == [{"image": inline, "boxes": _BOXES}]


@pytest.mark.asyncio
async def test_few_shot_fetched_reference_images_keep_their_positions(monkeypatch):
    inline = base64.b64encode(_jpeg()).decode()

    async def _fetch(urls, destination_policy=None):
        return [b"bytes:" + url.encode() for url in urls], None

    monkeypatch.setattr(
        "inference_server.handlers.open_vocabulary_object_detection.input_parser.fetch_images_from_urls",
        _fetch,
    )
    proxy = _proxy()
    request = _request(
        b"model_id=m&action=infer_with_reference_examples",
        b"application/json",
        json.dumps(
            {
                "inputs": {
                    "image": {
                        "type": "base64",
                        "value": base64.b64encode(_jpeg()).decode(),
                    },
                    "reference_examples": [
                        {"image": "https://example.com/a.jpg", "boxes": _BOXES},
                        {"image": inline, "boxes": _BOXES},
                        {"image": "https://example.com/b.jpg", "boxes": _BOXES},
                    ],
                }
            }
        ).encode(),
    )

    response = await _dispatch(request, proxy)

    assert response.status_code == 200, response.body
    images = [
        example["image"]
        for example in proxy.infer.await_args.kwargs["params"]["reference_examples"]
    ]
    assert images == [
        b"bytes:https://example.com/a.jpg",
        inline,
        b"bytes:https://example.com/b.jpg",
    ]


_MALFORMED_URLS = [
    "https://[",
    "http://[::1/ref.jpg",
    "https://example.com:abc/ref.jpg",
    "https://a..example.com/ref.jpg",
]


@pytest.mark.parametrize("malformed", _MALFORMED_URLS)
@pytest.mark.parametrize("where", ["image", "reference", "redirect"])
@pytest.mark.asyncio
async def test_malformed_url_is_refused_as_invalid_on_the_v2_route(
    monkeypatch, malformed, where
):
    redirects = {_REFERENCE_URL: malformed} if where == "redirect" else {}
    session = _Session(redirects=redirects)
    _configure(monkeypatch, session=session, allow_non_https=True)
    proxy = _proxy()
    if where == "image":
        request = _few_shot_request(_REFERENCE_URL, image_url=malformed)
    elif where == "reference":
        request = _few_shot_request(malformed)
    else:
        request = _few_shot_request(_REFERENCE_URL)

    response = await _dispatch(request, proxy)

    assert response.status_code == 400, response.body
    assert json.loads(response.body)["error_code"] == "INVALID_URL"
    assert session.requested == ([_REFERENCE_URL] if where == "redirect" else [])
    proxy.infer.assert_not_awaited()
