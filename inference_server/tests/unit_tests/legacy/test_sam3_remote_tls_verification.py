from types import SimpleNamespace

import pytest

from inference_server import platform_http
from tests.unit_tests.legacy.conftest import FakeGateway

_API_KEY = "remote-key-0123456789"
_IMAGE = {"type": "base64", "value": "aGVsbG8="}
_CONCEPT_BODY = {
    "prompt_results": [
        {
            "prompt_index": 0,
            "echo": {"prompt_index": 0, "type": "text", "text": "cat"},
            "predictions": [{"masks": [[[1, 1], [3, 1], [3, 5]]], "confidence": 0.8}],
        }
    ],
    "time": 0.2,
}
_VISUAL_BODY = {
    "predictions": [
        {"masks": [[[1, 1], [3, 1], [3, 5]]], "confidence": 0.9, "format": "json"}
    ],
    "time": 0.3,
}


@pytest.mark.parametrize(
    "path, body, response_body",
    [
        (
            "/sam3/concept_segment",
            {"image": _IMAGE, "prompts": [{"text": "cat"}]},
            _CONCEPT_BODY,
        ),
        (
            "/sam3/visual_segment",
            {
                "image": _IMAGE,
                "prompts": [{"points": [{"x": 5, "y": 6, "positive": True}]}],
            },
            _VISUAL_BODY,
        ),
    ],
)
def test_sam3_remote_proxy_keeps_tls_verification_when_platform_verification_is_off(
    legacy_client, monkeypatch, path, body, response_body
):
    monkeypatch.setattr("inference_server.configuration.SAM3_EXEC_MODE", "remote")
    monkeypatch.setattr(
        "inference_server.configuration.API_BASE_URL", "https://api.example.test"
    )
    monkeypatch.setattr("inference_server.configuration.ROBOFLOW_API_VERIFY_SSL", False)
    calls = []

    def _post(url, headers=None, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status_code=200, json=lambda: response_body)

    monkeypatch.setattr(platform_http.requests, "post", _post)

    response = legacy_client(FakeGateway()).post(
        f"{path}?api_key={_API_KEY}", json=body
    )

    assert response.status_code == 200, response.text
    (call_kwargs,) = calls
    assert call_kwargs.get("verify", True) is True


@pytest.mark.parametrize("endpoint", ["seg-preview", "sam3-pvs"])
def test_delegated_sam3_remote_request(monkeypatch, endpoint):
    from inference_server.legacy import router

    monkeypatch.setattr(
        "inference_server.configuration.API_BASE_URL", "https://api.example.test/"
    )
    monkeypatch.setattr(
        "inference_server.configuration.ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal"
    )
    monkeypatch.setattr(
        "inference_server.configuration.ROBOFLOW_INTERNAL_SERVICE_NAME",
        "serverless-inference",
    )
    calls = []

    def post(url, headers=None, **kwargs):
        calls.append((url, headers, kwargs))
        return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setattr(platform_http.requests, "post", post)
    payload = {
        "image": _IMAGE,
        "source": "test",
        "source_info": "private",
        "output_prob_thresh": None,
        "format": None,
        "prompts": [],
    }
    router._post_sam3_remote(endpoint, payload, "wfgr_grant", dict)
    ((url, headers, kwargs),) = calls
    assert url == f"https://api.example.test/inferenceproxy/{endpoint}"
    assert headers["Authorization"] == "Bearer wfgr_grant"
    assert headers[platform_http.INTERNAL_SERVICE_SECRET_HEADER] == "internal"
    assert headers["X-Roboflow-Internal-Service-Name"] == "serverless-inference"
    assert kwargs["json"] == {"image": _IMAGE, "prompts": []}
    assert kwargs["verify"] and not kwargs["allow_redirects"]
    with pytest.raises(ValueError):
        router._post_sam3_remote(
            endpoint,
            {"image": {"type": "url", "value": "https://other.example"}},
            "wfgr_grant",
            dict,
        )
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,inline",
    [
        (400, False),
        (400, True),
        (401, True),
        (402, True),
        (403, True),
        (404, True),
        (423, True),
        (429, True),
    ],
)
async def test_delegated_segmentation_preserves_refusals(monkeypatch, status, inline):
    from fastapi import HTTPException

    from inference_server.legacy import router

    monkeypatch.setattr(
        "inference_server.configuration.API_BASE_URL", "https://api.example.test"
    )
    monkeypatch.setattr(
        "inference_server.configuration.ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal"
    )
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(status_code=status, text="private")

    monkeypatch.setattr(platform_http.requests, "post", post)
    image = {"type": "url", "value": "https://other.example"} if not inline else _IMAGE
    with pytest.raises(HTTPException) as exc:
        await router._sam3_remote(
            "sam3-pvs", {"image": image}, "wfgr_test", dict, "Segmentation failed"
        )
    assert exc.value.status_code == status
    assert exc.value.detail == "Segmentation failed"
    assert len(calls) == int(inline)
