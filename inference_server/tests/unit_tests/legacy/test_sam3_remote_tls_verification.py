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
