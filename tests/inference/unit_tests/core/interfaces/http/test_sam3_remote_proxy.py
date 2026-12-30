"""SAM 3 routes forward requests to the Roboflow inference proxy when
``SAM3_EXEC_MODE=remote``."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.testclient import TestClient

from inference.core.interfaces.http import http_api

API_BASE_URL = "https://api.example.test"
IMAGE = {"type": "base64", "value": "image"}
RLE_MASK = {"size": [8, 8], "counts": "52000N`0"}
POLYGON_MASK = [[[1, 1], [3, 1], [3, 5]]]


class _RecordingPost:
    """Answers every POST with ``body`` and records the ones sent to the proxy.

    It replaces ``requests.post`` for the whole process, so the usage
    collector's background flush can call it too; those calls are not recorded.
    """

    def __init__(self, body: dict) -> None:
        self.body = body
        self.calls = []

    def __call__(self, url, **kwargs):
        if url.startswith(f"{API_BASE_URL}/"):
            self.calls.append({"url": url, **kwargs})

        return SimpleNamespace(status_code=200, url=url, json=lambda: self.body)


@pytest.fixture
def remote_client(monkeypatch):
    for name in ("CORE_MODELS_ENABLED", "CORE_MODEL_SAM3_ENABLED"):
        monkeypatch.setattr(http_api, name, True)
    monkeypatch.setattr(http_api, "SAM3_EXEC_MODE", "remote")
    monkeypatch.setattr(http_api, "API_BASE_URL", API_BASE_URL)
    monkeypatch.setattr(http_api, "ROBOFLOW_INTERNAL_SERVICE_NAME", None)
    monkeypatch.setattr(http_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", None)
    monkeypatch.setattr(http_api, "LAMBDA", False)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "InferenceInstrumentator", MagicMock())
    monkeypatch.setattr(
        http_api.usage_collector, "async_push_usage_payloads", AsyncMock()
    )
    manager = MagicMock()
    manager.pingback = None
    client = TestClient(http_api.HttpInterface(model_manager=manager).app)

    def install_proxy(body: dict) -> _RecordingPost:
        post = _RecordingPost(body=body)
        monkeypatch.setattr(http_api.requests, "post", post)
        return post

    return client, install_proxy


def _visual_body(masks) -> dict:
    return {"predictions": [{"masks": masks, "confidence": 0.9}], "time": 0.1}


def _concept_body(masks) -> dict:
    return {
        "prompt_results": [
            {
                "prompt_index": 0,
                "echo": {"prompt_index": 0, "type": "text", "text": "cat"},
                "predictions": [{"masks": masks, "confidence": 0.8}],
            }
        ],
        "time": 0.1,
    }


def test_visual_segment_forwards_the_rle_format(remote_client) -> None:
    client, install_proxy = remote_client
    proxy = install_proxy(body=_visual_body(masks=RLE_MASK))

    response = client.post(
        "/sam3/visual_segment",
        json={
            "image": IMAGE,
            "prompts": [{"points": [{"x": 5, "y": 6, "positive": True}]}],
            "format": "rle",
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["masks"] == RLE_MASK
    (call,) = proxy.calls
    assert call["url"].startswith(f"{API_BASE_URL}/inferenceproxy/sam3-pvs")
    assert call["json"]["format"] == "rle"


def test_visual_segment_forwards_the_default_format(remote_client) -> None:
    client, install_proxy = remote_client
    proxy = install_proxy(body=_visual_body(masks=POLYGON_MASK))

    response = client.post("/sam3/visual_segment", json={"image": IMAGE})

    assert response.status_code == 200, response.text
    (call,) = proxy.calls
    assert call["json"]["format"] == "json"


@pytest.mark.parametrize(
    "path, payload",
    [
        ("/sam3/visual_segment", {"image": IMAGE, "format": "binary"}),
        (
            "/sam3/concept_segment",
            {
                "image": IMAGE,
                "prompts": [{"type": "text", "text": "cat"}],
                "format": "binary",
            },
        ),
    ],
)
def test_binary_masks_are_rejected_in_remote_mode(remote_client, path, payload) -> None:
    client, install_proxy = remote_client
    proxy = install_proxy(body=_visual_body(masks=POLYGON_MASK))

    response = client.post(path, json=payload)

    assert response.status_code == 501, response.text
    assert proxy.calls == []


def test_concept_segment_forwards_the_rle_format_and_nms_threshold(
    remote_client,
) -> None:
    client, install_proxy = remote_client
    proxy = install_proxy(body=_concept_body(masks=RLE_MASK))

    response = client.post(
        "/sam3/concept_segment",
        json={
            "image": IMAGE,
            "prompts": [{"type": "text", "text": "cat"}],
            "format": "rle",
            "nms_iou_threshold": 0.5,
        },
    )

    assert response.status_code == 200, response.text
    prediction = response.json()["prompt_results"][0]["predictions"][0]
    assert prediction["masks"] == RLE_MASK
    (call,) = proxy.calls
    assert call["url"].startswith(f"{API_BASE_URL}/inferenceproxy/seg-preview")
    assert call["json"]["format"] == "rle"
    assert call["json"]["nms_iou_threshold"] == 0.5


def test_concept_segment_forwards_the_default_format(remote_client) -> None:
    client, install_proxy = remote_client
    proxy = install_proxy(body=_concept_body(masks=POLYGON_MASK))

    response = client.post(
        "/sam3/concept_segment",
        json={"image": IMAGE, "prompts": [{"type": "text", "text": "cat"}]},
    )

    assert response.status_code == 200, response.text
    (call,) = proxy.calls
    assert call["json"]["format"] == "polygon"
    assert call["json"]["nms_iou_threshold"] is None


@pytest.mark.parametrize(
    "route, endpoint, prompts, body",
    [
        ("visual_segment", "sam3-pvs", [], _visual_body(POLYGON_MASK)),
        (
            "concept_segment",
            "seg-preview",
            [{"type": "text", "text": "cat"}],
            _concept_body(POLYGON_MASK),
        ),
    ],
)
def test_delegated_segmentation_uses_service_headers(
    remote_client, monkeypatch, route, endpoint, prompts, body
):
    from inference.core import roboflow_api

    client, install_proxy = remote_client
    monkeypatch.setattr(roboflow_api, "API_BASE_URL", API_BASE_URL)
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    monkeypatch.setattr(
        roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_NAME", "serverless-inference"
    )
    proxy = install_proxy(body=body)
    response = client.post(
        f"/sam3/{route}",
        json={"api_key": "wfgr_test", "image": IMAGE, "prompts": prompts},
    )
    assert response.status_code == 200
    (call,) = proxy.calls
    assert call["url"] == f"{API_BASE_URL}/inferenceproxy/{endpoint}"
    assert call["headers"]["Authorization"] == "Bearer wfgr_test"
    assert call["headers"]["X-Roboflow-Internal-Service-Secret"] == "internal"
    assert call["headers"]["X-Roboflow-Internal-Service-Name"] == "serverless-inference"
    assert not call["allow_redirects"] and call["verify"]
    assert call["json"]["image"] == IMAGE
    assert None not in call["json"].values()
    assert "source" not in call["json"] and "source_info" not in call["json"]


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
@pytest.mark.parametrize(
    "route,endpoint",
    [("visual_segment", "sam3-pvs"), ("concept_segment", "seg-preview")],
)
def test_delegated_segmentation_preserves_refusals(
    remote_client, monkeypatch, requests_mock, status, inline, route, endpoint
):
    from inference.core import roboflow_api

    client, _ = remote_client
    monkeypatch.setattr(roboflow_api, "API_BASE_URL", API_BASE_URL)
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    requests_mock.post(
        f"{API_BASE_URL}/inferenceproxy/{endpoint}", status_code=status, text="private"
    )
    image = {"type": "url", "value": "https://other.example"} if not inline else IMAGE
    body = {"api_key": "wfgr_test", "image": image}
    if route == "concept_segment":
        body["prompts"] = [{"type": "text", "text": "cat"}]
    response = client.post(f"/sam3/{route}", json=body)
    assert response.status_code == status
    assert "private" not in response.text and "wfgr_" not in response.text
    assert requests_mock.call_count == int(inline)


@pytest.mark.parametrize(
    "status,error",
    [
        (401, "RoboflowAPINotAuthorizedError"),
        (402, "PaymentRequiredError"),
        (403, "RoboflowAPIForbiddenError"),
    ],
)
def test_seg_preview_workflow_keeps_typed_platform_errors(
    monkeypatch, requests_mock, status, error
):
    from roboflow_workflows.core_steps.models.foundation.segment_anything_common.proxy import (
        post_segmentation,
    )

    from inference.core import roboflow_api
    from inference.core.interfaces.roboflow_platform_client import (
        ServerRoboflowPlatformClient,
    )

    monkeypatch.setattr(roboflow_api, "API_BASE_URL", API_BASE_URL)
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    requests_mock.post(f"{API_BASE_URL}/inferenceproxy/seg-preview", status_code=status)
    with pytest.raises(getattr(roboflow_api, error)):
        post_segmentation(
            ServerRoboflowPlatformClient(),
            "inferenceproxy/seg-preview",
            "wfgr_test",
            {"image": IMAGE},
            allow_empty_on_error=True,
        )
