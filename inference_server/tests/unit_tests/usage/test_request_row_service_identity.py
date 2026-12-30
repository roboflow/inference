import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from inference_server import configuration
from inference_server.usage.collector import UsageCollector
from tests.unit_tests.legacy.conftest import FakeGateway

OWN_SERVICE = "own-service"
OWN_SECRET = "own-secret-placeholder"
CALLER_SECRET = "caller-secret-placeholder"
OWN_IDENTITY = (OWN_SERVICE, OWN_SECRET)
PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return buffer.getvalue()


def _image() -> dict:
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


@pytest.fixture
def collector(monkeypatch):
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_NAME", OWN_SERVICE)
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", OWN_SECRET)
    monkeypatch.setattr(
        "inference_server.usage.delivery.requests.post",
        lambda url, **kwargs: SimpleNamespace(status_code=200),
    )
    usage_collector = UsageCollector()
    monkeypatch.setattr(
        "inference_server.app._start_usage_collector", lambda: usage_collector
    )

    return usage_collector


@pytest.fixture
def detection_gateway(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer", "yolov8", "yolov8-n")
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): detections},
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )

    return gateway


def _identity(collector, category):
    (row,) = [
        row for row in collector._usage["k"].values() if row["category"] == category
    ]

    return row.get("roboflow_service_name"), row.get("roboflow_internal_secret")


@pytest.mark.parametrize(
    "query,body_source_info",
    [
        (f"?service_secret={CALLER_SECRET}", "svc"),
        (f"?source_info=svc&service_secret={CALLER_SECRET}", None),
    ],
    ids=["body-source-info", "query-source-info"],
)
def test_typed_route_request_row_keeps_the_server_service_identity(
    legacy_client, collector, detection_gateway, query, body_source_info
):
    client = legacy_client(detection_gateway)
    body = {"model_id": "ds/1", "api_key": "k", "image": _image()}
    if body_source_info is not None:
        body["source_info"] = body_source_info

    response = client.post(f"/infer/object_detection{query}", json=body)

    assert response.status_code == 200, response.text
    assert _identity(collector, "request") == OWN_IDENTITY
    assert _identity(collector, "model") == OWN_IDENTITY


@pytest.mark.parametrize("path", ["/workflows/run", "/infer/workflows"])
def test_workflow_route_request_row_keeps_the_server_service_identity(
    legacy_client, collector, path
):
    client = legacy_client(FakeGateway())

    response = client.post(
        f"{path}?source_info=svc&service_secret={CALLER_SECRET}",
        json={"specification": PASSTHROUGH_WF, "inputs": {"x": 3}, "api_key": "k"},
    )

    assert response.status_code == 200, response.text
    assert _identity(collector, "request") == OWN_IDENTITY
    assert _identity(collector, "workflows") == OWN_IDENTITY


def test_body_attributed_route_request_row_keeps_the_server_service_identity(
    collector, monkeypatch
):
    from inference_server.legacy.router import include_legacy_routers

    monkeypatch.setattr(configuration, "SAM3_3D_OBJECTS_ENABLED", True)
    app = FastAPI()
    app.state.usage_collector = collector
    include_legacy_routers(app)
    client = TestClient(app)

    response = client.post(
        f"/sam3_3d/infer?service_secret={CALLER_SECRET}",
        json={"api_key": "k", "model_id": "ws/model/7", "source_info": "svc"},
    )

    assert response.status_code == 501
    assert _identity(collector, "request") == OWN_IDENTITY


def _catch_all(client, query: str):
    response = client.post(
        f"/ds/1?api_key=k{query}",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    return response


def test_catch_all_request_row_takes_the_caller_service_identity(
    legacy_client, collector, detection_gateway
):
    client = legacy_client(detection_gateway)

    response = _catch_all(client, f"&source_info=svc&service_secret={CALLER_SECRET}")

    assert response.status_code == 200, response.text
    assert _identity(collector, "request") == ("svc", CALLER_SECRET)
    assert _identity(collector, "model") == OWN_IDENTITY


@pytest.mark.parametrize(
    "query",
    [
        f"&source_info=svc&source_info_origin=context&service_secret={CALLER_SECRET}",
        f"&source_info=external&service_secret={CALLER_SECRET}",
        f"&service_secret={CALLER_SECRET}",
        "&source_info=svc",
        "&source_info=svc&service_secret=",
    ],
    ids=[
        "inherited-source-info",
        "external-source-info",
        "default-source-info",
        "no-secret",
        "empty-secret",
    ],
)
def test_catch_all_request_row_keeps_the_server_service_identity(
    legacy_client, collector, detection_gateway, query
):
    client = legacy_client(detection_gateway)

    response = _catch_all(client, query)

    assert response.status_code == 200, response.text
    assert _identity(collector, "request") == OWN_IDENTITY
    assert _identity(collector, "model") == OWN_IDENTITY
