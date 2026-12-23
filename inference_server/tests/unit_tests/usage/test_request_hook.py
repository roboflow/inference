import asyncio
import base64
import io
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import urlencode

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image

from inference_models.errors import (
    ForbiddenModelAccessError,
    PaymentRequiredModelAccessError,
    RetryError,
    UnauthorizedModelAccessError,
    UsagePausedModelAccessError,
)
from inference_models.models.vllm_proxy.errors import VLLMConnectionError
from inference_models.weights_providers.roboflow import RoboflowModelMetadata
from inference_sdk.config import apply_duration_minimum, outbound_service_secret
from inference_server import configuration
from inference_server.errors import PayloadTooLargeError
from inference_server.framework import model_stat
from inference_server.gateway import _load_failure
from inference_server.legacy.errors import (
    SERVICE_MISCONFIGURATION_MESSAGE,
    VLLM_TIMEOUT_MESSAGE,
    VLLM_UNAVAILABLE_MESSAGE,
    InputImageLoadError,
    LegacyHTTPError,
)
from inference_server.usage import request_hook
from inference_server.usage.collector import UsageCollector
from inference_server.usage.request_hook import report_request_usage
from inference_server.usage.rows import (
    MODEL_CATEGORY,
    USAGE_SCOPE,
    exception_error_details,
    execution_duration,
    failure_status_reported_by,
)
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_embeddings import (
    _clip_gateway,
    _envelope,
    _gateway,
    _pretrained_gateway,
)

SECRET = "service-secret-1"
OBJECT_DETECTION = ("object-detection", "infer", "yolov8", "yolov8-n")


def _jpeg(w=8, h=6) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (w, h)).save(buffer, format="JPEG")

    return buffer.getvalue()


def _image(w=8, h=6) -> dict:
    return {"type": "base64", "value": base64.b64encode(_jpeg(w, h)).decode()}


def _det():
    return SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )


def _raising(error):
    def _raise(image, params):
        raise error

    return _raise


@pytest.fixture
def detection_gateway(fake_stat, perf_clock):
    fake_stat["ds/1"] = OBJECT_DETECTION

    def _slow_det(image, params):
        perf_clock.advance(0.02)
        return _det()

    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _slow_det},
        model_info={
            "ds/1": {
                "class_names": ["cat"],
                "actions": {"infer": {}},
                "input_height": 640,
                "input_width": 640,
            }
        },
    )

    return gateway


def _categories(usage_collector):
    return [row["category"] for row in usage_collector.rows]


def _rows_of(usage_collector, category):
    return [row for row in usage_collector.rows if row["category"] == category]


def _request_row(usage_collector):
    rows = _rows_of(usage_collector, "request")
    assert len(rows) == 1

    return rows[0]


def _model_row(usage_collector):
    rows = _rows_of(usage_collector, "model")
    assert len(rows) == 1

    return rows[0]


def _assert_success_row(row, *, resource_id, api_key="k"):
    assert row["category"] == "request"
    assert row["api_key"] == api_key
    assert row["resource_id"] == resource_id
    assert row["frames"] == 1
    assert row["billable"] is True
    assert row["error_type"] is None
    assert row["error_status_code"] is None
    assert row["roboflow_internal_secret"] is None
    details = row["resource_details"]
    assert "error" not in details
    assert "dedicated_deployment_id" not in details
    assert "device_id" not in details


def _classifier_embeddings_gateway():
    gateway = _gateway(
        "ds/1",
        "feature_vector",
        lambda image, params: _envelope("feature_vector", [1.0, 2.0]),
    )

    return gateway


@pytest.mark.parametrize(
    "model_id, registry, build_gateway, architecture, task_type",
    [
        (
            "ds/1",
            {"ds/1": ("classification", "infer", "resnet", "resnet18")},
            _classifier_embeddings_gateway,
            "resnet",
            "classification",
        ),
        (
            "dinov2/small",
            {"dinov2/small": ("embedding", "embed_images", "dinov2", "small")},
            _pretrained_gateway,
            "dinov2",
            "embedding",
        ),
        ("clip/ViT-B-16", {}, _clip_gateway, "clip", "embedding"),
    ],
    ids=["classifier", "pretrained", "clip"],
)
def test_embedding_request_records_billable_model_frames_for_every_image(
    usage_client,
    usage_collector,
    fake_stat,
    model_id,
    registry,
    build_gateway,
    architecture,
    task_type,
):
    fake_stat.update(registry)
    client = usage_client(build_gateway())

    response = client.post(
        "/infer/embeddings",
        json={"model_id": model_id, "api_key": "k", "image": [_image(), _image()]},
    )

    assert response.status_code == 200, response.text
    models = _rows_of(usage_collector, "model")
    assert sum(row["frames"] for row in models) == 2
    assert {row["resource_id"] for row in models} == {model_id}
    assert all(row["billable"] for row in models)
    details = [row["resource_details"] for row in models]
    assert {detail["model_architecture"] for detail in details} == {architecture}
    assert {detail["task_type"] for detail in details} == {task_type}


@pytest.mark.parametrize(
    "envelope, image, status_code, error_type, error_status_code",
    [
        (_raising(RuntimeError("out of memory")), _image(), 500, "RuntimeError", 500),
        (_raising(ValueError("bad shape")), _image(), 400, "ModelInputError", None),
        (
            _raising(PayloadTooLargeError("too large")),
            _image(),
            413,
            "PayloadTooLargeError",
            None,
        ),
        (
            _raising(AssertionError("not reached")),
            {"type": "base64", "value": "bm90LWFuLWltYWdl"},
            400,
            "InputImageLoadError",
            None,
        ),
    ],
    ids=["server_error", "model_input_error", "payload_too_large", "unreadable_image"],
)
def test_failed_embedding_call_reports_a_status_only_for_a_server_error(
    usage_client,
    usage_collector,
    fake_stat,
    envelope,
    image,
    status_code,
    error_type,
    error_status_code,
):
    fake_stat["ds/1"] = ("classification", "infer", "resnet", "resnet18")
    client = usage_client(_gateway("ds/1", "feature_vector", envelope))

    response = client.post(
        "/infer/embeddings",
        json={"model_id": "ds/1", "api_key": "k", "image": [image] * 3},
    )

    assert response.status_code == status_code, response.text
    model = _model_row(usage_collector)
    assert model["frames"] == 3
    assert model["error_type"] == error_type
    assert model["error_status_code"] == error_status_code


def _server_error_status(error):
    return None if isinstance(error, ValueError) else 500


@pytest.mark.parametrize(
    "error, expected_status_code",
    [
        (RuntimeError("out of memory"), 500),
        (ValueError("bad input"), None),
        (LegacyHTTPError(503, "busy"), 503),
        (InputImageLoadError("bad image"), None),
    ],
    ids=["server_error", "client_error", "own_status", "image_load_error"],
)
def test_bound_failure_status_fills_in_only_a_missing_status(
    error, expected_status_code
):
    with failure_status_reported_by(_server_error_status):
        details = exception_error_details(error, (), category=MODEL_CATEGORY)

    assert details.get("error_status_code") == expected_status_code


def test_error_without_a_status_has_none_unless_a_route_binds_one():
    details = exception_error_details(
        RuntimeError("out of memory"), (), category=MODEL_CATEGORY
    )

    assert "error_status_code" not in details


@pytest.mark.parametrize("category", ["request", "workflows", "workflow_block"])
def test_only_a_model_row_reports_a_bound_failure_status(category):
    with failure_status_reported_by(_server_error_status):
        details = exception_error_details(
            RuntimeError("out of memory"), (), category=category
        )

    assert "error_status_code" not in details


@pytest.mark.parametrize(
    "error, status_code, error_type, error_status_code",
    [
        (RuntimeError("CUDA out of memory"), 500, "RuntimeError", 500),
        (ValueError("bad shape"), 400, "ModelInputError", None),
    ],
    ids=["out_of_memory", "model_input_error"],
)
def test_failed_detection_reports_a_status_only_on_its_model_row(
    usage_client,
    usage_collector,
    fake_stat,
    error,
    status_code,
    error_type,
    error_status_code,
):
    fake_stat["ds/1"] = OBJECT_DETECTION
    gateway = FakeGateway(predictions={("ds/1", "infer"): _raising(error)})
    client = usage_client(gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == status_code, response.text
    request_row = _request_row(usage_collector)
    model_row = _model_row(usage_collector)
    assert request_row["error_type"] == model_row["error_type"] == error_type
    assert request_row["error_status_code"] is None
    # The platform leaves a Serverless row with a 5xx status out of billing.
    assert model_row["error_status_code"] == error_status_code
    assert model_row["resource_details"].get("error_status_code") == error_status_code


def test_object_detection_request_records_one_billable_row(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert _categories(usage_collector) == ["model", "request"]
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="ds/1")
    assert "source" not in row["resource_details"]
    assert "source_info" not in row["resource_details"]
    assert row["roboflow_service_name"] is None
    model = _model_row(usage_collector)
    assert model == {
        "api_key": "k",
        "category": "model",
        "resource_id": "ds/1",
        "resource_details": {
            "model_architecture": "yolov8",
            "model_variant": "yolov8-n",
            "task_type": "object-detection",
            "model_input_height": 640,
            "model_input_width": 640,
        },
        "frames": 1,
        "execution_duration": model["execution_duration"],
        "fps": 0.0,
        "source_duration": 0.0,
        "billable": True,
        "is_preview": False,
        "error_type": None,
        "error_status_code": None,
        "roboflow_service_name": None,
        "roboflow_internal_secret": None,
        "megapixel_buckets": {
            "0.25-0.5": {
                "processed_frames": 1,
                "execution_duration": model["execution_duration"],
            }
        },
    }
    assert model["execution_duration"] == pytest.approx(0.02)
    assert row["execution_duration"] >= model["execution_duration"]


def test_source_tags_and_deployment_ids_are_recorded(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "DEDICATED_DEPLOYMENT_ID", "dd-1")
    monkeypatch.setattr(configuration, "DEVICE_ID", "device-1")
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection?source=sdk&source_info=sdk-1.0",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    for row in (_request_row(usage_collector), _model_row(usage_collector)):
        details = row["resource_details"]
        assert details["dedicated_deployment_id"] == "dd-1"
        assert details["device_id"] == "device-1"
        assert details["source"] == "sdk"
        assert details["source_info"] == "sdk-1.0"
    assert _request_row(usage_collector)["roboflow_service_name"] is None
    assert _model_row(usage_collector)["roboflow_service_name"] == "sdk-1.0"


def test_source_tags_of_the_body_are_used_and_external_is_dropped(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection?source=external",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": _image(),
            "source": "ignored-by-query-external",
            "source_info": "body-info",
        },
    )

    assert response.status_code == 200, response.text
    details = _request_row(usage_collector)["resource_details"]
    assert details["source"] == "ignored-by-query-external"
    assert details["source_info"] == "body-info"


def test_anonymous_request_is_attributed_to_the_default_api_key(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection", json={"model_id": "ds/1", "image": _image()}
    )

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["api_key"] == "env-key"
    assert _model_row(usage_collector)["api_key"] == "env-key"


def test_batch_request_counts_one_frame_per_image_on_the_model_row(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": [_image()] * 3},
    )

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["frames"] == 1
    model = _model_row(usage_collector)
    assert model["frames"] == 3
    assert model["megapixel_buckets"] == {
        "0.25-0.5": {
            "processed_frames": 3,
            "execution_duration": model["execution_duration"],
        }
    }


def test_backend_failure_records_an_error_row(usage_client, usage_collector, fake_stat):
    fake_stat["ds/1"] = OBJECT_DETECTION
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _raising(ValueError("bad shape"))}
    )
    client = usage_client(gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 400
    row = _request_row(usage_collector)
    assert row["resource_id"] == "ds/1"
    assert row["error_type"] == "ModelInputError"
    assert row["error_status_code"] is None
    assert row["resource_details"]["error"] == "ModelInputError: bad shape"
    assert row["resource_details"]["error_type"] == "ModelInputError"
    model = _model_row(usage_collector)
    assert model["resource_id"] == "ds/1"
    assert model["frames"] == 1
    assert model["execution_duration"] > 0
    assert model["error_type"] == "ModelInputError"
    assert model["resource_details"]["error"] == "ModelInputError: bad shape"
    assert model["resource_details"]["error_type"] == "ModelInputError"
    assert row["execution_duration"] >= model["execution_duration"]


def test_registry_denial_records_the_cause_as_error_type(
    usage_client, usage_collector, fake_stat
):
    fake_stat["ds/1"] = UnauthorizedModelAccessError("denied")
    client = usage_client(FakeGateway())

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 401
    assert _categories(usage_collector) == ["request"]
    row = _request_row(usage_collector)
    assert row["error_type"] == "UnauthorizedModelAccessError"
    assert row["resource_details"]["error"] == "UnauthorizedModelAccessError: denied"
    assert "error_status_code" not in row["resource_details"]


def _posted_rows(
    usage_client,
    gateway,
    monkeypatch,
    *,
    path="/infer/object_detection",
    body=None,
):
    posts = []

    def _post(url, **kwargs):
        posts.append(kwargs["json"])
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr("inference_server.usage.delivery.requests.post", _post)
    collector = UsageCollector()
    monkeypatch.setattr(
        "inference_server.app._start_usage_collector", lambda: collector
    )
    client = usage_client(gateway)

    response = client.post(
        path,
        json=body or {"model_id": "ds/1", "api_key": "k", "image": _image()},
    )
    client.__exit__(None, None, None)

    assert len(posts) == 1
    rows = posts[0]

    return response, rows


@pytest.mark.parametrize(
    "error,status_code",
    [
        (PaymentRequiredModelAccessError("no credits"), 402),
        (ForbiddenModelAccessError("forbidden"), 403),
        (UsagePausedModelAccessError("paused"), 423),
    ],
)
def test_registry_refusal_posts_the_status_and_type_of_the_refusal(
    usage_client, fake_stat, monkeypatch, error, status_code
):
    fake_stat["ds/1"] = error

    response, rows = _posted_rows(usage_client, FakeGateway(), monkeypatch)

    assert response.status_code == status_code
    assert [row["category"] for row in rows] == ["request"]
    details = json.loads(rows[0]["resource_details"])
    assert details["error_type"] == type(error).__name__
    assert details["error_status_code"] == status_code


def test_vlm_model_row_posts_the_descriptor_the_legacy_server_reports(
    usage_client, fake_stat, monkeypatch
):
    fake_stat["qwen3_5-0.8b"] = ("vlm", "prompt", "qwen3_5", "qwen3_5-0.8b")
    gateway = FakeGateway(
        predictions={("qwen3_5-0.8b", "prompt"): ["a cat"]},
        model_info={"qwen3_5-0.8b": {"actions": {"prompt": {}}}},
    )

    response, rows = _posted_rows(
        usage_client,
        gateway,
        monkeypatch,
        path="/infer/lmm",
        body={
            "model_id": "qwen3_5-0.8b",
            "image": _image(),
            "prompt": "what is it?",
            "api_key": "k",
        },
    )

    assert response.status_code == 200, response.text
    (model,) = [row for row in rows if row["category"] == "model"]
    details = json.loads(model["resource_details"])
    assert details == {
        "billable": True,
        "model_architecture": "qwen3_5-0.8b",
        "task_type": "lmm",
    }


def test_rfdetr_nas_model_row_posts_the_registry_latency_the_platform_prices(
    usage_client, monkeypatch
):
    meta = RoboflowModelMetadata.model_validate(
        {
            "type": "external-model-metadata-v1",
            "modelId": "ds/1",
            "modelArchitecture": "rfdetr",
            "modelVariant": "rfdetr-nas",
            "taskType": "object-detection",
            "modelPackages": [],
            "modelLatencyMs": 3.5,
        }
    )
    monkeypatch.setattr(model_stat, "get_one_page_of_model_metadata", lambda **_: meta)
    monkeypatch.setattr(model_stat, "_get_model_stat", lambda **_: meta)
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _det()},
        model_info={
            "ds/1": {
                "class_names": ["cat"],
                "actions": {"infer": {}},
                "input_height": 640,
                "input_width": 640,
            }
        },
    )

    response, rows = _posted_rows(usage_client, gateway, monkeypatch)

    assert response.status_code == 200, response.text
    (model,) = [row for row in rows if row["category"] == "model"]
    details = json.loads(model["resource_details"])
    assert details == {
        "billable": True,
        "model_architecture": "rfdetr",
        "model_variant": "rfdetr-nas",
        "task_type": "object-detection",
        "model_latency_ms": 3.5,
        "model_input_height": 640,
        "model_input_width": 640,
    }
    assert type(details["model_latency_ms"]) is float


@pytest.mark.parametrize(
    "error",
    [OSError("unreachable"), RetryError("retries exhausted")],
)
def test_wrapped_registry_failure_without_a_status_posts_no_status(
    usage_client, fake_stat, monkeypatch, error
):
    fake_stat["ds/1"] = error

    _, rows = _posted_rows(usage_client, FakeGateway(), monkeypatch)

    assert [row["category"] for row in rows] == ["request"]
    details = json.loads(rows[0]["resource_details"])
    assert "error_status_code" not in details


def test_invalid_image_records_the_legacy_error_type_without_a_status(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {"type": "base64", "value": "bm90LWFuLWltYWdl"},
        },
    )

    assert response.status_code == 400
    row = _request_row(usage_collector)
    assert row["error_type"] == "InputImageLoadError"
    assert row["error_status_code"] is None
    assert row["resource_details"]["error"].startswith("InputImageLoadError: ")


def test_wrong_task_type_is_an_error_row_with_the_status(
    usage_client, usage_collector, fake_stat
):
    fake_stat["ds/1"] = ("classification", "infer")
    client = usage_client(FakeGateway())

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 400
    row = _request_row(usage_collector)
    assert (row["error_type"], row["error_status_code"]) == ("LegacyHTTPError", 400)


def _all_log_text(caplog) -> str:
    formatter = logging.Formatter()

    return "\n".join(formatter.format(record) for record in caplog.records)


def test_planted_key_is_absent_from_the_error_and_the_logs(
    usage_client, usage_collector, fake_stat, caplog
):
    fake_stat["ds/1"] = OBJECT_DETECTION
    message = "https://api.roboflow.com/x?api_key=PLANTED-KEY api_key=PLANTED-KEY"
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _raising(RuntimeError(message))}
    )
    client = usage_client(gateway)

    with caplog.at_level(logging.DEBUG):
        response = client.post(
            "/infer/object_detection",
            json={"model_id": "ds/1", "api_key": "k", "image": _image()},
        )

    assert response.status_code == 500
    row = _request_row(usage_collector)
    assert "PLANTED-KEY" not in row["resource_details"]["error"]
    assert row["resource_details"]["error"].startswith("RuntimeError: ")
    assert any(record.exc_info for record in caplog.records)
    assert "PLANTED-KEY" not in _all_log_text(caplog)


def test_bare_request_credentials_are_absent_from_the_error_and_the_logs(
    usage_client, usage_collector, fake_stat, caplog
):
    fake_stat["ds/1"] = OBJECT_DETECTION
    message = (
        "upstream said REQUEST-KEY-123 and SERVICE-SECRET-9 api_key=REQUEST-KEY-123 "
        "again REQUEST-KEY-123"
    )
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _raising(RuntimeError(message))}
    )
    client = usage_client(gateway)

    with caplog.at_level(logging.DEBUG):
        caplog.set_level(logging.WARNING, logger="httpx")
        response = client.post(
            "/infer/object_detection?service_secret=SERVICE-SECRET-9",
            json={"model_id": "ds/1", "api_key": "REQUEST-KEY-123", "image": _image()},
        )

    assert response.status_code == 500
    error = _request_row(usage_collector)["resource_details"]["error"]
    assert error.startswith("RuntimeError: upstream said *** and *** ")
    assert "REQUEST-KEY-123" not in error
    assert "SERVICE-SECRET-9" not in error
    assert any(record.exc_info for record in caplog.records)
    log_text = _all_log_text(caplog)
    assert "REQUEST-KEY-123" not in log_text
    assert "SERVICE-SECRET-9" not in log_text


def test_credentials_shorter_than_six_characters_are_not_searched_by_value(
    usage_client, usage_collector, fake_stat
):
    fake_stat["ds/1"] = OBJECT_DETECTION
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _raising(RuntimeError("model abcde failed"))}
    )
    client = usage_client(gateway)

    client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "abcde", "image": _image()},
    )

    error = _request_row(usage_collector)["resource_details"]["error"]
    assert error == "RuntimeError: model abcde failed"


def test_error_message_is_bounded(usage_client, usage_collector, fake_stat):
    fake_stat["ds/1"] = OBJECT_DETECTION
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _raising(RuntimeError("x" * 2000))}
    )
    client = usage_client(gateway)

    client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    error = _request_row(usage_collector)["resource_details"]["error"]
    assert error == "RuntimeError: " + "x" * 512


@pytest.mark.parametrize(
    "path,task_type",
    [
        ("/infer/instance_segmentation", "instance-segmentation"),
        ("/infer/classification", "classification"),
        ("/infer/keypoints_detection", "keypoint-detection"),
    ],
)
def test_other_cv_routes_record_the_wrong_task_type_as_an_error_row(
    usage_client, usage_collector, fake_stat, path, task_type
):
    fake_stat["ds/1"] = ("unknown-task", "infer")
    client = usage_client(FakeGateway())

    response = client.post(
        path, json={"model_id": "ds/1", "api_key": "k", "image": _image()}
    )

    assert response.status_code == 400, response.text
    row = _request_row(usage_collector)
    assert row["resource_id"] == "ds/1"
    assert row["error_status_code"] == 400


def _catch_all(client, query: str, **kwargs):
    return client.post(
        f"/ds/1?api_key=k{query}",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        **kwargs,
    )


def test_catch_all_post_records_a_row_keyed_by_the_path(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = _catch_all(client, "&source=sdk&source_info=sdk-2")

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="ds/1")
    assert row["resource_details"]["source"] == "sdk"
    assert row["resource_details"]["source_info"] == "sdk-2"
    assert _model_row(usage_collector)["resource_id"] == "ds/1"
    assert row["roboflow_service_name"] == "sdk-2"


def test_catch_all_default_source_tags_are_not_recorded(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = _catch_all(client, "")

    assert response.status_code == 200, response.text
    details = _request_row(usage_collector)["resource_details"]
    assert "source" not in details and "source_info" not in details


def test_catch_all_get_records_a_row(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    async def _fetch(urls, destination_policy=None):
        return [_jpeg() for _ in urls], None

    monkeypatch.setattr("inference_server.legacy.common.fetch_images_from_urls", _fetch)
    client = usage_client(detection_gateway)

    response = client.get("/ds/1?api_key=k&image=https://images.example.com/cat.jpg")

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="ds/1")
    assert _model_row(usage_collector)["frames"] == 1


def test_catch_all_missing_content_type_is_an_error_row(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = client.post("/ds/1?api_key=k")

    assert response.status_code == 400
    row = _request_row(usage_collector)
    assert row["resource_id"] == "ds/1"
    assert (row["error_type"], row["error_status_code"]) == ("LegacyHTTPError", 400)


def test_catch_all_refuses_countinference_false_without_a_secret(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = _catch_all(client, "&countinference=false")

    assert response.status_code == 500
    assert response.json() == {"message": SERVICE_MISCONFIGURATION_MESSAGE}
    assert not any(call[0] == "infer" for call in detection_gateway.calls)
    row = _request_row(usage_collector)
    assert row["billable"] is True
    assert row["error_type"] == "MissingServiceSecretError"
    assert row["error_status_code"] == 500


def test_catch_all_refuses_countinference_false_with_a_wrong_secret(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = _catch_all(client, "&countinference=false&service_secret=wrong")

    assert response.status_code == 500
    assert _request_row(usage_collector)["error_type"] == "MissingServiceSecretError"


def test_catch_all_refuses_countinference_false_when_no_secret_is_configured(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", None)
    client = usage_client(detection_gateway)

    response = _catch_all(client, f"&countinference=false&service_secret={SECRET}")

    assert response.status_code == 500
    assert _request_row(usage_collector)["error_type"] == "MissingServiceSecretError"


@pytest.mark.parametrize("spelling", ["false", "0", "no", "off"])
def test_catch_all_with_a_valid_secret_is_served_and_not_billable(
    usage_client, usage_collector, detection_gateway, monkeypatch, spelling
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = _catch_all(
        client, f"&countinference={spelling}&service_secret={SECRET}&source_info=svc"
    )

    assert response.status_code == 200, response.text
    for row in (_request_row(usage_collector), _model_row(usage_collector)):
        assert row["billable"] is False
        assert row["error_type"] is None
        assert row["roboflow_service_name"] == "svc"
    assert _request_row(usage_collector)["roboflow_internal_secret"] == SECRET
    assert _model_row(usage_collector)["roboflow_internal_secret"] is None


def test_catch_all_countinference_true_with_a_secret_stays_billable(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = _catch_all(client, f"&countinference=true&service_secret={SECRET}")

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["billable"] is True


def test_infer_route_ignores_countinference_false_without_a_secret(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection?countinference=false",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    assert row["billable"] is True
    assert row["error_type"] is None


@pytest.mark.parametrize("spelling", ["false", "0", "no", "off"])
def test_infer_route_with_a_valid_secret_is_not_billable(
    usage_client, usage_collector, detection_gateway, monkeypatch, spelling
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = client.post(
        f"/infer/object_detection?countinference={spelling}&service_secret={SECRET}",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["billable"] is False
    assert _model_row(usage_collector)["billable"] is False


def test_authenticated_opt_out_forwards_the_service_secret_to_remote_calls(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    seen = []
    original = detection_gateway.infer

    async def _infer(**kwargs):
        seen.append(outbound_service_secret.get())
        return await original(**kwargs)

    detection_gateway.infer = _infer
    client = usage_client(detection_gateway)

    plain = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )
    opted_out = client.post(
        f"/infer/object_detection?countinference=false&service_secret={SECRET}",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert plain.status_code == opted_out.status_code == 200
    assert seen == [None, SECRET]
    assert outbound_service_secret.get() is None


def test_opt_out_with_the_secondary_value_forwards_the_primary_value(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET_SECONDARY", "n3w")
    seen = []
    original = detection_gateway.infer

    async def _infer(**kwargs):
        seen.append(outbound_service_secret.get())
        return await original(**kwargs)

    detection_gateway.infer = _infer
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection?countinference=false&service_secret=n3w",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["billable"] is False
    assert seen == [SECRET]
    assert outbound_service_secret.get() is None


def _clip_gateway():
    gateway = FakeGateway(
        predictions={
            ("clip/ViT-B-16", "embed_text"): lambda image, params: np.array(
                [[1.0, 0.0]] * len(params["texts"])
            ),
            ("clip/ViT-B-16", "embed_images"): lambda image, params: np.array(
                [[1.0, 0.0]]
            ),
        },
        model_info={
            "clip/ViT-B-16": {
                "actions": {"embed_text": {}, "embed_images": {}, "compare": {}}
            }
        },
    )

    return gateway


def test_clip_embed_text_records_a_text_only_invocation(usage_client, usage_collector):
    client = usage_client(_clip_gateway())

    response = client.post("/clip/embed_text", json={"text": "hello", "api_key": "k"})

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="clip/ViT-B-16")
    model = _model_row(usage_collector)
    assert model["resource_id"] == "clip/ViT-B-16"
    assert model["resource_details"] == {
        "model_architecture": "clip",
        "model_variant": "ViT-B-16",
        "task_type": "embedding",
    }
    assert model["frames"] == 1
    assert model["megapixel_buckets"] == {
        "unknown": {
            "processed_frames": 1,
            "execution_duration": model["execution_duration"],
        }
    }


def test_clip_embed_image_batch_records_one_model_row_for_the_request(
    usage_client, usage_collector
):
    client = usage_client(_clip_gateway())

    response = client.post(
        "/clip/embed_image", json={"image": [_image()] * 4, "api_key": "k"}
    )

    assert response.status_code == 200, response.text
    assert _categories(usage_collector) == ["model", "request"]
    model = _model_row(usage_collector)
    assert model["resource_id"] == "clip/ViT-B-16"
    assert model["frames"] == 4
    assert model["megapixel_buckets"] == {
        "0-0.25": {
            "processed_frames": 4,
            "execution_duration": pytest.approx(model["execution_duration"]),
        }
    }


def test_clip_compare_records_one_model_row_counting_the_images_only(
    usage_client, usage_collector
):
    client = usage_client(_clip_gateway())

    response = client.post(
        "/clip/compare",
        json={
            "api_key": "k",
            "subject": _image(),
            "subject_type": "image",
            "prompt": {"x": "b", "y": "c"},
            "prompt_type": "text",
        },
    )

    assert response.status_code == 200, response.text
    assert _categories(usage_collector) == ["model", "request"]
    row = _request_row(usage_collector)
    assert row["resource_id"] == "clip/ViT-B-16"
    model = _model_row(usage_collector)
    assert model["resource_id"] == "clip/ViT-B-16"
    assert model["frames"] == 1
    assert model["megapixel_buckets"] == {
        "0-0.25": {
            "processed_frames": 1,
            "execution_duration": pytest.approx(model["execution_duration"]),
        }
    }


def test_clip_compare_with_image_prompts_counts_every_image(
    usage_client, usage_collector
):
    client = usage_client(_clip_gateway())

    response = client.post(
        "/clip/compare",
        json={
            "api_key": "k",
            "subject": _image(),
            "subject_type": "image",
            "prompt": {"x": _image(), "y": _image()},
            "prompt_type": "image",
        },
    )

    assert response.status_code == 200, response.text
    assert _categories(usage_collector) == ["model", "request"]
    assert _model_row(usage_collector)["frames"] == 3


def test_embedding_failing_on_the_first_image_still_counts_every_image(
    usage_client, usage_collector
):
    gateway = _clip_gateway()
    gateway.predictions[("clip/ViT-B-16", "embed_images")] = _raising(
        RuntimeError("down")
    )
    client = usage_client(gateway)

    response = client.post(
        "/clip/embed_image", json={"image": [_image()] * 3, "api_key": "k"}
    )

    assert response.status_code == 500
    assert _categories(usage_collector) == ["model", "request"]
    model = _model_row(usage_collector)
    assert model["frames"] == 3
    assert model["error_type"] == "RuntimeError"
    assert model["megapixel_buckets"]["0-0.25"]["processed_frames"] == 3
    assert _request_row(usage_collector)["error_type"] == "RuntimeError"


def test_fanned_out_embedding_call_is_floored_once(
    usage_client, usage_collector, monkeypatch, perf_clock
):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", True)
    gateway = _clip_gateway()
    slow = gateway.predictions[("clip/ViT-B-16", "embed_images")]

    def _slow(image, params):
        perf_clock.advance(0.02)
        return slow(image, params)

    gateway.predictions[("clip/ViT-B-16", "embed_images")] = _slow
    client = usage_client(gateway)
    token = apply_duration_minimum.set(True)
    try:
        response = client.post(
            "/clip/embed_image", json={"image": [_image()] * 3, "api_key": "k"}
        )
    finally:
        apply_duration_minimum.reset(token)

    assert response.status_code == 200, response.text
    model = _model_row(usage_collector)
    assert model["frames"] == 3
    assert model["execution_duration"] == 0.1
    assert model["megapixel_buckets"] == {
        "0-0.25": {"processed_frames": 3, "execution_duration": 0.1}
    }


def test_perception_encoder_keeps_the_requested_model_id(usage_client, usage_collector):
    gateway = FakeGateway(
        predictions={
            ("perception-encoder/PE-Core-L14-336", "embed_text"): np.array([[1.0]])
        },
        model_info={
            "perception-encoder/PE-Core-L14-336": {"actions": {"embed_text": {}}}
        },
    )
    client = usage_client(gateway)

    response = client.post(
        "/perception_encoder/embed_text", json={"text": "hi", "api_key": "k"}
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    assert row["resource_id"] == "perception_encoder/PE-Core-L14-336"
    model = _model_row(usage_collector)
    assert model["resource_id"] == "perception_encoder/PE-Core-L14-336"
    assert model["resource_details"]["model_architecture"] == "perception_encoder"
    assert model["resource_details"]["model_variant"] == "PE-Core-L14-336"


def test_aliased_model_id_is_kept_as_requested_on_the_model_row(
    usage_client, usage_collector, fake_stat
):
    fake_stat["coco/3"] = OBJECT_DETECTION
    gateway = FakeGateway(
        predictions={("coco/3", "infer"): _det()},
        model_info={"coco/3": {"class_names": ["cat"]}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "yolov8n-640", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    assert row["resource_id"] == "yolov8n-640"
    assert _model_row(usage_collector)["resource_id"] == "yolov8n-640"


def test_doctr_records_a_structured_ocr_invocation(usage_client, usage_collector):
    gateway = FakeGateway(
        predictions={
            ("doctr/default", "infer"): (
                ["hi"],
                [
                    SimpleNamespace(
                        xyxy=np.zeros((0, 4)),
                        confidence=np.zeros(0),
                        class_id=np.zeros(0),
                    )
                ],
            )
        },
        model_info={"doctr/default": {"actions": {"infer": {}}}},
    )
    client = usage_client(gateway)

    response = client.post("/doctr/ocr", json={"image": _image(), "api_key": "k"})

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="doctr/default")
    model = _model_row(usage_collector)
    assert model["resource_id"] == "doctr/default"
    assert model["resource_details"]["task_type"] == "ocr"
    assert model["frames"] == 1


def test_grounding_dino_records_an_open_vocabulary_invocation(
    usage_client, usage_collector
):
    model_id = "grounding_dino/default"
    gateway = FakeGateway(
        predictions={(model_id, "infer"): _det()},
        model_info={model_id: {"actions": {"infer": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/grounding_dino/infer",
        json={"image": _image(), "api_key": "k", "text": ["cat"]},
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id=model_id)
    model = _model_row(usage_collector)
    assert model["resource_id"] == model_id
    assert model["resource_details"]["model_architecture"] == "grounding-dino"
    assert model["resource_details"]["task_type"] == "object-detection"


def test_yolo_world_404_is_an_error_row(usage_client, usage_collector):
    client = usage_client(FakeGateway())

    response = client.post(
        "/yolo_world/infer", json={"image": _image(), "api_key": "k", "text": ["cat"]}
    )

    assert response.status_code == 404
    row = _request_row(usage_collector)
    assert row["resource_id"] == "unknown"
    assert (row["error_type"], row["error_status_code"]) == ("LegacyHTTPError", 404)


def test_lmm_path_route_records_the_path_model(
    usage_client, usage_collector, fake_stat
):
    fake_stat["smolvlm2/x"] = ("vlm", "prompt", "smolvlm2", "2.2b")
    gateway = FakeGateway(
        predictions={("smolvlm2/x", "prompt"): ["a cat"]},
        model_info={"smolvlm2/x": {"actions": {"prompt": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/infer/lmm/smolvlm2/x",
        json={
            "model_id": "smolvlm2/x",
            "image": _image(),
            "prompt": "what is it?",
            "api_key": "k",
        },
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="smolvlm2/x")
    model = _model_row(usage_collector)
    assert model["resource_id"] == "smolvlm2/x"
    assert model["resource_details"]["task_type"] == "lmm"
    assert model["resource_details"]["model_variant"] == "x"


def test_lmm_model_id_mismatch_records_the_http_exception(
    usage_client, usage_collector, fake_stat
):
    fake_stat["smolvlm2/x"] = ("vlm", "prompt")
    client = usage_client(FakeGateway())

    response = client.post(
        "/infer/lmm/smolvlm2/x",
        json={"model_id": "other/1", "image": _image(), "prompt": "hi", "api_key": "k"},
    )

    assert response.status_code == 400
    row = _request_row(usage_collector)
    assert (row["error_type"], row["error_status_code"]) == ("HTTPException", 400)


def test_depth_estimation_records_the_default_model(usage_client, usage_collector):
    gateway = FakeGateway(
        predictions={
            ("depth-anything-v2/small", "infer"): np.array(
                [[0.0, 1.0], [2.0, 3.0]], dtype=np.float32
            )
        },
        model_info={"depth-anything-v2/small": {"actions": {"infer": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/infer/depth-estimation", json={"image": _image(), "api_key": "k"}
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="depth-anything-v2/small")
    details = _model_row(usage_collector)["resource_details"]
    assert details["model_architecture"] == "depth-anything-v2"
    assert details["model_variant"] == "small"
    assert details["task_type"] == "depth-estimation"


def test_sam2_embed_image_records_an_interactive_segmentation_invocation(
    usage_client, usage_collector
):
    from inference_model_manager.hash_namespacing import namespace_client_hash_id

    gateway = FakeGateway(
        predictions={
            ("sam2/hiera_large", "embed"): [
                SimpleNamespace(image_hash=namespace_client_hash_id("img-1", "k"))
            ]
        },
        model_info={"sam2/hiera_large": {"actions": {"embed": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/sam2/embed_image",
        json={"image": _image(), "image_id": "img-1", "api_key": "k"},
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="sam2/hiera_large")
    details = _model_row(usage_collector)["resource_details"]
    assert details["model_architecture"] == "sam2"
    assert details["model_variant"] == "hiera_large"
    assert details["task_type"] == "unsupervised-segmentation"
    assert "execution_mode" not in row["resource_details"]


def test_sam3_concept_segment_records_the_execution_mode(
    usage_client, usage_collector, monkeypatch
):
    monkeypatch.setattr(configuration, "SAM3_EXEC_MODE", "local")
    gateway = FakeGateway(
        predictions={
            ("sam3/sam3_final", "segment"): [
                SimpleNamespace(masks=np.zeros((0, 6, 8)), scores=np.zeros((0,)))
            ]
        },
        model_info={"sam3/sam3_final": {"actions": {"segment": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/sam3/concept_segment?source=app&source_info=app-info",
        json={
            "image": _image(),
            "model_id": "sam3/sam3_final",
            "prompts": [{"text": "cat"}],
            "api_key": "k",
        },
    )

    row = _request_row(usage_collector)
    assert row["resource_id"] == "sam3/sam3_final"
    assert row["resource_details"]["execution_mode"] == "local"
    assert row["resource_details"]["source"] == "app"
    assert row["resource_details"]["source_info"] == "app-info"
    assert (row["error_type"] is None) == (response.status_code == 200)


@pytest.mark.parametrize(
    "path,flag",
    [
        ("/sam3_3d/infer", "SAM3_3D_OBJECTS_ENABLED"),
    ],
)
def test_501_stubs_record_an_error_row(usage_collector, monkeypatch, path, flag):
    from inference_server.legacy.router import include_legacy_routers

    monkeypatch.setattr(configuration, flag, True)
    app = FastAPI()
    app.state.usage_collector = usage_collector
    include_legacy_routers(app)
    client = TestClient(app)

    response = client.post(f"{path}?api_key=k", json={})

    assert response.status_code == 501
    row = _request_row(usage_collector)
    assert row["resource_id"] == "unknown"
    assert row["api_key"] == "k"
    assert (row["error_type"], row["error_status_code"]) == ("LegacyHTTPError", 501)
    assert _categories(usage_collector) == ["request"]


STUB_ROUTES = [
    ("/sam3_3d/infer", "SAM3_3D_OBJECTS_ENABLED"),
]


def _stub_client(usage_collector, monkeypatch, flag):
    from inference_server.legacy.router import include_legacy_routers

    monkeypatch.setattr(configuration, flag, True)
    app = FastAPI()
    app.state.usage_collector = usage_collector
    include_legacy_routers(app)

    return TestClient(app)


@pytest.mark.parametrize("path,flag", STUB_ROUTES)
def test_501_stubs_attribute_the_row_to_the_body_key_and_model(
    usage_collector, monkeypatch, path, flag
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")
    client = _stub_client(usage_collector, monkeypatch, flag)

    response = client.post(
        path,
        json={
            "api_key": "body-key",
            "model_id": "ws/model/7",
            "source": "body-source",
            "source_info": "body-info",
        },
    )

    assert response.status_code == 501
    row = _request_row(usage_collector)
    assert row["api_key"] == "body-key"
    assert row["resource_id"] == "ws/model/7"
    assert row["resource_details"]["source"] == "body-source"
    assert row["resource_details"]["source_info"] == "body-info"
    assert row["roboflow_service_name"] is None
    assert (row["error_type"], row["error_status_code"]) == ("LegacyHTTPError", 501)


@pytest.mark.parametrize(
    "content",
    [b"not json", b"[1, 2]", b'"text"', b"", b'{"api_key": 5, "model_id": ["x"]}'],
)
def test_501_stub_with_an_unusable_body_gets_no_body_attribution(
    usage_collector, monkeypatch, content
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")
    client = _stub_client(usage_collector, monkeypatch, "SAM3_3D_OBJECTS_ENABLED")

    response = client.post("/sam3_3d/infer", content=content)

    assert response.status_code == 501
    row = _request_row(usage_collector)
    assert row["api_key"] == "env-key"
    assert row["resource_id"] == "unknown"


def test_validation_failure_answers_422_and_records_no_row(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection", json={"api_key": "k", "image": _image()}
    )

    assert response.status_code == 422
    assert usage_collector.rows == []


def test_action_recognition_request_records_one_row_with_a_window_per_frame(
    usage_client, usage_collector, fake_stat, tmp_path, monkeypatch
):
    import tempfile

    from inference_models.models.base.action_recognition import (
        ActionRecognitionPrediction,
    )
    from tests.unit_tests.legacy.test_action_recognition import (
        PLANNED_WINDOWS,
        SAMPLING,
        clip_base64,
        write_clip,
    )

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    fake_stat["clips/1"] = ("action-recognition", "infer", "cosmos3-edge", "2b")
    gateway = FakeGateway(
        predictions={
            ("clips/1", "infer"): lambda image, params: [
                ActionRecognitionPrediction(0, 1, "wave")
            ]
        },
        model_info={
            "clips/1": {
                "class_names": ["wave"],
                "actions": {"infer": {}},
                "video_sampling": SAMPLING,
            }
        },
    )
    client = usage_client(gateway)

    response = client.post(
        "/infer/action_recognition",
        json={
            "model_id": "clips/1",
            "api_key": "k",
            "video": {
                "type": "base64",
                "value": clip_base64(write_clip(tmp_path / "clip.mp4")),
            },
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["windows_classified"] == len(PLANNED_WINDOWS)
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="clips/1")
    models = _rows_of(usage_collector, "model")
    assert {model["resource_id"] for model in models} == {"clips/1"}
    assert all(
        model["resource_details"]
        == {
            "model_architecture": "cosmos3-edge",
            "model_variant": "2b",
            "task_type": "action-recognition",
        }
        for model in models
    )
    assert sum(model["frames"] for model in models) == len(PLANNED_WINDOWS)


def _v2_client(usage_client, fake_stat, monkeypatch, prediction=None, model_info=None):
    import inference_server.app as app_mod
    from inference_server.usage import model_calls

    fake_stat["ds/1"] = OBJECT_DETECTION
    monkeypatch.setattr(
        app_mod, "validate_api_key", AsyncMock(return_value=(True, "ws-1"))
    )
    monkeypatch.setattr(model_calls, "_loaded_models", {})
    monkeypatch.setattr(model_calls, "_expires_at", 0.0)
    monkeypatch.setattr(model_calls, "_retry_at", 0.0)
    monkeypatch.setattr(model_calls, "_refresh_task", None)
    gateway = FakeGateway(
        predictions={
            ("ds/1", None): prediction or _det(),
            ("ds/1", "infer"): lambda image, params: _det(),
        },
        model_info={
            "ds/1": {
                "class_names": ["cat"],
                "actions": {"infer": {}},
                **(model_info or {}),
            }
        },
    )

    return usage_client(gateway), gateway


def _post_v2(client, query="model_id=ds/1", bearer="k", images=None):
    headers = {"Authorization": f"Bearer {bearer}"}
    body = {}
    if images is None:
        headers["Content-Type"] = "application/octet-stream"
        body["content"] = _jpeg(800, 600)
    else:
        body["files"] = [
            ("image", (f"{index}.jpg", image, "image/jpeg"))
            for index, image in enumerate(images)
        ]
    with patch(
        "inference_server.handlers.object_detection.output_serializer."
        "serialize_detections_compact",
        return_value={"detections": [{"cls": 0, "conf": 0.9}]},
    ):
        response = client.post(f"/v2/models/infer?{query}", headers=headers, **body)

    return response


def _v2_model_row(usage_collector, *, frames, buckets, error_type=None):
    model = _model_row(usage_collector)
    assert model == {
        "api_key": "k",
        "category": "model",
        "resource_id": "ds/1",
        "resource_details": {
            **model["resource_details"],
            "model_architecture": "yolov8",
            "model_variant": "yolov8-n",
            "task_type": "object-detection",
        },
        "frames": frames,
        "execution_duration": model["execution_duration"],
        "fps": 0.0,
        "source_duration": 0.0,
        "billable": True,
        "is_preview": False,
        "error_type": error_type,
        "error_status_code": None,
        "roboflow_service_name": None,
        "roboflow_internal_secret": None,
        "megapixel_buckets": {
            bucket: {
                "processed_frames": processed,
                "execution_duration": model["execution_duration"] * share,
            }
            for bucket, processed, share in buckets
        },
    }

    return model


def test_v2_request_records_one_billable_request_row(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, gateway = _v2_client(usage_client, fake_stat, monkeypatch)

    response = _post_v2(client)

    assert response.status_code == 200, response.text
    assert any(call[0] == "infer" for call in gateway.calls)
    assert _categories(usage_collector) == ["model", "request"]
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="ds/1")
    model = _v2_model_row(usage_collector, frames=1, buckets=[("0.25-0.5", 1, 1.0)])
    assert set(model["resource_details"]) == {
        "model_architecture",
        "model_variant",
        "task_type",
    }
    assert row["execution_duration"] >= model["execution_duration"]


def test_v2_request_with_two_images_records_one_model_row_of_two_frames(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, gateway = _v2_client(usage_client, fake_stat, monkeypatch)

    response = _post_v2(client, images=[_jpeg(800, 600), _jpeg(1000, 800)])

    assert response.status_code == 200, response.text
    assert sum(call[0] == "infer" for call in gateway.calls) == 2
    assert _categories(usage_collector) == ["model", "request"]
    assert _request_row(usage_collector)["frames"] == 1
    _v2_model_row(
        usage_collector,
        frames=2,
        buckets=[("0.25-0.5", 1, 0.5), ("0.5-1", 1, 0.5)],
    )


def test_v2_request_without_a_collector_records_nothing(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    import inference_server.app as app_mod

    client, gateway = _v2_client(usage_client, fake_stat, monkeypatch)
    app_mod.app.state.usage_collector = None

    response = _post_v2(client)

    assert response.status_code == 200, response.text
    assert any(call[0] == "infer" for call in gateway.calls)
    assert usage_collector.rows == []


def _without_durations(row):
    return {
        **row,
        "execution_duration": None,
        "megapixel_buckets": {
            bucket: counters["processed_frames"]
            for bucket, counters in row["megapixel_buckets"].items()
        },
    }


def test_v2_fixed_input_model_row_matches_the_legacy_row(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, _ = _v2_client(
        usage_client,
        fake_stat,
        monkeypatch,
        model_info={"input_height": 640, "input_width": 640},
    )

    legacy = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image(4000, 3000)},
    )
    assert legacy.status_code == 200, legacy.text
    legacy_row = _model_row(usage_collector)
    usage_collector.rows.clear()
    response = _post_v2(client, images=[_jpeg(4000, 3000)])

    assert response.status_code == 200, response.text
    v2_row = _model_row(usage_collector)
    assert v2_row["megapixel_buckets"].keys() == {"0.25-0.5"}
    assert v2_row["resource_details"]["model_input_height"] == 640
    assert _without_durations(v2_row) == _without_durations(legacy_row)


def test_v2_row_does_not_wait_for_slow_model_metadata(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    from inference_server.usage import model_calls

    client, gateway = _v2_client(
        usage_client,
        fake_stat,
        monkeypatch,
        model_info={"input_height": 640, "input_width": 640},
    )
    released = threading.Event()
    stored = threading.Event()
    stats = gateway.stats
    refresh = model_calls._refresh
    stats_calls = []

    async def _slow_stats():
        stats_calls.append(1)
        await asyncio.to_thread(released.wait, 5)
        return await stats()

    async def _refresh(gateway):
        await refresh(gateway)
        stored.set()

    gateway.stats = _slow_stats
    monkeypatch.setattr(model_calls, "_refresh", _refresh)
    monkeypatch.setattr(model_calls, "METADATA_WAIT_S", 0.01)

    first = _post_v2(client, images=[_jpeg(4000, 3000)])
    first_row = _model_row(usage_collector)
    usage_collector.rows.clear()
    released.set()
    refreshed = stored.wait(5)
    later = _post_v2(client, images=[_jpeg(4000, 3000)])

    assert first.status_code == later.status_code == 200
    assert refreshed
    assert first_row["megapixel_buckets"].keys() == {"unknown"}
    assert "model_input_height" not in first_row["resource_details"]
    later_row = _model_row(usage_collector)
    assert later_row["megapixel_buckets"].keys() == {"0.25-0.5"}
    assert later_row["resource_details"]["model_input_height"] == 640
    assert len(stats_calls) == 1


def test_v2_request_with_a_valid_secret_is_not_billable(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client, _ = _v2_client(usage_client, fake_stat, monkeypatch)

    response = _post_v2(
        client, query=f"model_id=ds/1&countinference=false&service_secret={SECRET}"
    )

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["billable"] is False
    assert _model_row(usage_collector)["billable"] is False


def test_v2_row_takes_the_task_type_of_the_loaded_model_class(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, _ = _v2_client(
        usage_client,
        fake_stat,
        monkeypatch,
        model_info={"model_class_name": "RFDetrForOrientedObjectDetectionONNX"},
    )

    response = _post_v2(client)

    assert response.status_code == 200, response.text
    details = _model_row(usage_collector)["resource_details"]
    assert details["task_type"] == "oriented-object-detection"


def test_v2_request_looks_the_model_up_in_the_registry_once(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, _ = _v2_client(usage_client, fake_stat, monkeypatch)
    lookups = []
    lookup = model_stat.get_one_page_of_model_metadata

    def _counted(**kwargs):
        lookups.append(kwargs["model_id"])
        return lookup(**kwargs)

    monkeypatch.setattr(model_stat, "get_one_page_of_model_metadata", _counted)
    monkeypatch.setattr(model_stat, "_cache", model_stat._TtlLruCache(0, 0.0))

    response = _post_v2(client)

    assert response.status_code == 200, response.text
    assert _categories(usage_collector) == ["model", "request"]
    assert lookups == ["ds/1"]


def test_v2_request_with_a_query_key_equal_to_the_bearer_is_billed_to_that_key(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, gateway = _v2_client(usage_client, fake_stat, monkeypatch)

    response = _post_v2(client, query="model_id=ds/1&api_key=k", bearer="k")

    assert response.status_code == 200, response.text
    assert ("ensure_loaded", "ds/1", "k") in gateway.calls
    assert _request_row(usage_collector)["api_key"] == "k"
    assert _model_row(usage_collector)["api_key"] == "k"


def test_v2_request_with_a_query_key_differing_from_the_bearer_is_refused_unbilled(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, gateway = _v2_client(usage_client, fake_stat, monkeypatch)

    response = _post_v2(client, query="model_id=ds/1&api_key=other", bearer="k")

    assert response.status_code == 400, response.text
    assert gateway.calls == []
    assert _categories(usage_collector) == []


def test_v2_model_failure_response_is_an_error_row(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    client, _ = _v2_client(
        usage_client,
        fake_stat,
        monkeypatch,
        prediction=_raising(RuntimeError("backend down")),
    )

    response = _post_v2(client)

    assert response.status_code == 500
    assert response.json()["error_code"] == "INFERENCE_FAILED"
    row = _request_row(usage_collector)
    assert row["api_key"] == "k"
    assert row["resource_id"] == "ds/1"
    assert row["frames"] == 1
    assert row["billable"] is True
    assert row["error_type"] == "HTTPResponseError"
    assert row["error_status_code"] == 500
    assert row["resource_details"]["error"] == (
        "HTTPResponseError500: response returned status 500"
    )
    model = _v2_model_row(
        usage_collector,
        frames=1,
        buckets=[("0.25-0.5", 1, 1.0)],
        error_type="RuntimeError",
    )
    assert model["execution_duration"] > 0
    assert model["resource_details"]["error"] == "RuntimeError: backend down"
    assert model["resource_details"]["error_type"] == "RuntimeError"


def test_v2_recording_failure_leaves_the_response_unchanged(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    usage_collector.error = RuntimeError("collector broke")
    client, _ = _v2_client(usage_client, fake_stat, monkeypatch)

    response = _post_v2(client)

    assert response.status_code == 200, response.text
    assert response.json()["predictions"] == [{"detections": [{"cls": 0, "conf": 0.9}]}]
    assert usage_collector.rows == []


def test_request_without_a_collector_is_served_and_records_nothing(
    legacy_client, detection_gateway
):
    import inference_server.app as app_mod

    client = legacy_client(detection_gateway)
    assert app_mod.app.state.usage_collector is None

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text


def test_recording_failure_leaves_the_response_unchanged(
    usage_client, usage_collector, detection_gateway, caplog
):
    usage_collector.error = RuntimeError("collector broke")
    client = usage_client(detection_gateway)

    with caplog.at_level(logging.DEBUG, logger="inference_server.usage.request_hook"):
        response = client.post(
            "/infer/object_detection",
            json={"model_id": "ds/1", "api_key": "k", "image": _image()},
        )

    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["class"] == "cat"
    assert usage_collector.rows == []
    assert "Usage of the request was not recorded: RuntimeError" in caplog.text
    assert "collector broke" not in caplog.text


def test_unprintable_exception_keeps_its_response(
    usage_client, usage_collector, fake_stat, caplog
):
    class Unprintable(Exception):
        def __str__(self):
            raise ValueError("no text")

    fake_stat["ds/1"] = OBJECT_DETECTION
    gateway = FakeGateway(predictions={("ds/1", "infer"): _raising(Unprintable())})
    client = usage_client(gateway)

    with caplog.at_level(logging.DEBUG, logger="inference_server.usage.request_hook"):
        response = client.post(
            "/infer/object_detection",
            json={"model_id": "ds/1", "api_key": "k", "image": _image()},
        )

    assert response.status_code == 500
    assert response.json() == {"message": "Internal error."}
    assert usage_collector.rows == []
    assert "Usage of the request was not recorded: ValueError" in caplog.text


def test_request_after_shutdown_is_served_and_records_nothing(
    usage_client, usage_collector, detection_gateway
):
    import inference_server.app as app_mod

    client = usage_client(detection_gateway)
    app_mod.app.state.usage_collector = None

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert usage_collector.rows == []


def test_rows_reach_a_real_collector_and_are_posted_only_at_shutdown(
    usage_client, detection_gateway, monkeypatch
):
    posts = []

    def _post(url, **kwargs):
        posts.append((url, kwargs["json"]))
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr("inference_server.usage.delivery.requests.post", _post)
    collector = UsageCollector()
    monkeypatch.setattr(
        "inference_server.app._start_usage_collector", lambda: collector
    )
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    rows = collector._usage["k"]
    assert list(rows) == [
        "model:ds/1:billable=true:outcome=success",
        "request:ds/1:billable=true:outcome=success",
    ]
    row = rows["request:ds/1:billable=true:outcome=success"]
    assert row["processed_frames"] == 1
    assert row["category"] == "request"
    assert row["execution_duration"] > 0
    assert posts == []

    client.__exit__(None, None, None)

    assert len(posts) == 1
    assert sorted(row["category"] for row in posts[0][1]) == ["model", "request"]
    assert {row["resource_id"] for row in posts[0][1]} == {"ds/1"}
    assert {row["api_key"] for row in posts[0][1]} == {"k"}
    assert collector.stop() is True


def _hook_app(usage_collector, handler):
    app = FastAPI()
    app.state.usage_collector = usage_collector
    app.post("/probe")(report_request_usage(handler))

    return TestClient(app, raise_server_exceptions=False)


def test_returned_4xx_response_is_an_error_row(usage_collector):
    async def handler(request: Request):
        return JSONResponse(status_code=404, content={"message": "no"})

    response = _hook_app(usage_collector, handler).post("/probe?api_key=k")

    assert response.status_code == 404
    row = _request_row(usage_collector)
    assert row["error_type"] == "HTTPResponseError"
    assert row["error_status_code"] == 404
    assert row["resource_details"]["error"] == (
        "HTTPResponseError404: response returned status 404"
    )


@pytest.mark.asyncio
async def test_base_exception_is_not_recorded(usage_collector):
    async def handler(request: Request):
        raise asyncio.CancelledError()

    scope = {
        "type": "http",
        "app": SimpleNamespace(state=SimpleNamespace(usage_collector=usage_collector)),
        "query_string": b"api_key=k",
        "headers": [],
    }

    with pytest.raises(asyncio.CancelledError):
        await report_request_usage(handler)(request=Request(scope))

    assert usage_collector.rows == []
    assert USAGE_SCOPE.get() is None


def test_scope_is_bound_during_the_handler_and_reset_after(usage_collector):
    seen = []

    async def handler(request: Request):
        seen.append(USAGE_SCOPE.get())
        return {"ok": True}

    client = _hook_app(usage_collector, handler)
    assert client.post("/probe?api_key=k&source_info=svc").status_code == 200

    (scope,) = seen
    assert scope.collector is usage_collector
    assert scope.api_key == "k"
    assert scope.billable is True
    assert scope.source_info == "svc"
    assert USAGE_SCOPE.get() is None
    assert _request_row(usage_collector)["api_key"] == "k"


def test_handler_runs_without_a_scope_when_the_request_cannot_be_attributed(
    usage_collector, monkeypatch, caplog
):
    seen = []

    async def handler(request: Request):
        seen.append(USAGE_SCOPE.get())
        return {"ok": True}

    failing_scope_of = _raising_scope_of()
    monkeypatch.setattr(request_hook, "_scope_of", failing_scope_of)
    client = _hook_app(usage_collector, handler)
    with caplog.at_level(logging.DEBUG, logger="inference_server.usage.request_hook"):
        response = client.post("/probe?api_key=k")

    assert response.status_code == 200
    assert failing_scope_of.calls == 1
    assert seen == [None]
    assert usage_collector.rows == []
    assert "Usage of the request was not recorded: RuntimeError" in caplog.text


def _raising_scope_of():
    def _scope_of(*args, **kwargs):
        _scope_of.calls += 1
        raise RuntimeError("no scope")

    _scope_of.calls = 0

    return _scope_of


@pytest.mark.parametrize(
    "serverless,floor_flag,raw,expected",
    [
        (False, None, 0.01, 0.01),
        (True, None, 0.01, 0.1),
        (True, True, 0.01, 0.1),
        (True, False, 0.01, 0.01),
        (True, True, 0.5, 0.5),
    ],
)
def test_execution_duration_floor(monkeypatch, serverless, floor_flag, raw, expected):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", serverless)
    token = None
    if floor_flag is not None:
        token = apply_duration_minimum.set(floor_flag)
    try:
        duration = execution_duration(raw)
    finally:
        if token is not None:
            apply_duration_minimum.reset(token)

    assert duration == expected


def test_serverless_floor_applies_to_the_recorded_row(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", True)
    monkeypatch.setattr(request_hook, "time", SimpleNamespace(perf_counter=lambda: 1.0))
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    assert _request_row(usage_collector)["execution_duration"] == 0.1


def test_embeddings_request_records_one_billable_row(
    usage_client, usage_collector, fake_stat
):
    fake_stat["ds/1"] = ("classification", "infer", "resnet", "resnet-101")
    key = "ds/1:capabilities=image_embeddings"
    gateway = FakeGateway(
        predictions={
            (key, "embed_images"): {
                "embeddings": np.array([[0.5, 0.5]], dtype=np.float32),
                "embedding_info": {
                    "feature_definition": "classifier-linear-input@v1",
                    "output_type": "feature_vector",
                    "normalization": "none",
                    "dimension": 2,
                    "preprocessing": {"image_pre_processing": {}, "network_input": {}},
                    "backend": "ResNetForClassificationOnnx",
                    "precision": "torch.float32",
                },
            }
        },
        model_info={key: {"actions": {"infer": {}, "embed_images": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(
        "/infer/embeddings",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == 200, response.text
    row = _request_row(usage_collector)
    _assert_success_row(row, resource_id="ds/1")
    model = _model_row(usage_collector)
    assert model["resource_id"] == "ds/1"
    assert model["resource_details"]["model_architecture"] == "resnet"
    assert model["resource_details"]["task_type"] == "classification"
    assert model["frames"] == 1


_UNDECODABLE = {"type": "base64", "value": "bm90LWFuLWltYWdl"}
_UNDECODABLE_MESSAGE = (
    "Could not load input image. Cause: Malformed base64 input image."
)
_ALL_ACTIONS = {
    action: {}
    for action in (
        "infer",
        "embed",
        "embed_images",
        "infer_with_reference_examples",
        "prompt",
    )
}


def _owlv2_reference(image):
    return [
        {
            "image": image,
            "boxes": [{"x": 1, "y": 1, "w": 2, "h": 2, "cls": "cat"}],
        }
    ]


@pytest.mark.parametrize(
    "path,body,stats,resource_id,frames,descriptor",
    [
        (
            "/infer/object_detection",
            {"model_id": "ds/1", "image": [_UNDECODABLE, _UNDECODABLE]},
            {"ds/1": OBJECT_DETECTION},
            "ds/1",
            2,
            ("yolov8", "yolov8-n", "object-detection"),
        ),
        (
            "/infer/object_detection",
            {"model_id": "yolov8n-640", "image": _UNDECODABLE},
            {"coco/3": OBJECT_DETECTION},
            "yolov8n-640",
            1,
            ("yolov8", "yolov8-n", "object-detection"),
        ),
        (
            "/infer/embeddings",
            {
                "model_id": "classifiers/4",
                "output_type": "feature_vector",
                "image": _UNDECODABLE,
            },
            {"classifiers/4": ("classification", "infer", "resnet", "resnet101")},
            "classifiers/4",
            1,
            ("resnet", "resnet101", "classification"),
        ),
        (
            "/clip/embed_image",
            {"image": [_UNDECODABLE, _UNDECODABLE, _UNDECODABLE]},
            {},
            "clip/ViT-B-16",
            3,
            ("clip", "ViT-B-16", "embedding"),
        ),
        (
            "/doctr/ocr",
            {"image": _UNDECODABLE},
            {},
            "doctr/default",
            1,
            ("doctr", "default", "ocr"),
        ),
        (
            "/grounding_dino/infer",
            {"image": _UNDECODABLE, "text": ["cat"]},
            {},
            "grounding_dino/default",
            1,
            ("grounding-dino", "default", "object-detection"),
        ),
        (
            "/infer/lmm",
            {"model_id": "my-vlm/1", "image": _UNDECODABLE, "prompt": "hi"},
            {"my-vlm/1": ("vlm", "prompt", "paligemma", "paligemma-3b")},
            "my-vlm/1",
            1,
            ("paligemma", "paligemma-3b", "lmm"),
        ),
        (
            "/infer/depth-estimation",
            {"image": _UNDECODABLE},
            {},
            "depth-anything-v2/small",
            1,
            ("depth-anything-v2", "small", "depth-estimation"),
        ),
        (
            "/sam2/embed_image",
            {"image": _UNDECODABLE, "image_id": "img-1"},
            {},
            "sam2/hiera_large",
            1,
            ("sam2", "hiera_large", "unsupervised-segmentation"),
        ),
    ],
)
def test_undecodable_image_records_the_model_row_legacy_records(
    usage_client,
    usage_collector,
    fake_stat,
    path,
    body,
    stats,
    resource_id,
    frames,
    descriptor,
):
    fake_stat.update(stats)
    client = usage_client(FakeGateway(predictions={}, model_info=_AllModelInfo()))

    response = client.post(path, json={**body, "api_key": "k"})

    _assert_undecodable_rows(response, usage_collector, resource_id, frames, descriptor)


@pytest.mark.parametrize(
    "image,reference,frames",
    [
        (_UNDECODABLE, _image(4, 4), 1),
        ([_image(), _image()], _UNDECODABLE, 2),
    ],
)
def test_undecodable_owlv2_image_records_the_model_row_legacy_records(
    usage_collector, fake_stat, monkeypatch, image, reference, frames
):
    from inference_server.legacy.bridge import LegacyModelBridge
    from inference_server.legacy.router import include_legacy_routers

    monkeypatch.setattr("inference_server.configuration.CORE_MODEL_OWLV2_ENABLED", True)
    app = FastAPI()
    app.state.legacy_bridge = LegacyModelBridge(
        FakeGateway(predictions={}, model_info=_AllModelInfo())
    )
    app.state.usage_collector = usage_collector
    include_legacy_routers(app)

    response = TestClient(app, raise_server_exceptions=False).post(
        "/owlv2/infer",
        json={
            "image": image,
            "training_data": _owlv2_reference(reference),
            "api_key": "k",
        },
    )

    _assert_undecodable_rows(
        response,
        usage_collector,
        "owlv2/owlv2-large-patch14-ensemble",
        frames,
        ("owlv2", "owlv2-large-patch14-ensemble", "object-detection"),
    )


def _assert_undecodable_rows(
    response, usage_collector, resource_id, frames, descriptor
):
    assert response.status_code == 400, response.text
    assert response.json() == {"message": _UNDECODABLE_MESSAGE}
    assert sorted(_categories(usage_collector)) == ["model", "request"]
    request_row = _request_row(usage_collector)
    assert (request_row["error_type"], request_row["error_status_code"]) == (
        "InputImageLoadError",
        None,
    )
    model = _model_row(usage_collector)
    assert (model["resource_id"], model["api_key"], model["frames"]) == (
        resource_id,
        "k",
        frames,
    )
    assert (model["error_type"], model["error_status_code"]) == (
        "InputImageLoadError",
        None,
    )
    details = model["resource_details"]
    assert (
        details["model_architecture"],
        details.get("model_variant"),
        details["task_type"],
    ) == descriptor
    assert details["error"] == f"InputImageLoadError: {_UNDECODABLE_MESSAGE}"
    assert details["error_type"] == "InputImageLoadError"
    assert "error_status_code" not in details
    assert (
        sum(
            bucket["processed_frames"] for bucket in model["megapixel_buckets"].values()
        )
        == frames
    )


class _AllModelInfo(dict):
    def __missing__(self, key):
        return {"actions": _ALL_ACTIONS, "class_names": ["cat"]}


def test_undecodable_image_is_bucketed_by_the_fixed_model_input(
    usage_client, usage_collector, detection_gateway
):
    client = usage_client(detection_gateway)

    client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": [_UNDECODABLE] * 2},
    )

    model = _model_row(usage_collector)
    assert model["megapixel_buckets"] == {
        "0.25-0.5": {
            "processed_frames": 2,
            "execution_duration": model["execution_duration"],
        }
    }
    assert (
        model["resource_details"]["model_input_height"],
        model["resource_details"]["model_input_width"],
    ) == (640, 640)


@pytest.mark.parametrize(
    "stat,status_code",
    [(UnauthorizedModelAccessError("denied"), 401), (None, 404)],
)
def test_undecodable_image_records_no_model_row_when_the_model_does_not_resolve(
    usage_client, usage_collector, fake_stat, stat, status_code
):
    if stat is not None:
        fake_stat["ds/1"] = stat
    client = usage_client(FakeGateway())

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _UNDECODABLE},
    )

    assert response.status_code == status_code
    assert _categories(usage_collector) == ["request"]


@pytest.mark.parametrize("status_code", [503, 504])
def test_vllm_connection_error_row_carries_its_status_code(status_code):
    error = VLLMConnectionError("Could not reach vLLM sidecar", status_code=status_code)

    details = exception_error_details(error, (), category=MODEL_CATEGORY)

    assert details == {
        "error": "VLLMConnectionError: Could not reach vLLM sidecar",
        "error_type": "VLLMConnectionError",
        "error_status_code": status_code,
    }


@pytest.mark.parametrize(
    "status_code,message",
    [(503, VLLM_UNAVAILABLE_MESSAGE), (504, VLLM_TIMEOUT_MESSAGE)],
)
def test_vllm_connection_error_during_a_cold_load_answers_and_records_its_status(
    usage_client, usage_collector, detection_gateway, status_code, message
):
    # The first request for a fine-tuned vLLM model registers its adapter with
    # the sidecar during the load, so the error arrives as a load failure.
    detection_gateway.ensure_results = [
        _load_failure(
            VLLMConnectionError(
                "Could not reach vLLM sidecar at http://vllm:8000/v1/load_lora_adapter",
                status_code=status_code,
            )
        )
    ]
    client = usage_client(detection_gateway)

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "ds/1", "api_key": "k", "image": _image()},
    )

    assert response.status_code == status_code
    assert response.json() == {"message": message}
    assert not any(call[0] == "infer" for call in detection_gateway.calls)
    row = _request_row(usage_collector)
    assert (row["error_type"], row["error_status_code"]) == (
        "VLLMConnectionError",
        status_code,
    )


BATCH_CONTEXT = json.dumps({"version": "batch-v1", "media": "image", "multiplier": 0.5})
CANONICAL_BATCH_CONTEXT = json.dumps(
    {"media": "image", "multiplier": 0.5, "version": "batch-v1"}, sort_keys=True
)


def _batch_query(context: str, secret: str) -> str:
    return "&" + urlencode({"billing_context": context, "service_secret": secret})


def test_authenticated_batch_context_is_carried_on_the_request_and_model_rows(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = _catch_all(client, _batch_query(BATCH_CONTEXT, SECRET))

    assert response.status_code == 200, response.text
    for row in (_request_row(usage_collector), _model_row(usage_collector)):
        assert row["billable"] is True
        assert row["resource_details"]["billing_context"] == CANONICAL_BATCH_CONTEXT


def test_authenticated_batch_context_keeps_the_job_it_names(
    usage_client, usage_collector, detection_gateway, monkeypatch
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)
    context = json.dumps({**json.loads(BATCH_CONTEXT), "jobId": "job-1"})

    response = _catch_all(client, _batch_query(context, SECRET))

    assert response.status_code == 200, response.text
    recorded = _model_row(usage_collector)["resource_details"]["billing_context"]
    assert json.loads(recorded) == {**json.loads(BATCH_CONTEXT), "jobId": "job-1"}


@pytest.mark.parametrize("secret", ["", "wrong-secret"])
def test_batch_context_without_a_valid_secret_is_ignored(
    usage_client, usage_collector, detection_gateway, monkeypatch, secret
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = _catch_all(client, _batch_query(BATCH_CONTEXT, secret))

    assert response.status_code == 200, response.text
    for row in (_request_row(usage_collector), _model_row(usage_collector)):
        assert "billing_context" not in row["resource_details"]


@pytest.mark.parametrize(
    "context",
    [
        "not-json",
        json.dumps({"version": "batch-v2", "media": "image", "multiplier": 0.5}),
        json.dumps({"version": "batch-v1", "media": "audio", "multiplier": 0.5}),
        json.dumps({"version": "batch-v1", "media": "image", "multiplier": 0}),
        json.dumps({"version": "batch-v1", "media": "image", "multiplier": 10**400}),
        json.dumps({"version": "batch-v1", "media": "image", "multiplier": True}),
        json.dumps(
            {"version": "batch-v1", "media": "image", "multiplier": 0.5, "jobId": "a/b"}
        ),
        json.dumps(
            {"version": "batch-v1", "media": "image", "multiplier": 0.5, "jobId": 7}
        ),
    ],
)
def test_invalid_authenticated_batch_context_is_never_served_unrecorded(
    usage_client, usage_collector, detection_gateway, monkeypatch, context
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(detection_gateway)

    response = _catch_all(client, _batch_query(context, SECRET))

    # Serving the call without its usage row would make it free.
    assert response.status_code >= 400
    assert _rows_of(usage_collector, "model") == []


def test_overly_nested_authenticated_batch_context_is_never_served_unrecorded(
    usage_collector, monkeypatch
):
    calls = []

    async def handler(request: Request):
        calls.append(request)
        return {"ok": True}

    def overly_nested(raw):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    monkeypatch.setattr(
        request_hook, "json", SimpleNamespace(loads=overly_nested, dumps=json.dumps)
    )
    client = _hook_app(usage_collector, handler)

    response = client.post("/probe?api_key=k" + _batch_query("[[]]", SECRET))

    assert response.status_code >= 400
    assert calls == []
