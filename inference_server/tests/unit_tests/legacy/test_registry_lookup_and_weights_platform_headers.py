import urllib.parse

import pytest
import requests
import requests_mock as rm
import torch

from inference_models import AutoModel
from inference_models.models.base.object_detection import (
    Detections,
    ObjectDetectionModel,
)
from inference_models.weights_providers import roboflow as roboflow_provider
from inference_server import configuration, gateway_resolver
from tests.unit_tests.legacy.test_router_core_models import _image

DUMMY_API_KEY = "dummy-api-key"
DUMMY_INTERNAL_SECRET = "dummy-internal-service-secret"
EXTRA_HEADERS = '{"X-Extra-Dummy": "extra-value"}'
STAT_URL = f"{roboflow_provider.ROBOFLOW_API_HOST}/models/v1/external/stat"


class _EmptyDetectionsModel(ObjectDetectionModel):
    @classmethod
    def from_pretrained(cls, model_name_or_path, **kwargs):
        return cls()

    @property
    def class_names(self):
        return ["thing"]

    def pre_process(self, images, **kwargs):
        return images, None

    def forward(self, pre_processed_images, **kwargs):
        return None

    def post_process(self, model_results, pre_processing_meta, **kwargs):
        return [
            Detections(
                xyxy=torch.zeros((0, 4)),
                class_id=torch.zeros((0,), dtype=torch.int64),
                confidence=torch.zeros((0,)),
            )
        ]


@pytest.fixture
def platform_env(monkeypatch):
    monkeypatch.setattr(configuration, "ROBOFLOW_API_EXTRA_HEADERS", EXTRA_HEADERS)
    monkeypatch.setattr(
        configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", DUMMY_INTERNAL_SECRET
    )
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", False)
    monkeypatch.setattr(configuration, "ENFORCE_CREDITS_VERIFICATION", False)
    monkeypatch.setattr(roboflow_provider, "SECURE_GATEWAY", None)


@pytest.fixture
def weights_loads(monkeypatch):
    calls = []

    def fake_from_pretrained(model_id_or_path, **kwargs):
        calls.append(kwargs)
        return _EmptyDetectionsModel()

    monkeypatch.setattr(AutoModel, "from_pretrained", fake_from_pretrained)

    return calls


@pytest.fixture
def direct_client(monkeypatch, request):
    from fastapi.testclient import TestClient

    import inference_server.app as app_mod

    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)

    def _make():
        gateway = gateway_resolver._build_direct_gateway()
        monkeypatch.setattr(
            "inference_server.gateway_resolver.resolve_gateway", lambda: gateway
        )
        client = TestClient(app_mod.app, raise_server_exceptions=False)
        client.__enter__()
        request.addfinalizer(lambda: client.__exit__(None, None, None))
        return client

    return _make


def _registry_requests(mocker) -> list:
    requests = [
        sent
        for sent in mocker.request_history
        if urllib.parse.urlsplit(sent.url).path.startswith("/models/v1/external/")
    ]

    return requests


def _expected_bundle() -> dict:
    expected = {
        "X-Extra-Dummy": "extra-value",
        "X-Roboflow-Internal-Service-Secret": DUMMY_INTERNAL_SECRET,
        "x-roboflow-inference-version": configuration.SERVER_VERSION,
        "X-Allow-Chunked": "true",
    }

    return expected


def _post_cold_object_detection(direct_client):
    with rm.Mocker() as mocker:
        mocker.get(
            rm.ANY,
            json={
                "modelMetadata": {
                    "modelArchitecture": "yolov8",
                    "taskType": "object-detection",
                }
            },
        )
        response = direct_client().post(
            "/infer/object_detection",
            json={"model_id": "acme/1", "api_key": DUMMY_API_KEY, "image": _image()},
        )

    return response, _registry_requests(mocker)


def test_cold_load_looks_the_model_up_on_the_stat_route_with_the_platform_headers(
    platform_env, weights_loads, direct_client
):
    response, registry_requests = _post_cold_object_detection(direct_client)

    assert len(registry_requests) == 1
    lookup = registry_requests[0]
    assert lookup.url == f"{STAT_URL}?modelId=acme%2F1"
    assert response.status_code == 200, response.text
    assert response.json()["predictions"] == []
    expected_headers = {
        **_expected_bundle(),
        "Authorization": f"Bearer {DUMMY_API_KEY}",
    }
    for name, value in expected_headers.items():
        assert lookup.headers.get(name) == value
    assert "x-enforce-internal-artefacts-urls" not in lookup.headers
    assert "x-enforce-credits-verification" not in lookup.headers


def test_cold_load_downloads_weights_with_the_platform_headers(
    platform_env, weights_loads, direct_client
):
    response, _ = _post_cold_object_detection(direct_client)

    assert response.status_code == 200, response.text
    assert len(weights_loads) == 1
    assert weights_loads[0]["weights_provider_extra_headers"] == _expected_bundle()


def test_credits_verification_reaches_the_lookup_but_not_the_weights_download(
    platform_env, weights_loads, direct_client, monkeypatch
):
    monkeypatch.setattr(configuration, "ENFORCE_CREDITS_VERIFICATION", True)

    response, registry_requests = _post_cold_object_detection(direct_client)

    assert response.status_code == 200, response.text
    assert registry_requests[0].headers.get("x-enforce-credits-verification") == "true"
    assert weights_loads[0]["weights_provider_extra_headers"] == _expected_bundle()


_STAT_ANSWER = {
    "json": {
        "modelMetadata": {
            "modelArchitecture": "yolov8",
            "taskType": "object-detection",
        }
    }
}


@pytest.fixture
def retry_settings(monkeypatch):
    from inference_server import platform_http

    sleeps = []
    monkeypatch.setattr(platform_http, "_sleep", sleeps.append)
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", set())
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 3)
    monkeypatch.setattr(
        configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL", 1
    )
    monkeypatch.setattr(configuration, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)

    return sleeps


def _post_with_stat_answers(direct_client, stat_answers):
    with rm.Mocker() as mocker:
        mocker.get(STAT_URL, stat_answers)
        response = direct_client().post(
            "/infer/object_detection",
            json={"model_id": "acme/1", "api_key": DUMMY_API_KEY, "image": _image()},
        )

    return response, len(_registry_requests(mocker))


def test_listed_transient_stat_status_is_retried_and_the_model_served(
    platform_env, weights_loads, direct_client, retry_settings, monkeypatch
):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})

    response, calls = _post_with_stat_answers(
        direct_client, [{"status_code": 503}, _STAT_ANSWER]
    )

    assert response.status_code == 200, response.text
    assert calls == 2
    assert len(retry_settings) == 1
    assert 0 <= retry_settings[0] <= 1


def test_unlisted_stat_status_is_not_retried(
    platform_env, weights_loads, direct_client, retry_settings
):
    response, calls = _post_with_stat_answers(
        direct_client, [{"status_code": 503}, _STAT_ANSWER]
    )

    assert calls == 1
    assert response.status_code == 502, response.text
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }
    assert weights_loads == []


def test_truncated_stat_answer_is_retried_and_the_model_served(
    platform_env, weights_loads, direct_client, retry_settings
):
    response, calls = _post_with_stat_answers(
        direct_client,
        [{"exc": requests.exceptions.ChunkedEncodingError}, _STAT_ANSWER],
    )

    assert response.status_code == 200, response.text
    assert calls == 2


@pytest.mark.parametrize("retry_connection_errors", [True, False])
def test_stat_connection_failure_is_retried_only_when_enabled(
    platform_env,
    weights_loads,
    direct_client,
    retry_settings,
    monkeypatch,
    retry_connection_errors,
):
    monkeypatch.setattr(
        configuration,
        "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API",
        retry_connection_errors,
    )

    response, calls = _post_with_stat_answers(
        direct_client,
        [{"exc": requests.exceptions.ConnectionError}, _STAT_ANSWER],
    )

    if retry_connection_errors:
        assert response.status_code == 200, response.text
        assert calls == 2
    else:
        assert response.status_code == 503, response.text
        assert response.json() == {
            "message": "Internal error. Could not connect to Roboflow API."
        }
        assert calls == 1


def test_stat_tries_follow_the_configured_retries(
    platform_env, weights_loads, direct_client, retry_settings, monkeypatch
):
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
    monkeypatch.setattr(configuration, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 2)

    response, calls = _post_with_stat_answers(
        direct_client, [{"status_code": 503}] * 3 + [_STAT_ANSWER]
    )

    assert calls == 2
    assert response.status_code == 502, response.text
    assert len(retry_settings) == 1
