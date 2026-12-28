import base64
import io

import pytest
from PIL import Image

from inference_server.framework import model_stat
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.usage.conftest import FakeUsageCollector

GAZE_REMOVED_MESSAGE = (
    "Feature 'Gaze (L2CS-Net) model via inference_models adapter' has been "
    "removed from inference. Reason: MediaPipe dependency removed from "
    "inference.. No drop-in replacement is provided; contact Roboflow if you "
    "require this capability."
)
GAZE_REMOVED = {
    "message": GAZE_REMOVED_MESSAGE,
    "error_type": "FeatureDeprecatedError",
    "feature": "Gaze (L2CS-Net) model via inference_models adapter",
    "removal_release": None,
    "replacement": None,
    "reason": "MediaPipe dependency removed from inference.",
}
SERVICE_MISCONFIGURATION = {"message": "Service misconfiguration."}
NOT_FOUND = {
    "message": (
        "Requested Roboflow resource not found. Make sure that workspace, project or "
        "model you referred in request exists."
    )
}
EMBEDDINGS_UNSUPPORTED = {
    "message": (
        "Image embeddings require a ResNet, ConvNeXt, ViT or DINOv3 classifier, or a "
        "pretrained embedding model (CLIP, DINOv2, DINOv3, SigLIP2)."
    )
}
IMAGE_URL = "https://example.com/a.jpg"


def _jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return buffer.getvalue()


def _image():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


def _get_catch_all(client):
    response = client.get(f"/gaze/L2CS?api_key=k&image={IMAGE_URL}")

    return response


def _post_catch_all(client):
    response = client.post(
        "/gaze/L2CS?api_key=k",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    return response


def _post_model_add(client, model_id="gaze/L2CS"):
    response = client.post("/model/add", json={"model_id": model_id, "api_key": "k"})

    return response


def _post_object_detection(client, model_id="gaze/L2CS"):
    response = client.post(
        "/infer/object_detection",
        json={"model_id": model_id, "image": _image(), "api_key": "k"},
    )

    return response


def _post_embeddings(client):
    response = client.post(
        "/infer/embeddings",
        json={"model_id": "gaze/L2CS", "image": _image(), "api_key": "k"},
    )

    return response


ROUTES = [_get_catch_all, _post_catch_all, _post_model_add, _post_object_detection]
ROUTE_IDS = ["catch_all_get", "catch_all_post", "model_add", "object_detection"]


@pytest.fixture
def platform_lookups(fake_stat, monkeypatch):
    lookups = []
    resolve = model_stat.get_one_page_of_model_metadata

    def _metadata(model_id, api_key=None, **kwargs):
        lookups.append(model_id)

        return resolve(model_id, api_key=api_key, **kwargs)

    monkeypatch.setattr(model_stat, "get_one_page_of_model_metadata", _metadata)
    monkeypatch.setattr(model_stat, "_get_model_stat", _metadata)

    return lookups


@pytest.fixture(autouse=True)
def _online_without_cache_auth(monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", False
    )


@pytest.fixture(params=[False, True], ids=["without_cache_auth", "with_cache_auth"])
def cache_auth(request, monkeypatch):
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", request.param
    )

    return request.param


@pytest.mark.parametrize("send", ROUTES, ids=ROUTE_IDS)
def test_gaze_model_id_answers_feature_deprecated_without_registry_lookup(
    legacy_client, platform_lookups, send
):
    gateway = FakeGateway()

    response = send(legacy_client(gateway))

    assert response.status_code == 410, response.text
    assert response.json() == GAZE_REMOVED
    assert response.headers.get("x-model-id") == "gaze/L2CS"
    assert platform_lookups == []
    assert gateway.calls == []


@pytest.mark.parametrize("send", ROUTES, ids=ROUTE_IDS)
def test_gaze_model_id_is_not_loaded_when_the_registry_knows_it(
    legacy_client, fake_stat, platform_lookups, send
):
    fake_stat["gaze/L2CS"] = ("gaze-detection", "infer")
    gateway = FakeGateway()

    response = send(legacy_client(gateway))

    assert response.status_code == 410, response.text
    assert response.json() == GAZE_REMOVED
    assert platform_lookups == []
    assert gateway.calls == []


@pytest.mark.parametrize("flag", ["CORE_MODELS_ENABLED", "CORE_MODEL_GAZE_ENABLED"])
@pytest.mark.parametrize(
    "send", ROUTES + [_post_embeddings], ids=ROUTE_IDS + ["embeddings"]
)
def test_gaze_model_id_without_the_gaze_model_is_a_service_misconfiguration(
    legacy_client, platform_lookups, monkeypatch, flag, send
):
    monkeypatch.setattr(f"inference_server.legacy.bridge.{flag}", False)
    gateway = FakeGateway()

    response = send(legacy_client(gateway))

    assert response.status_code == 500, response.text
    assert response.json() == SERVICE_MISCONFIGURATION
    assert platform_lookups == []
    assert gateway.calls == []


@pytest.mark.parametrize(
    "denied, status, body",
    [(False, 410, GAZE_REMOVED), (True, 401, None)],
    ids=["allowed_key", "denied_key"],
)
def test_gaze_model_id_with_cache_auth_checks_access_first(
    legacy_client, key_gated_stat, monkeypatch, denied, status, body
):
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", True
    )
    key_gated_stat.task_type = "gaze-detection"
    if denied:
        key_gated_stat.denied_keys.add("k")
    gateway = FakeGateway()

    response = _post_model_add(legacy_client(gateway))

    assert response.status_code == status, response.text
    if body is not None:
        assert response.json() == body
    assert key_gated_stat.calls == [("gaze/L2CS", "k")]
    assert gateway.calls == []


@pytest.mark.parametrize("version", [".", "..", "a/b"])
@pytest.mark.parametrize(
    "send", [_post_model_add, _post_object_detection], ids=["model_add", "infer"]
)
def test_unsafe_or_long_gaze_model_id_is_answered_like_any_core_model_id(
    legacy_client, platform_lookups, cache_auth, send, version
):
    client = legacy_client(FakeGateway())

    gaze = send(client, model_id=f"gaze/{version}")
    other = send(client, model_id=f"sam3-3d-objects/{version}")

    assert gaze.status_code == other.status_code, gaze.text
    assert gaze.json() == other.json()
    assert gaze.status_code != 410


@pytest.mark.parametrize(
    "known, offline",
    [(True, False), (False, False), (False, True)],
    ids=["registry_knows_it", "registry_does_not_know_it", "offline"],
)
def test_gaze_model_id_on_the_embeddings_route_is_not_supported(
    legacy_client, fake_stat, platform_lookups, monkeypatch, known, offline
):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", offline)
    if known:
        fake_stat["gaze/L2CS"] = ("gaze-detection", "infer")
    gateway = FakeGateway()

    response = _post_embeddings(legacy_client(gateway))

    assert response.status_code == 501, response.text
    assert response.json() == EMBEDDINGS_UNSUPPORTED
    assert platform_lookups == []
    assert gateway.calls == []


def test_start_route_with_a_gaze_model_id_still_asks_the_registry(
    legacy_client, platform_lookups
):
    gateway = FakeGateway()

    response = legacy_client(gateway).get("/start/gaze/L2CS?api_key=k")

    assert response.status_code == 404, response.text
    assert response.json() == NOT_FOUND
    assert platform_lookups == ["gaze/L2CS"]
    assert gateway.calls == []


def test_gaze_detection_stub_route_is_unchanged(legacy_client, platform_lookups):
    response = legacy_client(FakeGateway()).post("/gaze/gaze_detection")

    assert response.status_code == 410, response.text
    body = response.json()
    assert body["error_type"] == "FeatureDeprecatedError"
    assert body["feature"] == "/gaze/gaze_detection"
    assert body["removal_release"] == "end of Q2 2026"
    assert platform_lookups == []


@pytest.mark.parametrize(
    "send",
    [_post_catch_all, _post_object_detection],
    ids=["catch_all", "object_detection"],
)
def test_gaze_model_id_records_one_failed_request_row(
    legacy_client, platform_lookups, monkeypatch, send
):
    usage_collector = FakeUsageCollector()
    monkeypatch.setattr(
        "inference_server.app._start_usage_collector", lambda: usage_collector
    )

    response = send(legacy_client(FakeGateway()))

    assert response.status_code == 410, response.text
    assert [row["category"] for row in usage_collector.rows] == ["request"]
    row = usage_collector.rows[0]
    assert row["resource_id"] == "gaze/L2CS"
    assert (row["error_type"], row["error_status_code"]) == ("LegacyHTTPError", 410)
    assert (
        row["resource_details"]["error"] == f"LegacyHTTPError: {GAZE_REMOVED_MESSAGE}"
    )
    assert row["resource_details"]["error_type"] == "LegacyHTTPError"
    assert row["resource_details"]["error_status_code"] == 410


def test_gaze_model_id_on_model_add_records_no_usage_row(
    legacy_client, platform_lookups, monkeypatch
):
    usage_collector = FakeUsageCollector()
    monkeypatch.setattr(
        "inference_server.app._start_usage_collector", lambda: usage_collector
    )

    response = _post_model_add(legacy_client(FakeGateway()))

    assert response.status_code == 410, response.text
    assert usage_collector.rows == []


def test_workflow_model_step_with_a_gaze_model_id_fails_as_deprecated(
    legacy_client, platform_lookups
):
    specification = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v2",
                "name": "detection",
                "image": "$inputs.image",
                "model_id": "gaze/L2CS",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.detection.predictions",
            }
        ],
    }
    gateway = FakeGateway()

    response = legacy_client(gateway).post(
        "/workflows/run",
        json={
            "specification": specification,
            "inputs": {"image": _image()},
            "api_key": "k",
        },
    )

    assert response.status_code == 410, response.text
    body = response.json()
    assert body["message"] == GAZE_REMOVED_MESSAGE
    assert body["error_type"] == "ClientCausedStepExecutionError"
    assert body["context"] == "workflow_execution | step_execution | feature_deprecated"
    assert body["inner_error_type"] == "FeatureDeprecatedError"
    assert body["inner_error_message"] == GAZE_REMOVED_MESSAGE
    assert platform_lookups == []
    assert gateway.calls == []
