import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_model_manager import configuration as manager_configuration
from inference_models.errors import ModelNotFoundError
from inference_server.framework import model_stat
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.usage.conftest import FakeUsageCollector

INVALID_MODEL_ID = {"message": "Invalid Model ID sent in request."}
UNDECODABLE_IMAGE = {"type": "base64", "value": "bm90LWFuLWltYWdl"}


def _image():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return {"type": "base64", "value": base64.b64encode(buffer.getvalue()).decode()}


@pytest.fixture
def platform_lookups(fake_stat, monkeypatch):
    lookups = []

    def _metadata(model_id, api_key=None, **_):
        lookups.append(model_id)
        raise ModelNotFoundError(message=model_id, help_url="")

    monkeypatch.setattr(model_stat, "get_one_page_of_model_metadata", _metadata)
    monkeypatch.setattr(model_stat, "_get_model_stat", _metadata)

    return lookups


@pytest.fixture(params=[False, True], ids=["without_cache_auth", "with_cache_auth"])
def cache_auth(request, monkeypatch):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", request.param
    )

    return request.param


@pytest.mark.parametrize(
    "path, body",
    [
        ("/infer/object_detection", {"model_id": "a/b/c", "image": _image()}),
        ("/infer/instance_segmentation", {"model_id": "a/b/c", "image": _image()}),
        ("/infer/classification", {"model_id": "a/b/c", "image": _image()}),
        ("/infer/keypoints_detection", {"model_id": "a/b/c", "image": _image()}),
        ("/infer/embeddings", {"model_id": "a/b/c", "image": _image()}),
        ("/infer/object_detection", {"model_id": "a/b/c/d", "image": _image()}),
        ("/model/add", {"model_id": "a/b/c"}),
        ("/clip/embed_image", {"clip_version_id": "a/b", "image": _image()}),
    ],
)
def test_model_id_with_more_than_two_parts_is_refused_before_any_lookup(
    legacy_client, platform_lookups, cache_auth, path, body
):
    gateway = FakeGateway()

    response = legacy_client(gateway).post(path, json={**body, "api_key": "k"})

    assert response.status_code == 400, response.text
    assert response.json() == INVALID_MODEL_ID
    assert platform_lookups == []
    assert gateway.calls == []


def test_refused_model_id_is_reported_in_the_model_id_header_only_without_cache_auth(
    legacy_client, platform_lookups, cache_auth
):
    response = legacy_client(FakeGateway()).post(
        "/infer/object_detection",
        json={"model_id": "a/b/c", "image": _image(), "api_key": "k"},
    )

    assert response.status_code == 400, response.text
    assert response.headers.get("x-model-id") == (None if cache_auth else "a/b/c")


@pytest.mark.parametrize(
    "body",
    [
        {"model_id": "a/b/c", "image": UNDECODABLE_IMAGE, "api_key": "k"},
        {"model_id": "a/b/c", "image": _image()},
    ],
    ids=["undecodable_image", "missing_api_key"],
)
def test_refused_model_id_wins_over_image_and_api_key_errors(
    legacy_client, platform_lookups, cache_auth, monkeypatch, body
):
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", None)

    response = legacy_client(FakeGateway()).post("/infer/object_detection", json=body)

    assert response.status_code == 400, response.text
    assert response.json() == INVALID_MODEL_ID
    assert platform_lookups == []


@pytest.mark.parametrize("model_id", ["a/b/", "a//b"])
def test_model_id_with_empty_parts_is_refused_before_any_lookup_with_cache_auth(
    legacy_client, platform_lookups, monkeypatch, model_id
):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", True
    )

    response = legacy_client(FakeGateway()).post(
        "/infer/object_detection",
        json={"model_id": model_id, "image": _image(), "api_key": "k"},
    )

    assert response.status_code == 400, response.text
    assert response.json() == INVALID_MODEL_ID
    assert platform_lookups == []


@pytest.mark.parametrize(
    "model_id, looked_up",
    [
        ("abc", "abc"),
        ("a/b", "a/b"),
        ("yolov8n-640", "coco/3"),
        ("a/b/", "a/b/"),
        ("a//b", "a//b"),
    ],
)
def test_model_id_legacy_does_not_refuse_as_invalid_without_cache_auth_is_looked_up(
    legacy_client, platform_lookups, monkeypatch, model_id, looked_up
):
    monkeypatch.setattr("inference_server.legacy.bridge.LEGACY_OFFLINE_MODE", False)
    monkeypatch.setattr(
        "inference_server.legacy.bridge.MODELS_CACHE_AUTH_ENABLED", False
    )

    response = legacy_client(FakeGateway()).post(
        "/infer/object_detection",
        json={"model_id": model_id, "image": _image(), "api_key": "k"},
    )

    assert response.json() != INVALID_MODEL_ID
    assert platform_lookups == [looked_up]


def test_refused_model_id_records_a_request_row_and_no_model_row(
    legacy_client, platform_lookups, cache_auth, monkeypatch
):
    usage_collector = FakeUsageCollector()
    monkeypatch.setattr(
        "inference_server.app._start_usage_collector", lambda: usage_collector
    )

    response = legacy_client(FakeGateway()).post(
        "/infer/object_detection",
        json={"model_id": "a/b/c", "image": _image(), "api_key": "k"},
    )

    assert response.status_code == 400, response.text
    assert [row["category"] for row in usage_collector.rows] == ["request"]
    assert usage_collector.rows[0]["resource_id"] == "a/b/c"


def test_workflow_model_step_with_more_than_two_parts_is_refused_before_any_lookup(
    legacy_client, platform_lookups, cache_auth
):
    specification = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/roboflow_object_detection_model@v2",
                "name": "detection",
                "image": "$inputs.image",
                "model_id": "a/b/c",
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

    response = legacy_client(FakeGateway()).post(
        "/workflows/run",
        json={
            "specification": specification,
            "inputs": {"image": _image()},
            "api_key": "k",
        },
    )

    assert response.status_code == 400, response.text
    assert platform_lookups == []


class _UnreadablePath:
    def __init__(self, path):
        self.path = path

    def is_dir(self):
        raise PermissionError(13, "Permission denied", self.path)


def test_model_id_whose_directory_probe_fails_is_refused_like_a_missing_directory(
    legacy_client, platform_lookups, cache_auth, monkeypatch
):
    monkeypatch.setattr(
        manager_configuration,
        "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES",
        True,
    )
    monkeypatch.setattr("inference_server.legacy.bridge.Path", _UnreadablePath)

    response = legacy_client(FakeGateway()).post(
        "/infer/object_detection",
        json={"model_id": "a/b/c", "image": _image(), "api_key": "k"},
    )

    assert response.status_code == 400, response.text
    assert response.json() == INVALID_MODEL_ID
    assert platform_lookups == []


def _local_package_gateway(model_id):
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={(model_id, "infer"): detections},
        model_info={model_id: {"class_names": ["cat"], "actions": {"infer": {}}}},
    )

    return gateway


def _without_detection_ids(response):
    predictions = [
        {key: value for key, value in prediction.items() if key != "detection_id"}
        for prediction in response.json()["predictions"]
    ]

    return predictions


def test_loaded_local_package_with_its_directory_gone_is_served_without_cache_auth(
    legacy_client, fake_stat, cache_auth, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        manager_configuration,
        "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES",
        True,
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "packages" / "local" / "model").mkdir(parents=True)
    fake_stat["packages/local/model"] = ("object-detection", "infer")
    client = legacy_client(_local_package_gateway("packages/local/model"))

    def _post(model_id):
        response = client.post(
            "/infer/object_detection",
            json={"model_id": model_id, "image": _image(), "api_key": "k"},
        )

        return response

    first = _post("packages/local/model")
    (tmp_path / "packages").rename(tmp_path / "moved")
    second = _post("packages/local/model")
    never_loaded = _post("packages/local/other")

    assert first.status_code == 200, first.text
    if cache_auth:
        assert second.status_code == 400, second.text
        assert second.json() == INVALID_MODEL_ID
    else:
        assert second.status_code == 200, second.text
        assert _without_detection_ids(second) == _without_detection_ids(first)
    assert never_loaded.status_code == 400, never_loaded.text
    assert never_loaded.json() == INVALID_MODEL_ID
