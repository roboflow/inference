import base64
import io

import pytest
from PIL import Image

from inference_model_manager.errors import ModelNotLoadedError
from inference_server.gateway import ModelManagerGateway
from tests.unit_tests.legacy.test_errors import INTERNAL_ERROR


def _jpeg_b64():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


class KeyErrorModelManager:
    def __init__(self, error=None):
        self.error = error or KeyError("predictions")
        self.loaded: set[str] = set()
        self.load_calls = 0
        self.process_calls = 0
        self.executor = None

    def __contains__(self, key):
        return key in self.loaded

    def load(self, key, api_key, **kwargs):
        self.load_calls += 1
        self.loaded.add(key)

    def unload(self, key):
        self.loaded.discard(key)

    def stats(self):
        return {
            "models": [
                {"model_id": key, "class_names": ["cat"], "actions": {"infer": {}}}
                for key in self.loaded
            ]
        }

    def shutdown(self):
        pass

    async def process_async(self, key, **kwargs):
        self.process_calls += 1
        raise self.error


def test_key_error_raised_by_model_code_answers_internal_error_after_one_run(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    manager = KeyErrorModelManager()

    response = legacy_client(ModelManagerGateway(manager)).post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {"type": "base64", "value": _jpeg_b64()},
        },
    )

    assert response.status_code == 500
    assert response.json() == INTERNAL_ERROR
    assert "retry-after" not in response.headers
    assert manager.process_calls == 1
    assert manager.load_calls == 1


def test_key_error_for_a_model_that_is_not_loaded_is_retried_once_then_answers_busy(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    manager = KeyErrorModelManager(ModelNotLoadedError("Model 'x' is not loaded"))

    response = legacy_client(ModelManagerGateway(manager)).post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {"type": "base64", "value": _jpeg_b64()},
        },
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    assert response.json() == {
        "message": "Server is at its concurrent request limit - retry request."
    }
    assert manager.process_calls == 2
    assert manager.load_calls == 1


def test_model_code_key_error_mentioning_not_loaded_answers_internal_error_after_one_run(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    manager = KeyErrorModelManager(KeyError("weights is not loaded"))

    response = legacy_client(ModelManagerGateway(manager)).post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {"type": "base64", "value": _jpeg_b64()},
        },
    )

    assert response.status_code == 500
    assert response.json() == INTERNAL_ERROR
    assert "retry-after" not in response.headers
    assert manager.process_calls == 1
