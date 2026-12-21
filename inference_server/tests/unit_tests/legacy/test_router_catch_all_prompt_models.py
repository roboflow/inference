import base64
import io
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_server import configuration
from inference_server.active_learning import middlewares as middlewares_module
from inference_server.legacy import active_learning_registration as registration
from tests.unit_tests.legacy.conftest import FakeGateway

FORM_HEADERS = {"Content-Type": "application/x-www-form-urlencoded"}
MODEL_ID = "prompt-model/1"


def _png_b64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), (255, 0, 0)).save(buffer, format="PNG")

    return base64.b64encode(buffer.getvalue()).decode()


def _post(
    legacy_client,
    fake_stat,
    model_class_name,
    prediction,
    actions=("prompt",),
    query="",
):
    fake_stat[MODEL_ID] = ("vlm", "prompt")
    gateway = FakeGateway(
        predictions={(MODEL_ID, action): prediction for action in actions},
        model_info={
            MODEL_ID: {
                "actions": {action: {} for action in actions},
                "model_class_name": model_class_name,
            }
        },
    )
    response = legacy_client(gateway).post(
        f"/{MODEL_ID}?api_key=k{query}",
        content=_png_b64(),
        headers=FORM_HEADERS,
    )

    return response, gateway


def _infer_calls(gateway):
    calls = [call for call in gateway.calls if call[0] == "infer"]

    return calls


def test_florence2_runs_with_an_empty_prompt_and_answers_the_lmm_body(
    legacy_client, fake_stat
):
    response, gateway = _post(legacy_client, fake_stat, "Florence2HF", [{">": "23"}])

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["response"] == {">": "23"}
    assert body["image"] == {"width": 8, "height": 6}
    assert body["inference_id"]
    assert "predictions" not in body
    calls = _infer_calls(gateway)
    assert len(calls) == 1
    assert calls[0][2] == "prompt"
    assert calls[0][3] == {"prompt": "", "task": ">"}


@pytest.mark.parametrize(
    "model_class_name, expected_params",
    [
        ("SmolVLMHF", {"prompt": ""}),
        ("Qwen35HF", {"prompt": ""}),
        ("GlmOcrHF", {"prompt": ""}),
        ("PaliGemmaHF", {"prompt": "", "skip_special_tokens": False}),
        ("Qwen25VLHF", {"prompt": "", "skip_special_tokens": False}),
        ("Qwen3VLHF", {"prompt": "", "skip_special_tokens": False}),
    ],
)
def test_prompt_models_run_with_an_empty_prompt(
    legacy_client, fake_stat, model_class_name, expected_params
):
    response, gateway = _post(legacy_client, fake_stat, model_class_name, ["a text"])

    assert response.status_code == 200, response.text
    assert response.json()["response"] == "a text"
    calls = _infer_calls(gateway)
    assert len(calls) == 1
    assert calls[0][2] == "prompt"
    assert calls[0][3] == expected_params


def test_moondream_runs_detection_with_an_empty_class(legacy_client, fake_stat):
    prediction = SimpleNamespace(xyxy=np.array([[0.0, 0.0, 2.0, 4.0]]))

    response, gateway = _post(
        legacy_client,
        fake_stat,
        "MoonDream2HF",
        [prediction],
        actions=("detect", "prompt"),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["class"] for item in body["predictions"]] == [""]
    calls = _infer_calls(gateway)
    assert len(calls) == 1
    assert calls[0][2] == "detect"
    assert calls[0][3] == {"classes": [""]}


@pytest.mark.parametrize("image_format", ["image", "image_and_json"])
def test_visualization_formats_are_refused_before_inference(
    legacy_client, fake_stat, image_format
):
    response, gateway = _post(
        legacy_client,
        fake_stat,
        "Qwen25VLHF",
        ["a text"],
        query=f"&format={image_format}",
    )

    assert response.status_code == 501, response.text
    assert "Visualization is not supported for task type 'vlm'." in response.text
    assert _infer_calls(gateway) == []


def test_disabled_preprocessing_reaches_the_parameters(legacy_client, fake_stat):
    response, gateway = _post(
        legacy_client,
        fake_stat,
        "Qwen35HF",
        ["a text"],
        query="&disable_preproc_contrast=true",
    )

    assert response.status_code == 200, response.text
    assert _infer_calls(gateway)[0][3] == {
        "prompt": "",
        "disable_preproc_contrast": True,
    }


@pytest.fixture
def active_learning(monkeypatch):
    state = SimpleNamespace(calls=[])

    class FakeMiddleware:
        active = True

        @classmethod
        def init(cls, api_key, target_dataset, model_id, cache, platform_client):
            return cls()

        def register_batch(self, images, predictions, prediction_type, inference_id):
            state.calls.append(
                SimpleNamespace(
                    prediction_type=prediction_type, inference_id=inference_id
                )
            )

    monkeypatch.setattr(middlewares_module, "ActiveLearningMiddleware", FakeMiddleware)
    monkeypatch.setattr(configuration, "ACTIVE_LEARNING_ENABLED", True)
    monkeypatch.setattr(configuration, "LAMBDA", False)
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", False)

    return state


def _settle():
    registrar = registration._REGISTRAR
    deadline = time.monotonic() + 5
    while registrar._pending and time.monotonic() < deadline:
        time.sleep(0.01)
    assert registrar._pending == 0


def test_prompt_model_request_is_registered_once_as_lmm(
    legacy_client, fake_stat, active_learning
):
    response, _ = _post(legacy_client, fake_stat, "Qwen35HF", ["a text"])
    _settle()

    assert response.status_code == 200, response.text
    assert len(active_learning.calls) == 1
    assert active_learning.calls[0].prediction_type == "lmm"
    assert active_learning.calls[0].inference_id == response.json()["inference_id"]


def test_prompt_model_request_is_not_registered_when_disabled(
    legacy_client, fake_stat, active_learning
):
    response, _ = _post(
        legacy_client,
        fake_stat,
        "Qwen35HF",
        ["a text"],
        query="&disable_active_learning=true",
    )
    _settle()

    assert response.status_code == 200, response.text
    assert active_learning.calls == []
