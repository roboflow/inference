import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway

_REFUSAL_BODY = {
    "message": (
        "Fine-tuned SAM 3 models are not supported on Serverless. "
        "Use the base SAM 3 model (sam3/sam3_final), a Dedicated Deployment, "
        "or self-hosted Inference."
    )
}
_LOAD_CALLS = {"load", "ensure_loaded", "infer"}


def _load_calls(gateway):
    calls = [call for call in gateway.calls if call[0] in _LOAD_CALLS]

    return calls


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return buf.getvalue()


def _gateway(model_id):
    mask = np.zeros((1, 6, 8), dtype=bool)
    mask[0, 1:5, 1:5] = True
    prediction = SimpleNamespace(
        xyxy=np.array([[1, 1, 5, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
        mask=mask,
    )
    return FakeGateway(
        predictions={(model_id, "infer"): prediction},
        model_info={model_id: {"class_names": ["cat"]}},
    )


_UNREGISTERED_ACTION_MESSAGE = (
    "Action 'embed' not registered for SAM3Torch. Available actions: "
    "['embed_images', 'segment_with_visual_prompts', 'segment_with_text_prompts']"
)


def _dispatch_refusing_the_action(image, params):
    raise ValueError(_UNREGISTERED_ACTION_MESSAGE)


def _post_catch_all(client, model_id):
    response = client.post(
        f"/{model_id}?api_key=k", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}
    )

    return response


@pytest.fixture
def fine_tuned_disabled(monkeypatch):
    monkeypatch.setattr(
        "inference_server.configuration.SAM3_FINE_TUNED_MODELS_ENABLED", False
    )


@pytest.mark.parametrize("architecture", ["sam3", "sam3-large"])
def test_catch_all_rejects_fine_tuned_sam3_when_disabled(
    legacy_client, fake_stat, fine_tuned_disabled, architecture
):
    fake_stat["myws/3"] = ("instance-segmentation", "infer", architecture, None)
    gateway = _gateway("myws/3")

    response = _post_catch_all(legacy_client(gateway), "myws/3")

    assert response.status_code == 501, response.text
    assert response.json() == _REFUSAL_BODY
    assert _load_calls(gateway) == []


def test_infer_instance_segmentation_route_rejects_fine_tuned_sam3_when_disabled(
    legacy_client, fake_stat, fine_tuned_disabled
):
    fake_stat["myws/3"] = ("instance-segmentation", "infer", "sam3", None)
    gateway = _gateway("myws/3")

    response = legacy_client(gateway).post(
        "/infer/instance_segmentation",
        json={
            "model_id": "myws/3",
            "image": {"type": "base64", "value": base64.b64encode(_jpeg()).decode()},
            "api_key": "k",
        },
    )

    assert response.status_code == 501, response.text
    assert response.json() == _REFUSAL_BODY
    assert _load_calls(gateway) == []


def test_model_add_rejects_fine_tuned_sam3_when_disabled(
    legacy_client, fake_stat, fine_tuned_disabled
):
    fake_stat["myws/3"] = ("instance-segmentation", "infer", "sam3", None)
    gateway = _gateway("myws/3")

    response = legacy_client(gateway).post(
        "/model/add", json={"model_id": "myws/3", "api_key": "k"}
    )

    assert response.status_code == 501, response.text
    assert response.json() == _REFUSAL_BODY
    assert _load_calls(gateway) == []


def test_catch_all_serves_fine_tuned_sam3_when_enabled(
    legacy_client, fake_stat, monkeypatch
):
    monkeypatch.setattr(
        "inference_server.configuration.SAM3_FINE_TUNED_MODELS_ENABLED", True
    )
    fake_stat["myws/3"] = ("instance-segmentation", "infer", "sam3", None)

    response = _post_catch_all(legacy_client(_gateway("myws/3")), "myws/3")

    assert response.status_code == 200, response.text


def test_catch_all_types_base_sam3_model_id_as_the_core_family_when_disabled(
    legacy_client, fake_stat, fine_tuned_disabled
):
    fake_stat["sam3/sam3_final"] = ("instance-segmentation", "infer", "sam3", None)
    gateway = _gateway("sam3/sam3_final")
    gateway.predictions[("sam3/sam3_final", "embed")] = _dispatch_refusing_the_action

    response = _post_catch_all(legacy_client(gateway), "sam3/sam3_final")

    assert response.status_code == 400, response.text
    assert response.json() == {
        "message": (f"Error with model input. Cause: {_UNREGISTERED_ACTION_MESSAGE}"),
        "help_url": None,
    }
    assert [call[2] for call in gateway.calls if call[0] == "infer"] == ["embed"]


def test_concept_segment_serves_base_sam3_model_id_when_disabled(
    legacy_client, fake_stat, fine_tuned_disabled
):
    fake_stat["sam3/sam3_final"] = ("instance-segmentation", "infer", "sam3", None)
    masks = np.zeros((1, 6, 8), dtype=bool)
    masks[0, 1:4, 1:5] = True
    gateway = FakeGateway(
        predictions={
            ("sam3/sam3_final", "segment_with_text_prompts"): [
                {"prompt_index": 0, "masks": masks, "scores": [0.8]}
            ]
        },
        model_info={"sam3/sam3_final": {"actions": {"segment_with_text_prompts": {}}}},
    )

    response = legacy_client(gateway).post(
        "/sam3/concept_segment",
        json={
            "image": {"type": "base64", "value": base64.b64encode(_jpeg()).decode()},
            "model_id": "sam3/sam3_final",
            "prompts": [{"text": "cat"}],
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["prompt_results"][0]["predictions"][0]["confidence"] == 0.8


def test_catch_all_serves_other_architectures_when_disabled(
    legacy_client, fake_stat, fine_tuned_disabled
):
    fake_stat["myws/4"] = ("instance-segmentation", "infer", "yolov8", None)

    response = _post_catch_all(legacy_client(_gateway("myws/4")), "myws/4")

    assert response.status_code == 200, response.text


def test_catch_all_serves_sam3_of_other_task_when_disabled(
    legacy_client, fake_stat, fine_tuned_disabled
):
    fake_stat["myws/5"] = ("object-detection", "infer", "sam3", None)

    response = _post_catch_all(legacy_client(_gateway("myws/5")), "myws/5")

    assert response.status_code == 200, response.text
