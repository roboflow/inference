import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_models.models.base.object_detection import (
    ObjectDetectionModelWithOrientedBoxes,
    OrientedDetections,
)
from inference_server import configuration
from inference_server.legacy import active_learning_registration as registration
from tests.unit_tests.legacy.conftest import FakeGateway

ROUTE = "/infer/oriented_object_detection"
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}


def _jpeg_b64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode()

    return encoded


def _large_jpeg_b64(size):
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode()

    return encoded


def _image():
    image = {"type": "base64", "value": _jpeg_b64()}

    return image


def _prediction():
    prediction = OrientedDetections(
        obb=np.array(
            [[4.0, 3.0, 2.5, 1.5, 0.25], [2.0, 1.0, 1.5, 0.5, -2.5]],
            dtype=np.float32,
        ),
        class_id=np.array([1, 0], dtype=np.int32),
        confidence=np.array([0.75, 0.5], dtype=np.float32),
        heading=np.array([False, True]),
        image_metadata={"native_obb": True, "class_heading": CLASS_HEADING},
    )

    return prediction


def _gateway():
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _prediction()},
        model_info={
            "ds/1": {
                "class_names": ["forklift", "scissor-lift"],
                "model_class_name": "RFDetrForOrientedObjectDetectionONNX",
                "model_mro_names": [
                    "RFDetrForOrientedObjectDetectionONNX",
                    *(
                        cls.__name__
                        for cls in ObjectDetectionModelWithOrientedBoxes.__mro__
                    ),
                ],
                "actions": {"infer": {}},
            }
        },
    )

    return gateway


def _post(legacy_client, fake_stat, **body):
    fake_stat["ds/1"] = ("oriented-object-detection", "infer")
    gateway = _gateway()
    payload = {"model_id": "ds/1", "api_key": "k", "image": _image()}
    payload.update(body)
    response = legacy_client(gateway).post(ROUTE, json=payload)

    return response, gateway


def _infer_params(gateway):
    params = next(call for call in gateway.calls if call[0] == "infer")[3]

    return params


@pytest.fixture
def active_learning(monkeypatch):
    submitted = []

    def recording_submit(self, job):
        submitted.append(job)

    monkeypatch.setattr(
        registration.ActiveLearningRegistrar, "submit", recording_submit
    )
    monkeypatch.setattr(configuration, "ACTIVE_LEARNING_ENABLED", True)
    monkeypatch.setattr(configuration, "LAMBDA", False)
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", False)

    return submitted


def test_oriented_model_answers_with_native_boxes(legacy_client, fake_stat):
    response, _ = _post(legacy_client, fake_stat, confidence=0.5)

    assert response.status_code == 200, response.text
    body = response.json()
    detection_ids = [pred.pop("detection_id") for pred in body["predictions"]]
    assert body["task_type"] == "oriented-object-detection"
    assert body["image"] == {"width": 8, "height": 6}
    assert body["class_heading"] == CLASS_HEADING
    assert body["predictions"] == [
        {
            "obb": [4.0, 3.0, 2.5, 1.5, 0.25],
            "confidence": 0.75,
            "class": "scissor-lift",
            "class_id": 1,
            "heading": False,
        },
        {
            "obb": [2.0, 1.0, 1.5, 0.5, -2.5],
            "confidence": 0.5,
            "class": "forklift",
            "class_id": 0,
            "heading": True,
        },
    ]
    assert all(isinstance(detection_id, str) for detection_id in detection_ids)
    assert len(set(detection_ids)) == 2


def test_confidence_defaults_to_half(legacy_client, fake_stat):
    response, gateway = _post(legacy_client, fake_stat)

    assert response.status_code == 200, response.text
    assert _infer_params(gateway)["confidence"] == 0.5


@pytest.mark.parametrize("confidence", [1.5, "best"])
def test_invalid_confidence_is_refused(legacy_client, fake_stat, confidence):
    response, gateway = _post(legacy_client, fake_stat, confidence=confidence)

    assert response.status_code == 422, response.text
    assert [call for call in gateway.calls if call[0] == "infer"] == []


def test_confidence_of_one_is_accepted(legacy_client, fake_stat):
    response, gateway = _post(legacy_client, fake_stat, confidence=1)

    assert response.status_code == 200, response.text
    assert _infer_params(gateway)["confidence"] == 1


def test_model_of_another_task_is_refused(legacy_client, fake_stat):
    fake_stat["ds/plain"] = ("object-detection", "infer")
    prediction = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={("ds/plain", "infer"): prediction},
        model_info={"ds/plain": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )

    response = legacy_client(gateway).post(
        ROUTE, json={"model_id": "ds/plain", "api_key": "k", "image": _image()}
    )

    assert response.status_code == 400, response.text
    assert response.json() == {
        "message": "Model 'ds/plain' is a object-detection model."
    }
    assert [call for call in gateway.calls if call[0] == "infer"] == []


def test_serverless_rejects_oversized_batches_before_model_lookup(
    legacy_client, monkeypatch
):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", True)
    monkeypatch.setattr(configuration, "MAX_IMAGES_PER_REQUEST", 2)
    gateway = FakeGateway()
    response = legacy_client(gateway).post(
        ROUTE,
        json={"model_id": "unknown/1", "api_key": "k", "image": [_image()] * 3},
    )

    assert response.status_code == 400, response.text
    assert response.json() == {"message": "at most 2 images per request"}
    assert gateway.calls == []


def test_batch_of_two_images_answers_a_list_of_two(legacy_client, fake_stat):
    response, _ = _post(legacy_client, fake_stat, image=[_image(), _image()])

    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body, list)
    assert len(body) == 2
    assert all(item["task_type"] == "oriented-object-detection" for item in body)
    assert all(len(item["predictions"]) == 2 for item in body)


def test_request_is_not_registered_for_active_learning(
    legacy_client, fake_stat, active_learning
):
    response, _ = _post(legacy_client, fake_stat, disable_active_learning=False)

    assert response.status_code == 200, response.text
    assert active_learning == []


def test_request_schema_carries_the_oriented_confidence_bounds(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("oriented-object-detection", "infer")
    client = legacy_client(_gateway())

    schema = client.get("/openapi.json").json()

    request_schema = schema["components"]["schemas"][
        "OrientedObjectDetectionInferenceRequest"
    ]
    confidence = request_schema["properties"]["confidence"]
    assert confidence["default"] == 0.5
    assert confidence["minimum"] == 0
    assert confidence["maximum"] == 1
    assert request_schema["properties"]["disable_active_learning"]["default"] is True


def test_visualization_of_oriented_boxes_is_drawn_on_the_input(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("oriented-object-detection", "infer")
    gateway = _gateway()
    large = _prediction()
    large.obb[:] = [[32.0, 32.0, 30.0, 12.0, 0.6], [20.0, 44.0, 16.0, 8.0, -0.4]]
    gateway.predictions[("ds/1", "infer")] = large
    sizes = [(64, 64), (80, 72)]
    images = [{"type": "base64", "value": _large_jpeg_b64(size)} for size in sizes]

    response = legacy_client(gateway).post(
        ROUTE,
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": images,
            "visualize_predictions": True,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body) == 2
    for answer, size in zip(body, sizes):
        assert len(answer["predictions"]) == 2
        drawn = Image.open(io.BytesIO(base64.b64decode(answer["visualization"])))
        assert drawn.format == "JPEG"
        assert drawn.size == size
        pixels = np.asarray(drawn.convert("RGB")).astype(int)
        window = pixels[39:42, 43:46].reshape(-1, 3)
        assert np.abs(window - np.array([0xA3, 0x51, 0xFB])).max(axis=1).min() <= 80
