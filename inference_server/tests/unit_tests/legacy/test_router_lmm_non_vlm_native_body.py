import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway

PER_CALL_FIELDS = ("time", "inference_id")


def _image(width=8, height=6):
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _png_b64(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _infer_calls(gateway):
    return [call for call in gateway.calls if call[0] == "infer"]


def _without_per_call_fields(body):
    return {key: value for key, value in body.items() if key not in PER_CALL_FIELDS}


def _without_detection_ids(body):
    predictions = [
        {key: value for key, value in prediction.items() if key != "detection_id"}
        for prediction in body["predictions"]
    ]

    return dict(_without_per_call_fields(body), predictions=predictions)


def _detection():
    return SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )


def _gateway(prediction, class_names):
    return FakeGateway(
        predictions={("ds/1", "infer"): prediction},
        model_info={"ds/1": {"class_names": class_names, "actions": {"infer": {}}}},
    )


def _post_lmm(client, path):
    return client.post(path, json={"model_id": "ds/1", "image": _image()})


def _typed_body(legacy_client, gateway, path, **fields):
    response = legacy_client(gateway).post(
        path, json={"model_id": "ds/1", "image": _image(), **fields}
    )
    assert response.status_code == 200, response.text

    return response.json()


@pytest.mark.parametrize("path", ["/infer/lmm", "/infer/lmm/ds/1"])
def test_lmm_answers_a_single_label_classifier_with_its_native_body(
    legacy_client, fake_stat, path
):
    fake_stat["ds/1"] = ("classification", "infer")
    prediction = SimpleNamespace(confidence=np.array([0.45, 0.55]))
    gateway = _gateway(prediction, ["cat", "dog"])

    response = _post_lmm(legacy_client(gateway), path)

    assert response.status_code == 200, response.text
    body = response.json()
    assert "response" not in body
    assert body["predictions"] == [{"class": "dog", "class_id": 1, "confidence": 0.55}]
    assert body["top"] == "dog"
    assert body["confidence"] == 0.55
    assert body["image"] == {"width": 8, "height": 6}
    assert body["inference_id"]
    assert "time" in body
    assert [call[2:4] for call in _infer_calls(gateway)] == [("infer", {})]
    typed = _typed_body(
        legacy_client,
        _gateway(prediction, ["cat", "dog"]),
        "/infer/classification",
        confidence=0.5,
    )
    assert _without_per_call_fields(body) == _without_per_call_fields(typed)


def test_lmm_answers_a_multi_label_classifier_with_its_native_body(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("multi-label-classification", "infer")
    prediction = SimpleNamespace(
        confidence=np.array([0.2, 0.8]), class_ids=np.array([1])
    )
    gateway = _gateway(prediction, ["cat", "dog"])

    response = _post_lmm(legacy_client(gateway), "/infer/lmm")

    assert response.status_code == 200, response.text
    body = response.json()
    assert "response" not in body
    assert body["predicted_classes"] == ["dog"]
    assert body["predictions"] == {
        "cat": {"confidence": 0.2, "class_id": 0},
        "dog": {"confidence": 0.8, "class_id": 1},
    }
    assert [call[2:4] for call in _infer_calls(gateway)] == [("infer", {})]
    typed = _typed_body(
        legacy_client, _gateway(prediction, ["cat", "dog"]), "/infer/classification"
    )
    assert _without_per_call_fields(body) == _without_per_call_fields(typed)


@pytest.mark.parametrize("path", ["/infer/lmm", "/infer/lmm/ds/1"])
def test_lmm_answers_an_object_detector_with_its_native_body(
    legacy_client, fake_stat, path
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = _gateway(_detection(), ["cat"])

    response = _post_lmm(legacy_client(gateway), path)

    assert response.status_code == 200, response.text
    body = response.json()
    assert "response" not in body
    assert body["image"] == {"width": 8, "height": 6}
    assert [p["class"] for p in body["predictions"]] == ["cat"]
    assert [call[2:4] for call in _infer_calls(gateway)] == [("infer", {})]
    typed = _typed_body(
        legacy_client, _gateway(_detection(), ["cat"]), "/infer/object_detection"
    )
    assert body["predictions"][0]["detection_id"]
    assert _without_detection_ids(body) == _without_detection_ids(typed)


def test_lmm_answers_a_batch_for_a_non_vlm_model_with_a_list_of_native_bodies(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = _gateway(_detection(), ["cat"])

    response = legacy_client(gateway).post(
        "/infer/lmm", json={"model_id": "ds/1", "image": [_image(), _image()]}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body, list) and len(body) == 2
    assert all(item["predictions"][0]["class"] == "cat" for item in body)


def test_lmm_answers_a_batch_in_image_order(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    class_ids = iter([0, 1])

    def _next_detection(image, params):
        return SimpleNamespace(
            xyxy=np.array([[1, 1, 3, 5]], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([next(class_ids)]),
        )

    gateway = _gateway(_next_detection, ["cat", "dog"])

    response = legacy_client(gateway).post(
        "/infer/lmm",
        json={"model_id": "ds/1", "image": [_image(), _image(width=10, height=4)]},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["image"] for item in body] == [
        {"width": 8, "height": 6},
        {"width": 10, "height": 4},
    ]
    assert [item["predictions"][0]["class"] for item in body] == ["cat", "dog"]


def test_lmm_still_requires_the_body_model_id_with_the_id_in_the_path(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = _gateway(_detection(), ["cat"])

    response = legacy_client(gateway).post("/infer/lmm/ds/1", json={"image": _image()})

    assert response.status_code == 422, response.text
    locations = [error["loc"] for error in response.json()["detail"]]
    assert locations == [["body", "model_id"]]
    assert _infer_calls(gateway) == []


def test_lmm_answers_an_instance_segmentation_model_with_its_native_body(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("instance-segmentation", "infer")
    mask = np.zeros((1, 6, 8), dtype=bool)
    mask[0, 1:5, 1:5] = True
    prediction = SimpleNamespace(
        xyxy=np.array([[1, 1, 5, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
        mask=mask,
    )
    gateway = _gateway(prediction, ["cat"])

    response = _post_lmm(legacy_client(gateway), "/infer/lmm")

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "inference_id",
        "time",
        "resolved_model",
        "image",
        "predictions",
    }
    assert body["image"] == {"width": 8, "height": 6}
    assert body["resolved_model"] == {"model_id": "ds/1"}
    assert _without_detection_ids(body)["predictions"] == [
        {
            "x": 3.0,
            "y": 3.0,
            "width": 4.0,
            "height": 4.0,
            "confidence": 0.9,
            "class": "cat",
            "class_id": 0,
            "points": [
                {"x": 1.0, "y": 1.0},
                {"x": 1.0, "y": 4.0},
                {"x": 4.0, "y": 4.0},
                {"x": 4.0, "y": 1.0},
            ],
            "mask_format": "polygon",
        }
    ]
    assert [call[2:4] for call in _infer_calls(gateway)] == [("infer", {})]


def test_lmm_answers_a_keypoint_model_with_its_native_body(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("keypoint-detection", "infer")
    keypoints = SimpleNamespace(
        xy=np.array([[[1.0, 2.0], [3.0, 4.0]]]),
        class_id=np.array([0]),
        confidence=np.array([[0.9, 0.0]]),
    )
    detections = SimpleNamespace(
        xyxy=np.array([[0, 0, 6, 4]], dtype=float),
        confidence=np.array([0.8]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): ([keypoints], [detections])},
        model_info={
            "ds/1": {
                "class_names": ["person"],
                "key_points_classes": [["nose", "eye"]],
                "actions": {"infer": {}},
            }
        },
    )

    response = _post_lmm(legacy_client(gateway), "/infer/lmm")

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "inference_id",
        "time",
        "resolved_model",
        "image",
        "predictions",
    }
    assert body["image"] == {"width": 8, "height": 6}
    assert _without_detection_ids(body)["predictions"] == [
        {
            "x": 3.0,
            "y": 2.0,
            "width": 6.0,
            "height": 4.0,
            "confidence": 0.8,
            "class": "person",
            "class_id": 0,
            "keypoints": [
                {"x": 1.0, "y": 2.0, "confidence": 0.9, "class_id": 0, "class": "nose"}
            ],
        }
    ]
    assert [call[2:4] for call in _infer_calls(gateway)] == [("infer", {})]


def test_lmm_answers_a_semantic_segmentation_model_with_its_native_body(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("semantic-segmentation", "infer")
    segmentation_map = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    confidence = np.array([[1.0, 0.5], [0.5, 1.0]])
    prediction = SimpleNamespace(
        segmentation_map=segmentation_map, confidence=confidence
    )
    gateway = _gateway(prediction, ["background", "cat"])

    response = _post_lmm(legacy_client(gateway), "/infer/lmm")

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "inference_id",
        "time",
        "resolved_model",
        "image",
        "predictions",
    }
    assert body["image"] == {"width": 8, "height": 6}
    assert body["predictions"] == {
        "segmentation_mask": _png_b64(segmentation_map),
        "confidence_mask": _png_b64(np.array([[255, 127], [127, 255]], np.uint8)),
        "class_map": {"0": "background", "1": "cat"},
        "present_class_ids": [0, 1],
    }
    assert [call[2:4] for call in _infer_calls(gateway)] == [("infer", {})]


@pytest.mark.parametrize("prompt", [None, "find cats"])
def test_lmm_sends_a_roboflow_instant_model_the_defaults_legacy_applies(
    legacy_client, fake_stat, monkeypatch, prompt
):
    monkeypatch.setattr(configuration, "MAX_DETECTIONS", 123)
    fake_stat["ds/1"] = ("object-detection", "infer")
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): _detection()},
        model_info={
            "ds/1": {
                "class_names": ["cat"],
                "actions": {"infer": {}},
                "model_class_name": "RoboflowInstantHF",
            }
        },
    )

    response = legacy_client(gateway).post(
        "/infer/lmm", json={"model_id": "ds/1", "image": _image(), "prompt": prompt}
    )

    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["class"] == "cat"
    assert [call[2:4] for call in _infer_calls(gateway)] == [
        ("infer", {"confidence": 0.95, "iou_threshold": 0.3, "max_detections": 123})
    ]


def test_lmm_keeps_the_prompt_dispatch_for_an_open_vocabulary_detector(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("open-vocabulary-object-detection", "infer")

    def _missing_classes(image, params):
        raise TypeError("infer() missing 1 required positional argument: 'classes'")

    gateway = _gateway(_missing_classes, ["cat"])

    response = legacy_client(gateway).post(
        "/infer/lmm", json={"model_id": "ds/1", "image": _image(), "prompt": "cat"}
    )

    assert response.status_code == 500
    assert response.json() == {"message": "Internal error."}
    assert [call[2:4] for call in _infer_calls(gateway)] == [
        ("infer", {"prompt": "cat"})
    ]


def test_lmm_keeps_the_text_response_for_a_vlm(legacy_client, fake_stat):
    fake_stat["vlm/x"] = ("vlm", "prompt")
    gateway = FakeGateway(
        predictions={("vlm/x", "prompt"): ["a cat"]},
        model_info={
            "vlm/x": {"actions": {"prompt": {}}, "model_class_name": "SmolVLMHF"}
        },
    )

    response = legacy_client(gateway).post(
        "/infer/lmm", json={"model_id": "vlm/x", "image": _image(), "prompt": "what?"}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["response"] == "a cat"
    assert body["image"] == {"width": 8, "height": 6}
    assert [call[2:4] for call in _infer_calls(gateway)] == [
        ("prompt", {"prompt": "what?"})
    ]
