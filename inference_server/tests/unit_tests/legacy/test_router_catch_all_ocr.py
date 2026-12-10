import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_model_manager.registry_defaults import _ACTION_CONFIGS, _unpack_config
from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway

FORM_HEADERS = {"Content-Type": "application/x-www-form-urlencoded"}
EASY_OCR_ID = "easy_ocr/english_g2"
TROCR_ID = "trocr/trocr-base-printed"
PP_OCR_ID = "pp_ocr/small-small"
DOCTR_ID = "doctr/default"
DEPTH_ID = "depth-anything-v2/small"
IMAGE_URL = "https://example.com/a.jpg"


def _jpeg(w=8, h=6, orientation=None):
    buffer = io.BytesIO()
    if orientation is None:
        Image.new("RGB", (w, h)).save(buffer, format="JPEG")
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        Image.new("RGB", (w, h)).save(buffer, format="JPEG", exif=exif)

    return buffer.getvalue()


def _ocr_det(texts):
    return SimpleNamespace(
        xyxy=np.array([[0, 0, 2, 2]] * len(texts), dtype=float),
        confidence=np.array([0.9] * len(texts)),
        class_id=np.array([0] * len(texts)),
        bboxes_metadata=[{"text": text} for text in texts],
    )


@pytest.fixture
def gateway(fake_stat):
    fake_stat["pp-ocrv6-det/small"] = ("object-detection", "infer")
    fake_stat["pp-ocrv6-rec/small"] = ("text-only-ocr", "infer")
    structured = (["hello world"], [_ocr_det(["hello", "world"])])
    model_ids = (EASY_OCR_ID, TROCR_ID, PP_OCR_ID, DOCTR_ID, DEPTH_ID)

    return FakeGateway(
        predictions={
            (EASY_OCR_ID, "infer"): structured,
            (TROCR_ID, "infer"): ["abc"],
            (PP_OCR_ID, "infer"): structured,
            (DOCTR_ID, "infer"): structured,
            (DEPTH_ID, "infer"): np.array([[[0.0, 1.0], [2.0, 3.0]]]),
        },
        model_info={model_id: {"actions": {"infer": {}}} for model_id in model_ids},
    )


def _catch_all(client, model_id, query="", image=None):
    response = client.post(
        f"/{model_id}?api_key=k{query}",
        content=base64.b64encode(image or _jpeg()),
        headers=FORM_HEADERS,
    )

    return response


def _comparable(body):
    body = dict(body)
    body.pop("time", None)
    if "predictions" in body:
        body["predictions"] = [
            {key: value for key, value in prediction.items() if key != "detection_id"}
            for prediction in body["predictions"]
        ]

    return body


def _infer_params(gateway):
    calls = [call for call in gateway.calls if call[0] == "infer"]
    assert len(calls) == 1

    return calls[0][3]


@pytest.mark.parametrize(
    "model_id,path,body",
    [
        (EASY_OCR_ID, "/easy_ocr/ocr", {}),
        (TROCR_ID, "/ocr/trocr", {}),
        (PP_OCR_ID, "/ocr/pp-ocr", {}),
    ],
)
def test_catch_all_ocr_answers_the_dedicated_route_body_without_parent_id(
    legacy_client, gateway, model_id, path, body
):
    client = legacy_client(gateway)
    image = {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}

    dedicated = client.post(path, json={"image": image, "api_key": "k", **body})
    response = _catch_all(client, model_id)

    assert dedicated.status_code == 200, dedicated.text
    assert response.status_code == 200, response.text
    expected = _comparable(dedicated.json())
    assert expected.pop("parent_id") is None
    assert _comparable(response.json()) == expected
    assert "parent_id" not in response.json()
    assert "inference_id" not in response.json()


def test_catch_all_easy_ocr_returns_text_boxes_and_image_size(legacy_client, gateway):
    response = _catch_all(legacy_client(gateway), EASY_OCR_ID)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"] == "hello world"
    assert body["image"] == {"width": 8, "height": 6}
    assert [p["class"] for p in body["predictions"]] == ["hello", "world"]
    assert [p["class_id"] for p in body["predictions"]] == [0, 0]
    assert [p["confidence"] for p in body["predictions"]] == [0.9, 0.9]
    assert body["resolved_model"]["model_id"] == EASY_OCR_ID


def test_catch_all_trocr_returns_text_only(legacy_client, gateway):
    response = _catch_all(legacy_client(gateway), TROCR_ID)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"] == "abc"
    assert "predictions" not in body and "image" not in body


def test_catch_all_pp_ocr_has_no_resolved_model(legacy_client, gateway):
    response = _catch_all(legacy_client(gateway), PP_OCR_ID)

    assert response.status_code == 200, response.text
    assert response.json()["result"] == "hello world"
    assert "resolved_model" not in response.json()


@pytest.mark.parametrize(
    "model_id,expected_params",
    [(EASY_OCR_ID, {"confidence": 0.0}), (TROCR_ID, {}), (PP_OCR_ID, {})],
)
def test_catch_all_ocr_sends_the_model_only_the_dedicated_route_params(
    legacy_client, gateway, model_id, expected_params
):
    query = (
        "&confidence=0.9&overlap=50&max_detections=7&keypoint_confidence=0.2"
        "&disable_preproc_contrast=true&format=image_and_json"
    )

    response = _catch_all(legacy_client(gateway), model_id, query)

    assert response.status_code == 200, response.text
    assert _infer_params(gateway) == expected_params
    assert "visualization" not in response.json()


@pytest.mark.parametrize(
    "class_name,accepted",
    [
        ("EasyOCRTorch", {"images", "confidence", "text_regions_separator"}),
        ("StructuredOCRModel", {"images"}),
        ("PPOCRv6StructuredOCR", {"images"}),
        ("TextOnlyOCRModel", {"images"}),
    ],
)
def test_ocr_model_actions_accept_no_detection_params(class_name, accepted):
    configs = {cfg[0]: _unpack_config(cfg) for cfg in _ACTION_CONFIGS[class_name]}

    assert set(configs) == {"infer"}
    assert set(configs["infer"][3]) == accepted


def test_catch_all_ocr_applies_exif_orientation_even_when_asked_not_to(
    legacy_client, gateway
):
    rotated = _jpeg(8, 6, orientation=6)

    response = _catch_all(
        legacy_client(gateway),
        EASY_OCR_ID,
        "&disable_preproc_auto_orient=true",
        image=rotated,
    )

    assert response.status_code == 200, response.text
    assert response.json()["image"] == {"width": 6, "height": 8}


@pytest.mark.parametrize(
    "model_id,task_type",
    [(DOCTR_ID, "structured-ocr"), (DEPTH_ID, "depth-estimation")],
)
def test_catch_all_task_without_a_legacy_answer_stays_501(
    legacy_client, gateway, model_id, task_type
):
    response = _catch_all(legacy_client(gateway), model_id)

    assert response.status_code == 501, response.text
    assert response.json() == {
        "message": f"No response translation for task type '{task_type}'."
    }


PREDICTION_KEYS = {
    "x",
    "y",
    "width",
    "height",
    "confidence",
    "class",
    "class_id",
    "detection_id",
}


@pytest.mark.parametrize(
    "model_id,keys",
    [
        (EASY_OCR_ID, {"result", "image", "predictions", "time", "resolved_model"}),
        (TROCR_ID, {"result", "time", "resolved_model"}),
        (PP_OCR_ID, {"result", "image", "predictions", "time"}),
    ],
)
def test_catch_all_ocr_body_has_exactly_the_legacy_keys(
    legacy_client, gateway, model_id, keys
):
    response = _catch_all(legacy_client(gateway), model_id)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == keys
    for prediction in body.get("predictions", []):
        assert set(prediction) == PREDICTION_KEYS


@pytest.mark.parametrize(
    "model_id,flag",
    [
        (EASY_OCR_ID, "CORE_MODEL_EASYOCR_ENABLED"),
        (TROCR_ID, "CORE_MODEL_TROCR_ENABLED"),
        (PP_OCR_ID, "CORE_MODEL_PPOCR_ENABLED"),
    ],
)
def test_catch_all_disabled_ocr_family_is_a_misconfiguration_without_loading(
    legacy_client, gateway, monkeypatch, model_id, flag
):
    monkeypatch.setattr(configuration, flag, False)

    response = _catch_all(legacy_client(gateway), model_id)

    assert response.status_code == 500, response.text
    assert response.json() == {"message": "Service misconfiguration."}
    assert gateway.calls == []


@pytest.mark.parametrize("model_id", [EASY_OCR_ID, TROCR_ID, PP_OCR_ID])
def test_catch_all_ocr_family_does_not_depend_on_the_core_models_flag(
    legacy_client, gateway, monkeypatch, model_id
):
    monkeypatch.setattr(configuration, "CORE_MODELS_ENABLED", False)

    response = _catch_all(legacy_client(gateway), model_id)

    assert response.status_code == 200, response.text
    assert len([call for call in gateway.calls if call[0] == "infer"]) == 1


def test_catch_all_ocr_with_image_format_stays_501(legacy_client, gateway):
    response = _catch_all(legacy_client(gateway), EASY_OCR_ID, "&format=image")

    assert response.status_code == 501, response.text
    assert response.json() == {
        "message": "No response translation for task type 'structured-ocr'."
    }


def test_catch_all_ocr_get_fetches_the_query_image(legacy_client, gateway, monkeypatch):
    seen = []

    async def _fetch(urls, destination_policy=None):
        seen.append(list(urls))
        return [_jpeg() for _ in urls], None

    monkeypatch.setattr("inference_server.legacy.common.fetch_images_from_urls", _fetch)

    response = legacy_client(gateway).get(f"/{EASY_OCR_ID}?api_key=k&image={IMAGE_URL}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"] == "hello world"
    assert body["image"] == {"width": 8, "height": 6}
    assert seen == [[IMAGE_URL]]
