import pytest

from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_core_models import (
    _OWLV2_MODEL_ID,
    _det,
    _image,
    _owlv2_body,
    _owlv2_client,
)


def _text_gateway():
    return FakeGateway(predictions={(_OWLV2_MODEL_ID, "infer"): _det(class_id=0)})


def _few_shot_gateway():
    detections = _det()
    detections.image_metadata = {"class_names": ["cat"]}
    return FakeGateway(
        predictions={(_OWLV2_MODEL_ID, "infer_with_reference_examples"): detections},
        model_info={
            _OWLV2_MODEL_ID: {"actions": {"infer_with_reference_examples": {}}}
        },
    )


def _post_text(monkeypatch, fake_stat, gateway):
    client = _owlv2_client(monkeypatch, fake_stat, gateway)
    fake_stat[_OWLV2_MODEL_ID] = (
        "open-vocabulary-object-detection",
        "infer",
        "owlv2",
        "owlv2",
    )
    response = client.post(
        "/owlv2/infer",
        json={"image": _image(), "model_id": _OWLV2_MODEL_ID, "text": ["cat"]},
    )
    assert response.status_code == 200, response.text
    return next(call for call in gateway.calls if call[0] == "infer")[3]


def _post_few_shot(monkeypatch, fake_stat, gateway):
    response = _owlv2_client(monkeypatch, fake_stat, gateway).post(
        "/owlv2/infer", json=_owlv2_body()
    )
    assert response.status_code == 200, response.text
    return next(call for call in gateway.calls if call[0] == "infer")[3]


@pytest.mark.parametrize("post", [_post_text, _post_few_shot])
def test_owlv2_sends_legacy_iou_and_default_max_detections(
    monkeypatch, fake_stat, post
):
    gateway = _text_gateway() if post is _post_text else _few_shot_gateway()
    params = post(monkeypatch, fake_stat, gateway)
    assert params["iou_threshold"] == 0.3
    assert params["max_detections"] == 300


@pytest.mark.parametrize("post", [_post_text, _post_few_shot])
def test_owlv2_max_detections_follows_configured_cap(monkeypatch, fake_stat, post):
    monkeypatch.setattr("inference_server.configuration.MAX_DETECTIONS", 50)
    gateway = _text_gateway() if post is _post_text else _few_shot_gateway()
    params = post(monkeypatch, fake_stat, gateway)
    assert params["max_detections"] == 50
