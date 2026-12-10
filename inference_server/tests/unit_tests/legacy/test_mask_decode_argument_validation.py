import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway

FORM_CONTENT_TYPE = {"Content-Type": "application/x-www-form-urlencoded"}
INVALID_MASK_DECODE_MESSAGE = (
    "Invalid mask decode argument sent. tradeoff_factor must be in [0.0, 1.0], "
    "mask_decode_mode: must be one of ['accurate', 'fast', 'tradeoff']"
)


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return buf.getvalue()


def _gateway():
    mask = np.zeros((1, 6, 8), dtype=bool)
    mask[0, 1:5, 1:5] = True
    prediction = SimpleNamespace(
        xyxy=np.array([[1, 1, 5, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
        mask=mask,
    )
    return FakeGateway(
        predictions={("ds/1", "infer"): prediction},
        model_info={
            "ds/1": {"class_names": ["cat"], "actions": {"infer": {}}},
        },
    )


def _post_json(legacy_client, fake_stat, **fields):
    fake_stat["ds/1"] = ("instance-segmentation", "infer")
    gateway = _gateway()
    image = {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}
    response = legacy_client(gateway).post(
        "/infer/instance_segmentation",
        json={"model_id": "ds/1", "api_key": "k", "image": image, **fields},
    )
    return response, gateway


def _post_catch_all(legacy_client, fake_stat, query):
    fake_stat["ds/1"] = ("instance-segmentation", "infer")
    gateway = _gateway()
    response = legacy_client(gateway).post(
        f"/ds/1?api_key=k{query}",
        content=base64.b64encode(_jpeg()),
        headers=FORM_CONTENT_TYPE,
    )
    return response, gateway


def _infer_calls(gateway):
    return [call for call in gateway.calls if call[0] == "infer"]


@pytest.mark.parametrize(
    "fields",
    [
        {"mask_decode_mode": "bogus"},
        {"mask_decode_mode": "tradeoff", "tradeoff_factor": 2},
        {"mask_decode_mode": "tradeoff", "tradeoff_factor": -0.1},
    ],
)
def test_infer_route_rejects_invalid_mask_decode_arguments(
    legacy_client, fake_stat, fields
):
    response, gateway = _post_json(legacy_client, fake_stat, **fields)

    assert response.status_code == 400, response.text
    assert response.json() == {"message": INVALID_MASK_DECODE_MESSAGE}
    assert _infer_calls(gateway) == []


@pytest.mark.parametrize(
    "query",
    [
        "&mask_decode_mode=bogus",
        "&mask_decode_mode=tradeoff&tradeoff_factor=2",
        "&mask_decode_mode=tradeoff&tradeoff_factor=-0.1",
    ],
)
def test_catch_all_rejects_invalid_mask_decode_arguments(
    legacy_client, fake_stat, query
):
    response, gateway = _post_catch_all(legacy_client, fake_stat, query)

    assert response.status_code == 400, response.text
    assert response.json() == {"message": INVALID_MASK_DECODE_MESSAGE}
    assert _infer_calls(gateway) == []


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"mask_decode_mode": None},
        {"mask_decode_mode": "accurate", "tradeoff_factor": 5},
        {"mask_decode_mode": "fast", "tradeoff_factor": -3},
        {"mask_decode_mode": "tradeoff", "tradeoff_factor": None},
        {"mask_decode_mode": "tradeoff", "tradeoff_factor": 1},
        {"mask_decode_mode": "tradeoff", "tradeoff_factor": 0.5},
        {"tradeoff_factor": 7},
    ],
)
def test_infer_route_accepts_valid_mask_decode_arguments(
    legacy_client, fake_stat, fields
):
    response, gateway = _post_json(legacy_client, fake_stat, **fields)

    assert response.status_code == 200, response.text
    assert len(_infer_calls(gateway)) == 1
