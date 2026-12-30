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
UNDECODABLE_MESSAGE = "Could not load input image. Cause: Malformed base64 input image."
UNDECODABLE = {"type": "base64", "value": "bm90LWFuLWltYWdl"}


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return buf.getvalue()


def _image():
    return {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}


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
        model_info={"ds/1": {"class_names": ["cat"], "actions": {"infer": {}}}},
    )


def _rows(usage_collector, category):
    return [row for row in usage_collector.rows if row["category"] == category]


def _post_json(usage_client, fake_stat, image):
    fake_stat["ds/1"] = ("instance-segmentation", "infer")
    gateway = _gateway()
    response = usage_client(gateway).post(
        "/infer/instance_segmentation",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": image,
            "mask_decode_mode": "bogus",
        },
    )

    return response, gateway


def _post_catch_all(usage_client, fake_stat, body):
    fake_stat["ds/1"] = ("instance-segmentation", "infer")
    gateway = _gateway()
    response = usage_client(gateway).post(
        "/ds/1?api_key=k&mask_decode_mode=bogus",
        content=body,
        headers=FORM_CONTENT_TYPE,
    )

    return response, gateway


def _assert_rejected_call_recorded(response, usage_collector, frames):
    assert response.status_code == 400, response.text
    assert response.json() == {"message": INVALID_MASK_DECODE_MESSAGE}
    assert len(_rows(usage_collector, "request")) == 1
    model_rows = _rows(usage_collector, "model")
    assert len(model_rows) == 1
    assert model_rows[0]["frames"] == frames
    assert model_rows[0]["error_type"] == "LegacyHTTPError"
    assert model_rows[0]["resource_details"]["error"]


@pytest.mark.parametrize("frames", [1, 2])
def test_infer_route_records_a_model_row_for_invalid_mask_decode_mode(
    usage_client, usage_collector, fake_stat, frames
):
    image = _image() if frames == 1 else [_image(), _image()]

    response, gateway = _post_json(usage_client, fake_stat, image)

    _assert_rejected_call_recorded(response, usage_collector, frames)
    assert [call for call in gateway.calls if call[0] == "infer"] == []


def test_catch_all_records_a_model_row_for_invalid_mask_decode_mode(
    usage_client, usage_collector, fake_stat
):
    response, gateway = _post_catch_all(
        usage_client, fake_stat, base64.b64encode(_jpeg())
    )

    _assert_rejected_call_recorded(response, usage_collector, 1)
    assert [call for call in gateway.calls if call[0] == "infer"] == []


def test_infer_route_reports_the_image_error_before_the_mask_error(
    usage_client, usage_collector, fake_stat
):
    response, _ = _post_json(usage_client, fake_stat, UNDECODABLE)

    assert response.status_code == 400
    assert response.json() == {"message": UNDECODABLE_MESSAGE}
    assert _rows(usage_collector, "model")[0]["error_type"] == "InputImageLoadError"


def test_catch_all_reports_the_image_error_before_the_mask_error(
    usage_client, usage_collector, fake_stat
):
    response, _ = _post_catch_all(usage_client, fake_stat, b"bm90LWFuLWltYWdl")

    assert response.status_code == 400
    assert response.json() == {"message": UNDECODABLE_MESSAGE}
    assert _rows(usage_collector, "model")[0]["error_type"] == "InputImageLoadError"
