import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway

MALFORMED_BASE64 = "Could not load input image. Cause: Malformed base64 input image."


def _jpeg_b64():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def _client(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): detections},
        model_info={"ds/1": {"class_names": ["cat"]}},
    )

    return legacy_client(gateway)


@pytest.mark.parametrize("subtype", ["JPEG", "PNG", "Jpeg"])
def test_json_base64_with_upper_case_data_uri_subtype_is_refused(
    legacy_client, fake_stat, subtype
):
    response = _client(legacy_client, fake_stat).post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {
                "type": "base64",
                "value": f"data:image/{subtype};base64,{_jpeg_b64()}",
            },
        },
    )

    assert response.status_code == 400
    assert response.json() == {"message": MALFORMED_BASE64}


@pytest.mark.parametrize("subtype", ["jpeg", "png"])
def test_json_base64_with_lower_case_data_uri_subtype_is_accepted(
    legacy_client, fake_stat, subtype
):
    response = _client(legacy_client, fake_stat).post(
        "/infer/object_detection",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {
                "type": "base64",
                "value": f"data:image/{subtype};base64,{_jpeg_b64()}",
            },
        },
    )

    assert response.status_code == 200


def test_catch_all_raw_body_with_upper_case_data_uri_subtype_is_refused(
    legacy_client, fake_stat
):
    response = _client(legacy_client, fake_stat).post(
        "/ds/1?api_key=k",
        content=f"data:image/JPEG;base64,{_jpeg_b64()}",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 400
    assert response.json() == {"message": MALFORMED_BASE64}
