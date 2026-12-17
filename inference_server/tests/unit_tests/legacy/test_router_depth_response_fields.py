import base64
import io

import numpy as np
import pytest
from PIL import Image

from inference_server import pingback
from tests.unit_tests.legacy.conftest import FakeGateway


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _gateway():
    return FakeGateway(
        predictions={
            ("depth-anything-v2/small", "infer"): np.array(
                [[0.0, 1.0], [2.0, 3.0]], dtype=np.float32
            )
        },
        model_info={"depth-anything-v2/small": {"actions": {"infer": {}}}},
    )


@pytest.mark.parametrize(
    "path",
    [
        "/infer/depth-estimation",
        "/infer/depth-estimation/depth-anything-v2/small",
    ],
)
def test_depth_response_leaves_time_and_inference_id_null(
    legacy_client, fake_stat, path
):
    r = legacy_client(_gateway()).post(path, json={"image": _image(), "id": "d1"})

    assert r.status_code == 200, r.text
    body = r.json()
    assert "time" in body and body["time"] is None
    assert "inference_id" in body and body["inference_id"] is None
    assert body["depth_map_format"] == "json"


def test_depth_monitoring_record_still_sees_time_and_inference_id(
    legacy_client, fake_stat, monkeypatch
):
    seen = []
    monkeypatch.setattr(
        pingback,
        "record_inference",
        lambda model_id, request, response: seen.append(
            (response.time, response.inference_id)
        ),
    )

    r = legacy_client(_gateway()).post(
        "/infer/depth-estimation", json={"image": _image(), "id": "d1"}
    )

    assert r.status_code == 200, r.text
    assert len(seen) == 1
    assert seen[0][0] is not None
    assert seen[0][1] == "d1"
