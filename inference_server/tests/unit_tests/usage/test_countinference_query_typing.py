import base64
import io

import numpy as np
import pytest
from PIL import Image

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway

SECRET = "service-secret-1"
IN_SCOPE_PATHS = [
    "/infer/classification",
    "/infer/embeddings",
    "/infer/action_recognition",
    "/infer/lmm",
    "/infer/lmm/some/model",
    "/infer/depth-estimation",
    "/infer/depth-estimation/depth-anything-v2/small",
]


def _image():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return {"type": "base64", "value": base64.b64encode(buffer.getvalue()).decode()}


def _depth_gateway():
    return FakeGateway(
        predictions={
            ("depth-anything-v2/small", "infer"): np.array(
                [[0.0, 1.0], [2.0, 3.0]], dtype=np.float32
            )
        },
        model_info={"depth-anything-v2/small": {"actions": {"infer": {}}}},
    )


def _request_rows(usage_collector):
    return [row for row in usage_collector.rows if row["category"] == "request"]


@pytest.mark.parametrize("path", IN_SCOPE_PATHS)
def test_non_boolean_countinference_is_rejected_with_a_validation_error(
    usage_client, path
):
    client = usage_client(_depth_gateway())

    response = client.post(
        f"{path}?countinference=maybe",
        json={"model_id": "depth-anything-v2/small", "image": _image()},
    )

    assert response.status_code == 422, response.text
    locations = [error["loc"] for error in response.json()["detail"]]
    assert ["query", "countinference"] in locations


@pytest.mark.parametrize("spelling", ["f", "n", "false", "0", "no", "off"])
@pytest.mark.parametrize(
    "path",
    [
        "/infer/depth-estimation",
        "/infer/depth-estimation/depth-anything-v2/small",
    ],
)
def test_falsy_countinference_with_a_valid_secret_is_not_billable(
    usage_client, usage_collector, monkeypatch, path, spelling
):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    client = usage_client(_depth_gateway())

    response = client.post(
        f"{path}?countinference={spelling}&service_secret={SECRET}",
        json={"model_id": "depth-anything-v2/small", "image": _image()},
    )

    assert response.status_code == 200, response.text
    rows = _request_rows(usage_collector)
    assert len(rows) == 1
    assert rows[0]["billable"] is False
