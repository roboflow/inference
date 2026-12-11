import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _rows(usage_collector, category):
    return [row for row in usage_collector.rows if row["category"] == category]


@pytest.mark.parametrize(
    "task_type,prediction,usage_task_type",
    [
        (
            "classification",
            SimpleNamespace(confidence=np.array([0.3, 0.7])),
            "classification",
        ),
        (
            "multi-label-classification",
            SimpleNamespace(confidence=np.array([0.3, 0.7]), class_ids=np.array([1])),
            "classification",
        ),
        (
            "object-detection",
            SimpleNamespace(
                xyxy=np.array([[1, 1, 3, 5]], dtype=float),
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            ),
            "object-detection",
        ),
    ],
)
def test_lmm_records_the_rows_legacy_records_for_a_non_vlm_model(
    usage_client, usage_collector, fake_stat, task_type, prediction, usage_task_type
):
    fake_stat["ds/1"] = (task_type, "infer")
    gateway = FakeGateway(
        predictions={("ds/1", "infer"): prediction},
        model_info={"ds/1": {"class_names": ["cat", "dog"], "actions": {"infer": {}}}},
    )

    response = usage_client(gateway).post(
        "/infer/lmm", json={"model_id": "ds/1", "image": _image(), "api_key": "k"}
    )

    assert response.status_code == 200, response.text
    (request_row,) = _rows(usage_collector, "request")
    assert request_row["resource_id"] == "ds/1"
    assert request_row["frames"] == 1
    assert request_row["billable"] is True
    assert request_row["error_type"] is None
    (model_row,) = _rows(usage_collector, "model")
    assert model_row["resource_id"] == "ds/1"
    assert model_row["frames"] == 1
    assert model_row["resource_details"]["task_type"] == usage_task_type
