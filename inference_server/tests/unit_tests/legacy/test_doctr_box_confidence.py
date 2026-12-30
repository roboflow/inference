from types import SimpleNamespace

import numpy as np

from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_core_models import _image


def _doctr_gateway():
    detections = SimpleNamespace(
        xyxy=np.array([[0, 0, 2, 2], [1, 1, 4, 3]], dtype=float),
        confidence=np.array([0.98, 0.5]),
        class_id=np.array([0, 1]),
    )
    return FakeGateway(
        predictions={("doctr/default", "infer"): (["hi"], [detections])},
        model_info={"doctr/default": {"actions": {"infer": {}}}},
    )


def test_doctr_boxes_report_constant_confidence(legacy_client, fake_stat):
    response = legacy_client(_doctr_gateway()).post(
        "/doctr/ocr",
        json={"image": _image(), "api_key": "k", "generate_bounding_boxes": True},
    )

    assert response.status_code == 200, response.text
    predictions = response.json()["predictions"]
    assert [p["confidence"] for p in predictions] == [1.0, 1.0]
    assert [p["class_id"] for p in predictions] == [0, 1]
