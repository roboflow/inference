import pytest

from inference_server.prometheus import MODEL_METRICS
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.test_telemetry import fake_otel  # noqa: F401
from tests.unit_tests.test_telemetry_call_sites import INFER_COUNT, otel  # noqa: F401
from tests.unit_tests.usage.test_request_hook import (
    _assert_success_row,
    _model_row,
    _request_row,
    _rows_of,
)

TROCR_MODEL_ID = "trocr/trocr-base-printed"


@pytest.fixture(autouse=True)
def _clear_model_metrics():
    MODEL_METRICS.clear()
    yield
    MODEL_METRICS.clear()


@pytest.mark.parametrize(
    ("path", "model_id"),
    [
        ("/doctr/ocr", "doctr/default"),
        ("/easy_ocr/ocr", "easy_ocr/english_g2"),
        ("/ocr/pp-ocr", "pp_ocr/small-small"),
    ],
)
def test_ocr_empty_image_list_records_the_request_without_a_model_row(
    usage_client, usage_collector, fake_stat, otel, path, model_id  # noqa: F811
):
    fake_stat["pp-ocrv6-det/small"] = ("object-detection", "infer")
    fake_stat["pp-ocrv6-rec/small"] = ("text-only-ocr", "infer")
    gateway = FakeGateway(
        predictions={(model_id, "infer"): ([], [])},
        model_info={model_id: {"actions": {"infer": {}}}},
    )
    client = usage_client(gateway)

    response = client.post(path, json={"image": [], "api_key": "k"})

    assert response.status_code == 200, response.text
    assert response.json() == []
    assert ("ensure_loaded", model_id, "k") in gateway.calls
    assert not any(call[0] == "infer" for call in gateway.calls)
    MODEL_METRICS.observe_loaded([model_id])
    assert MODEL_METRICS.metrics()[model_id] == {
        "num_inferences": 1,
        "num_errors": 0,
        "avg_inference_time": 0.0,
    }
    assert otel.named(INFER_COUNT) == [(INFER_COUNT, 1, {"model.id": model_id})]
    _assert_success_row(_request_row(usage_collector), resource_id=model_id)
    assert _rows_of(usage_collector, "model") == []


def test_trocr_empty_image_list_still_records_a_one_frame_model_row(
    usage_client, usage_collector, fake_stat
):
    gateway = FakeGateway(
        predictions={(TROCR_MODEL_ID, "infer"): []},
        model_info={TROCR_MODEL_ID: {"actions": {"infer": {}}}},
    )
    client = usage_client(gateway)

    response = client.post("/ocr/trocr", json={"image": [], "api_key": "k"})

    assert response.status_code == 200, response.text
    assert response.json() == []
    _assert_success_row(_request_row(usage_collector), resource_id=TROCR_MODEL_ID)
    model = _model_row(usage_collector)
    assert model["resource_id"] == TROCR_MODEL_ID
    assert model["frames"] == 1
    assert model["error_type"] is None
