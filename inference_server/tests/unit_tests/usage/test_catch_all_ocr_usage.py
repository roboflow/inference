import base64

from inference_server import configuration
from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_catch_all_ocr import _ocr_det
from tests.unit_tests.usage.test_request_hook import (
    _categories,
    _image,
    _jpeg,
    _model_row,
    _raising,
    _request_row,
)

EASY_OCR_ID = "easy_ocr/english_g2"
FORM_HEADERS = {"Content-Type": "application/x-www-form-urlencoded"}


def _gateway(prediction):
    return FakeGateway(
        predictions={(EASY_OCR_ID, "infer"): prediction},
        model_info={EASY_OCR_ID: {"actions": {"infer": {}}}},
    )


def _catch_all(client):
    response = client.post(
        f"/{EASY_OCR_ID}?api_key=k",
        content=base64.b64encode(_jpeg()),
        headers=FORM_HEADERS,
    )

    return response


def _without_durations(row):
    row = dict(row)
    row.pop("execution_duration")
    row["megapixel_buckets"] = {
        bucket: {
            key: value for key, value in entry.items() if key != "execution_duration"
        }
        for bucket, entry in row["megapixel_buckets"].items()
    }

    return row


def test_catch_all_ocr_records_the_model_row_of_the_dedicated_route(
    usage_client, usage_collector, fake_stat
):
    client = usage_client(_gateway((["a"], [_ocr_det(["a"])])))

    dedicated = client.post("/easy_ocr/ocr", json={"image": _image(), "api_key": "k"})
    dedicated_model = _model_row(usage_collector)
    usage_collector.rows.clear()
    response = _catch_all(client)

    assert dedicated.status_code == 200, dedicated.text
    assert response.status_code == 200, response.text
    assert _categories(usage_collector) == ["model", "request"]
    model = _model_row(usage_collector)
    assert _without_durations(model) == _without_durations(dedicated_model)
    assert model["resource_id"] == EASY_OCR_ID
    assert model["frames"] == 1
    assert model["error_type"] is None
    assert model["resource_details"]["task_type"] == "ocr"
    assert model["resource_details"]["model_architecture"] == "easy_ocr"
    assert model["resource_details"]["model_variant"] == "english_g2"
    request = _request_row(usage_collector)
    assert request["resource_id"] == EASY_OCR_ID
    assert request["frames"] == 1
    assert request["error_type"] is None


def test_catch_all_disabled_ocr_family_records_no_model_row(
    usage_client, usage_collector, fake_stat, monkeypatch
):
    monkeypatch.setattr(configuration, "CORE_MODEL_EASYOCR_ENABLED", False)
    gateway = _gateway((["a"], [_ocr_det(["a"])]))
    client = usage_client(gateway)

    response = _catch_all(client)

    assert response.status_code == 500, response.text
    assert _categories(usage_collector) == ["request"]
    assert _request_row(usage_collector)["resource_id"] == EASY_OCR_ID
    assert gateway.calls == []


def test_catch_all_ocr_failure_records_failed_model_and_request_rows(
    usage_client, usage_collector, fake_stat
):
    client = usage_client(_gateway(_raising(ValueError("bad shape"))))

    response = _catch_all(client)

    assert response.status_code == 400, response.text
    model = _model_row(usage_collector)
    assert model["resource_id"] == EASY_OCR_ID
    assert model["frames"] == 1
    assert model["error_type"] == "ModelInputError"
    assert model["resource_details"]["error"] == "ModelInputError: bad shape"
    request = _request_row(usage_collector)
    assert request["error_type"] == "ModelInputError"
