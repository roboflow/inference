import io

import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway

MISSING_FILE_PART = {
    "message": "Could not load input image. Cause: Expected image to be send in "
    "part named 'file' of multipart/form-data request"
}


def _jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return buffer.getvalue()


@pytest.fixture
def gateway(fake_stat):
    fake_stat["ds/1"] = ("object-detection", "infer")

    return FakeGateway(model_info={"ds/1": {"class_names": ["cat"]}})


@pytest.mark.parametrize("method", ["POST", "GET"])
def test_multipart_without_file_part_is_400_and_records_no_usage(
    usage_client, usage_collector, gateway, method
):
    client = usage_client(gateway)

    response = client.request(
        method,
        "/ds/1?api_key=k",
        files={"other": ("a.jpg", _jpeg(), "image/jpeg")},
    )

    assert response.status_code == 400
    assert response.json() == MISSING_FILE_PART
    assert usage_collector.rows == []
    assert not any(call[0] == "infer" for call in gateway.calls)


def test_multipart_without_file_part_with_query_image_records_no_usage(
    usage_client, usage_collector, gateway
):
    client = usage_client(gateway)

    response = client.post(
        "/ds/1?api_key=k&image=https://images.example.com/cat.jpg",
        files={"other": ("a.jpg", _jpeg(), "image/jpeg")},
    )

    assert response.status_code == 400
    assert response.json() == MISSING_FILE_PART
    assert usage_collector.rows == []
