import pytest
from aioresponses import aioresponses
from requests_mock.mocker import Mocker
from yarl import URL

from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from inference_sdk.http.errors import HTTPCallErrorError, HTTPClientError


def test_fast_plate_ocr_single_crop(requests_mock: Mocker) -> None:
    http_client = InferenceHTTPClient(
        api_key="my-api-key", api_url="http://localhost:9001"
    )
    reads = [
        {"result": "AB123CD", "char_probs": None, "region": None, "region_prob": None}
    ]
    requests_mock.post("http://localhost:9001/ocr/fast-plate-ocr", json=reads)

    result = http_client.fast_plate_ocr("crop")

    assert result == reads
    assert requests_mock.last_request.json() == {
        "api_key": "my-api-key",
        "model_id": "fast-plate-ocr/xs-v2-global",
        "image": {"type": "base64", "value": "crop"},
        "return_region": False,
        "return_confidence": False,
        "remove_pad_char": True,
    }


def test_fast_plate_ocr_preserves_order_across_batches(requests_mock: Mocker) -> None:
    http_client = InferenceHTTPClient(
        api_key="my-api-key", api_url="http://localhost:9001"
    )
    http_client.configure(
        InferenceConfiguration(max_batch_size=2, api_key_transport="header")
    )
    reads = [
        {"result": text, "region": "UK", "region_prob": 0.9, "char_probs": [0.8]}
        for text in ("A", "", "C")
    ]
    requests_mock.post(
        "http://localhost:9001/ocr/fast-plate-ocr",
        [{"json": reads[:2]}, {"json": reads[2:]}],
    )

    result = http_client.fast_plate_ocr(
        ["first", "second", "third"],
        model_id="fast-plate-ocr/s-v2-global",
        return_region=True,
        return_confidence=True,
        remove_pad_char=False,
    )

    assert result == reads
    first, last = requests_mock.request_history
    assert first.json()["image"] == [
        {"type": "base64", "value": "first"},
        {"type": "base64", "value": "second"},
    ]
    assert last.json()["image"] == {"type": "base64", "value": "third"}
    for request in (first, last):
        assert request.headers["Authorization"] == "Bearer my-api-key"
        assert "api_key" not in request.url
        assert "api_key" not in request.json()
        assert request.json()["model_id"] == "fast-plate-ocr/s-v2-global"
        assert request.json()["return_region"] is True
        assert request.json()["return_confidence"] is True
        assert request.json()["remove_pad_char"] is False


@pytest.mark.parametrize("response", [[], {"result": "A"}, [None], [{}]])
def test_fast_plate_ocr_rejects_malformed_reads(
    requests_mock: Mocker, response
) -> None:
    http_client = InferenceHTTPClient(
        api_key="my-api-key", api_url="http://localhost:9001"
    )
    requests_mock.post("http://localhost:9001/ocr/fast-plate-ocr", json=response)

    with pytest.raises(HTTPClientError, match="one read per crop"):
        http_client.fast_plate_ocr("crop")


@pytest.mark.asyncio
async def test_fast_plate_ocr_async_uses_hosted_auth_and_preserves_order() -> None:
    api_url = "https://infer.roboflow.com"
    http_client = InferenceHTTPClient(
        api_key="my-api-key", api_url=api_url
    ).select_api_v0()
    url = f"{api_url}/ocr/fast-plate-ocr?api_key=my-api-key"
    reads = [
        {"result": "AB123CD", "region": "Unknown"},
        {"result": "MN55KLP", "region": "United Kingdom"},
    ]
    with aioresponses() as responses:
        for read in reads:
            responses.post(url, payload=[read])

        result = await http_client.fast_plate_ocr_async(
            ["first", "second"],
            model_id="fast-plate-ocr/s-v2-global",
            return_region=True,
        )

        assert result == reads
        requests_sent = responses.requests[("POST", URL(url))]
        assert [request.kwargs["json"] for request in requests_sent] == [
            {
                "image": {"type": "base64", "value": crop},
                "model_id": "fast-plate-ocr/s-v2-global",
                "return_region": True,
                "return_confidence": False,
                "remove_pad_char": True,
            }
            for crop in ("first", "second")
        ]


@pytest.mark.asyncio
async def test_fast_plate_ocr_skips_empty_input(requests_mock: Mocker) -> None:
    http_client = InferenceHTTPClient(
        api_key="my-api-key", api_url="http://localhost:9001"
    )
    with aioresponses() as responses:
        assert http_client.fast_plate_ocr([]) == []
        assert await http_client.fast_plate_ocr_async([]) == []
        assert not requests_mock.called
        assert not responses.requests


@pytest.mark.asyncio
async def test_fast_plate_ocr_async_reports_invalid_model() -> None:
    client = InferenceHTTPClient(api_url="http://localhost:9001", api_key="my-api-key")
    with aioresponses() as responses:
        responses.post(
            "http://localhost:9001/ocr/fast-plate-ocr",
            status=422,
            payload={"message": "Unsupported model"},
        )
        with pytest.raises(HTTPCallErrorError) as error:
            await client.fast_plate_ocr_async("crop", model_id="invalid")

    assert error.value.status_code == 422
