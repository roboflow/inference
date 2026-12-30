import numpy as np
import pytest
from aioresponses import aioresponses

from inference_sdk import InferenceConfiguration, InferenceHTTPClient

URL = "http://localhost:9001"
ENDPOINT = URL + "/sam3_3d/infer"
MASK = np.array([[1, 0, 1, 0, 0], [0, 0, 1, 1, 0], [1, 0, 0, 0, 0]], dtype=bool)
# Compressed COCO RLE from pycocotools for MASK and its complement.
RLE = {"size": [3, 5], "counts": "011021OO2"}
INVERSE = {"size": [3, 5], "counts": "11121OO2"}
POLYGON = [0, 0, 4, 0, 4, 2]


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    "masks, expected",
    [
        (MASK, RLE),
        (np.stack([MASK, ~MASK]), [RLE, INVERSE]),
        ([MASK.astype(np.uint8) * 255, ~MASK], [RLE, INVERSE]),
        ([MASK, POLYGON], [RLE, POLYGON]),
        (POLYGON, POLYGON),
        (RLE, RLE),
        (dict(RLE, counts=b"011021OO2"), RLE),
    ],
)
@pytest.mark.asyncio
async def test_sam3_3d_mask_payload(requests_mock, masks, expected, async_call):
    client = InferenceHTTPClient(URL, api_key="test")
    client.configure(InferenceConfiguration(api_key_transport="header"))
    image = np.zeros((3, 5, 3), dtype=np.uint8)
    reply = {"objects": []}
    if async_call:
        with aioresponses() as responses:
            responses.post(ENDPOINT, payload=reply)
            result = await client.sam3_3d_infer_async(image, masks, output_scene=False)
            call = next(iter(responses.requests.values()))[0]
            payload = call.kwargs["json"]
    else:
        call = requests_mock.post(ENDPOINT, json=reply)
        result = client.sam3_3d_infer(image, masks, output_scene=False)
        payload = call.last_request.json()
    assert payload["mask_input"] == expected
    assert payload["output_scene"] is False
    assert result == reply


@pytest.mark.parametrize("shape", [(3,), (0, 3, 5), (3, 0), (1, 2, 3, 4)])
def test_invalid_array_does_not_send_request(shape, requests_mock):
    from inference_sdk.http.errors import InvalidParameterError

    client = InferenceHTTPClient(URL, api_key="test")
    client.configure(InferenceConfiguration(api_key_transport="header"))
    with pytest.raises(InvalidParameterError, match="HxW"):
        client.sam3_3d_infer(np.zeros((3, 5, 3), dtype=np.uint8), np.zeros(shape))
    assert not requests_mock.called
