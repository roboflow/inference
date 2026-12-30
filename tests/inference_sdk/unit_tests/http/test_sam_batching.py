import numpy as np
import pytest
from aioresponses import aioresponses

from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from inference_sdk.http.errors import InvalidParameterError
from inference_sdk.http.utils.encoding import numpy_array_to_base64_jpeg

URL = "http://localhost:9001"
IMAGES = [np.full((16, 16, 3), value, dtype=np.uint8) for value in (0, 255)]


@pytest.fixture
def client():
    client = InferenceHTTPClient(URL, api_key="test")
    client.configure(
        InferenceConfiguration(max_batch_size=2, api_key_transport="header")
    )
    return client


@pytest.mark.parametrize(
    "method,endpoint,options",
    [
        ("sam2_segment_image", "/sam2/segment_image", {"multimask_output": False}),
        (
            "sam3_concept_segment",
            "/sam3/concept_segment",
            {"prompts": [{"text": "bus"}]},
        ),
        ("sam3_visual_segment", "/sam3/visual_segment", {"multimask_output": False}),
        ("sam3_embed_image", "/sam3/embed_image", {}),
    ],
)
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.asyncio
async def test_sam_sends_one_image_per_request(
    client, requests_mock, method, endpoint, options, async_call
):
    replies = [{"index": 0}, {"index": 1}]
    if async_call:
        with aioresponses() as responses:
            for reply in replies:
                responses.post(URL + endpoint, payload=reply)
            result = await getattr(client, method + "_async")(IMAGES, **options)
            bodies = [r.kwargs["json"] for r in next(iter(responses.requests.values()))]
    else:
        calls = requests_mock.post(URL + endpoint, [{"json": r} for r in replies])
        result = getattr(client, method)(IMAGES, **options)
        bodies = [r.json() for r in calls.request_history]

    assert result == replies
    assert [body["image"] for body in bodies] == [
        {"type": "base64", "value": numpy_array_to_base64_jpeg(image)}
        for image in IMAGES
    ]
    for body in bodies:
        for name, value in options.items():
            assert body[name] == value


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.asyncio
async def test_sam3_cache_key_identifies_one_image(client, requests_mock, async_call):
    url = URL + "/sam3/embed_image"
    reply = {"image_id": "frame"}
    if async_call:
        with aioresponses() as responses:
            responses.post(url, payload=reply)
            result = await client.sam3_embed_image_async([IMAGES[0]], image_id="frame")
            call = next(iter(responses.requests.values()))[0]
            body = call.kwargs["json"]
            with pytest.raises(InvalidParameterError, match="image_id"):
                await client.sam3_embed_image_async(IMAGES, image_id="frame")
    else:
        calls = requests_mock.post(url, json=reply)
        result = client.sam3_embed_image(IMAGES[0], image_id="frame")
        body = calls.last_request.json()
        with pytest.raises(InvalidParameterError, match="image_id"):
            client.sam3_embed_image(IMAGES, image_id="frame")
        assert calls.call_count == 1
    assert result == reply
    assert body["image_id"] == "frame"


def test_other_embedding_endpoints_still_batch(client, requests_mock):
    call = requests_mock.post(
        URL + "/infer/embeddings", json={"embeddings": [[1], [2]]}
    )
    client.get_image_embeddings(IMAGES, "resnet101")
    assert call.call_count == 1
    assert len(call.last_request.json()["image"]) == 2
