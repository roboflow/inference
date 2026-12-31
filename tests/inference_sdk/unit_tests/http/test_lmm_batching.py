import numpy as np
import pytest
from aioresponses import aioresponses

from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from inference_sdk.http.errors import HTTPClientError
from inference_sdk.http.utils.encoding import numpy_array_to_base64_jpeg

URL = "http://localhost:9001"
MODEL = "vlm/x"
IMAGES = [np.full((16, 16, 3), i, dtype=np.uint8) for i in (0, 64, 128, 255)]
A = {"response": {"boxes": [[0, 1, 2, 3]], "labels": ["dog"]}}
B = {"response": "cat"}
C = {"response": "bird"}
D = {"response": "horse"}
STUB = {"is_stub": True, "model_id": "ds/0", "task_type": "classification"}


async def _infer(images, replies, *, async_call, requests_mock, model=MODEL):
    client = InferenceHTTPClient(URL, api_key="test")
    client.configure(
        InferenceConfiguration(max_batch_size=2, api_key_transport="header")
    )
    endpoint = f"{URL}/infer/lmm"
    if async_call:
        with aioresponses() as responses:
            for reply in replies:
                responses.post(f"{endpoint}/{model}", payload=reply)
            result = await client.infer_lmm_async(images, model, model_id_in_path=True)
            bodies = [r.kwargs["json"] for r in next(iter(responses.requests.values()))]
    else:
        calls = requests_mock.post(endpoint, [{"json": r} for r in replies])
        result = client.infer_lmm(images, model)
        bodies = [r.json() for r in calls.request_history]

    return result, [body["image"] for body in bodies]


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    "count,replies,expected",
    [
        (1, [A], A),
        (1, [[A]], [A]),
        (2, [[A, B]], [A, B]),
        (3, [[A, B], C], [A, B, C]),
        (4, [[A, B], [C, D]], [A, B, C, D]),
    ],
)
@pytest.mark.asyncio
async def test_lmm_returns_results_in_image_order(
    requests_mock, async_call, count, replies, expected
):
    images = IMAGES[:count]
    result, batches = await _infer(
        images[0] if count == 1 else images,
        replies,
        async_call=async_call,
        requests_mock=requests_mock,
    )

    assert result == expected
    encoded = [
        {"type": "base64", "value": numpy_array_to_base64_jpeg(image)}
        for image in images
    ]
    expected_batches = []
    for start in range(0, count, 2):
        batch = encoded[start : start + 2]
        expected_batches.append(batch[0] if len(batch) == 1 else batch)
    assert batches == expected_batches


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    "replies",
    [
        [[A], [B, C]],  # Right total, wrong number of results in each request.
        [A, C],
        [[A, B], []],
        [[A, B], [C, D]],
        [[A, None], C],
        [[A, B], STUB],
    ],
)
@pytest.mark.asyncio
async def test_lmm_rejects_misaligned_results(requests_mock, async_call, replies):
    with pytest.raises(HTTPClientError, match="result"):
        await _infer(
            IMAGES[:3], replies, async_call=async_call, requests_mock=requests_mock
        )


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    "count,replies,expected", [(2, [STUB], STUB), (3, [STUB, STUB], [STUB, STUB])]
)
@pytest.mark.asyncio
async def test_lmm_preserves_one_stub_per_request(
    requests_mock, async_call, count, replies, expected
):
    result, batches = await _infer(
        IMAGES[:count],
        replies,
        async_call=async_call,
        requests_mock=requests_mock,
        model=STUB["model_id"],
    )

    assert len(batches) == len(replies)
    assert result == expected
