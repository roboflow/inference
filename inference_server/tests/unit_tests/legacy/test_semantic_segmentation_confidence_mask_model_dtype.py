import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_server.legacy.translation import repack_semantic_segmentation_response
from tests.unit_tests.legacy.conftest import FakeGateway

FLOAT16_BOUNDARY_CONFIDENCE = np.array(
    [[1 / 255, 2 / 255], [3 / 255, 4 / 255]], dtype=np.float16
)
EXPECTED_BOUNDARY_MASK = np.array([[1, 2], [3, 4]], dtype=np.uint8)


def _float16_unit_interval() -> np.ndarray:
    bits = np.arange(0, int(np.float16(1.0).view(np.uint16)) + 1, dtype=np.uint16)

    return bits.view(np.float16)


def _float32_around_steps(ulps: int) -> np.ndarray:
    steps = (np.arange(256, dtype=np.float64) / 255).astype(np.float32)
    offsets = np.arange(-ulps, ulps + 1, dtype=np.int32)
    neighbours = (steps.view(np.int32)[:, None] + offsets[None, :]).reshape(-1)
    upper = int(np.float32(1.0).view(np.int32))
    neighbours = neighbours[(neighbours >= 0) & (neighbours <= upper)]

    return np.unique(neighbours).view(np.float32)


def _decode_png(value: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(value))))


def _jpeg() -> bytes:
    buffered = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffered, format="JPEG")

    return buffered.getvalue()


def _boundary_prediction() -> SimpleNamespace:
    return SimpleNamespace(
        segmentation_map=np.array([[0, 1], [1, 0]]),
        confidence=FLOAT16_BOUNDARY_CONFIDENCE.copy(),
    )


def _gateway() -> FakeGateway:
    return FakeGateway(
        predictions={("ds/1", "infer"): _boundary_prediction()},
        model_info={"ds/1": {"class_names": ["bg", "fg"], "actions": {"infer": {}}}},
    )


@pytest.mark.parametrize(
    "confidence",
    [_float16_unit_interval(), _float32_around_steps(ulps=256)],
    ids=["float16-all-values", "float32-around-every-step"],
)
def test_confidence_mask_matches_quantisation_in_model_dtype(confidence):
    torch = pytest.importorskip("torch")
    expected = (torch.from_numpy(confidence) * 255).to(torch.uint8).numpy()
    prediction = SimpleNamespace(
        segmentation_map=np.zeros((1, confidence.size), dtype=np.uint8),
        confidence=confidence.reshape(1, -1),
    )

    response = repack_semantic_segmentation_response(
        prediction, (confidence.size, 1), ["bg"], None
    )

    mask = _decode_png(response.predictions.confidence_mask).reshape(-1)
    assert np.array_equal(mask, expected)


def test_infer_semantic_segmentation_quantises_float16_confidence_in_float16(
    legacy_client, fake_stat
):
    fake_stat["ds/1"] = ("semantic-segmentation", "infer")
    image = base64.b64encode(_jpeg()).decode()

    response = legacy_client(_gateway()).post(
        "/infer/semantic_segmentation",
        json={
            "model_id": "ds/1",
            "api_key": "k",
            "image": {"type": "base64", "value": image},
        },
    )

    assert response.status_code == 200, response.text
    mask = _decode_png(response.json()["predictions"]["confidence_mask"])
    assert mask.tolist() == EXPECTED_BOUNDARY_MASK.tolist()


def test_catch_all_quantises_float16_confidence_in_float16(legacy_client, fake_stat):
    fake_stat["ds/1"] = ("semantic-segmentation", "infer")

    response = legacy_client(_gateway()).post(
        "/ds/1?api_key=k",
        content=base64.b64encode(_jpeg()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 200, response.text
    mask = _decode_png(response.json()["predictions"]["confidence_mask"])
    assert mask.tolist() == EXPECTED_BOUNDARY_MASK.tolist()
