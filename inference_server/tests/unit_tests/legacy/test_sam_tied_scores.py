import io
from types import SimpleNamespace

import numpy as np
from pycocotools import mask as mask_utils

from tests.unit_tests.legacy.conftest import FakeGateway
from tests.unit_tests.legacy.test_router_core_models import _image


def _tied_prediction():
    masks = np.full((1, 3, 6, 8), -1.0, dtype=np.float32)
    masks[0, 0, 0:2, 0:2] = 1.0
    masks[0, 1, 1:4, 1:5] = 1.0
    logits = np.zeros((1, 3, 256, 256), dtype=np.float32)
    logits[0, 0, :4, :4] = 1.0
    logits[0, 1, :8, :8] = 2.0
    scores = np.array([[0.8, 0.8, 0.1]])
    return masks, logits, scores


def _sam2_gateway(scores_dtype=np.float64):
    masks, logits, scores = _tied_prediction()
    scores = scores.astype(scores_dtype)
    return FakeGateway(
        predictions={
            ("sam2/hiera_large", "segment"): [
                SimpleNamespace(masks=masks, scores=scores, logits=logits)
            ]
        },
        model_info={"sam2/hiera_large": {"actions": {"segment": {}}}},
    )


def test_sam2_binary_segment_takes_last_of_tied_top_scores(legacy_client, fake_stat):
    masks, logits, _ = _tied_prediction()
    r = legacy_client(_sam2_gateway()).post(
        "/sam2/segment_image", json={"image": _image(), "format": "binary"}
    )
    assert r.status_code == 200, r.text
    decoded = np.load(io.BytesIO(r.content))
    np.testing.assert_array_equal(decoded["masks"], masks[:, 1])
    np.testing.assert_array_equal(decoded["low_res_masks"], logits[:, 1])


def test_sam2_json_segment_takes_last_of_tied_top_scores(legacy_client, fake_stat):
    r = legacy_client(_sam2_gateway()).post(
        "/sam2/segment_image", json={"image": _image(), "format": "json"}
    )
    assert r.status_code == 200, r.text
    polygon = r.json()["predictions"][0]["masks"][0]
    xs = {point[0] for point in polygon}
    ys = {point[1] for point in polygon}
    assert (min(xs), max(xs)) == (1, 4)
    assert (min(ys), max(ys)) == (1, 3)


def test_sam2_rle_segment_takes_last_of_tied_top_scores(legacy_client, fake_stat):
    masks, _, _ = _tied_prediction()
    r = legacy_client(_sam2_gateway()).post(
        "/sam2/segment_image", json={"image": _image(), "format": "rle"}
    )
    assert r.status_code == 200, r.text
    prediction = r.json()["predictions"][0]
    assert prediction["format"] == "rle"
    decoded = mask_utils.decode(prediction["masks"]).astype(bool)
    np.testing.assert_array_equal(decoded, masks[0, 1] > 0)


def test_sam2_float32_scores_take_last_of_tied_top_scores(legacy_client, fake_stat):
    masks, logits, _ = _tied_prediction()
    r = legacy_client(_sam2_gateway(np.float32)).post(
        "/sam2/segment_image", json={"image": _image(), "format": "binary"}
    )
    assert r.status_code == 200, r.text
    decoded = np.load(io.BytesIO(r.content))
    np.testing.assert_array_equal(decoded["masks"], masks[:, 1])
    np.testing.assert_array_equal(decoded["low_res_masks"], logits[:, 1])
