import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_model_manager.hash_namespacing import namespace_client_hash_id
from tests.unit_tests.legacy.conftest import FakeGateway

API_KEY = "k"
EMPTY_HASH = namespace_client_hash_id("", API_KEY)
GENERATED_HASH = namespace_client_hash_id("generated", API_KEY)


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _masks():
    masks = np.full((1, 3, 6, 8), -1.0, dtype=np.float32)
    masks[0, 1, 1:4, 1:5] = 1.0
    logits = np.zeros((1, 3, 256, 256), dtype=np.float32)
    scores = np.array([[0.2, 0.9, 0.1]])
    return SimpleNamespace(masks=masks, scores=scores, logits=logits)


def _infer_call(gw):
    return next(c for c in gw.calls if c[0] == "infer")


def _embedding(image_hash):
    return SimpleNamespace(
        embeddings=np.zeros((1, 2, 2, 2), dtype=np.float32), image_hash=image_hash
    )


@pytest.mark.parametrize(
    "path,model_id,action",
    [
        ("/sam2/embed_image", "sam2/hiera_large", "embed"),
        ("/sam3/embed_image", "sam3/sam3_interactive", "embed_images"),
    ],
)
def test_embed_with_empty_image_id_uses_it_as_the_cache_key_and_echoes_it(
    legacy_client, fake_stat, path, model_id, action
):
    gw = FakeGateway(
        predictions={(model_id, action): [_embedding(GENERATED_HASH)]},
        model_info={model_id: {"actions": {action: {}}}},
    )
    r = legacy_client(gw).post(
        path, json={"image": _image(), "image_id": "", "api_key": API_KEY}
    )
    assert r.status_code == 200, r.text
    assert r.json()["image_id"] == ""
    assert _infer_call(gw)[3]["image_hashes"] == [EMPTY_HASH]


def test_sam_embed_with_empty_image_id_uses_it_as_the_cache_key(
    legacy_client, fake_stat
):
    gw = FakeGateway(
        predictions={("sam/vit_h", "embed"): [_embedding(EMPTY_HASH)]},
        model_info={"sam/vit_h": {"actions": {"embed": {}}}},
    )
    r = legacy_client(gw).post(
        "/sam/embed_image",
        json={"image": _image(), "image_id": "", "api_key": API_KEY},
    )
    assert r.status_code == 200, r.text
    assert _infer_call(gw)[3]["image_hashes"] == [EMPTY_HASH]


def test_sam_segment_by_empty_image_id_hits_the_cache_key(legacy_client, fake_stat):
    masks = np.zeros((1, 6, 8), dtype=bool)
    masks[0, 1:4, 1:5] = True
    logits = np.full((1, 256, 256), -1.5, dtype=np.float32)
    gw = FakeGateway(
        predictions={
            ("sam/vit_h", "segment"): [SimpleNamespace(masks=masks, logits=logits)]
        },
        model_info={"sam/vit_h": {"actions": {"segment": {}}}},
    )
    r = legacy_client(gw).post(
        "/sam/segment_image",
        json={
            "image_id": "",
            "api_key": API_KEY,
            "point_coords": [[1, 1]],
            "point_labels": [1],
        },
    )
    assert r.status_code == 200, r.text
    call = _infer_call(gw)
    assert call[3]["image_hashes"] == [EMPTY_HASH]
    assert call[4] is None


def test_sam_segment_with_injected_embeddings_keeps_empty_image_id_as_hash(
    legacy_client, fake_stat
):
    masks = np.zeros((1, 6, 8), dtype=bool)
    logits = np.full((1, 256, 256), -1.5, dtype=np.float32)
    gw = FakeGateway(
        predictions={
            ("sam/vit_h", "segment"): [SimpleNamespace(masks=masks, logits=logits)]
        },
        model_info={"sam/vit_h": {"actions": {"segment": {}}}},
    )
    r = legacy_client(gw).post(
        "/sam/segment_image",
        json={
            "image_id": "",
            "api_key": API_KEY,
            "embeddings": np.zeros((1, 2, 2, 2)).tolist(),
            "orig_im_size": [6, 8],
            "point_coords": [[1, 1]],
            "point_labels": [1],
        },
    )
    assert r.status_code == 200, r.text
    assert _infer_call(gw)[3]["embeddings"]["image_hash"] == EMPTY_HASH


@pytest.mark.parametrize(
    "path,model_id,action",
    [
        ("/sam2/segment_image", "sam2/hiera_large", "segment_with_visual_prompts"),
        (
            "/sam3/visual_segment",
            "sam3/sam3_interactive",
            "segment_with_visual_prompts",
        ),
    ],
)
def test_visual_segment_with_empty_image_id_sends_it_as_the_cache_key(
    legacy_client, fake_stat, path, model_id, action
):
    gw = FakeGateway(
        predictions={(model_id, action): [_masks()]},
        model_info={model_id: {"actions": {action: {}}}},
    )
    r = legacy_client(gw).post(
        path,
        json={
            "image": _image(),
            "image_id": "",
            "api_key": API_KEY,
            "prompts": {"prompts": [{"points": [{"x": 1, "y": 1, "positive": True}]}]},
        },
    )
    assert r.status_code == 200, r.text
    assert _infer_call(gw)[3]["image_hashes"] == [EMPTY_HASH]
