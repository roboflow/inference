import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


@pytest.mark.parametrize("orig_im_size", [[0, 0], [480, 640, 3], [480], [], [-1, 8]])
def test_sam_segment_image_with_image_ignores_orig_im_size(
    legacy_client, fake_stat, orig_im_size
):
    masks = np.zeros((1, 6, 8), dtype=bool)
    masks[0, 1:4, 1:5] = True
    logits = np.full((1, 256, 256), -1.5, dtype=np.float32)
    embeddings = np.random.default_rng(3).random((1, 2, 2, 2), dtype=np.float32)
    gw = FakeGateway(
        predictions={
            ("sam/vit_h", "segment"): [SimpleNamespace(masks=masks, logits=logits)]
        },
        model_info={"sam/vit_h": {"actions": {"segment": {}}}},
    )
    r = legacy_client(gw).post(
        "/sam/segment_image",
        json={
            "image": _image(),
            "embeddings": embeddings.tolist(),
            "orig_im_size": orig_im_size,
            "point_coords": [[1, 1]],
            "point_labels": [1],
        },
    )
    assert r.status_code == 200, r.text
    assert len(r.json()["masks"]) == 1
    call = next(c for c in gw.calls if c[0] == "infer")
    assert isinstance(call[4], bytes)
    assert call[3]["embeddings"]["image_size_hw"] is None
