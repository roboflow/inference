import base64
import io

import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _infer_params(gateway):
    return next(call for call in gateway.calls if call[0] == "infer")[3]


def _gateway(model_class_name):
    return FakeGateway(
        predictions={("vlm/x", "prompt"): ["a cat <|im_end|>"]},
        model_info={
            "vlm/x": {"actions": {"prompt": {}}, "model_class_name": model_class_name}
        },
    )


@pytest.mark.parametrize("model_class_name", ["PaliGemmaHF", "Qwen25VLHF", "Qwen3VLHF"])
@pytest.mark.parametrize("path", ["/infer/lmm", "/infer/lmm/vlm/x"])
def test_lmm_keeps_special_tokens_for_families_that_legacy_does_not_strip(
    legacy_client, fake_stat, model_class_name, path
):
    fake_stat["vlm/x"] = ("vlm", "prompt")
    gw = _gateway(model_class_name)
    r = legacy_client(gw).post(
        path, json={"model_id": "vlm/x", "image": _image(), "prompt": "caption"}
    )
    assert r.status_code == 200, r.text
    assert r.json()["response"] == "a cat <|im_end|>"
    assert _infer_params(gw) == {"prompt": "caption", "skip_special_tokens": False}


@pytest.mark.parametrize("model_class_name", ["Qwen35HF", "SmolVLMHF", "Florence2HF"])
def test_lmm_does_not_send_skip_special_tokens_for_other_families(
    legacy_client, fake_stat, model_class_name
):
    fake_stat["vlm/x"] = ("vlm", "prompt")
    gw = _gateway(model_class_name)
    r = legacy_client(gw).post(
        "/infer/lmm",
        json={"model_id": "vlm/x", "image": _image(), "prompt": "caption"},
    )
    assert r.status_code == 200, r.text
    assert "skip_special_tokens" not in _infer_params(gw)
