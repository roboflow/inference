import base64
import io

import pytest
from PIL import Image

from tests.unit_tests.legacy.conftest import FakeGateway


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


@pytest.mark.parametrize(
    "architecture, model_class_name",
    [("florence-2", "Florence2HF"), ("glm-ocr", "GlmOcrHF")],
)
@pytest.mark.parametrize("path", ["/infer/lmm", "/infer/lmm/vlm/x"])
def test_lmm_runs_the_prompt_for_families_whose_own_default_is_another_action(
    legacy_client, fake_stat, architecture, model_class_name, path
):
    fake_stat["vlm/x"] = ("vlm", None, architecture, "base")
    gw = FakeGateway(
        predictions={("vlm/x", "prompt"): ["an answer"]},
        model_info={
            "vlm/x": {"actions": {"prompt": {}}, "model_class_name": model_class_name}
        },
    )

    r = legacy_client(gw).post(
        path, json={"model_id": "vlm/x", "image": _image(), "prompt": "<OD>"}
    )

    assert r.status_code == 200, r.text
    infer_call = next(call for call in gw.calls if call[0] == "infer")
    assert infer_call[2] == "prompt"
