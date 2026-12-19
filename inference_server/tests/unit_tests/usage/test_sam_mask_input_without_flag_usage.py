import base64
import io
from types import SimpleNamespace

import numpy as np
from PIL import Image

from inference_models.errors import ModelInputError
from tests.unit_tests.legacy.conftest import FakeGateway

UNDECODABLE_MESSAGE = "Could not load input image. Cause: Malformed base64 input image."
UNDECODABLE = {"type": "base64", "value": "bm90LWFuLWltYWdl"}


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _sam_model(image, params):
    mask_input = params.get("mask_input")
    if mask_input is not None and len(mask_input) != 1:
        error = ModelInputError(message="mask_input batch size mismatch")
        raise ValueError(str(error)) from error

    masks = np.zeros((1, 6, 8), dtype=bool)
    logits = np.full((1, 256, 256), -1.5, dtype=np.float32)

    return [SimpleNamespace(masks=masks, logits=logits)]


def _post(usage_client, image):
    gateway = FakeGateway(
        predictions={("sam/vit_h", "segment"): _sam_model},
        model_info={"sam/vit_h": {"actions": {"segment": {}}}},
    )
    response = usage_client(gateway).post(
        "/sam/segment_image",
        json={
            "api_key": "k",
            "image": image,
            "mask_input": np.zeros((256, 256)).tolist(),
        },
    )

    return response


def _rows(usage_collector, category):
    return [row for row in usage_collector.rows if row["category"] == category]


def test_sam_segment_records_a_failed_model_row_for_mask_input_batch_mismatch(
    usage_client, usage_collector, fake_stat
):
    response = _post(usage_client, _image())

    assert response.status_code == 400, response.text
    assert len(_rows(usage_collector, "request")) == 1
    model_rows = _rows(usage_collector, "model")
    assert len(model_rows) == 1
    assert model_rows[0]["frames"] == 1
    assert model_rows[0]["error_type"] == "ModelInputError"
    assert model_rows[0]["resource_details"]["error"]


def test_sam_segment_reports_the_image_error_before_the_mask_input_error(
    usage_client, usage_collector, fake_stat
):
    response = _post(usage_client, UNDECODABLE)

    assert response.status_code == 400
    assert response.json() == {"message": UNDECODABLE_MESSAGE}
    assert _rows(usage_collector, "model")[0]["error_type"] == "InputImageLoadError"
