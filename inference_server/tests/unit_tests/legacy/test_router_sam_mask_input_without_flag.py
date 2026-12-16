import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference_models.errors import ModelInputError
from tests.unit_tests.legacy.conftest import FakeGateway

HELP_URL = (
    "https://inference-models.roboflow.com/errors/input-validation/#modelinputerror"
)


def _image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="JPEG")
    return {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}


def _batch_mismatch(size):
    message = (
        "When using SAM model, parameter `mask_input` was provided with invalid "
        f"value indicating different input batch size ({size}) than provided "
        "images / embeddings (1). If you run inference locally, verify your "
        "integration making sure that the model interface is used correctly. "
        "Running on Roboflow platform - contact us to get help."
    )

    return message


def _sam_model(image, params):
    mask_input = params.get("mask_input")
    if mask_input is not None and len(mask_input) != 1:
        error = ModelInputError(
            message=_batch_mismatch(len(mask_input)), help_url=HELP_URL
        )
        raise ValueError(str(error)) from error

    masks = np.zeros((1, 6, 8), dtype=bool)
    masks[0, 1:4, 1:5] = True
    logits = np.full((1, 256, 256), -1.5, dtype=np.float32)

    return [SimpleNamespace(masks=masks, logits=logits)]


def _post(legacy_client, **fields):
    gateway = FakeGateway(
        predictions={("sam/vit_h", "segment"): _sam_model},
        model_info={"sam/vit_h": {"actions": {"segment": {}}}},
    )
    response = legacy_client(gateway).post(
        "/sam/segment_image",
        json={
            "image": _image(),
            "point_coords": [[1, 1]],
            "point_labels": [1],
            **fields,
        },
    )
    calls = [call for call in gateway.calls if call[0] == "infer"]

    return response, calls


FLAG_ABSENT_OR_FALSE = [{}, {"has_mask_input": False}]


@pytest.mark.parametrize("flag", FLAG_ABSENT_OR_FALSE)
@pytest.mark.parametrize(
    "mask_input,size",
    [
        (np.zeros((256, 256)).tolist(), 256),
        (np.zeros((2, 256, 256)).tolist(), 2),
        ([], 0),
    ],
)
def test_sam_segment_rejects_mask_input_batch_not_matching_one_image(
    legacy_client, fake_stat, flag, mask_input, size
):
    response, calls = _post(legacy_client, mask_input=mask_input, **flag)

    assert response.status_code == 400, response.text
    assert response.json() == {
        "message": "Error with model input. Cause: "
        f"{_batch_mismatch(size)} - VISIT {HELP_URL} FOR FURTHER SUPPORT",
        "help_url": HELP_URL,
    }
    assert calls[0][3]["mask_input"] == mask_input
    assert "enforce_mask_input" not in calls[0][3]


@pytest.mark.parametrize("flag", FLAG_ABSENT_OR_FALSE)
@pytest.mark.parametrize(
    "mask_input",
    [np.zeros((1, 256, 256)).tolist(), np.zeros((1, 1, 256, 256)).tolist()],
)
def test_sam_segment_sends_mask_input_without_flag_to_the_model_as_given(
    legacy_client, fake_stat, flag, mask_input
):
    response, calls = _post(legacy_client, mask_input=mask_input, **flag)

    assert response.status_code == 200, response.text
    assert len(response.json()["masks"]) == 1
    assert calls[0][3]["mask_input"] == mask_input


def test_sam_segment_with_flag_still_sends_one_decoded_mask(legacy_client, fake_stat):
    mask_input = np.zeros((1, 256, 256)).tolist()

    response, calls = _post(
        legacy_client,
        mask_input=mask_input,
        has_mask_input=True,
        mask_input_format="list",
    )

    assert response.status_code == 200, response.text
    assert calls[0][3]["mask_input"] == [mask_input]
    assert calls[0][3]["enforce_mask_input"] is True
