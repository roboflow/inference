import base64
import os
from io import BytesIO

import pytest
import requests

from tests.inference.fast_plate_ocr_fixture import render_plate
from tests.inference.integration_tests.conftest import (
    api_key_auth_headers,
    without_api_key_in_header_mode,
)

pytestmark = pytest.mark.skipif(
    os.getenv("USE_INFERENCE_MODELS", "false").lower() != "true",
    reason="FastPlateOCR requires USE_INFERENCE_MODELS=true",
)


def _crop(text: str) -> dict:
    buffer = BytesIO()
    render_plate(text).save(buffer, format="PNG")
    return {"type": "base64", "value": base64.b64encode(buffer.getvalue()).decode()}


def _post(server_url: str, auth_mode: str, **payload) -> requests.Response:
    api_key = os.environ.get("API_KEY")
    response = requests.post(
        f"{server_url}/ocr/fast-plate-ocr",
        json=without_api_key_in_header_mode(auth_mode, {"api_key": api_key, **payload}),
        headers=api_key_auth_headers(auth_mode, api_key),
        timeout=120,
    )
    return response


def test_fast_plate_ocr_single_crop(
    server_url: str, auth_mode: str, clean_loaded_models_fixture
) -> None:
    response = _post(
        server_url,
        auth_mode,
        model_id="fast-plate-ocr/xs-v2-global",
        image=_crop("AB123CD"),
    )

    response.raise_for_status()
    assert response.json() == [
        {"result": "AB123CD", "char_probs": None, "region": None, "region_prob": None}
    ]


def test_fast_plate_ocr_batch_with_confidences(
    server_url: str, auth_mode: str, clean_loaded_models_fixture
) -> None:
    response = _post(
        server_url,
        auth_mode,
        model_id="fast-plate-ocr/s-v2-global",
        image=[_crop("AB123CD"), _crop("MN55KLP")],
        return_region=True,
        return_confidence=True,
        remove_pad_char=False,
    )

    response.raise_for_status()
    reads = response.json()
    assert [read["result"] for read in reads] == ["AB123CD___", "MN55KLP___"]
    for read in reads:
        assert read["region"]
        assert 0 < read["region_prob"] <= 1
        assert len(read["char_probs"]) == 10
        assert all(0 <= score <= 1 for score in read["char_probs"])


def test_fast_plate_ocr_rejects_unsupported_model(
    server_url: str, auth_mode: str
) -> None:
    response = _post(
        server_url, auth_mode, model_id="fast-plate-ocr/invalid", image=_crop("AB123CD")
    )

    assert response.status_code == 422
