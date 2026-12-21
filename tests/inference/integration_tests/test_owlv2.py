import base64
import os

import pytest
import requests

from tests.inference.integration_tests.conftest import (
    api_key_auth_headers,
    without_api_key_in_header_mode,
)
from tests.inference.owlv2_fixture import (
    BASE_MODEL_ID,
    DOGS_IMAGE,
    TEXT_PROMPTS,
    assert_dogs_detected,
)


@pytest.mark.skipif(
    os.getenv("IMAGE_FAMILY") != "gpu"
    or os.getenv("USE_INFERENCE_MODELS", "").lower() != "true",
    reason="Requires the GPU server with inference-models enabled",
)
def test_pretrained_owlv2_text_detection(auth_mode):
    api_key = os.environ["API_KEY"]
    payload = {
        "api_key": api_key,
        "model_id": BASE_MODEL_ID,
        "image": {
            "type": "base64",
            "value": base64.b64encode(DOGS_IMAGE.read_bytes()).decode("ascii"),
        },
        "text": TEXT_PROMPTS,
        "confidence": 0.2,
    }
    response = requests.post(
        f"{os.getenv('BASE_URL', 'http://localhost')}:{os.getenv('PORT', '9001')}/owlv2/infer",
        json=without_api_key_in_header_mode(auth_mode, payload),
        headers=api_key_auth_headers(auth_mode, api_key),
        timeout=300,
    )
    response.raise_for_status()
    assert_dogs_detected(response.json()["predictions"])
