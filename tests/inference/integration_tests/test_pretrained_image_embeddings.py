import os

import numpy as np
import pytest
import requests

from tests.inference.integration_tests.conftest import (
    api_key_auth_headers,
    without_api_key_in_header_mode,
)
from tests.inference.integration_tests.regression_test import bool_env

api_key = os.environ.get("API_KEY")


@pytest.mark.skipif(
    bool_env(os.getenv("SKIP_PRETRAINED_IMAGE_EMBEDDINGS_TEST", False))
    or os.getenv("USE_INFERENCE_MODELS", "false").lower() != "true",
    reason="Skipping pretrained image embeddings test (requires USE_INFERENCE_MODELS=true)",
)
@pytest.mark.parametrize(
    "model_id, feature_definition, dimension",
    [
        ("dinov2/small", "dinov2-cls-token@v1", 384),
        ("dinov3/vits16", "dinov3-cls-token@v1", 384),
        ("siglip2/base-patch16-224", "siglip2-pooler-output@v1", 768),
        ("clip/ViT-B-16", "clip-image-embeds@v1", 512),
    ],
)
def test_pretrained_image_embeddings(
    server_url: str,
    auth_mode: str,
    clean_loaded_models_fixture,
    model_id: str,
    feature_definition: str,
    dimension: int,
) -> None:
    # given
    image = {"type": "url", "value": "https://media.roboflow.com/dog.jpeg"}
    payload = {"api_key": api_key, "model_id": model_id, "image": [image, image]}

    # when
    response = requests.post(
        f"{server_url}/infer/embeddings",
        json=without_api_key_in_header_mode(auth_mode, payload),
        headers=api_key_auth_headers(auth_mode, api_key),
    )

    # then
    response.raise_for_status()
    data = response.json()
    embeddings = np.array(data["embeddings"])
    assert embeddings.shape == (2, dimension)
    assert np.all(np.isfinite(embeddings)) and np.any(embeddings != 0)
    assert np.allclose(embeddings[0], embeddings[1], atol=1e-4)
    info = data["embedding_info"]
    assert info["model_id"] == model_id
    assert info["feature_definition"] == feature_definition
    assert info["output_type"] == "feature_vector"
    assert info["normalization"] == "none"
    assert info["dimension"] == dimension
