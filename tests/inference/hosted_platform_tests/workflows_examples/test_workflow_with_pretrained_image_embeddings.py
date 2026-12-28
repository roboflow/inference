import numpy as np
import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    ROBOFLOW_API_KEY,
    apply_auth_mode,
)

WORKFLOW_WITH_IMAGE_EMBEDDING = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "model_id"},
    ],
    "steps": [
        {
            "type": "roboflow_core/embedding_model@v1",
            "name": "embedding",
            "data": "$inputs.image",
            "model_id": "$inputs.model_id",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "embedding",
            "selector": "$steps.embedding.embedding",
        },
        {
            "type": "JsonField",
            "name": "embedding_info",
            "selector": "$steps.embedding.embedding_info",
        },
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
@pytest.mark.parametrize(
    "model_id, feature_definition, dimension",
    [
        ("dinov2/small", "dinov2-cls-token@v1", 384),
        ("dinov3/vits16", "dinov3-cls-token@v1", 384),
        ("siglip2/base-patch16-224", "siglip2-pooler-output@v1", 768),
    ],
)
def test_workflow_with_pretrained_image_embedding_model(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
    model_id: str,
    feature_definition: str,
    dimension: int,
) -> None:
    # given
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=WORKFLOW_WITH_IMAGE_EMBEDDING,
        images={"image": dogs_image},
        parameters={"model_id": model_id},
    )

    # then
    assert len(result) == 1, "1 image submitted, expected one output"
    embedding = np.array(result[0]["embedding"])
    assert embedding.shape == (dimension,), "Expected one vector of the model size"
    assert np.all(np.isfinite(embedding)), "Expected finite values"
    assert np.linalg.norm(embedding) > 0, "Expected a non-zero vector"
    info = result[0]["embedding_info"]
    assert info["model_id"] == model_id
    assert info["feature_definition"] == feature_definition
    assert info["dimension"] == dimension
