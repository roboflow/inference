import numpy as np
import pytest

from inference_sdk import InferenceHTTPClient
from tests.inference.hosted_platform_tests.conftest import (
    ROBOFLOW_API_KEY,
    ROBOFLOW_MANAGED_API_KEY,
    apply_auth_mode,
)

# Reasoning effort and temperature are left unset, so each model runs with the
# block's own defaults.
UNCONSTRAINED_WORKFLOW_V3 = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "api_key"},
        {"type": "WorkflowParameter", "name": "model_version"},
        {"type": "WorkflowParameter", "name": "prompt"},
    ],
    "steps": [
        {
            "type": "roboflow_core/mistral_vlm@v3",
            "name": "mistral",
            "images": "$inputs.image",
            "model_version": "$inputs.model_version",
            "task_type": "unconstrained",
            "prompt": "$inputs.prompt",
            "api_key": "$inputs.api_key",
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.mistral.output"},
    ],
}


@pytest.mark.flaky(retries=4, delay=1)
@pytest.mark.parametrize(
    "model_version", ["Mistral Large 4", "Mistral 5 Nano", "Mistral 5 Flash"]
)
def test_unconstrained_prompt_workflow_v3(
    object_detection_service_url: str,
    dogs_image: np.ndarray,
    auth_mode: str,
    model_version: str,
) -> None:
    client = InferenceHTTPClient(
        api_url=object_detection_service_url,
        api_key=ROBOFLOW_API_KEY,
    )
    client = apply_auth_mode(client, auth_mode)

    # when
    result = client.run_workflow(
        specification=UNCONSTRAINED_WORKFLOW_V3,
        images={
            "image": dogs_image,
        },
        parameters={
            "api_key": ROBOFLOW_MANAGED_API_KEY,
            "model_version": model_version,
            "prompt": "What animals are in the image? Answer in one sentence.",
        },
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {"result"}, "Expected all outputs to be delivered"
    assert isinstance(result[0]["result"], str), "Expected a text answer"
    assert len(result[0]["result"]) > 0, "Expected a non-empty answer"
