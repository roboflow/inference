"""Live tests of the Mistral AI v3 block through the Roboflow API proxy.

The block is called with the Roboflow-managed key (`rf_key:account`), so the
request goes through `apiproxy/` and is billed to the workspace that owns
`ROBOFLOW_API_KEY`. Every test here spends model tokens: the tests are marked
`token_expensive` and run only when selected with `-m token_expensive`.

Reasoning effort and temperature are left unset, so each model runs with the
block's own defaults.
"""

import numpy as np
import pytest

from inference.core.env import WORKFLOWS_MAX_CONCURRENT_STEPS
from inference.core.interfaces.roboflow_platform_client import (
    ServerRoboflowPlatformClient,
)
from inference.core.managers.base import ModelManager
from inference.core.workflows.execution_engine.core import ExecutionEngine

BLOCK_TYPE = "roboflow_core/mistral_vlm@v3"
ROBOFLOW_MANAGED_API_KEY = "rf_key:account"

UNCONSTRAINED_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "model_version"},
        {"type": "WorkflowParameter", "name": "prompt"},
    ],
    "steps": [
        {
            "type": BLOCK_TYPE,
            "name": "mistral",
            "images": "$inputs.image",
            "model_version": "$inputs.model_version",
            "task_type": "unconstrained",
            "prompt": "$inputs.prompt",
            "api_key": ROBOFLOW_MANAGED_API_KEY,
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.mistral.output"},
    ],
}


@pytest.mark.token_expensive
@pytest.mark.parametrize(
    "model_version", ["Mistral Large 4", "Mistral 5 Nano", "Mistral 5 Flash"]
)
def test_unconstrained_prompt_through_roboflow_proxy(
    model_manager: ModelManager,
    roboflow_api_key: str,
    dogs_image: np.ndarray,
    model_version: str,
) -> None:
    # given
    execution_engine = ExecutionEngine.init(
        workflow_definition=UNCONSTRAINED_WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": roboflow_api_key,
            "workflows_core.platform_client": ServerRoboflowPlatformClient(),
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={
            "image": dogs_image,
            "model_version": model_version,
            "prompt": "What animals are in the image? Answer in one sentence.",
        }
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {"result"}, "Expected all outputs to be delivered"
    assert isinstance(result[0]["result"], str), "Expected a text answer"
    assert len(result[0]["result"]) > 0, "Expected a non-empty answer"
