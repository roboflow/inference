"""Live tests of the Qwen v5 (OpenRouter backend) block through the Roboflow API proxy.

The block is called with the Roboflow-managed key (`rf_key:account`), so the
request goes through `apiproxy/` and is billed to the workspace that owns
`ROBOFLOW_API_KEY`. Every test here spends model tokens: the tests are marked
`token_expensive` and run only when selected with `-m token_expensive`.
"""

import numpy as np
import pytest
import supervision as sv

from inference.core.env import WORKFLOWS_MAX_CONCURRENT_STEPS
from inference.core.interfaces.roboflow_platform_client import (
    ServerRoboflowPlatformClient,
)
from inference.core.managers.base import ModelManager
from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.execution_engine.core import ExecutionEngine

BLOCK_TYPE = "roboflow_core/qwen_vlm@v5"
ROBOFLOW_MANAGED_API_KEY = "rf_key:account"

UNCONSTRAINED_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "prompt"},
    ],
    "steps": [
        {
            "type": BLOCK_TYPE,
            "name": "qwen",
            "images": "$inputs.image",
            "backend": "openrouter",
            "task_type": "unconstrained",
            "prompt": "$inputs.prompt",
            "api_key": ROBOFLOW_MANAGED_API_KEY,
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.qwen.output"},
    ],
}

OBJECT_DETECTION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "classes"},
    ],
    "steps": [
        {
            "type": BLOCK_TYPE,
            "name": "qwen",
            "images": "$inputs.image",
            "backend": "openrouter",
            "task_type": "object-detection",
            "classes": "$inputs.classes",
            "api_key": ROBOFLOW_MANAGED_API_KEY,
        },
    ],
    "outputs": [
        {"type": "JsonField", "name": "result", "selector": "$steps.qwen.output"},
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.qwen.predictions",
        },
        {
            "type": "JsonField",
            "name": "error_status",
            "selector": "$steps.qwen.error_status",
        },
    ],
}


@pytest.mark.token_expensive
def test_unconstrained_prompt_through_roboflow_proxy(
    model_manager: ModelManager,
    roboflow_api_key: str,
    dogs_image: np.ndarray,
) -> None:
    # given
    execution_engine = ExecutionEngine.init(
        workflow_definition=UNCONSTRAINED_WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            "workflows_core.api_key": roboflow_api_key,
            "workflows_core.platform_client": ServerRoboflowPlatformClient(),
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={
            "image": dogs_image,
            "prompt": "What animals are in the image? Answer in one sentence.",
        }
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {"result"}, "Expected all outputs to be delivered"
    assert isinstance(result[0]["result"], str), "Expected a text answer"
    assert len(result[0]["result"]) > 0, "Expected a non-empty answer"


@pytest.mark.token_expensive
def test_object_detection_through_roboflow_proxy(
    model_manager: ModelManager,
    roboflow_api_key: str,
    dogs_image: np.ndarray,
) -> None:
    # given
    execution_engine = ExecutionEngine.init(
        workflow_definition=OBJECT_DETECTION_WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            "workflows_core.api_key": roboflow_api_key,
            "workflows_core.platform_client": ServerRoboflowPlatformClient(),
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={"image": dogs_image, "classes": ["dog"]}
    )

    # then
    assert len(result) == 1, "Single image given, expected single output"
    assert set(result[0].keys()) == {
        "result",
        "predictions",
        "error_status",
    }, "Expected all outputs to be delivered"
    assert result[0]["error_status"] is False, "Expected the answer to be decoded"
    predictions = result[0]["predictions"]
    assert isinstance(predictions, sv.Detections), "Expected decoded detections"
    raw_answer = result[0]["result"]
    assert len(predictions) > 0, f"Expected a detection, model answered: {raw_answer}"
    # The label text is the live model's choice: an entry without a label decodes
    # to "unknown". The block's contract is a class name for every decoded box.
    assert "class_name" in predictions.data, "Expected class names to be decoded"
