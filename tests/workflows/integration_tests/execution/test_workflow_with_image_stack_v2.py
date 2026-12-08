from copy import deepcopy

import cv2
import numpy as np
import pytest
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.workflows.integration_tests.execution.tensor_input_utils import (
    numpy_image_as_tensor,
)

IMAGE_STACK_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "InferenceImage", "name": "image"},
        {"type": "InferenceParameter", "name": "stack_size", "default_value": 3},
        {"type": "InferenceParameter", "name": "clear", "default_value": False},
    ],
    "steps": [
        {
            "type": "roboflow_core/image_stack@v1",
            "name": "image_stack",
            "image": "$inputs.image",
            "stack_size": "$inputs.stack_size",
            "clear": "$inputs.clear",
        }
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "frames",
            "selector": "$steps.image_stack.frames",
        },
        {
            "type": "JsonField",
            "name": "frames_count",
            "selector": "$steps.image_stack.frames_count",
        },
    ],
}


@pytest.mark.parametrize("version, previous_frame", [("v1", 64), ("v2", 96)])
def test_image_stack_shrink_for_each_version(version: str, previous_frame: int) -> None:
    """Changing the stack size through a selector keeps the current and prior frame."""
    definition = deepcopy(IMAGE_STACK_WORKFLOW)
    definition["steps"][0]["type"] = f"roboflow_core/image_stack@{version}"
    execution_engine = ExecutionEngine.init(
        workflow_definition=definition,
        init_parameters={},
    )

    try:
        (registered,) = execution_engine._engine._compiled_workflow.steps.values()
        assert type(registered.step).__module__.endswith(f".image_stack.{version}")
        for value, stack_size in ((32, 3), (64, 3), (96, 3), (128, 2)):
            image = np.full((64, 64, 3), value, dtype=np.uint8)
            result = execution_engine.run(
                runtime_parameters={
                    "image": (
                        numpy_image_as_tensor(image)
                        if ENABLE_TENSOR_DATA_REPRESENTATION
                        else image
                    ),
                    "stack_size": stack_size,
                }
            )[0]
    finally:
        execution_engine.close()

    assert result["frames_count"] == 2
    frame_values = []
    for frame in result["frames"]:
        decoded = cv2.imdecode(
            np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
        )
        assert decoded is not None
        frame_values.append(int(decoded[32, 32]))
    assert frame_values == [128, previous_frame]
