import numpy as np
import pytest
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.workflows.integration_tests.execution.tensor_input_utils import (
    numpy_image_as_tensor,
)


def test_workflow_counts_white_pixels_after_thresholding_grayscale() -> None:
    """Count white pixels in a single-channel mask from upstream blocks."""
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/convert_grayscale@v1",
                "name": "grayscale",
                "image": "$inputs.image",
            },
            {
                "type": "roboflow_core/threshold@v1",
                "name": "threshold",
                "image": "$steps.grayscale.image",
                "threshold_type": "binary",
                "thresh_value": 127,
                "max_value": 255,
            },
            {
                "type": "roboflow_core/pixel_color_count@v2",
                "name": "count",
                "color_mode": "grayscale",
                "image": "$steps.threshold.image",
                "target_color": "#fff",
                "tolerance": 0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "matching_pixels_count",
                "selector": "$steps.count.matching_pixels_count",
            }
        ],
    }
    levels = np.array([[0, 64, 127, 128], [255, 12, 130, 255]], dtype=np.uint8)
    bgr = np.repeat(levels[:, :, None], 3, axis=2)
    image = numpy_image_as_tensor(bgr) if ENABLE_TENSOR_DATA_REPRESENTATION else bgr
    execution_engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={},
    )

    try:
        compiled = execution_engine._engine._compiled_workflow
        block = next(
            step.step
            for step in compiled.steps.values()
            if step.manifest.name == "count"
        )
        backend = "v2_tensor" if ENABLE_TENSOR_DATA_REPRESENTATION else "v2"
        assert type(block).__module__.endswith(f".pixel_color_count.{backend}")
        result = execution_engine.run(runtime_parameters={"image": image})
    finally:
        execution_engine.close()

    assert result == [{"matching_pixels_count": 4}]


def test_workflow_reports_mode_mismatch_as_runtime_input_error() -> None:
    """A mode that does not fit the image must surface as a client input error.

    The executor wraps unknown exceptions into StepExecutionError, which servers
    answer with HTTP 500. RuntimeInputError must pass through unwrapped so that
    servers answer HTTP 400.
    """
    workflow = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/pixel_color_count@v2",
                "name": "count",
                "color_mode": "grayscale",
                "image": "$inputs.image",
                "target_color": "#fff",
                "tolerance": 0,
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "matching_pixels_count",
                "selector": "$steps.count.matching_pixels_count",
            }
        ],
    }
    bgr = np.zeros((2, 4, 3), dtype=np.uint8)
    image = numpy_image_as_tensor(bgr) if ENABLE_TENSOR_DATA_REPRESENTATION else bgr
    execution_engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={},
    )

    try:
        with pytest.raises(RuntimeInputError) as error:
            execution_engine.run(runtime_parameters={"image": image})
    finally:
        execution_engine.close()

    assert error.value.public_message == (
        "Pixel Color Count in grayscale mode expects 1 image channel(s), received 3."
    )
    assert error.value.context == "workflow_execution | step_execution"
