import math
import os

import cv2
import numpy as np
import pytest
import requests
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference.core.env import USE_INFERENCE_MODELS, WORKFLOWS_MAX_CONCURRENT_STEPS
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)

# RF-DETR Oriented 2X Large trained on the Roboflow platform (forklifts; letterbox 1024). Forklifts have a front,
# scissor lifts do not; the project's empty "obb-v1" class is part of its frozen class heading policy.
MODEL_ID = "paul-guerrie-tang1/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1"
IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]

ORIENTED_OBJECT_DETECTION_WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "model_id", "default_value": MODEL_ID},
        {"type": "WorkflowParameter", "name": "confidence", "default_value": 0.5},
    ],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$inputs.image",
            "model_id": "$inputs.model_id",
            "confidence": "$inputs.confidence",
        },
        {
            "type": "roboflow_core/oriented_box_visualization@v1",
            "name": "visualization",
            "image": "$inputs.image",
            "predictions": "$steps.model.predictions",
        },
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.model.predictions",
        },
        {
            "type": "JsonField",
            "name": "visualization",
            "selector": "$steps.visualization.image",
        },
    ],
}


@pytest.fixture
def obb_api_key() -> str:
    """The model's workspace has its own key (CI: LOAD_TEST_PRODUCTION_API_KEY, the hosted platform tests' one)."""
    api_key = os.environ.get("OBB_API_KEY")
    if api_key is None:
        pytest.skip("OBB_API_KEY is not set")
    return api_key


@pytest.fixture(scope="module")
def forklift_and_scissor_lift_image() -> np.ndarray:
    response = requests.get(IMAGE_URL, timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode test image"
    return image


def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)
def test_oriented_object_detection_workflow(
    model_manager: ModelManagerModelsProvider,
    obb_api_key: str,
    forklift_and_scissor_lift_image: np.ndarray,
) -> None:
    # given
    execution_engine = ExecutionEngine.init(
        workflow_definition=ORIENTED_OBJECT_DETECTION_WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": obb_api_key,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )

    # when
    result = execution_engine.run(
        runtime_parameters={"image": forklift_and_scissor_lift_image}
    )

    # then
    assert len(result) == 1, "Single image provided - single output expected"
    native = serialise_native_obb(result[0]["predictions"])
    assert native["task_type"] == "oriented-object-detection"
    assert native["image"] == {"width": 1920, "height": 1200}
    assert native["class_heading"] == CLASS_HEADING
    assert len(native["predictions"]) == len(EXPECTED)
    for prediction, (class_name, heading, confidence, obb) in zip(
        native["predictions"], EXPECTED
    ):
        assert prediction["class"] == class_name
        assert prediction["heading"] is heading
        assert prediction["confidence"] == pytest.approx(confidence, abs=0.01)
        assert prediction["obb"][:4] == pytest.approx(obb[:4], abs=2.0)
        assert abs(_wrapped(prediction["obb"][4] - obb[4])) < 0.01
    visualization = result[0]["visualization"].numpy_image
    assert visualization.shape == forklift_and_scissor_lift_image.shape
    assert not np.array_equal(visualization, forklift_and_scissor_lift_image)
