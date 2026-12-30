import numpy as np
import pytest
from roboflow_workflows.core_steps.models.foundation.owlv2 import v1

from inference.core.env import USE_INFERENCE_MODELS
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from inference.core.managers.base import ModelManager
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.execution_engine.core import ExecutionEngine
from tests.inference.owlv2_fixture import (
    BASE_MODEL_ID,
    TEXT_PROMPTS,
    assert_dogs_detected,
    owlv2_workflow,
)


@pytest.mark.skipif(
    not USE_INFERENCE_MODELS, reason="Text queries require inference-models"
)
def test_local_workflow_detects_dogs_with_google_weights(dogs_image, roboflow_api_key):
    from inference.models.owlv2.owlv2_inference_models import (
        InferenceModelsOwlV2Adapter,
    )

    registry = RoboflowModelRegistry(
        {("object-detection", "owlv2"): InferenceModelsOwlV2Adapter}
    )
    model_manager = ModelManagerModelsProvider(ModelManager(model_registry=registry))
    engine = ExecutionEngine.init(
        workflow_definition=owlv2_workflow(BASE_MODEL_ID),
        init_parameters={
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": roboflow_api_key,
        },
    )
    try:
        outputs = engine.run(
            runtime_parameters={"image": dogs_image, "prompts": TEXT_PROMPTS},
            serialize_results=True,
        )
    finally:
        engine.close()
    assert_dogs_detected(outputs[0]["boxes"]["predictions"])


def test_remote_workflow_sends_runtime_prompts_and_returns_labeled_boxes(
    requests_mock, monkeypatch, model_manager
):
    api_url = "http://localhost:9001"
    monkeypatch.setattr(v1, "WORKFLOWS_REMOTE_API_TARGET", "local")
    monkeypatch.setattr(v1, "LOCAL_INFERENCE_API_URL", api_url)
    monkeypatch.setattr(v1, "WORKFLOWS_REMOTE_API_KEY_TRANSPORT", "header")
    box = {
        "x": 4,
        "y": 5,
        "width": 2,
        "height": 4,
        "class": "bicycle",
        "class_id": 1,
        "confidence": 0.9,
    }
    endpoint = requests_mock.post(
        f"{api_url}/owlv2/infer",
        json={"image": {"width": 8, "height": 8}, "predictions": [box]},
    )
    engine = ExecutionEngine.init(
        workflow_definition=owlv2_workflow("ds/1", confidence=0.4),
        init_parameters={
            "workflows_core.step_execution_mode": StepExecutionMode.REMOTE,
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": "test-key",
        },
    )
    prompts = ["bus", "bicycle"]
    pixels = np.zeros((8, 8, 3), dtype=np.uint8)
    try:
        outputs = engine.run(
            runtime_parameters={"image": [pixels, pixels], "prompts": prompts},
            serialize_results=True,
        )
    finally:
        engine.close()

    assert len(outputs) == endpoint.call_count == 2
    for request in endpoint.request_history:
        body = request.json()
        assert request.headers["Authorization"] == "Bearer test-key"
        assert body["model_id"] == "ds/1" and body["text"] == prompts
        assert body["confidence"] == 0.4
        assert body["image"]["type"] == "base64" and body["image"]["value"]
    for output in outputs:
        (prediction,) = output["boxes"]["predictions"]
        assert prediction["class"] == "bicycle" and prediction["class_id"] == 1
        assert [prediction[k] for k in ("x", "y", "width", "height")] == [4, 5, 2, 4]
