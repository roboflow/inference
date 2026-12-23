"""Exercise Mistral model selectors through the engine without calling OpenRouter."""

from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest

from inference.core.interfaces.roboflow_platform_client import (
    ServerRoboflowPlatformClient,
)
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from inference.core.workflows.errors import RuntimeInputError
from inference.core.workflows.execution_engine.core import ExecutionEngine


def _compile(
    model_manager: ModelManagerModelsProvider,
    *,
    client: ServerRoboflowPlatformClient,
    version: str,
    **settings: str,
) -> ExecutionEngine:
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "model"},
        ],
        "steps": [
            {
                "type": f"roboflow_core/mistral_vlm@{version}",
                "name": "mistral",
                "images": "$inputs.image",
                "model_version": "$inputs.model",
                "task_type": "ocr",
                **settings,
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "text", "selector": "$steps.mistral.output"}
        ],
    }
    engine = ExecutionEngine.init(
        workflow_definition=definition,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.platform_client": client,
            "workflows_core.api_key": "test-workspace-key",
        },
    )
    return engine


@pytest.mark.parametrize(
    "version, model, slug, expected_effort",
    [
        ("v1", "Mistral Large 4", "mistralai/mistral-large-4-0", "low"),
        ("v2", "Mistral Large 4", "mistralai/mistral-large-4-0", "low"),
        ("v3", "Mistral Large 4", "mistralai/mistral-large-4-0", "high"),
        ("v3", "Mistral 5 Nano", "mistralai/mistral-5-nano", "high"),
        ("v3", "Mistral 5 Flash", "mistralai/mistral-5-flash", "high"),
    ],
)
def test_model_selector_uses_version_specific_default_effort(
    model_manager: ModelManagerModelsProvider,
    multi_line_text_image: np.ndarray,
    version: str,
    model: str,
    slug: str,
    expected_effort: str,
) -> None:
    client = ServerRoboflowPlatformClient()
    response = {"choices": [{"message": {"content": "text"}}]}
    with patch.object(client, "post", return_value=response) as post:
        with closing(_compile(model_manager, client=client, version=version)) as engine:
            results = engine.run({"image": multi_line_text_image, "model": model})

    post.assert_called_once()
    assert post.call_args.kwargs["endpoint"] == "apiproxy/openrouter"
    payload = post.call_args.kwargs["payload"]
    assert payload["openrouter_api_key"] == "rf_key:account"
    assert payload["model"] == slug
    assert payload["reasoning"] == {"effort": expected_effort}
    assert results == [{"text": "text"}]


def test_v3_rejects_low_effort_for_selected_large_4_before_calling_proxy(
    model_manager: ModelManagerModelsProvider,
    multi_line_text_image: np.ndarray,
) -> None:
    client = ServerRoboflowPlatformClient()
    with patch.object(client, "post") as post:
        engine = _compile(
            model_manager, client=client, version="v3", reasoning_effort="low"
        )
        with closing(engine), pytest.raises(RuntimeInputError, match="model_version"):
            engine.run({"image": multi_line_text_image, "model": "Mistral Large 4"})

    post.assert_not_called()
