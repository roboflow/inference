import os

import pytest

from inference.core.env import MAX_ACTIVE_MODELS
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from inference.core.managers.base import ModelManager
from inference.core.managers.decorators.fixed_size_cache import WithFixedSizeCache
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.models.utils import ROBOFLOW_MODEL_TYPES
from tests.workflows.integration_tests.token_expensive_selection import (
    TOKEN_EXPENSIVE_MARKER,
    selects_token_expensive,
)


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    """Skip `token_expensive` tests unless the run selects them with `-m`.

    These tests call third-party models through the Roboflow API proxy and are
    billed per token, so they must not run in the regular test grid or in a
    plain local `pytest` run. The dedicated CI workflow selects them with
    `-m token_expensive`.
    """
    mark_expression = config.getoption("-m", default="") or ""
    skip_token_expensive = pytest.mark.skip(
        reason="spends model tokens; select with `-m token_expensive`"
    )
    for item in items:
        markers = {marker.name for marker in item.iter_markers()}
        if TOKEN_EXPENSIVE_MARKER not in markers:
            continue

        if not selects_token_expensive(mark_expression, markers=markers):
            item.add_marker(skip_token_expensive)


@pytest.fixture
def roboflow_api_key() -> str:
    return os.environ["ROBOFLOW_API_KEY"]


@pytest.fixture
def deep_lab_v3_api_key() -> str:
    return os.environ["DEEP_LAB_V3_API_KEY"]


@pytest.fixture(scope="function")
def raw_model_manager() -> ModelManager:
    # The decorated server manager - what this fixture returned before Phase 11.
    # For INSPECTION only (`raw_model_manager.models()`); never bound to a workflow.
    model_registry = RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES)
    model_manager = ModelManager(model_registry=model_registry)
    return WithFixedSizeCache(model_manager, max_size=MAX_ACTIVE_MODELS)


@pytest.fixture(scope="function")
def model_manager(raw_model_manager) -> ModelManagerModelsProvider:
    # What the composition roots inject: the adapter over that SAME manager, so a
    # test can run a workflow with `model_manager` and inspect
    # `raw_model_manager.models()` afterwards. Class-level patches on
    # `ModelManager.infer_from_request_sync` / `add_model` still intercept -
    # the adapter forwards to the wrapped instance.
    return ModelManagerModelsProvider(raw_model_manager)
