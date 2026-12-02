"""Tests for ``on_selected_model_discontinuation`` in third-party VLM blocks.

Anthropic Claude v6, Google Gemini v7, OpenAI v8 and SpaceXAI v4 each hold their
own ``DISCONTINUED_MODEL_SUCCESSORS`` table and resolution code. The contract is
the same in all four, so the shared cases run against every block; the Claude
cases at the bottom cover the one real table entry (``claude-sonnet-4-5``).
"""

import importlib
import inspect
from types import ModuleType
from typing import Any, Dict

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.models.foundation.anthropic_claude import (
    v6 as claude_v6,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)

from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

FOUNDATION = "roboflow_workflows.core_steps.models.foundation"
BLOCKS = {
    "anthropic_claude@v6": (
        f"{FOUNDATION}.anthropic_claude.v6",
        "AnthropicClaudeBlockV6",
    ),
    "google_gemini@v7": (f"{FOUNDATION}.google_gemini.v7", "GoogleGeminiBlockV7"),
    "open_ai@v8": (f"{FOUNDATION}.openai.v8", "OpenAIBlockV8"),
    "spacexai@v4": (f"{FOUNDATION}.spacexai.v4", "SpaceXAIBlockV4"),
}
ALL_BLOCKS = pytest.mark.parametrize("block_type", BLOCKS, ids=BLOCKS.keys())

RETIRED_MODEL = "retired-model"
ALSO_RETIRED_MODEL = "also-retired-model"

PROXY_RESPONSE = {
    "content": [{"type": "text", "text": "ok"}],
    "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
    "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
}


def _module(block_type: str) -> ModuleType:
    return importlib.import_module(BLOCKS[block_type][0])


def _retire_models(module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> str:
    """Add a two-step chain ending at a model the block offers; return that model."""
    served_model = module.MODEL_VERSION_IDS[0]
    monkeypatch.setitem(
        module.DISCONTINUED_MODEL_SUCCESSORS, RETIRED_MODEL, ALSO_RETIRED_MODEL
    )
    monkeypatch.setitem(
        module.DISCONTINUED_MODEL_SUCCESSORS, ALSO_RETIRED_MODEL, served_model
    )

    return served_model


def _specification(block_type: str, **overrides: Any) -> Dict[str, Any]:
    specification = {
        "type": f"roboflow_core/{block_type}",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "prompt": "describe",
        "api_key": "$inputs.api_key",
    }
    specification.update(overrides)

    return specification


def _run_with_managed_key(
    block_type: str,
    *,
    client: RecordingPlatformClient,
    model_version: str,
    on_selected_model_discontinuation: str,
) -> Any:
    module = _module(block_type)
    block = getattr(module, BLOCKS[block_type][1])(
        api_key="workspace-key", platform_client=client
    )
    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        numpy_image=np.zeros((8, 8, 3), dtype=np.uint8),
    )
    kwargs = {
        name: (
            None if parameter.default is inspect.Parameter.empty else parameter.default
        )
        for name, parameter in inspect.signature(block.run).parameters.items()
    }
    kwargs.update(
        images=Batch.init(content=[image], indices=[(0,)]),
        task_type="caption",
        model_version=model_version,
        api_key="rf_key:account:managed-key",
        max_concurrent_requests=1,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )
    if "max_image_size" in kwargs:
        kwargs["max_image_size"] = 512
    if "image_detail" in kwargs:
        kwargs["image_detail"] = "auto"
    result = block.run(**kwargs)

    return result


@ALL_BLOCKS
def test_every_discontinued_model_leads_to_an_offered_model(block_type: str) -> None:
    # given
    module = _module(block_type)
    successors = module.DISCONTINUED_MODEL_SUCCESSORS

    # then
    for retired_model in successors:
        assert retired_model not in module.MODEL_VERSION_IDS
        visited = [retired_model]
        while visited[-1] in successors:
            assert successors[visited[-1]] not in visited, f"cycle: {visited}"
            visited.append(successors[visited[-1]])
        assert visited[-1] in module.MODEL_VERSION_IDS, f"dead end: {visited}"


@ALL_BLOCKS
def test_resolution_keeps_a_model_that_is_still_served(block_type: str) -> None:
    # given
    module = _module(block_type)
    served_model = module.MODEL_VERSION_IDS[0]

    # when
    results = [
        module.resolve_model_version(
            served_model, on_selected_model_discontinuation=policy
        )
        for policy in (module.SUBSTITUTE_WITH_SUCCESSOR, module.RAISE_ERROR)
    ]

    # then
    assert results == [served_model, served_model]


@ALL_BLOCKS
def test_resolution_follows_the_chain_to_the_last_successor(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    module = _module(block_type)
    served_model = _retire_models(module, monkeypatch)

    # when
    result = module.resolve_model_version(
        RETIRED_MODEL,
        on_selected_model_discontinuation=module.SUBSTITUTE_WITH_SUCCESSOR,
    )

    # then
    assert result == served_model


@ALL_BLOCKS
def test_resolution_raises_when_the_policy_is_raise_error(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    module = _module(block_type)
    served_model = _retire_models(module, monkeypatch)

    # when
    with pytest.raises(ValueError) as error:
        module.resolve_model_version(
            RETIRED_MODEL, on_selected_model_discontinuation=module.RAISE_ERROR
        )

    # then
    assert RETIRED_MODEL in str(error.value)
    assert served_model in str(error.value)


@ALL_BLOCKS
def test_manifest_defaults_to_substitution_and_names_both_options(
    block_type: str,
) -> None:
    # given
    module = _module(block_type)

    # when
    manifest = module.BlockManifest.model_validate(_specification(block_type))
    schema = module.BlockManifest.model_json_schema()

    # then
    assert manifest.on_selected_model_discontinuation == "substitute_with_successor"
    field_schema = schema["properties"]["on_selected_model_discontinuation"]
    assert field_schema["enum"] == ["substitute_with_successor", "raise_error"]
    assert field_schema["values_metadata"] == {
        "substitute_with_successor": {
            "name": "Substitute with successor",
            "description": "Run the successor model the block maps the discontinued model to",
        },
        "raise_error": {
            "name": "Raise error",
            "description": "Fail the step, so the model never changes without your decision",
        },
    }


@ALL_BLOCKS
def test_manifest_rejects_unknown_policy_and_unknown_model(block_type: str) -> None:
    # given
    module = _module(block_type)

    # when / then
    with pytest.raises(ValidationError):
        module.BlockManifest.model_validate(
            _specification(block_type, on_selected_model_discontinuation="ignore")
        )
    with pytest.raises(ValidationError):
        module.BlockManifest.model_validate(
            _specification(block_type, model_version="never-offered-model")
        )


@ALL_BLOCKS
def test_manifest_keeps_a_selector_for_resolution_at_execution(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    module = _module(block_type)
    served_model = _retire_models(module, monkeypatch)

    # when
    manifest = module.BlockManifest.model_validate(
        _specification(
            block_type,
            model_version="$inputs.model",
            on_selected_model_discontinuation="raise_error",
        )
    )
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert manifest.model_version == "$inputs.model"
    assert resource.metadata.model_id == "$inputs.model"
    assert resource.metadata.model_id_resolver(RETIRED_MODEL) == served_model


@ALL_BLOCKS
def test_run_calls_the_successor_of_a_model_provided_as_input(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    served_model = _retire_models(_module(block_type), monkeypatch)
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    result = _run_with_managed_key(
        block_type,
        client=client,
        model_version=RETIRED_MODEL,
        on_selected_model_discontinuation="substitute_with_successor",
    )

    # then
    assert result[0]["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [served_model]


@ALL_BLOCKS
def test_run_raises_for_a_discontinued_input_model_under_raise_error(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    _retire_models(_module(block_type), monkeypatch)
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match=RETIRED_MODEL):
        _run_with_managed_key(
            block_type,
            client=client,
            model_version=RETIRED_MODEL,
            on_selected_model_discontinuation="raise_error",
        )

    # then
    assert client.posts == []


def test_claude_manifest_replaces_retired_sonnet_4_5_by_default() -> None:
    # when
    manifest = claude_v6.BlockManifest.model_validate(
        _specification("anthropic_claude@v6", model_version="claude-sonnet-4-5")
    )
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert manifest.model_version == "claude-sonnet-4-6"
    assert resource.metadata.model_id == "claude-sonnet-4-6"


def test_claude_manifest_rejects_retired_sonnet_4_5_under_raise_error() -> None:
    # when
    with pytest.raises(ValidationError) as error:
        claude_v6.BlockManifest.model_validate(
            _specification(
                "anthropic_claude@v6",
                model_version="claude-sonnet-4-5",
                on_selected_model_discontinuation="raise_error",
            )
        )

    # then
    assert "was discontinued by Anthropic" in str(error.value)
    assert "claude-sonnet-4-6" in str(error.value)


def test_claude_dropdown_metadata_marks_retired_sonnet_4_5() -> None:
    # when
    schema = claude_v6.BlockManifest.model_json_schema()
    metadata = schema["properties"]["model_version"]["values_metadata"]

    # then
    assert metadata["claude-sonnet-4-5"] == {
        "name": "claude-sonnet-4-5 (discontinued)",
        "discontinued": True,
        "successor": "claude-sonnet-4-6",
    }
    assert "discontinued" not in metadata["claude-sonnet-4-6"]


def test_claude_selector_resolver_returns_the_exact_successor_version() -> None:
    # given
    manifest = claude_v6.BlockManifest.model_validate(
        _specification("anthropic_claude@v6", model_version="$inputs.model")
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    resolver = resource.metadata.model_id_resolver
    assert resolver("claude-sonnet-4-5") == "claude-sonnet-4-6"
    assert resolver("claude-haiku-4-5") == "claude-haiku-4-5-20251001"
