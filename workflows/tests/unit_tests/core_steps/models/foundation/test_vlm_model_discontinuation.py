"""Tests for ``on_selected_model_discontinuation`` in third-party VLM blocks.

Ten block versions hold their own ``DISCONTINUED_MODEL_SUCCESSORS`` table and
resolution code: four call the provider's API (Anthropic Claude v6, Google
Gemini v7, OpenAI v8, SpaceXAI v4) and six go through OpenRouter (Kimi v4,
Gemma v5, Meta v4, Mistral v2, Z.ai v3, Qwen v5). The contract is the same in
all of them, so every case runs against every block.

The tables ship empty. Cases that need a discontinued model patch the table of
the block under test.
"""

import importlib
import inspect
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Callable, Dict, List

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)

from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

FOUNDATION = "roboflow_workflows.core_steps.models.foundation"


def _same(module: ModuleType, model: str) -> str:
    return model


@dataclass(frozen=True)
class BlockCase:
    """How one block exposes its models; `requested_model` maps a value of the
    model field to the identifier the block sends in the request."""

    module_name: str
    class_name: str
    offered_models: str = "MODEL_VERSION_IDS"
    model_field: str = "model_version"
    requested_model: Callable[[ModuleType, str], str] = _same
    init_kwargs: Dict[str, Any] = field(default_factory=dict)
    extra_specification: Dict[str, Any] = field(default_factory=dict)

    @property
    def module(self) -> ModuleType:
        return importlib.import_module(f"{FOUNDATION}.{self.module_name}")

    @property
    def offered(self) -> List[str]:
        return list(getattr(self.module, self.offered_models))


def _openrouter_case(module_name: str, class_name: str, **overrides: Any) -> BlockCase:
    settings = {
        "offered_models": "MODEL_VARIANTS",
        "requested_model": lambda module, label: module.MODEL_IDS[label],
        "init_kwargs": {"model_manager": None},
    }
    settings.update(overrides)

    return BlockCase(module_name, class_name, **settings)


CASES = {
    "anthropic_claude@v6": BlockCase("anthropic_claude.v6", "AnthropicClaudeBlockV6"),
    "google_gemini@v7": BlockCase("google_gemini.v7", "GoogleGeminiBlockV7"),
    "open_ai@v8": BlockCase("openai.v8", "OpenAIBlockV8"),
    "spacexai@v4": BlockCase("spacexai.v4", "SpaceXAIBlockV4"),
    "kimi_openrouter@v4": _openrouter_case(
        "kimi_openrouter.v4",
        "KimiOpenrouterBlockV4",
        offered_models="MODEL_VERSION_MAPPING",
        requested_model=lambda module, label: module.MODEL_VERSION_MAPPING[label],
    ),
    "google_gemma@v5": _openrouter_case(
        "google_gemma.v5",
        "GoogleGemmaBlockV5",
        offered_models="MODEL_VERSION_MAPPING",
        requested_model=lambda module, label: module.MODEL_VERSION_MAPPING[label],
    ),
    "meta_vlm@v4": _openrouter_case("meta_vlm.v4", "MetaVlmBlockV4"),
    "mistral_vlm@v2": _openrouter_case("mistral_vlm.v2", "MistralVlmBlockV2"),
    "zai_vlm@v3": _openrouter_case("zai_vlm.v3", "ZaiVlmBlockV3"),
    "qwen_vlm@v5": _openrouter_case(
        "qwen_vlm.v5",
        "QwenVlmBlockV5",
        offered_models="OPENROUTER_VARIANT_LABELS",
        model_field="openrouter_model_version",
        requested_model=lambda module, label: module.MODEL_VARIANTS[label]["model_id"],
        init_kwargs={"model_manager": None, "step_execution_mode": None},
        extra_specification={"backend": "openrouter"},
    ),
}
ALL_BLOCKS = pytest.mark.parametrize("block_type", CASES, ids=CASES.keys())

RETIRED_MODEL = "retired-model"
ALSO_RETIRED_MODEL = "also-retired-model"

PROXY_RESPONSE = {
    "content": [{"type": "text", "text": "ok"}],
    "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
    "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
    "choices": [{"message": {"content": "ok"}}],
}


def _retire_unknown_models(case: BlockCase, monkeypatch: pytest.MonkeyPatch) -> str:
    """Add a two-step chain ending at a model the block offers; return that model."""
    served_model = case.offered[0]
    successors = case.module.DISCONTINUED_MODEL_SUCCESSORS
    monkeypatch.setitem(successors, RETIRED_MODEL, ALSO_RETIRED_MODEL)
    monkeypatch.setitem(successors, ALSO_RETIRED_MODEL, served_model)

    return served_model


def _retire_offered_model(case: BlockCase, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Retire a model the manifest still accepts; return (retired, successor).

    The manifest's accepted values are fixed at import, so a fixed-value case
    can only retire a model that is already among them.
    """
    if len(case.offered) < 2:
        pytest.skip("needs a block that offers at least two models")
    successor, retired = case.offered[0], case.offered[1]
    monkeypatch.setitem(case.module.DISCONTINUED_MODEL_SUCCESSORS, retired, successor)

    return retired, successor


def _specification(block_type: str, **overrides: Any) -> Dict[str, Any]:
    specification = {
        "type": f"roboflow_core/{block_type}",
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "prompt": "describe",
        "api_key": "$inputs.api_key",
        **CASES[block_type].extra_specification,
    }
    specification.update(overrides)

    return specification


def _run_with_managed_key(
    block_type: str,
    *,
    client: RecordingPlatformClient,
    model: str,
    on_selected_model_discontinuation: str,
) -> Any:
    case = CASES[block_type]
    block = getattr(case.module, case.class_name)(
        api_key="workspace-key", platform_client=client, **case.init_kwargs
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
        api_key="rf_key:account",
        max_concurrent_requests=1,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
        **case.extra_specification,
    )
    kwargs[case.model_field] = model
    if "max_image_size" in kwargs:
        kwargs["max_image_size"] = 512
    if "image_detail" in kwargs:
        kwargs["image_detail"] = "auto"
    if "privacy_level" in kwargs:
        kwargs["privacy_level"] = "deny"
        kwargs["max_tokens"] = 256
    if "reasoning_effort" in kwargs:
        kwargs["reasoning_effort"] = getattr(
            case.module, "DEFAULT_REASONING_EFFORT", None
        )
    result = block.run(**kwargs)

    return result


@ALL_BLOCKS
def test_every_discontinued_model_leads_to_an_offered_model(block_type: str) -> None:
    # given
    case = CASES[block_type]
    successors = case.module.DISCONTINUED_MODEL_SUCCESSORS

    # then
    for retired_model in successors:
        assert retired_model not in case.offered
        visited = [retired_model]
        while visited[-1] in successors:
            assert successors[visited[-1]] not in visited, f"cycle: {visited}"
            visited.append(successors[visited[-1]])
        assert visited[-1] in case.offered, f"dead end: {visited}"


@ALL_BLOCKS
def test_resolution_keeps_a_model_that_is_still_served(block_type: str) -> None:
    # given
    case = CASES[block_type]
    served_model = case.offered[0]

    # when
    results = [
        case.module.resolve_model_version(
            served_model, on_selected_model_discontinuation=policy
        )
        for policy in ("substitute_with_successor", "raise_error")
    ]

    # then
    assert results == [served_model, served_model]


@ALL_BLOCKS
def test_resolution_follows_the_chain_to_the_last_successor(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    case = CASES[block_type]
    served_model = _retire_unknown_models(case, monkeypatch)

    # when
    result = case.module.resolve_model_version(
        RETIRED_MODEL, on_selected_model_discontinuation="substitute_with_successor"
    )

    # then
    assert result == served_model


@ALL_BLOCKS
def test_resolution_raises_when_the_policy_is_raise_error(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    case = CASES[block_type]
    served_model = _retire_unknown_models(case, monkeypatch)

    # when
    with pytest.raises(ValueError) as error:
        case.module.resolve_model_version(
            RETIRED_MODEL, on_selected_model_discontinuation="raise_error"
        )

    # then
    assert RETIRED_MODEL in str(error.value)
    assert served_model in str(error.value)


@ALL_BLOCKS
def test_manifest_defaults_to_substitution_and_names_both_options(
    block_type: str,
) -> None:
    # given
    manifest_class = CASES[block_type].module.BlockManifest

    # when
    manifest = manifest_class.model_validate(_specification(block_type))
    schema = manifest_class.model_json_schema()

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
    case = CASES[block_type]

    # when / then
    with pytest.raises(ValidationError):
        case.module.BlockManifest.model_validate(
            _specification(block_type, on_selected_model_discontinuation="ignore")
        )
    with pytest.raises(ValidationError):
        case.module.BlockManifest.model_validate(
            _specification(block_type, **{case.model_field: "never-offered-model"})
        )


@ALL_BLOCKS
def test_manifest_replaces_a_fixed_discontinued_model_with_its_successor(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    case = CASES[block_type]
    retired, successor = _retire_offered_model(case, monkeypatch)

    # when
    manifest = case.module.BlockManifest.model_validate(
        _specification(block_type, **{case.model_field: retired})
    )
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert getattr(manifest, case.model_field) == successor
    assert resource.metadata.model_id == case.requested_model(case.module, successor)


@ALL_BLOCKS
def test_manifest_rejects_a_fixed_discontinued_model_under_raise_error(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    case = CASES[block_type]
    retired, successor = _retire_offered_model(case, monkeypatch)

    # when
    with pytest.raises(ValidationError) as error:
        case.module.BlockManifest.model_validate(
            _specification(
                block_type,
                on_selected_model_discontinuation="raise_error",
                **{case.model_field: retired},
            )
        )

    # then
    assert f"Model `{retired}` was discontinued" in str(error.value)
    assert f"its successor is `{successor}`" in str(error.value)


@ALL_BLOCKS
def test_manifest_keeps_a_selector_for_resolution_at_execution(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    case = CASES[block_type]
    served_model = _retire_unknown_models(case, monkeypatch)

    # when
    manifest = case.module.BlockManifest.model_validate(
        _specification(
            block_type,
            on_selected_model_discontinuation="raise_error",
            **{case.model_field: "$inputs.model"},
        )
    )
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert getattr(manifest, case.model_field) == "$inputs.model"
    assert resource.metadata.model_id == "$inputs.model"
    assert resource.metadata.model_id_resolver(RETIRED_MODEL) == case.requested_model(
        case.module, served_model
    )


@ALL_BLOCKS
def test_run_calls_the_successor_of_a_model_provided_as_input(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    case = CASES[block_type]
    served_model = _retire_unknown_models(case, monkeypatch)
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    result = _run_with_managed_key(
        block_type,
        client=client,
        model=RETIRED_MODEL,
        on_selected_model_discontinuation="substitute_with_successor",
    )

    # then
    assert result[0]["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [
        case.requested_model(case.module, served_model)
    ]


@ALL_BLOCKS
def test_run_raises_for_a_discontinued_input_model_under_raise_error(
    block_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    _retire_unknown_models(CASES[block_type], monkeypatch)
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match=RETIRED_MODEL):
        _run_with_managed_key(
            block_type,
            client=client,
            model=RETIRED_MODEL,
            on_selected_model_discontinuation="raise_error",
        )

    # then
    assert client.posts == []
