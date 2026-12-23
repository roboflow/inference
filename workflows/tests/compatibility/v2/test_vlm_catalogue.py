"""Compare vendor revisions still shared by the V1 and V2 catalogues."""

import pytest
from roboflow_workflows.core_steps.models.foundation.anthropic_claude import (
    v5 as claude,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini import v6 as gemini
from roboflow_workflows.core_steps.models.foundation.meta_vlm import v3 as meta
from roboflow_workflows.core_steps.models.foundation.openai import v7 as openai
from roboflow_workflows.v2.blocks.models.vision_language_models._shared.openai import (
    OPENAI_MODELS,
    default_model,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.anthropic_claude.v5 import (
    CLAUDE_MODELS,
    AnthropicClaudeBlock,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.google_gemini.v6 import (
    GEMINI_MODELS,
    MODEL_ALIASES,
    GoogleGeminiBlock,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.meta_vlm.v3 import (
    META_MODELS,
    MetaVlmBlock,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.open_ai.v7 import (
    OpenAIBlock,
)


@pytest.mark.parametrize(
    "legacy,block,model_ids,models",
    [
        (claude, AnthropicClaudeBlock, claude.EXACT_MODEL_VERSIONS, CLAUDE_MODELS),
        (gemini, GoogleGeminiBlock, gemini.MODEL_VERSION_IDS, GEMINI_MODELS),
        (meta, MetaVlmBlock, meta.MODEL_IDS, META_MODELS),
        (openai, OpenAIBlock, openai.MODEL_VERSION_IDS, OPENAI_MODELS),
    ],
)
def test_shared_revisions_offer_the_same_models_and_default(
    legacy, block, model_ids, models
):
    default = legacy.BlockManifest.model_fields["model_version"].default

    actual = block.Params.model_fields["model_version"].default
    if block is OpenAIBlock:
        # OpenAI selects a separate default for segmentation in V2.
        actual = default_model(actual, task_type="unconstrained")

    assert actual == default
    assert set(models) == set(model_ids)


def test_model_identifiers_and_retired_aliases_match_v1():
    assert {
        key: model.exact_version for key, model in CLAUDE_MODELS.items()
    } == claude.EXACT_MODEL_VERSIONS
    assert {key: model.slug for key, model in META_MODELS.items()} == meta.MODEL_IDS
    assert MODEL_ALIASES == gemini.MODEL_ALIASES
