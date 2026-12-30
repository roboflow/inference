"""Active OpenRouter vendor blocks for Kimi, Meta Muse and Z.ai GLM."""

from roboflow_workflows.v2.blocks.models.vision_language_models.kimi_openrouter.v3 import (
    KimiOpenRouterBlock,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.meta_vlm.v3 import (
    MetaVlmBlock,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.zai_vlm.v2 import (
    ZaiVlmBlock,
)


BLOCKS = (KimiOpenRouterBlock, MetaVlmBlock, ZaiVlmBlock)
