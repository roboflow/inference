"""Active OpenAI-compatible vendor blocks for Google Gemma and xAI."""

from roboflow_workflows.v2.blocks.models.vision_language_models.google_gemma.v4 import (
    GoogleGemmaBlock,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.spacexai.v3 import (
    SpaceXAIBlock,
)


BLOCKS = (
    GoogleGemmaBlock,
    SpaceXAIBlock,
)
