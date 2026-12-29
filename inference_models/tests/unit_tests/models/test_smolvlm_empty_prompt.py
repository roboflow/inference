import numpy as np
import pytest

from inference_models.models.smolvlm.smolvlm_hf import SmolVLMHF

DEFAULT_PROMPT = "Describe what's in this image."


@pytest.mark.parametrize(
    "call_kwargs, expected_prompt",
    [
        ({"prompt": ""}, ""),
        ({}, DEFAULT_PROMPT),
        ({"prompt": "what is it"}, "what is it"),
    ],
)
def test_smolvlm_default_prompt_applies_only_when_the_prompt_is_omitted(
    call_kwargs, expected_prompt
):
    model = SmolVLMHF.__new__(SmolVLMHF)
    seen = []

    def pre_process_generation(**kwargs):
        seen.append(kwargs["prompt"])

        return {}

    model.pre_process_generation = pre_process_generation
    model.generate = lambda **kwargs: "ids"
    model.post_process_generation = lambda **kwargs: ["text"]

    result = model.prompt(images=np.zeros((4, 4, 3), dtype=np.uint8), **call_kwargs)

    assert result == ["text"]
    assert seen == [expected_prompt]
