import pytest

from inference.core.entities.requests.owlv2 import OwlV2InferenceRequest
from inference.core.env import OWLV2_VERSION_ID


def test_owlv2_request_derives_model_id_from_version_id() -> None:
    request = OwlV2InferenceRequest(
        image={"type": "url", "value": "https://some/image.jpg"},
        training_data=[],
        owlv2_version_id="owlv2-base-patch16-ensemble",
    )

    assert request.model_id == "owlv2/owlv2-base-patch16-ensemble"


def test_owlv2_request_derives_model_id_from_default_version_id() -> None:
    request = OwlV2InferenceRequest(
        image={"type": "url", "value": "https://some/image.jpg"},
        training_data=[],
    )

    assert request.model_id == f"owlv2/{OWLV2_VERSION_ID}"


def test_owlv2_request_keeps_explicit_model_id() -> None:
    request = OwlV2InferenceRequest(
        image={"type": "url", "value": "https://some/image.jpg"},
        training_data=[],
        model_id="owlv2/owlv2-large-patch14-ensemble",
        owlv2_version_id="owlv2-base-patch16-ensemble",
    )

    assert request.model_id == "owlv2/owlv2-large-patch14-ensemble"


def test_owlv2_text_prompt_limits():
    from pydantic import ValidationError

    from inference.core.entities.requests.owlv2 import OwlV2TextInferenceRequest
    from inference.core.env import OWLV2_MAX_TEXT_PROMPTS

    request = {
        "model_id": "workspace/model",
        "image": {"type": "url", "value": "https://example.com/image.jpg"},
    }
    prompts = ["dog"] * OWLV2_MAX_TEXT_PROMPTS
    assert OwlV2TextInferenceRequest(**request, text=prompts).text == prompts
    for invalid in [prompts + ["cat"], ["a" * 1025]]:
        with pytest.raises(ValidationError):
            OwlV2TextInferenceRequest(**request, text=invalid)
