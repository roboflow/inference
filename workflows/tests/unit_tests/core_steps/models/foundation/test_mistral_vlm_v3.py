"""Check the per-model settings, requests and outputs of Mistral VLM v3."""

from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.model_discontinuation import ModelTransition
from roboflow_workflows.core_steps.models.foundation.mistral_vlm import v3
from roboflow_workflows.core_steps.models.foundation.mistral_vlm.v3 import (
    BlockManifest,
    MistralVlmBlockV3,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)

from tests.unit_tests.core_steps._vlm_prediction_readers import (
    detection_boxes,
    detection_class_names,
)
from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

BLOCK_TYPE = "roboflow_core/mistral_vlm@v3"

# Default model and its OpenRouter slug.
SERVED_MODEL = "Mistral Large 4"
SERVED_MODEL_SLUG = "mistralai/mistral-large-4-0"
MISTRAL_5_MODELS = {
    "Mistral 5 Nano": "mistralai/mistral-5-nano",
    "Mistral 5 Flash": "mistralai/mistral-5-flash",
}

# The discontinuation tests simulate a retired model replaced by SERVED_MODEL.
RETIRED_MODEL = "Mistral Large 3"

PROXY_RESPONSE = {
    "choices": [{"message": {"content": "ok", "reasoning": "thought"}}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
}


def _specification(**overrides: Any) -> Dict[str, Any]:
    specification = {
        "type": BLOCK_TYPE,
        "name": "step_1",
        "images": "$inputs.image",
        "task_type": "unconstrained",
        "prompt": "describe the image",
    }
    specification.update(overrides)

    return specification


def _workflow_image(width: int, height: int) -> WorkflowImageData:
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="parent"),
        numpy_image=np.zeros((height, width, 3), dtype=np.uint8),
    )


def _proxy_response(content: str) -> dict:
    return {
        "choices": [{"message": {"content": content, "reasoning": "thought"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def _run_block(
    client: RecordingPlatformClient,
    *,
    model_version: str = SERVED_MODEL,
    task_type: str = "caption",
    classes: Optional[List[str]] = None,
    image: Optional[WorkflowImageData] = None,
    reasoning_effort: Optional[str] = None,
    temperature: Optional[float] = None,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    block = MistralVlmBlockV3(
        model_manager=None, api_key="workspace-key", platform_client=client
    )
    image = image if image is not None else _workflow_image(width=64, height=64)
    results = block.run(
        images=Batch.init(content=[image], indices=[(0,)]),
        model_version=model_version,
        task_type=task_type,
        prompt=None,
        output_structure=None,
        classes=classes,
        reasoning_effort=reasoning_effort,
        api_key="rf_key:account",
        privacy_level="deny",
        max_tokens=None,
        temperature=temperature,
        max_concurrent_requests=1,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


def test_manifest_parses_minimal_specification_with_defaults() -> None:
    # when
    manifest = BlockManifest.model_validate(_specification())

    # then
    assert manifest.type == BLOCK_TYPE
    assert manifest.model_version == SERVED_MODEL
    assert manifest.reasoning_effort is None
    assert manifest.max_tokens is None
    assert manifest.temperature is None
    assert manifest.api_key == "rf_key:account"
    assert manifest.privacy_level == "deny"
    assert manifest.on_selected_model_discontinuation == "substitute_with_successor"


def test_manifest_exposes_model_specific_reasoning_choices() -> None:
    fields = BlockManifest.model_json_schema()["properties"]
    models = fields["model_version"]["values_metadata"]

    assert models[SERVED_MODEL]["reasoning_levels"] == ["high"]
    for model in MISTRAL_5_MODELS:
        assert models[model]["reasoning_levels"] == ["low", "high", "max"]
    assert set(fields["reasoning_effort"]["values_metadata"]) == {"low", "high", "max"}
    assert fields["temperature"]["relevant_for"]["model_version"] == {
        "values": [SERVED_MODEL],
        "required": False,
    }


@pytest.mark.parametrize("model, variant", v3.MODEL_VARIANTS.items())
def test_each_model_has_a_supported_default_effort(model: str, variant: dict) -> None:
    manifest = BlockManifest.model_validate(_specification(model_version=model))
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    _run_block(
        client,
        model_version=manifest.model_version,
        reasoning_effort=manifest.reasoning_effort,
    )

    (request,) = client.posts
    expected = variant["default_reasoning_effort"]
    assert expected in variant["reasoning_levels"]
    assert request["payload"]["reasoning"] == {"effort": expected}


@pytest.mark.parametrize("model", MISTRAL_5_MODELS)
@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_mistral_5_sends_selected_model_and_effort(model: str, effort: str) -> None:
    manifest = BlockManifest.model_validate(
        _specification(model_version=model, reasoning_effort=effort)
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    _run_block(
        client,
        model_version=manifest.model_version,
        reasoning_effort=manifest.reasoning_effort,
    )

    (request,) = client.posts
    assert request["payload"]["model"] == MISTRAL_5_MODELS[model]
    assert request["payload"]["reasoning"] == {"effort": effort}
    assert "temperature" not in request["payload"]


def test_large_4_sends_high_and_accepts_temperature() -> None:
    manifest = BlockManifest.model_validate(_specification(temperature=0.0))
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    _run_block(
        client,
        reasoning_effort=manifest.reasoning_effort,
        temperature=manifest.temperature,
    )

    (request,) = client.posts
    assert request["payload"]["model"] == SERVED_MODEL_SLUG
    assert request["payload"]["reasoning"] == {"effort": "high"}
    assert request["payload"]["temperature"] == 0.0


@pytest.mark.parametrize(
    "model, effort",
    [
        (SERVED_MODEL, "low"),
        (SERVED_MODEL, "max"),
        *[
            (model, effort)
            for model in [SERVED_MODEL, *MISTRAL_5_MODELS]
            for effort in ("none", "medium", "xhigh")
        ],
    ],
)
def test_invalid_effort_fails_before_the_request(model: str, effort: str) -> None:
    with pytest.raises(ValidationError, match="reasoning_effort"):
        BlockManifest.model_validate(
            _specification(model_version=model, reasoning_effort=effort)
        )

    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)
    with pytest.raises(ValueError, match="reasoning_effort"):
        _run_block(client, model_version=model, reasoning_effort=effort)

    assert client.posts == []


@pytest.mark.parametrize("temperature", [-0.1, 2.1, float("nan")])
def test_large_4_checks_fixed_and_resolved_temperatures(temperature: float) -> None:
    with pytest.raises(ValidationError, match="temperature"):
        BlockManifest.model_validate(_specification(temperature=temperature))

    BlockManifest.model_validate(_specification(temperature="$inputs.temperature"))
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)
    with pytest.raises(ValueError, match="temperature"):
        _run_block(client, temperature=temperature)

    assert client.posts == []


@pytest.mark.parametrize("model", MISTRAL_5_MODELS)
def test_mistral_5_rejects_temperature_before_the_request(model: str) -> None:
    with pytest.raises(ValidationError, match="temperature"):
        BlockManifest.model_validate(
            _specification(model_version=model, temperature=0.0)
        )

    BlockManifest.model_validate(
        _specification(model_version="$inputs.model", temperature=0.0)
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)
    with pytest.raises(ValueError, match="temperature"):
        _run_block(client, model_version=model, temperature=0.0)

    assert client.posts == []


@pytest.mark.parametrize("model", [SERVED_MODEL, *MISTRAL_5_MODELS])
def test_run_decodes_detections_into_pixels_of_the_original_image(model: str) -> None:
    # given: Mistral answers on a 0-999 grid, so on a 1998x999 image one grid
    # unit is 2 px horizontally and 1 px vertically
    answer = '[{"box_2d": [100, 200, 500, 600], "label": "cat"}]'
    client = RecordingPlatformClient(post_response=_proxy_response(content=answer))

    # when
    (result,) = _run_block(
        client,
        model_version=model,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=1998, height=999),
    )

    # then
    assert set(result) == {
        "output",
        "classes",
        "thinking",
        "input_tokens",
        "output_tokens",
        "predictions",
        "error_status",
        "inference_id",
    }
    assert result["output"] == answer
    assert result["classes"] == ["cat", "dog"]
    assert result["thinking"] == "thought"
    assert (result["input_tokens"], result["output_tokens"]) == (11, 7)
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[200.0, 200.0, 1000.0, 600.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


# --------------------------------------------------------------------------
# Dependent resources
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model, slug", [(SERVED_MODEL, SERVED_MODEL_SLUG), *MISTRAL_5_MODELS.items()]
)
def test_fixed_and_selector_models_resolve_to_the_same_openrouter_slug(
    model: str, slug: str
) -> None:
    # given
    manifest = BlockManifest.model_validate(_specification(model_version=model))
    dynamic = BlockManifest.model_validate(
        _specification(model_version="$inputs.model")
    )

    # when
    (resource,) = manifest.discover_dependent_resources()
    (selector,) = dynamic.discover_dependent_resources()

    # then
    assert resource.metadata.provider == "openrouter"
    assert resource.metadata.model_id == slug
    assert selector.metadata.model_id_resolver(model) == slug


def test_every_default_model_is_served() -> None:
    # when
    default_model = BlockManifest.model_fields["model_version"].default

    # then: a default must never be a discontinued model
    assert default_model in v3.MODEL_VARIANTS


def test_every_transition_points_at_a_served_model() -> None:
    # then: a successor is never a retired model, so there is no chain to follow
    for retired_model, transition in v3.DISCONTINUED_MODEL_TRANSITIONS.items():
        assert retired_model not in v3.MODEL_VARIANTS
        assert transition.successor in v3.MODEL_VARIANTS


def test_every_transition_yields_settings_the_successor_accepts() -> None:
    # given: every task the block supports, with the fields each one requires,
    # combined with the default reasoning level (field left out) and every
    # level the field accepts
    reasoning_settings = [{}] + [
        {"reasoning_effort": level} for level in v3.REASONING_EFFORT_OPTIONS
    ]
    specifications = [
        _specification(
            task_type=task_type,
            prompt="describe the image",
            classes=["cat", "dog"],
            output_structure={"color": "color of the object"},
            **reasoning_setting,
        )
        for task_type in v3.SUPPORTED_TASK_TYPES_LIST
        for reasoning_setting in reasoning_settings
    ]

    # then: a retired model either compiles or is refused as discontinued;
    # any other error means the transition needs `adapt_parameters`
    for retired_model in v3.DISCONTINUED_MODEL_TRANSITIONS:
        for specification in specifications:
            try:
                BlockManifest.model_validate(
                    {**specification, "model_version": retired_model}
                )
            except ValidationError as error:
                assert "was discontinued" in str(error), (retired_model, specification)


def test_validate_settings_against_the_successor_before_sending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        v3.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_MODEL,
        ModelTransition(successor=SERVED_MODEL),
    )
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    with pytest.raises(ValueError, match="reasoning_effort"):
        _run_block(client, model_version=RETIRED_MODEL, reasoning_effort="low")

    assert client.posts == []
