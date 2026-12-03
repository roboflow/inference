"""Tests for the Google Gemma v5 block (OpenRouter).

The block is a full copy of v4 plus ``on_selected_model_discontinuation``, so
this file covers the block's own code on its own: manifest, ``run()`` through
the Roboflow proxy, ``run()`` wiring, dependent resources and model
discontinuation.

Prompt builders, the request executor and the reasoning config are shared code in
``common/openrouter.py``, and decoding of model answers is shared code tested
in ``common/test_vlm_decoding.py``; here only their wiring into ``run()`` is
checked.
"""

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.models.foundation.google_gemma import v5
from roboflow_workflows.core_steps.models.foundation.google_gemma.v5 import (
    BlockManifest,
    GoogleGemmaBlockV5,
    get_model_successor,
    resolve_model_version,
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

BLOCK_TYPE = "roboflow_core/google_gemma@v5"

# `model_version` takes display labels; the block sends the OpenRouter slug.
# These are the two labels the block offers. The discontinuation tests pretend
# OpenRouter retired the first one: RETIRED_LABEL -> SERVED_LABEL.
RETIRED_LABEL = "Gemma 4 26B A4B - OpenRouter"
RETIRED_SLUG = "google/gemma-4-26b-a4b-it"
SERVED_LABEL = "Gemma 4 31B - OpenRouter"
SERVED_SLUG = "google/gemma-4-31b-it"
# A made-up label, retired before RETIRED_LABEL was. The manifest does not
# accept it; it only makes the chain two steps long:
# LONG_RETIRED_LABEL -> RETIRED_LABEL -> SERVED_LABEL.
LONG_RETIRED_LABEL = "retired-label"

PROXY_RESPONSE = {
    "choices": [{"message": {"content": "ok"}}],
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


def _run_block(
    client: RecordingPlatformClient,
    *,
    task_type: str = "caption",
    classes: Optional[List[str]] = None,
    image: Optional[WorkflowImageData] = None,
    privacy_level: str = "deny",
    model_version: str = SERVED_LABEL,
    max_tokens: int = 2048,
    temperature: float = 0.1,
    reasoning_effort: Optional[str] = None,
    on_selected_model_discontinuation: str = "substitute_with_successor",
) -> List[dict]:
    block = GoogleGemmaBlockV5(
        model_manager=None, api_key="workspace-key", platform_client=client
    )
    image = image if image is not None else _workflow_image(width=64, height=64)
    results = block.run(
        images=Batch.init(content=[image], indices=[(0,)]),
        task_type=task_type,
        prompt=None,
        output_structure=None,
        classes=classes,
        api_key="rf_key:account",
        privacy_level=privacy_level,
        model_version=model_version,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        max_concurrent_requests=1,
        on_selected_model_discontinuation=on_selected_model_discontinuation,
    )

    return results


@pytest.fixture
def retired_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend OpenRouter retired LONG_RETIRED_LABEL and then RETIRED_LABEL."""
    monkeypatch.setitem(
        v5.DISCONTINUED_MODEL_SUCCESSORS, LONG_RETIRED_LABEL, RETIRED_LABEL
    )
    monkeypatch.setitem(v5.DISCONTINUED_MODEL_SUCCESSORS, RETIRED_LABEL, SERVED_LABEL)


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------


def test_manifest_parses_minimal_specification_with_defaults() -> None:
    # when
    manifest = BlockManifest.model_validate(_specification())

    # then
    assert manifest.type == BLOCK_TYPE
    assert manifest.model_version == "Gemma 4 31B - OpenRouter"
    assert manifest.api_key == "rf_key:account"
    assert manifest.privacy_level == "deny"
    assert manifest.max_tokens == 2048
    assert manifest.temperature == 0.1
    assert manifest.reasoning_effort is None
    assert manifest.on_selected_model_discontinuation == "substitute_with_successor"


@pytest.mark.parametrize(
    "task_type, missing_field",
    [
        ("unconstrained", "prompt"),
        ("visual-question-answering", "prompt"),
        ("classification", "classes"),
        ("multi-label-classification", "classes"),
        ("object-detection", "classes"),
        ("structured-answering", "output_structure"),
    ],
)
def test_manifest_requires_the_field_each_task_depends_on(
    task_type: str, missing_field: str
) -> None:
    # given
    specification = _specification(task_type=task_type, prompt=None)

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert f"`{missing_field}` parameter required" in str(error.value)


def test_manifest_accepts_tasks_that_need_no_extra_field() -> None:
    # when
    manifests = [
        BlockManifest.model_validate(_specification(task_type=task_type, prompt=None))
        for task_type in ("ocr", "caption", "detailed-caption")
    ]

    # then
    assert [m.task_type for m in manifests] == ["ocr", "caption", "detailed-caption"]


@pytest.mark.parametrize("temperature", [0.0, 2.0, "$inputs.temperature"])
def test_manifest_accepts_temperature_in_range_or_given_as_selector(
    temperature: Any,
) -> None:
    # when
    manifest = BlockManifest.model_validate(_specification(temperature=temperature))

    # then
    assert manifest.temperature == temperature


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_manifest_rejects_temperature_out_of_range(temperature: float) -> None:
    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(_specification(temperature=temperature))

    # then
    assert "'temperature' parameter required to be in range [0.0, 2.0]" in str(
        error.value
    )


@pytest.mark.parametrize(
    "reasoning_effort",
    ["none", "minimal", "low", "medium", "high", "xhigh", "max", "$inputs.effort"],
)
def test_manifest_accepts_every_reasoning_effort_or_a_selector(
    reasoning_effort: str,
) -> None:
    # when
    manifest = BlockManifest.model_validate(
        _specification(reasoning_effort=reasoning_effort)
    )

    # then
    assert manifest.reasoning_effort == reasoning_effort


def test_manifest_rejects_an_unknown_reasoning_effort() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(reasoning_effort="extreme"))


def test_manifest_rejects_a_model_label_the_block_never_offered() -> None:
    # when / then: the OpenRouter slug is not a valid value, only the label is
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(_specification(model_version=SERVED_SLUG))


# --------------------------------------------------------------------------
# run(): request through the Roboflow proxy (Roboflow-managed key)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label, expected_slug",
    [(SERVED_LABEL, SERVED_SLUG), (RETIRED_LABEL, RETIRED_SLUG)],
)
def test_run_sends_the_openrouter_slug_of_the_selected_label(
    label: str, expected_slug: str
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    (result,) = _run_block(client, model_version=label)

    # then
    assert result["output"] == "ok"
    assert len(client.posts) == 1
    assert client.posts[0]["endpoint"] == "apiproxy/openrouter"
    assert client.posts[0]["api_key"] == "workspace-key"
    assert client.posts[0]["payload"]["model"] == expected_slug
    assert client.posts[0]["payload"]["openrouter_api_key"] == "rf_key:account"


def test_run_forwards_max_tokens_temperature_and_privacy_level() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, max_tokens=128, temperature=0.4, privacy_level="zdr")

    # then
    payload = client.posts[0]["payload"]
    assert payload["max_tokens"] == 128
    assert payload["temperature"] == 0.4
    assert payload["privacy_level"] == "zdr"


def test_run_sends_no_reasoning_config_when_reasoning_effort_is_unset() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, reasoning_effort=None)

    # then
    assert "reasoning" not in client.posts[0]["payload"]


@pytest.mark.parametrize(
    "reasoning_effort, expected_reasoning_config",
    [("low", {"effort": "low"}), ("none", {"enabled": False})],
)
def test_run_forwards_reasoning_effort_as_openrouter_reasoning_config(
    reasoning_effort: str, expected_reasoning_config: dict
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    _run_block(client, reasoning_effort=reasoning_effort)

    # then
    assert client.posts[0]["payload"]["reasoning"] == expected_reasoning_config


def test_run_reports_the_token_usage_returned_by_openrouter() -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    (result,) = _run_block(client)

    # then
    assert (result["input_tokens"], result["output_tokens"]) == (11, 7)


# --------------------------------------------------------------------------
# run(): wiring of the request and the shared decoder
# --------------------------------------------------------------------------


def test_run_decodes_detections_into_pixels_of_the_original_image() -> None:
    # given: Gemma answers in fractions of the image, so on an 800x400 image the
    # box (0.1, 0.25, 0.5, 0.75) is the pixels [80, 100, 400, 300]
    answer = json.dumps(
        {
            "detections": [
                {
                    "x_min": 0.1,
                    "y_min": 0.25,
                    "x_max": 0.5,
                    "y_max": 0.75,
                    "class_name": "cat",
                    "confidence": 0.7,
                }
            ]
        }
    )
    client = RecordingPlatformClient(
        post_response={**PROXY_RESPONSE, "choices": [{"message": {"content": answer}}]}
    )

    # when
    (result,) = _run_block(
        client,
        task_type="object-detection",
        classes=["cat", "dog"],
        image=_workflow_image(width=800, height=400),
    )

    # then
    assert set(result) == {
        "output",
        "classes",
        "input_tokens",
        "output_tokens",
        "predictions",
        "error_status",
        "inference_id",
    }
    assert result["output"] == answer
    assert result["classes"] == ["cat", "dog"]
    assert (result["input_tokens"], result["output_tokens"]) == (11, 7)
    assert result["error_status"] is False
    assert detection_boxes(result["predictions"]) == [[80.0, 100.0, 400.0, 300.0]]
    assert detection_class_names(result["predictions"]) == ["cat"]


# --------------------------------------------------------------------------
# Dependent resources
# --------------------------------------------------------------------------


def test_fixed_model_label_is_reported_as_its_openrouter_slug() -> None:
    # given
    manifest = BlockManifest.model_validate(_specification(model_version=RETIRED_LABEL))

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.metadata.provider == "openrouter"
    assert resource.metadata.model_id == RETIRED_SLUG


# --------------------------------------------------------------------------
# Model discontinuation
# --------------------------------------------------------------------------


def test_every_discontinued_model_leads_to_a_model_the_block_offers() -> None:
    # given: the shipped table, which starts empty
    successors = v5.DISCONTINUED_MODEL_SUCCESSORS

    # then
    for retired_label in successors:
        assert retired_label not in v5.MODEL_VERSION_MAPPING
        chain = [retired_label]
        while chain[-1] in successors:
            assert successors[chain[-1]] not in chain, f"cycle: {chain}"
            chain.append(successors[chain[-1]])
        assert chain[-1] in v5.MODEL_VERSION_MAPPING, f"dead end: {chain}"


def test_served_model_is_kept_under_both_policies(retired_models: None) -> None:
    # when
    substituted = resolve_model_version(
        SERVED_LABEL, on_selected_model_discontinuation="substitute_with_successor"
    )
    strict = resolve_model_version(
        SERVED_LABEL, on_selected_model_discontinuation="raise_error"
    )

    # then
    assert (substituted, strict) == (SERVED_LABEL, SERVED_LABEL)


def test_discontinued_model_resolves_to_the_last_successor_in_the_chain(
    retired_models: None,
) -> None:
    # when
    successor = get_model_successor(LONG_RETIRED_LABEL)
    resolved = resolve_model_version(
        LONG_RETIRED_LABEL,
        on_selected_model_discontinuation="substitute_with_successor",
    )

    # then
    assert (successor, resolved) == (SERVED_LABEL, SERVED_LABEL)


def test_discontinued_model_raises_under_raise_error(retired_models: None) -> None:
    # when
    with pytest.raises(ValueError) as error:
        resolve_model_version(
            RETIRED_LABEL, on_selected_model_discontinuation="raise_error"
        )

    # then
    assert f"Model `{RETIRED_LABEL}` was discontinued by OpenRouter" in str(error.value)
    assert f"its successor is `{SERVED_LABEL}`" in str(error.value)


def test_policy_field_offers_two_named_options() -> None:
    # when
    schema = BlockManifest.model_json_schema()

    # then
    policy_schema = schema["properties"]["on_selected_model_discontinuation"]
    assert policy_schema["default"] == "substitute_with_successor"
    assert policy_schema["enum"] == ["substitute_with_successor", "raise_error"]
    assert policy_schema["values_metadata"] == {
        "substitute_with_successor": {
            "name": "Substitute with successor",
            "description": "Run the successor model the block maps the discontinued model to",
        },
        "raise_error": {
            "name": "Raise error",
            "description": "Fail the step, so the model never changes without your decision",
        },
    }


def test_manifest_rejects_an_unknown_policy() -> None:
    # when / then
    with pytest.raises(ValidationError):
        BlockManifest.model_validate(
            _specification(on_selected_model_discontinuation="ignore")
        )


def test_manifest_replaces_a_fixed_discontinued_model_with_its_successor(
    retired_models: None,
) -> None:
    # when
    manifest = BlockManifest.model_validate(_specification(model_version=RETIRED_LABEL))
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert manifest.model_version == SERVED_LABEL
    assert resource.metadata.model_id == SERVED_SLUG


def test_manifest_rejects_a_fixed_discontinued_model_under_raise_error(
    retired_models: None,
) -> None:
    # given
    specification = _specification(
        model_version=RETIRED_LABEL, on_selected_model_discontinuation="raise_error"
    )

    # when
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(specification)

    # then
    assert f"Model `{RETIRED_LABEL}` was discontinued by OpenRouter" in str(error.value)


def test_manifest_leaves_a_model_selector_for_resolution_at_execution(
    retired_models: None,
) -> None:
    # given
    specification = _specification(
        model_version="$inputs.model", on_selected_model_discontinuation="raise_error"
    )

    # when
    manifest = BlockManifest.model_validate(specification)
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert manifest.model_version == "$inputs.model"
    assert resource.metadata.model_id == "$inputs.model"
    assert resource.metadata.model_id_resolver(RETIRED_LABEL) == SERVED_SLUG


def test_run_requests_the_successor_of_a_discontinued_input_model(
    retired_models: None,
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    (result,) = _run_block(
        client,
        model_version=RETIRED_LABEL,
        on_selected_model_discontinuation="substitute_with_successor",
    )

    # then
    assert result["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [SERVED_SLUG]


def test_run_raises_for_a_discontinued_input_model_under_raise_error(
    retired_models: None,
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with pytest.raises(ValueError, match="was discontinued by OpenRouter"):
        _run_block(
            client,
            model_version=RETIRED_LABEL,
            on_selected_model_discontinuation="raise_error",
        )

    # then: the step failed before any request was sent
    assert client.posts == []
