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
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import model_discontinuation
from roboflow_workflows.core_steps.common.model_discontinuation import (
    ModelDiscontinuationError,
    ModelTransition,
)
from roboflow_workflows.core_steps.models.foundation.google_gemma import v5
from roboflow_workflows.core_steps.models.foundation.google_gemma.v5 import (
    BlockManifest,
    GoogleGemmaBlockV5,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    ImageParentMetadata,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.v1.compiler.entities import InputSubstitution
from roboflow_workflows.execution_engine.v1.executor.runtime_input_validator import (
    validate_runtime_input,
)

from tests.unit_tests.core_steps._vlm_prediction_readers import (
    detection_boxes,
    detection_class_names,
)
from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

BLOCK_TYPE = "roboflow_core/google_gemma@v5"

# `model_version` takes display labels; the block sends the OpenRouter slug.
# These are the two labels the block offers. The discontinuation tests pretend
# OpenRouter retired the first one and replaced it with the second.
RETIRED_LABEL = "Gemma 4 26B A4B - OpenRouter"
RETIRED_SLUG = "google/gemma-4-26b-a4b-it"
SERVED_LABEL = "Gemma 4 31B - OpenRouter"
SERVED_SLUG = "google/gemma-4-31b-it"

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
def retired_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend OpenRouter retired RETIRED_LABEL in favour of SERVED_LABEL."""
    monkeypatch.setitem(
        v5.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_LABEL,
        ModelTransition(successor=SERVED_LABEL),
    )
    # The substitution warning is logged once per process; start clean.
    monkeypatch.setattr(model_discontinuation, "_WARNINGS_EMITTED", set())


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
#
# The mechanism is shared code tested in `common/test_model_discontinuation.py`.
# These tests cover this block's table, defaults and wiring. The table ships
# empty, so the `retired_model` fixture pretends OpenRouter retired a model.
# --------------------------------------------------------------------------


def test_every_default_model_is_served() -> None:
    # when
    default_label = BlockManifest.model_fields["model_version"].default

    # then: a default must never be a discontinued model
    assert default_label in v5.MODEL_VERSION_MAPPING


def test_every_transition_points_at_a_served_model() -> None:
    # then: a successor is never a retired model, so there is no chain to follow
    for retired_label, transition in v5.DISCONTINUED_MODEL_TRANSITIONS.items():
        assert retired_label not in v5.MODEL_VERSION_MAPPING
        assert transition.successor in v5.MODEL_VERSION_MAPPING


def test_every_transition_yields_settings_the_successor_accepts() -> None:
    # given: every task the block supports, with the fields each one requires
    specifications = [
        _specification(
            task_type=task_type,
            prompt="describe the image",
            classes=["cat", "dog"],
            output_structure={"color": "color of the object"},
        )
        for task_type in v5.SUPPORTED_TASK_TYPES_LIST
    ]

    # then: a retired model either compiles or is refused as discontinued;
    # any other error means the transition needs `adapt_parameters`
    for retired_label in v5.DISCONTINUED_MODEL_TRANSITIONS:
        for specification in specifications:
            try:
                BlockManifest.model_validate(
                    {**specification, "model_version": retired_label}
                )
            except ValidationError as error:
                assert "was discontinued" in str(error), (retired_label, specification)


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
            "description": "Run the model that replaced it, adjusting settings it does not accept",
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


def test_manifest_keeps_a_fixed_discontinued_model_and_reports_its_successor(
    retired_model: None,
) -> None:
    # when
    manifest = BlockManifest.model_validate(_specification(model_version=RETIRED_LABEL))
    (resource,) = manifest.discover_dependent_resources()

    # then: the saved label is not rewritten; `run()` does the swap
    assert manifest.model_version == RETIRED_LABEL
    assert resource.metadata.model_id == SERVED_SLUG


def test_manifest_rejects_a_fixed_discontinued_model_under_raise_error(
    retired_model: None,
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
    assert f"its successor is `{SERVED_LABEL}`" in str(error.value)


def test_manifest_rejects_a_task_the_transition_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given: a successor that, unlike the retired model, cannot detect objects
    def refuse_object_detection(parameters: Dict[str, Any]) -> Dict[str, Any]:
        if parameters["task_type"] == "object-detection":
            raise ModelDiscontinuationError(
                f"Model `{RETIRED_LABEL}` was discontinued by OpenRouter. Its "
                f"successor `{SERVED_LABEL}` does not support object detection."
            )
        return parameters

    monkeypatch.setitem(
        v5.DISCONTINUED_MODEL_TRANSITIONS,
        RETIRED_LABEL,
        ModelTransition(
            successor=SERVED_LABEL, adapt_parameters=refuse_object_detection
        ),
    )

    # when
    caption_manifest = BlockManifest.model_validate(
        _specification(model_version=RETIRED_LABEL, task_type="caption")
    )
    with pytest.raises(ValidationError) as error:
        BlockManifest.model_validate(
            _specification(
                model_version=RETIRED_LABEL,
                task_type="object-detection",
                classes=["cat"],
            )
        )

    # then
    assert caption_manifest.model_version == RETIRED_LABEL
    assert "does not support object detection" in str(error.value)


def test_manifest_leaves_a_model_selector_untouched(retired_model: None) -> None:
    # given
    specification = _specification(
        model_version="$inputs.model", on_selected_model_discontinuation="raise_error"
    )

    # when
    manifest = BlockManifest.model_validate(specification)
    (resource,) = manifest.discover_dependent_resources()

    # then: the selector is reported as it is. Under `raise_error` its
    # resolver names a served model and declares a discontinued one
    # unresolvable, because the step will fail before any request.
    assert manifest.model_version == "$inputs.model"
    assert resource.metadata.model_id == "$inputs.model"
    assert resource.metadata.model_id_resolver(SERVED_LABEL) == SERVED_SLUG
    assert resource.metadata.model_id_resolver(RETIRED_LABEL) is None


def test_selector_resolver_names_the_successor_of_a_discontinued_model(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version="$inputs.model")
    )

    # when
    (resource,) = manifest.discover_dependent_resources()

    # then
    assert resource.metadata.model_id_resolver(SERVED_LABEL) == SERVED_SLUG
    assert resource.metadata.model_id_resolver(RETIRED_LABEL) == SERVED_SLUG


def test_discontinued_workflow_input_is_accepted_under_substitution(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(model_version="$inputs.model")
    )

    # when / then: the engine's input validation does not raise
    validate_runtime_input(
        runtime_parameters={"model": RETIRED_LABEL},
        input_substitutions=[
            InputSubstitution(
                input_parameter_name="model",
                step_manifest=manifest,
                manifest_property="model_version",
            )
        ],
    )


def test_discontinued_workflow_input_fails_input_validation_under_raise_error(
    retired_model: None,
) -> None:
    # given
    manifest = BlockManifest.model_validate(
        _specification(
            model_version="$inputs.model",
            on_selected_model_discontinuation="raise_error",
        )
    )

    # when: the engine validates workflow inputs before any step runs
    with pytest.raises(RuntimeInputError) as error:
        validate_runtime_input(
            runtime_parameters={"model": RETIRED_LABEL},
            input_substitutions=[
                InputSubstitution(
                    input_parameter_name="model",
                    step_manifest=manifest,
                    manifest_property="model_version",
                )
            ],
        )

    # then
    assert "was discontinued by OpenRouter" in str(error.value.inner_error)


def test_run_requests_the_successor_of_a_discontinued_model(
    retired_model: None,
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when: `run()` receives the retired label, fixed or delivered by a selector
    (result,) = _run_block(
        client,
        model_version=RETIRED_LABEL,
        on_selected_model_discontinuation="substitute_with_successor",
    )

    # then: the request carries the slug of the successor
    assert result["output"] == "ok"
    assert [post["payload"]["model"] for post in client.posts] == [SERVED_SLUG]


def test_run_raises_under_raise_error_for_a_model_produced_by_another_step(
    retired_model: None,
) -> None:
    # given: a `$steps` selector value is not covered by input validation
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


def test_run_logs_the_substitution_once_across_calls(
    retired_model: None, caplog: pytest.LogCaptureFixture
) -> None:
    # given
    client = RecordingPlatformClient(post_response=PROXY_RESPONSE)

    # when
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            _run_block(client, model_version=RETIRED_LABEL)

    # then
    assert [record.getMessage() for record in caplog.records] == [
        f"Model {RETIRED_LABEL} was discontinued by OpenRouter; "
        f"running its successor {SERVED_LABEL}."
    ]
