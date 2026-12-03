"""Tests for the shared handling of discontinued third-party models.

The blocks that use it have their own tests of the wiring, next to their other
tests (``models/foundation/test_<block>_v<N>.py``).
"""

import logging
from typing import Any, Dict

import pytest
from roboflow_workflows.core_steps.common import model_discontinuation
from roboflow_workflows.core_steps.common.model_discontinuation import (
    ModelTransition,
    apply_model_transition,
    list_selectable_models,
    mark_discontinued_models,
    resolve_selector_fed_model,
)
from roboflow_workflows.errors import ModelDiscontinuationError

RETIRED_MODEL = "model-1"
SERVED_MODEL = "model-2"
TRANSITIONS = {RETIRED_MODEL: ModelTransition(successor=SERVED_MODEL)}


def _lowest_effort_becomes_low(parameters: Dict[str, Any]) -> Dict[str, Any]:
    if parameters.get("reasoning_effort") == "minimal":
        return {**parameters, "reasoning_effort": "low"}

    return parameters


def _refuse_segmentation(parameters: Dict[str, Any]) -> Dict[str, Any]:
    if parameters.get("task_type") == "instance-segmentation":
        raise ModelDiscontinuationError("the successor does not segment")

    return parameters


def _apply(model: Any, parameters: Dict[str, Any], **overrides: Any) -> tuple:
    arguments = {
        "transitions": TRANSITIONS,
        "policy": "substitute_with_successor",
        "provider_name": "Provider",
    }
    arguments.update(overrides)

    return apply_model_transition(model, parameters, **arguments)


@pytest.fixture(autouse=True)
def no_warnings_emitted_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test as a fresh process: no discontinuation warning logged."""
    monkeypatch.setattr(model_discontinuation, "_WARNINGS_EMITTED", set())


# --------------------------------------------------------------------------
# Models that are not discontinued
# --------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["substitute_with_successor", "raise_error"])
def test_served_model_is_returned_with_its_settings_under_both_policies(
    policy: str,
) -> None:
    # given
    parameters = {"reasoning_effort": "minimal"}

    # when
    model, transitioned_parameters = _apply(SERVED_MODEL, parameters, policy=policy)

    # then
    assert model == SERVED_MODEL
    assert transitioned_parameters is parameters


@pytest.mark.parametrize(
    "model", ["$inputs.model", "$steps.picker.model", ["model-1"], {"id": "model-1"}]
)
def test_selector_or_non_string_model_is_returned_unchanged(model: Any) -> None:
    # when: `raise_error` proves the value is not treated as discontinued
    result, _ = _apply(model, {}, policy="raise_error")

    # then
    assert result == model


# --------------------------------------------------------------------------
# Discontinued models
# --------------------------------------------------------------------------


def test_discontinued_model_raises_under_raise_error() -> None:
    # when
    with pytest.raises(ModelDiscontinuationError) as error:
        _apply(RETIRED_MODEL, {}, policy="raise_error")

    # then
    assert str(error.value) == (
        "Model `model-1` was discontinued by Provider. Select another model "
        "(its successor is `model-2`) or set `on_selected_model_discontinuation` "
        "to `substitute_with_successor`."
    )


def test_discontinuation_error_is_a_value_error_for_pydantic_validators() -> None:
    # then
    assert issubclass(ModelDiscontinuationError, ValueError)


def test_discontinued_model_is_replaced_by_its_successor() -> None:
    # when
    model, parameters = _apply(RETIRED_MODEL, {"reasoning_effort": "minimal"})

    # then: without `adapt_parameters` the settings are kept
    assert model == SERVED_MODEL
    assert parameters == {"reasoning_effort": "minimal"}


def test_successor_is_looked_up_once_and_never_followed_further() -> None:
    # given: a table that breaks the rule "every successor is a served model"
    transitions = {
        "model-0": ModelTransition(successor=RETIRED_MODEL),
        RETIRED_MODEL: ModelTransition(successor=SERVED_MODEL),
    }

    # when
    model, _ = _apply("model-0", {}, transitions=transitions)

    # then: no chain is followed, so a cycle cannot hang the block
    assert model == RETIRED_MODEL


def test_adapt_parameters_changes_a_setting_the_successor_rejects() -> None:
    # given
    transitions = {
        RETIRED_MODEL: ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=_lowest_effort_becomes_low
        )
    }
    parameters = {"task_type": "caption", "reasoning_effort": "minimal"}

    # when
    model, transitioned_parameters = _apply(
        RETIRED_MODEL, parameters, transitions=transitions
    )

    # then
    assert model == SERVED_MODEL
    assert transitioned_parameters == {
        "task_type": "caption",
        "reasoning_effort": "low",
    }
    assert parameters == {"task_type": "caption", "reasoning_effort": "minimal"}


def test_adapt_parameters_does_not_see_settings_given_as_selectors() -> None:
    # given
    seen_parameters = []

    def record_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
        seen_parameters.append(parameters)
        return parameters

    transitions = {
        RETIRED_MODEL: ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=record_parameters
        )
    }
    parameters = {"task_type": "caption", "reasoning_effort": "$inputs.effort"}

    # when
    _, transitioned_parameters = _apply(
        RETIRED_MODEL, parameters, transitions=transitions
    )

    # then: the selector is hidden from the function and kept in the result
    assert seen_parameters == [{"task_type": "caption"}]
    assert transitioned_parameters == parameters


def test_adapt_parameters_can_refuse_the_transition() -> None:
    # given
    transitions = {
        RETIRED_MODEL: ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=_refuse_segmentation
        )
    }

    # when / then
    with pytest.raises(ModelDiscontinuationError, match="does not segment"):
        _apply(
            RETIRED_MODEL,
            {"task_type": "instance-segmentation"},
            transitions=transitions,
        )


# --------------------------------------------------------------------------
# Warning
# --------------------------------------------------------------------------


def test_substitution_is_logged_once_per_process(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # when
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            _apply(RETIRED_MODEL, {"reasoning_effort": "high"})

    # then
    assert [record.getMessage() for record in caplog.records] == [
        "Model model-1 was discontinued by Provider; running its successor model-2."
    ]


def test_warning_names_every_setting_that_was_changed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # given
    transitions = {
        RETIRED_MODEL: ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=_lowest_effort_becomes_low
        )
    }

    # when: the same model with two different outcomes is logged twice
    with caplog.at_level(logging.WARNING):
        _apply(RETIRED_MODEL, {"reasoning_effort": "high"}, transitions=transitions)
        _apply(RETIRED_MODEL, {"reasoning_effort": "minimal"}, transitions=transitions)

    # then
    assert [record.getMessage() for record in caplog.records] == [
        "Model model-1 was discontinued by Provider; running its successor model-2.",
        "Model model-1 was discontinued by Provider; running its successor model-2 "
        "with reasoning_effort 'low' instead of 'minimal'.",
    ]


# --------------------------------------------------------------------------
# Model named for a value delivered by a selector (`model_id_resolver`)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["substitute_with_successor", "raise_error"])
def test_selector_fed_served_model_is_named_as_it_is(policy: str) -> None:
    # when
    model = resolve_selector_fed_model(
        SERVED_MODEL, transitions=TRANSITIONS, policy=policy
    )

    # then
    assert model == SERVED_MODEL


def test_selector_fed_discontinued_model_is_named_as_its_successor() -> None:
    # given: the resolver sees only the model, so a transition that would
    # refuse the step's task is still named by its successor
    transitions = {
        RETIRED_MODEL: ModelTransition(
            successor=SERVED_MODEL, adapt_parameters=_refuse_segmentation
        )
    }

    # when
    model = resolve_selector_fed_model(
        RETIRED_MODEL, transitions=transitions, policy="substitute_with_successor"
    )

    # then
    assert model == SERVED_MODEL


def test_selector_fed_discontinued_model_is_unresolvable_under_raise_error() -> None:
    # when
    model = resolve_selector_fed_model(
        RETIRED_MODEL, transitions=TRANSITIONS, policy="raise_error"
    )

    # then: the step fails before any request, so no model is used
    assert model is None


# --------------------------------------------------------------------------
# Values and drop-down metadata of a block's model field
# --------------------------------------------------------------------------


def test_selectable_models_are_served_models_followed_by_discontinued_ones() -> None:
    # when
    selectable_models = list_selectable_models([SERVED_MODEL, "model-3"], TRANSITIONS)

    # then
    assert selectable_models == [SERVED_MODEL, "model-3", RETIRED_MODEL]


def test_discontinued_model_metadata_is_marked_and_based_on_the_successor() -> None:
    # given
    values_metadata = {
        SERVED_MODEL: {"name": "Model 2", "reasoning_levels": ["low", "high"]}
    }

    # when
    marked_metadata = mark_discontinued_models(values_metadata, TRANSITIONS)

    # then
    assert marked_metadata == {
        SERVED_MODEL: {"name": "Model 2", "reasoning_levels": ["low", "high"]},
        RETIRED_MODEL: {
            "name": "model-1 (discontinued)",
            "reasoning_levels": ["low", "high"],
            "discontinued": True,
            "successor": SERVED_MODEL,
        },
    }
    assert RETIRED_MODEL not in values_metadata


def test_metadata_is_unchanged_when_no_model_is_discontinued() -> None:
    # given
    values_metadata = {SERVED_MODEL: {"name": "Model 2"}}

    # when
    marked_metadata = mark_discontinued_models(values_metadata, {})

    # then
    assert marked_metadata == values_metadata
