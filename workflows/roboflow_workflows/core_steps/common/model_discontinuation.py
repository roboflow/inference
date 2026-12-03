"""Handling of third-party models a provider no longer serves.

A block that calls third-party models keeps a table of retired models next to
its model list: ``{"<retired model>": ModelTransition(successor="<model>")}``.
The retired value stays valid in saved workflows, and the block's
``on_selected_model_discontinuation`` field decides what happens to it.

This module holds the mechanism. Each block holds its own table and, where a
successor rejects a setting the retired model accepted, its own
``adapt_parameters`` functions.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from roboflow_workflows._compat_names import get_logger

logger = get_logger(__name__)

SUBSTITUTE_WITH_SUCCESSOR = "substitute_with_successor"
RAISE_ERROR = "raise_error"

MODEL_DISCONTINUATION_POLICIES_METADATA = {
    SUBSTITUTE_WITH_SUCCESSOR: {
        "name": "Substitute with successor",
        "description": "Run the model that replaced it, adjusting settings it does not accept",
    },
    RAISE_ERROR: {
        "name": "Raise error",
        "description": "Fail the step, so the model never changes without your decision",
    },
}

MODEL_FIELD_DISCONTINUATION_NOTE = (
    "A model the provider discontinues later stays accepted - see "
    "`on_selected_model_discontinuation`."
)

_WARNINGS_EMITTED: Set[Tuple[str, str, str, str]] = set()


class ModelDiscontinuationError(ValueError):
    """Raised when a discontinued model cannot be run on its successor.

    Subclasses ``ValueError`` so that pydantic reports it as a
    ``ValidationError`` when a manifest validator raises it.
    """


@dataclass(frozen=True)
class ModelTransition:
    """What replaces a discontinued model.

    Attributes:
        successor: Model the block serves today. Never another discontinued
            model: transitions are not chained.
        adapt_parameters: Optional function for a successor that rejects a
            setting the retired model accepted. It receives the settings whose
            values are known (selectors are left out) and returns them changed,
            or raises ``ModelDiscontinuationError`` when they cannot be adapted.
    """

    successor: str
    adapt_parameters: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None


def apply_model_transition(
    model: Any,
    parameters: Dict[str, Any],
    *,
    transitions: Dict[str, ModelTransition],
    policy: str,
    provider_name: str,
) -> Tuple[Any, Dict[str, Any]]:
    """Return the model to call and the settings to call it with.

    A model absent from ``transitions`` is returned unchanged with its
    settings. So is a selector, or any other value that is not a known
    discontinued model.

    Args:
        model: Value of the block's model field.
        parameters: Settings whose accepted values depend on the model, by
            field name. Selector values are passed through untouched.
        transitions: The block's table of discontinued models.
        policy: Value of ``on_selected_model_discontinuation``.
        provider_name: Provider named in messages, e.g. ``OpenAI``.

    Returns:
        Tuple of the model to call and the settings to call it with.

    Raises:
        ModelDiscontinuationError: If the model is discontinued and ``policy``
            is ``raise_error``, or its settings cannot be adapted.
    """
    if not _is_discontinued(model, transitions=transitions):
        return model, parameters

    transition = transitions[model]
    if policy == RAISE_ERROR:
        raise ModelDiscontinuationError(
            f"Model `{model}` was discontinued by {provider_name}. Select another "
            f"model (its successor is `{transition.successor}`) or set "
            f"`on_selected_model_discontinuation` to `{SUBSTITUTE_WITH_SUCCESSOR}`."
        )

    known_parameters = {
        name: value for name, value in parameters.items() if not _is_selector(value)
    }
    adapted_parameters = known_parameters
    if transition.adapt_parameters is not None:
        adapted_parameters = transition.adapt_parameters(dict(known_parameters))
    _warn_once(
        model,
        transition.successor,
        provider_name=provider_name,
        before=known_parameters,
        after=adapted_parameters,
    )
    transitioned_parameters = {**parameters, **adapted_parameters}

    return transition.successor, transitioned_parameters


def resolve_selector_fed_model(
    model: str,
    *,
    transitions: Dict[str, ModelTransition],
    policy: str,
) -> Optional[str]:
    """Name the model a value delivered by a selector will run on.

    Meant for the ``model_id_resolver`` of a block's dependent resource. A
    resolver sees only the model value, never the step's other settings, so
    ``adapt_parameters`` is not consulted: other settings may come from
    selectors that have no value yet. A transition that later refuses the step
    is therefore still reported as its successor.

    Args:
        model: Value substituted for the block's model field.
        transitions: The block's table of discontinued models.
        policy: Value of ``on_selected_model_discontinuation``.

    Returns:
        ``model`` when it is not discontinued, its successor under
        ``substitute_with_successor``, and ``None`` under ``raise_error``:
        the step fails before any request, so no model is used.
    """
    if not _is_discontinued(model, transitions=transitions):
        return model

    if policy == RAISE_ERROR:
        return None

    return transitions[model].successor


def list_selectable_models(
    served_models: Sequence[str],
    transitions: Dict[str, ModelTransition],
) -> List[str]:
    """List the values a block's model field accepts.

    Args:
        served_models: Models the block offers today.
        transitions: The block's table of discontinued models.

    Returns:
        Served models followed by discontinued ones, which stay valid so that
        saved workflows keep compiling.
    """
    selectable_models = [*served_models, *transitions]

    return selectable_models


def mark_discontinued_models(
    values_metadata: Dict[str, dict],
    transitions: Dict[str, ModelTransition],
) -> Dict[str, dict]:
    """Add discontinued models to a model field's drop-down metadata.

    Args:
        values_metadata: Metadata of the served models, by model.
        transitions: The block's table of discontinued models.

    Returns:
        A copy of ``values_metadata`` with one entry per discontinued model. It
        carries the successor's metadata plus ``"discontinued": True`` and
        ``"successor"``, so the UI can hide or mark it.
    """
    discontinued_models_metadata = {
        model: {
            **values_metadata.get(transition.successor, {}),
            "name": f"{model} (discontinued)",
            "discontinued": True,
            "successor": transition.successor,
        }
        for model, transition in transitions.items()
    }
    marked_metadata = {**values_metadata, **discontinued_models_metadata}

    return marked_metadata


def _is_discontinued(model: Any, *, transitions: Dict[str, ModelTransition]) -> bool:
    # A selector can deliver any value, a list or a dict included; only a
    # string can name a model.
    return isinstance(model, str) and model in transitions


def _is_selector(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("$")


def _warn_once(
    model: str,
    successor: str,
    *,
    provider_name: str,
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> None:
    changes = ", ".join(
        f"{name} {after[name]!r} instead of {value!r}"
        for name, value in before.items()
        if name in after and after[name] != value
    )
    warning_key = (provider_name, model, successor, changes)
    if warning_key in _WARNINGS_EMITTED:
        return

    _WARNINGS_EMITTED.add(warning_key)
    logger.warning(
        "Model %s was discontinued by %s; running its successor %s%s.",
        model,
        provider_name,
        successor,
        f" with {changes}" if changes else "",
    )
