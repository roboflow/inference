"""Conflict checks for shared handler inputs."""

from roboflow_workflows.v2.engine.errors import MutationConflictError, format_step_path
from roboflow_workflows.v2.engine.plan import InputPort
from roboflow_workflows.v2.engine.reactions.plan import PlannedHandler, scoped_name


def check_shared_mutations(handler: PlannedHandler) -> None:
    """Reject mutating consumers of shared event payloads.

    Child boundaries preserve payload identity. Stop at block outputs, even
    those declaring a context source, because a block can return a fresh copy.

    Args:
        handler: Compiled handler with resolved input ownership.

    Raises:
        MutationConflictError: A declared mutator consumes a shared event field.
    """
    if handler.input_ownership != "shared" or not handler.bindings:
        return

    for step in handler.plan.steps:
        for binding in step.bindings:
            if binding.field not in step.spec.mutates:
                continue
            origin = handler.plan.origin(binding.source)
            if not isinstance(origin, InputPort) or origin.name not in handler.bindings:
                continue
            field = handler.bindings[origin.name]
            raise MutationConflictError(
                f"$handlers.{scoped_name(handler.path)} binds shared $event.{field} "
                f"to {origin.describe()}, but {format_step_path(step.path)} "
                f"declares an in-place mutation of {binding.field!r}. "
                "Use private input ownership or copy the value before mutation.",
                step_path=handler.path,
                field_path=("bindings", origin.name),
            )
