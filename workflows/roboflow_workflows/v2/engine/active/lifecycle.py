"""Dispatch alignment timeline changes while the operator stage is held."""

from typing import TYPE_CHECKING, Optional

from roboflow_workflows.v2.engine.errors import ActiveRunError, OperatorError
from roboflow_workflows.v2.engine.events import AlignmentLifecycle
from roboflow_workflows.v2.engine.pipelining.stages import RunAborted

if TYPE_CHECKING:
    from roboflow_workflows.v2.engine.operators import Operator
    from roboflow_workflows.v2.engine.plan import ExecutionObserver, PulseKey
    from roboflow_workflows.v2.engine.reactions.runtime import ReactionRuntime


def drain_alignment_events(
    instance: "Operator",
    *,
    operator: str,
    observer: "ExecutionObserver",
    reactions: Optional["ReactionRuntime"],
    pulse: Optional["PulseKey"],
) -> None:
    """Notify the observer and workflow in operator order, even without output.

    The scheduler already admitted this work. Waiting on external signal
    ingress here would deadlock a graph update waiting for this stage.

    Args:
        instance: Operator that just completed its lifecycle call.
        operator: Declared name used to verify the notification origin.
        observer: Run observer, including the pipeline serialization proxy.
        reactions: Active workflow reactions, if configured.
        pulse: Triggering input pulse, absent for timer and end notifications.
    """
    drain = getattr(instance, "drain_events", None)
    if drain is None:
        return

    for name, fields in drain():
        event = AlignmentLifecycle(event=name, **fields)
        if event.operator != operator:
            raise OperatorError(
                "Alignment notification names another operator", operator=operator
            )
        try:
            hook = getattr(observer, "on_alignment_lifecycle", None)
            if hook is not None:
                hook(operator=operator, event=event, pulse=pulse)
        except BaseException as error:
            raise ActiveRunError(
                f"on_alignment_lifecycle raised {type(error).__name__}: {error}",
                stage="observer",
                operator=operator,
            ) from error
        if reactions is not None:
            try:
                reactions.system(name, lifecycle=event, pulse=pulse)
            except RunAborted:
                raise
            except BaseException as error:
                raise ActiveRunError(
                    f"{name} raised {type(error).__name__}: {error}",
                    stage="handler",
                    operator=operator,
                ) from error
