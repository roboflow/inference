"""Executor of compiled V2 plans: one run, steps in plan order.

``ExecutionSession.run`` and ``RunResult.rows`` delegate here::

    run_session(session, inputs=...)
        prepare_inputs            defaults, V1 input forms, broadcasting, codecs
        execute_steps             plan order, one step at a time (steps.py);
                                  a pipelined run with a team: by dependencies
        build_result              one entry per selected port (outputs.py)

    build_rows(result, serialize=...)   V1-shaped rows (outputs.py)

A passive pipeline (``pipelining.passive``) prepares inputs when a caller
submits them and executes each submission with ``run_prepared`` on one of its
workers. The algorithm is the same; the run's ``Coordination`` and ``Ticket``
make its steps take their turn at shared stages, so different runs may be at
different steps at once. With ``max_workflow_parallelism`` above 1, the
worker's team runs independent steps of one submission at once. Serially,
``SERIAL`` gates nothing.

A plan with event handlers or state machines runs them through the
session's reaction runtime (``reactions.runtime``): passive runs support
synchronous handlers only. A handler's own plan runs with ``run_handler``,
serially on the calling thread, carrying the handled event as the run's cause
and origin, its handler identity (for ``state_machine_set`` steps) and the
parent's reaction runtime. Events of the handler plan's own steps reach no
subscriber.

The session reuses block instances. Passive runs have fresh engine-owned
state unless the caller requests session continuity. Block and phase calls must
return ready results before dependent steps can execute.
"""

import uuid
from contextlib import nullcontext
from typing import Any, Callable, Dict, Mapping, Optional

from roboflow_workflows.v2.engine.context import use_pulse_run_id
from roboflow_workflows.v2.engine.controls import ControlSnapshot
from roboflow_workflows.v2.engine.errors import StepPath
from roboflow_workflows.v2.engine.execution.entries import Entry
from roboflow_workflows.v2.engine.execution.inputs import prepare_inputs
from roboflow_workflows.v2.engine.execution.outputs import (
    build_result,
    build_rows,
)
from roboflow_workflows.v2.engine.execution.steps import (
    RunState,
    execute_steps,
)
from roboflow_workflows.v2.engine.pipelining.stages import (
    SERIAL,
    Coordination,
    RunAborted,
    Ticket,
)
from roboflow_workflows.v2.engine.plan import ExecutionSession, RunResult
from roboflow_workflows.v2.engine.reactions.dispatch import (
    EventCause,
    Reactions,
)
from roboflow_workflows.v2.engine.reactions.runtime import (
    session_reactions,
)

__all__ = ["build_rows", "run_handler", "run_prepared", "run_session"]


def run_session(session: ExecutionSession, *, inputs: Mapping[str, Any]) -> RunResult:
    """Execute a session's plan once.

    Args:
        session: Session holding the plan and its block instances.
        inputs: Workflow input values by name. The mapping is not modified.

    Returns:
        The run result.

    Raises:
        WorkflowInputError: When inputs are invalid.
        StepExecutionError: When a step fails; the session's error handler and
            observer are notified first.
    """
    # The snapshot is taken once, here: inputs and every step of the run use it.
    controls = session.controls.current
    result = _run(
        session,
        entries=lambda: prepare_inputs(session.plan, inputs, controls=controls),
        coordination=SERIAL,
        ticket=None,
        aborted=None,
        controls=controls,
    )

    return result


def run_prepared(
    session: ExecutionSession,
    *,
    entries: Dict[str, Entry],
    coordination: Coordination,
    ticket: Ticket,
    aborted: Callable[[], Exception],
    controls: ControlSnapshot,
) -> RunResult:
    """Execute a session's plan once as one turn-taking run of a pipeline.

    Args:
        session: Session holding the plan and its block instances.
        entries: Inputs already validated by ``prepare_inputs``; owned by
            this run.
        coordination: The pipeline's coordination: stage gates and the
            serialized observer and error handler.
        ticket: This run's place in the order of every stage.
        aborted: Builds the error reported to the observer and raised when
            the coordination aborts this run before it completes.
        controls: Control snapshot taken when the run was submitted; the
            run's controlled inputs in ``entries`` were prepared from it.

    Returns:
        The run result.

    Raises:
        StepExecutionError: When a step fails; the error handler and the
            observer are notified first.
        Exception: The error built by ``aborted`` when the run stops at a
            stage because the coordination aborted.
    """
    result = _run(
        session,
        entries=lambda: entries,
        coordination=coordination,
        ticket=ticket,
        aborted=aborted,
        controls=controls,
    )

    return result


def run_handler(
    session: ExecutionSession,
    *,
    inputs: Mapping[str, Any],
    cause: EventCause,
    handler: StepPath,
    reactions: Reactions,
) -> RunResult:
    """Execute a handler plan once for one event (reaction runtime only).

    The caller guarantees that one event at a time runs on the session.

    Args:
        session: Persistent session of the handler plan.
        inputs: Handler inputs, each an ``InputValue`` carrying the event's
            source and temporal context.
        cause: The handled event; calls read it as ``execution_context.cause``
            and fall back to its contexts when their arguments carry none.
        handler: Path of the handler in the parent plan.
        reactions: The parent's reaction runtime, used by machine setters.

    Returns:
        The handler run's result.

    Raises:
        WorkflowInputError: When inputs are invalid.
        StepExecutionError: When a handler step fails.
    """
    # Like ``run_session``: the handler run takes its session's snapshot once.
    controls = session.controls.current
    result = _run(
        session,
        entries=lambda: prepare_inputs(session.plan, inputs, controls=controls),
        coordination=SERIAL,
        ticket=None,
        aborted=None,
        controls=controls,
        cause=cause,
        handler=handler,
        reactions=reactions,
    )

    return result


def _run(
    session: ExecutionSession,
    *,
    entries: Callable[[], Dict[str, Entry]],
    coordination: Coordination,
    ticket: Optional[Ticket],
    aborted: Optional[Callable[[], Exception]],
    controls: ControlSnapshot,
    cause: Optional[EventCause] = None,
    handler: Optional[StepPath] = None,
    reactions: Optional[Reactions] = None,
) -> RunResult:
    if handler is None:
        reactions = session_reactions(session)
    run_id = uuid.uuid4().hex
    observer = coordination.observer(session)
    ownership = session._ownership
    lifetime = (
        ownership.invocation(session)
        if handler is None and ownership is not None and ownership.temporary
        else nullcontext()
    )
    with use_pulse_run_id(run_id), lifetime:
        observer.on_run_started(session_id=session.session_id, run_id=run_id)
        try:
            run = RunState(
                session=session,
                run_id=run_id,
                inputs=entries(),
                coordination=coordination,
                ticket=ticket,
                reactions=reactions,
                cause=cause,
                handler=handler,
                origin=None if cause is None else (cause.sample, cause.temporal),
                controls=controls,
            )
            run.record("run_started", run_id=run_id, session_id=session.session_id)
            if not session.plan.controls.is_empty:
                run.record("controls", **controls.view().describe())
            if session.plan.passive_history:
                # Imported here: the driver reuses active.execution, which
                # imports this package.
                from roboflow_workflows.v2.engine.execution.passive_history import (
                    execute_history,
                )

                execute_history(run)
            else:
                execute_steps(run, session.plan.schedule())
            result = build_result(run)
        except RunAborted:
            if aborted is None:
                raise
            error = aborted()
            observer.on_run_finished(run_id=run_id, result=None, error=error)
            raise error from None
        except Exception as error:
            observer.on_run_finished(run_id=run_id, result=None, error=error)
            raise

        observer.on_run_finished(run_id=run_id, result=result, error=None)

    return result
