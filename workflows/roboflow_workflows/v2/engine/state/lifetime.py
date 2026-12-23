"""Ownership of private step state and the portable invocation namespace."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import replace

from roboflow_workflows.v2.engine.context import get_execution_context
from roboflow_workflows.v2.engine.errors import (
    ContractError,
    ResourceError,
    WorkflowCompileError,
)
from roboflow_workflows.v2.engine.events import ProcessingLifecycle
from roboflow_workflows.v2.engine.state.local import ProcessingState
from roboflow_workflows.v2.engine.processing import StateLifetime, StateStorage


def _diagnostic(path, reason, source_id):
    context = get_execution_context()
    scope = context.call_scope
    if scope is not None:
        scope.processing_event(ProcessingLifecycle("/".join(path), reason, source_id))


class Ownership:
    """Bind step-private storage to a session or to a passive submission.

    Args:
        session: Owner of the compiled steps and portable service.
        lifetime: Requested policy. Active runs own state across pulses.
        prefix: Parent handler path for persistent record isolation.
    """

    def __init__(self, session, lifetime, prefix=()):
        policy = StateLifetime(lifetime)
        if session.plan.is_active and policy is StateLifetime.INVOCATION:
            raise ContractError("Active sources require session state across pulses")
        self.lifetime = policy
        self.prefix = prefix
        self.temporary = (
            not session.plan.is_active and policy is not StateLifetime.SESSION
        )
        self.service = session.managed_state
        self.owned = session.owned_state is not None
        self.failure = session.plan.options.on_storage_failure
        self._binding = ContextVar("workflow_processing", default=None)
        self._session = None if self.temporary else self._create()

    def _create(self):
        return ProcessingState(
            self.service,
            on_storage_failure=self.failure,
            diagnostic=_diagnostic,
            prefix=self.prefix,
        )

    @property
    def current(self):
        """Return the private store for this execution."""
        owner = self._session if not self.temporary else self._binding.get()
        if owner is None:
            raise ContractError("No current state lifetime for this invocation")

        return owner

    @contextmanager
    def invocation(self, session):
        """Keep synchronous handlers in the submitting run's ownership tree."""
        if not self.temporary:
            yield
            return

        with ExitStack() as cleanup:
            if self.owned:
                cleanup.enter_context(self.service.invocation())
            owner = self._create()
            cleanup.callback(owner.close)
            token = self._binding.set(owner)
            cleanup.callback(self._binding.reset, token)
            for child in session.handler_sessions.values():
                if child._ownership is not None:
                    cleanup.enter_context(child._ownership.invocation(child))
            yield

    def close(self):
        """Release retained private objects after all executions drain."""
        if self._session is not None:
            self._session.close()


def effective_plan(plan, owned):
    """Resolve an absent host backend before constructing steps or handlers.

    A caller-supplied service can serve persistent state. An engine-owned
    service is ephemeral, so a preference list allowing local state must be
    resolved again against native implementations. Keep the compiled plan
    untouched for callers creating other sessions with different resources.
    """
    if owned is None:
        return plan

    reactions = plan.reactions
    handlers = []
    for handler in reactions.handlers:
        child = effective_plan(handler.plan, owned)
        handlers.append(
            handler if child is handler.plan else replace(handler, plan=child)
        )
    if any(old is not new for old, new in zip(reactions.handlers, handlers)):
        reactions = replace(reactions, handlers=tuple(handlers))

    first = next(
        (
            step
            for step in plan.steps
            if step.selected.state_storage is StateStorage.PERSISTENT
        ),
        None,
    )
    if first is None:
        return (
            plan if reactions is plan.reactions else replace(plan, reactions=reactions)
        )

    requested = plan.options.state_storage
    preferences = requested if isinstance(requested, tuple) else (requested,)
    if StateStorage.AUTO not in preferences and StateStorage.NATIVE not in preferences:
        raise _backend_required(first)

    options = replace(plan.options, state_storage=StateStorage.NATIVE)
    steps = tuple(
        _native_step(step, options) if step.spec.state_partition is not None else step
        for step in plan.steps
    )
    effective = replace(plan, steps=steps, options=options, reactions=reactions)
    if plan.controls.controls:
        from roboflow_workflows.v2.engine.compilation.controls import _state_class

        for control in plan.controls.controls.values():
            for path, state_class in control.state_classes.items():
                if _state_class(effective.step(path)) != state_class:
                    raise _backend_required(
                        plan.step(path),
                        "native implementation changes control reset behavior",
                    )
    return effective


def _native_step(step, options):
    from roboflow_workflows.v2.engine.plan import step_execution
    from roboflow_workflows.v2.engine.targets import select_implementation

    try:
        choice = select_implementation(
            step.spec,
            target=options.target,
            step_path=step.path,
            quality_request=step.implementation.request,
            strict_execution=step.implementation.strict_execution,
            state_storage=options.state_storage,
            on_storage_failure=options.on_storage_failure,
        )
        return replace(
            step,
            implementation=choice,
            execution=step_execution(choice.spec, options=options),
        )
    except (WorkflowCompileError, ContractError) as error:
        raise _backend_required(step, str(error)) from error


def _backend_required(step, reason=""):
    message = f"{step.block_type} needs an explicit managed_state backend for persistent storage"
    if reason:
        message += f". Native fallback unavailable: {reason}"
    return ResourceError(
        message,
        step_path=step.path,
        block_type=step.block_type,
        parameter="managed_state",
    )
