"""Error types shared by the V2 execution engine.

The V2 runtime distinguishes three failure families:

* ``ContractError``: a data, block, catalogue or resource contract was
  violated. Raised by the data API (malformed batches, layouts or metadata),
  by block declarations, by the catalogue and when an execution session
  cannot provide or construct a block.
* ``WorkflowCompileError``: a workflow definition cannot be compiled.
* ``WorkflowExecutionError``: a compiled workflow failed while running. An
  active run reports its one terminal failure as ``ActiveRunError``.

A rejected graph update of a session raises a ``GraphUpdateError``, which is
a ``ContractError``. Using a closed session raises ``SessionClosedError``.

``InvocationBatchError`` is raised by implementations, not by the engine: a
``run_many`` method uses it to name the invocation that failed.

``ContractError`` is defined with the shared data contracts
(``roboflow_workflows.v2.data.errors``) and re-exported here.

Subclasses carry structured location data (step path, field path, index) in
addition to their message. The engine preserves an underlying exception as
``__cause__``. The three base classes accept a plain message, so older
callers that raise them with one string keep working.
"""

from typing import Any, Literal, Optional, Tuple

from roboflow_workflows.v2.data.errors import ContractError

StepPath = Tuple[str, ...]
"""Scope path of a step, e.g. ``("child", "scale")`` for a nested step."""

FieldPath = Tuple[Any, ...]
"""Field name followed by list positions or mapping keys inside that field."""


def format_step_path(step_path: StepPath) -> str:
    """Render a step path the way error messages and descriptions show it.

    Args:
        step_path: Scope path of a step.

    Returns:
        ``"$steps.child/scale"`` style text; ``"<workflow>"`` for an empty
        path; ``"$sources.camera"`` for a source's reserved path
        ``("$sources", "camera")`` and ``"$operators.pair"`` for an
        operator's ``("$operators", "pair")``.
    """
    if not step_path:
        return "<workflow>"
    if len(step_path) == 2 and step_path[0] in ("$sources", "$operators"):
        return f"{step_path[0]}.{step_path[1]}"

    rendered = "$steps." + "/".join(step_path)

    return rendered


class DeclarationError(ContractError):
    """A block class declares an invalid or inconsistent contract.

    Raised while the class body is being created, so invalid blocks fail at
    import time rather than during compilation or execution.

    Args:
        message: Human-readable explanation.
        block_class: Name of the offending class, when known.
    """

    def __init__(self, message: str, *, block_class: Optional[str] = None):
        prefix = f"Block class {block_class}: " if block_class else ""
        super().__init__(prefix + message)
        self.block_class = block_class


class CatalogueError(ContractError):
    """A catalogue cannot be built or queried (duplicates, unknown types)."""


class ResourceError(ContractError):
    """An execution session cannot provide a resource or construct a block.

    Args:
        message: Human-readable explanation.
        step_path: Step whose construction failed.
        block_type: Block type of that step.
        parameter: Constructor parameter involved, when relevant.
    """

    def __init__(
        self,
        message: str,
        *,
        step_path: StepPath = (),
        block_type: Optional[str] = None,
        parameter: Optional[str] = None,
    ):
        super().__init__(f"{format_step_path(step_path)}: {message}")
        self.step_path = step_path
        self.block_type = block_type
        self.parameter = parameter


class ResolvedParameterError(ContractError):
    """A resolved parameter value violates the block's ``Params`` declaration.

    Raised by ``BlockSpec.validate_resolved_arguments``; the executor wraps it
    into ``StepExecutionError`` with this error as the cause.

    Args:
        message: Human-readable explanation.
        field_path: Parameter name followed by list positions or dict keys;
            empty for a model-level validator failure.
    """

    def __init__(self, message: str, *, field_path: FieldPath = ()):
        super().__init__(message)
        self.field_path = field_path


class WorkflowCompileError(ValueError):
    """A V2 workflow definition could not be compiled.

    Args:
        message: Human-readable explanation.
        step_path: Step the problem belongs to; empty for workflow-level issues.
        field_path: Parameter name and position inside it, when relevant.
    """

    def __init__(
        self,
        message: str,
        *,
        step_path: StepPath = (),
        field_path: FieldPath = (),
    ):
        super().__init__(message)
        self.step_path = step_path
        self.field_path = field_path


class OperatorInputError(WorkflowCompileError):
    """An operator cannot plan one of its named inputs.

    Raised by an operator class's ``plan_ports``; ``field_path`` is
    ``(role, input)``, so the compiler can add the input's selector and the
    origin of ``axis_id`` without repeating the operator's rules.

    Args:
        message: Human-readable explanation.
        step_path: The operator's path, ``("$operators", name)``.
        role: ``input``, ``collect`` or ``hold``.
        input: Name of the input.
        axis_id: The offending axis of the input's layout, when one is.
    """

    def __init__(
        self,
        message: str,
        *,
        step_path: StepPath,
        role: str,
        input: str,
        axis_id: Optional[str] = None,
    ):
        super().__init__(message, step_path=step_path, field_path=(role, input))
        self.role = role
        self.input = input
        self.axis_id = axis_id


class ParamsValidationError(WorkflowCompileError):
    """Step parameters do not satisfy the block's ``Params`` model."""


class SelectorError(WorkflowCompileError):
    """A selector is malformed, unknown or used where it is not allowed."""


class UnknownBlockError(WorkflowCompileError):
    """A step names a block type the catalogue does not contain."""


class EngineCompatibilityError(UnknownBlockError):
    """A discovered declaration excludes the installed engine version."""

    def __init__(
        self, *, category: str, identity: str, reason: str, step_path: StepPath
    ):
        super().__init__(
            f"{format_step_path(step_path)} uses unavailable {category} "
            f"{identity!r}. {reason}",
            step_path=step_path,
        )
        self.category = category
        self.identity = identity


class KindMismatchError(WorkflowCompileError):
    """A bound value's kinds are incompatible with the consuming field."""


class LineageError(WorkflowCompileError):
    """Bound values or control decisions do not share a compatible lineage."""


class CycleError(WorkflowCompileError):
    """Step dependencies or nested workflow references form a cycle."""


class NestedWorkflowError(WorkflowCompileError):
    """A nested workflow cannot be composed (bindings, outputs, limits)."""


class MutationConflictError(WorkflowCompileError):
    """Declared in-place mutations conflict under strict mutation handling."""


class DemandError(WorkflowCompileError):
    """Requested outputs name nothing the definition declares, or a recorded group partially."""


class ControlDefinitionError(WorkflowCompileError):
    """A root ``controls`` declaration is malformed or targets what cannot be controlled.

    Raised for an unknown control type or key, a member that is not a block
    step of the main flow, a reader of a controlled output that is neither
    listed nor ``prunable``, a state policy a member cannot honour, or a
    control that would change a recording's static schema or settings.
    """


class WorkflowExecutionError(RuntimeError):
    """A compiled V2 workflow failed during execution."""


class StepExecutionError(WorkflowExecutionError):
    """A block raised, or returned a result that violates its declaration.

    Args:
        message: Human-readable explanation.
        step_path: Failing step.
        block_type: Block type of that step.
        index: Logical invocation index; ``None`` for a vectorized call.
        phase: Phase that failed, when the failure happened in one, in
            either execution mode.
    """

    def __init__(
        self,
        message: str,
        *,
        step_path: StepPath,
        block_type: str,
        index: Optional[Tuple[int, ...]] = None,
        phase: Optional[str] = None,
    ):
        location = format_step_path(step_path)
        if index is not None:
            location = f"{location} at index {list(index)}"
        super().__init__(f"{location} ({block_type}): {message}")
        self.step_path = step_path
        self.block_type = block_type
        self.index = index
        self.phase = phase


class InvocationBatchError(Exception):
    """Attributes a ``run_many`` failure to one of its invocations.

    An implementation raises it from the row's original exception, e.g.
    ``raise InvocationBatchError(position) from error``. The engine fails the
    step at that row's logical index with the original exception as the
    cause. A position outside the call's invocations, or this error raised
    from ``run``, fails the whole call instead.

    Args:
        position: Position in the ``invocations`` sequence, from 0.

    Raises:
        ContractError: When ``position`` is not a non-negative int (a bool
            is rejected).
    """

    def __init__(self, position: int):
        if not _is_invocation_position(position):
            raise ContractError(
                f"InvocationBatchError position must be a non-negative int, got "
                f"{position!r}"
            )
        super().__init__(f"run_many invocation at position {position} failed")
        self.position = position


def _is_invocation_position(position: Any, *, size: Optional[int] = None) -> bool:
    """Whether ``position`` is a valid ``InvocationBatchError`` position.

    Args:
        position: Candidate position.
        size: Number of invocations of the call; ``None`` skips the upper bound.

    Returns:
        ``True`` for a non-bool int at least 0 and, with ``size``, below it.
    """
    valid = (
        isinstance(position, int)
        and not isinstance(position, bool)
        and position >= 0
        and (size is None or position < size)
    )

    return valid


class WorkflowInputError(WorkflowExecutionError):
    """Workflow inputs failed preparation, validation or deserialization."""


class OperatorError(WorkflowExecutionError):
    """An operator cannot process what it received, or exceeds its bounds.

    The active runtime reports it as ``ActiveRunError`` with stage
    ``operator`` and the operator's name.

    Args:
        message: Human-readable explanation.
        operator: Declared operator name.
        input: Operator input involved, when any.
    """

    def __init__(self, message: str, *, operator: str, input: Optional[str] = None):
        location = f"$operators.{operator}"
        if input is not None:
            location = f"{location} input {input!r}"
        super().__init__(f"{location}: {message}")
        self.operator = operator
        self.input = input


ActiveRunStage = Literal[
    "start",
    "open",
    "read",
    "emission",
    "step",
    "handler",
    "observer",
    "operator",
    "close",
    "recording",
    "engine",
    "finalize",
]


class ActiveRunError(WorkflowExecutionError):
    """An active run failed; the one terminal error of that run.

    The first failure of a run becomes its ``ActiveRunError`` and keeps the
    original exception as ``__cause__``. Errors raised while the run cleans
    up after that failure (for example a source ``close`` that also raises)
    are appended to ``suppressed`` so they never disappear.

    Args:
        message: Human-readable explanation.
        stage: Where the run failed: ``start`` (validation or construction
            before acquisition), ``open``, ``read``, ``emission`` (an
            emission violating the source's declaration), ``step``,
            ``handler``, ``observer`` (a session observer callback raised),
            ``operator`` (an operator rejected its arrivals, exceeded a bound
            or failed to finish or close), ``close``, ``recording`` (the
            engine could not record a group or finalize its recording),
            ``engine`` (driver defect) or ``finalize`` (resource release).
        source: Declared name of the source involved, when any.
        pulse: Sequence number of the pulse involved, when any: a pulse of
            ``source`` when it is set, otherwise of ``operator``.
        group: Output group whose handler failed, when any.
        step_path: Failing step, when a step failed.
        operator: Declared operator involved, when any: the operator whose
            own code failed (stage ``operator``) or whose emitted pulse was
            being processed.
        phase: Phase of the failing step, when a phase failed.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: ActiveRunStage,
        source: Optional[str] = None,
        pulse: Optional[int] = None,
        group: Optional[str] = None,
        step_path: Optional[StepPath] = None,
        operator: Optional[str] = None,
        phase: Optional[str] = None,
    ):
        where = [f"stage {stage}"]
        if source is not None:
            where.append(f"source {source!r}")
        if operator is not None:
            where.append(f"operator {operator!r}")
        if pulse is not None:
            where.append(f"pulse {pulse}")
        if group is not None:
            where.append(f"group {group!r}")
        if step_path is not None:
            where.append(format_step_path(step_path))
        if phase is not None:
            where.append(f"phase {phase!r}")
        super().__init__(f"Active run failed ({', '.join(where)}): {message}")
        self.stage = stage
        self.source = source
        self.pulse = pulse
        self.group = group
        self.step_path = step_path
        self.operator = operator
        self.phase = phase
        self.suppressed: Tuple[BaseException, ...] = ()


class EventEmissionError(ContractError):
    """A block emitted an event the engine cannot accept.

    Raised for an undeclared event, a missing or foreign ``at`` index, an
    emission outside an engine call, a field value without a supported
    ownership snapshot, or an emission after the run's reactions closed or
    were cancelled. Missing, unknown or ill-kinded fields raise
    ``events.EventPayloadError`` instead.
    """


class ControlError(ContractError):
    """A runtime control update was rejected; no part of it was applied.

    Raised by ``ControlPanel.update`` for an unknown control name, a value of
    the wrong type or kind, or an update that would need a new compiled plan
    (an implementation, quality or graph change). The current snapshot and
    every admitted pulse are unaffected.
    """


class SessionClosedError(ContractError):
    """The session was closed, so it no longer runs or changes its graph.

    ``close`` released the services the session owns. Create a new session.
    """


class GraphUpdateError(ContractError):
    """A graph update of a session was rejected before its commit point.

    The session keeps its current plan, block instances, state and resources.
    Instances an update constructed for new steps are dropped; effects of
    their constructors and factories are not undone.
    """


class IncompatibleUpdateError(GraphUpdateError):
    """The new plan cannot reuse the session's current graph.

    Args:
        message: Summary of the breaking changes.
        diff: The ``updates.PlanDiff`` naming every change and its reason.
        assessment: The ``updates.UpdateAssessment`` of a refused reset,
            with the session's own reasons; ``None`` for a preserving update.
    """

    def __init__(self, message: str, *, diff: Any = None, assessment: Any = None):
        super().__init__(message)
        self.diff = diff
        self.assessment = assessment


class UpdateConflictError(GraphUpdateError):
    """A prepared update no longer applies to its session.

    Raised when the candidate belongs to another session, was already applied
    or discarded, or was prepared from a graph version the session has since
    left, and when another reset of the session is being prepared.
    """


class SessionBusyError(GraphUpdateError):
    """The session is executing, so its graph cannot change now.

    A direct run, an open passive pipeline or an unfinished active run uses
    the current block instances. Wait for them to finish, then update the
    idle session, or update the active run itself (``ActiveRun.apply_update``).
    """


class UpdateTimeoutError(GraphUpdateError):
    """An active run's update did not complete within the timeout.

    Either the run did not reach its update boundary in time, or a lock of
    the commit (the session, its run registry, the candidate, the control
    panel or the run) was not free in time; a control write with a slow
    custom kind codec holds the panel, for example. The pause was abandoned:
    the run continues with its current graph, no admitted work was lost and
    the candidate stays prepared, so the update can be tried again. Discard
    the candidate when giving up.
    """


class ReactionError(WorkflowExecutionError):
    """A synchronous event handler failed while handling an emitted event.

    Raised out of ``emit()`` on the emitting thread. Effects the handler
    already performed are not rolled back. Unless the block catches it, the
    emitting step fails with this error as its cause.

    Args:
        message: Human-readable explanation.
        emitter: Step path of the emitting step.
        event: Name of the emitted event.
        handler: Selector of the failing handler, e.g. ``$handlers.notify``.
        step_path: Failing step inside the handler workflow, when a step failed.
    """

    def __init__(
        self,
        message: str,
        *,
        emitter: StepPath,
        event: str,
        handler: str,
        step_path: Optional[StepPath] = None,
    ):
        where = f"{format_step_path(emitter)} event {event!r} -> {handler}"
        if step_path is not None:
            where = f"{where} at {format_step_path(step_path)}"
        super().__init__(f"{where}: {message}")
        self.emitter = emitter
        self.event = event
        self.handler = handler
        self.step_path = step_path


class ReactionCycleError(ReactionError):
    """A handler was re-entered on the thread already running it.

    Compilation rejects declared event cycles; this guards the runtime
    against an emission chain that would otherwise deadlock or reenter the
    handler's block instances.
    """
