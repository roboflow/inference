"""Sequential execution of one planned step.

    domain    every index of P known to a varying element/group binding's
              source (filtered ones included); without such bindings, every
              index known to the gating controllers at P; () at P == ().
              A position only an absent group would supply is never invoked
    gates     at i, every controller must have selected this step's target at
              i[:len(controller axes)] (conjunction; empty selection denies)
    leaves    one value per binding (arguments.resolve_leaf); default blocks
              skip unavailable or None values, accepts_empty blocks do not
    validate  each admitted logical invocation with
              BlockSpec.validate_resolved_arguments, before
              batch packaging and before any call of the step
    call      per invocation, or once for a batch-delivering step, inside an
              ExecutionContext with the run id and the call's indices: the
              selected implementation's run(), or for execution "phases"
              run_phases over its graph with the same arguments; a phase
              failure names the phase in both modes. A coalescing step
              (PlannedStep.coalesces_invocations) makes one batched
              run_many(invocations=...) call with every admitted row's run()
              arguments, none when nothing is admitted; its result splits
              per row after readiness, and InvocationBatchError(position)
              names a failing row. Observers get one on_invocation per row
    stages    in a pipelined run each call takes the pulse's turn at the
              step's stages (pipelining.stages): one per phase when the
              implementation allows phase_overlap, else one for the whole
              call including readiness; serially nothing waits
    ready     check each call for deferred values, including payloads of
              Selected and Selection
    record    one Entry per output (or the controller's decisions), keeping
              skipped and denied indices as filtered positions; a
              ``selected`` output resolves Selected/Selection to the chosen
              members' payloads, and member policies take their contexts
    demand    every call learns the step's wanted outputs (plan.demand) in
              its ExecutionContext; ``self.wants(name)`` answers from them
              and records the question. A result may leave out exactly the
              outputs the call asked about and was told nobody wants; such
              an output gets no entry (nobody reads it) and is traced as
              omitted. Any other missing key is still an error

Skipped invocations, denied ones included, run zero times and produce no
placeholder values: their positions are filtered in every output.

``execute_steps`` runs the steps of one run: in plan order, or, for a
pipelined run on a worker that leads a team (``max_workflow_parallelism``
above 1), on the team in dependency order (pipelining.teams). A skipped or
omitted step still settles: its successors become ready like after a call.
"""

import copy
import dataclasses
import logging
import threading
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    FrozenSet,
    Iterator,
    List,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
)

from roboflow_workflows.v2.engine import recovery as _recovery
from roboflow_workflows.v2.data.batch import (
    Batch,
    EntryMetadata,
    Index,
    SampleContext,
    TemporalContext,
)
from roboflow_workflows.v2.data.readiness import require_ready
from roboflow_workflows.v2.engine.context import (
    ExecutionContext,
    answer_wants,
    use_execution_context,
)
from roboflow_workflows.v2.engine.controls import (
    ControlSnapshot,
    ControlView,
    StepActivity,
)
from roboflow_workflows.v2.engine.declaration import (
    MEMBER_POLICIES,
    SAME_PAYLOAD,
    Select,
    Selected,
    Selection,
)
from roboflow_workflows.v2.engine.errors import (
    ContractError,
    InvocationBatchError,
    StepExecutionError,
    StepPath,
    format_step_path,
    _is_invocation_position,
)
from roboflow_workflows.v2.engine.execution.arguments import (
    Leaf,
    arguments_for,
    batch_values,
    has_group,
    resolve_leaf,
    skip_reason,
    validation_arguments,
)
from roboflow_workflows.v2.engine.execution.entries import (
    Entry,
    common_or_none,
    scalar_entry,
)
from roboflow_workflows.v2.engine.execution.inputs import (
    check_kinds,
    check_payload,
    decode_payload,
    kinds_named,
)
from roboflow_workflows.v2.engine.phases import PhaseFailure, run_phases
from roboflow_workflows.v2.engine.pipelining.stages import (
    SERIAL,
    WHOLE_CALL,
    Coordination,
    RunAborted,
    StepStages,
    Ticket,
    gates_each_phase,
    step_stage_units,
)
from roboflow_workflows.v2.engine.pipelining.teams import team_for
from roboflow_workflows.v2.engine.plan import (
    NULL_OBSERVER,
    ChildInputPort,
    ChildOutputPort,
    CompiledWorkflow,
    Constant,
    ErrorHandler,
    ExecutionObserver,
    ExecutionSession,
    Gate,
    InputPort,
    PlannedOutput,
    PlannedStep,
    PulseKey,
    Source,
    SourcePort,
    StepSchedule,
)
from roboflow_workflows.v2.engine.reactions.dispatch import (
    EventCause,
    Reactions,
    emit_event,
    has_subscribers,
)


@dataclass
class RunState:
    """Mutable state of one run: entries by source, decisions and trace.

    A passive run holds the workflow inputs; a pulse of an active run holds
    the static inputs and the emitted source ports of that pulse.

    Args:
        session: Session whose block instances run.
        run_id: Identity of the run; for a pulse, ``PulseKey.run_id``.
        inputs: Workflow input entries by name.
        pulse: Identity of the pulse; ``None`` for a passive run.
        ports: Entries of every declared port of the pulse's source, the
            omitted ones terminally absent; empty for a passive run.
        causes: Upstream pulses whose arrivals produced this operator
            emission, in contribution order; empty for source pulses and
            passive runs.
        coordination: How this run shares stages and callbacks with other
            runs; ``SERIAL`` unless the run is pipelined.
        ticket: The run's place in the per-domain stage order; required
            by a pipelined coordination, ``None`` serially.
        reactions: Reaction runtime receiving the run's emitted events;
            ``None`` when the plan has no handlers or transitions. In a
            handler run, the parent run's runtime (machine setters only).
        cause: The event a handler run handles; ``None`` otherwise.
        handler: Path of the handler whose plan this run executes; ``None``
            in the main flow. Its steps' own events reach no subscriber, so
            a handler step never matches a main-flow step of the same name.
        origin: Source and temporal context of the run's origin (the source
            pulse, or the handled event), used by a call whose arguments
            carry none; ``None`` when the run has no single origin.
        controls: The immutable control snapshot this whole run uses: which
            steps are omitted, which outputs are wanted, which result fields
            are omitted and the controlled input values (``controls``).
            ``None`` for a hand-built run, which controls nothing.
        silent_operators: Passive history operators that emitted no pulse
            in this run, so their whole domain is unavailable; empty
            otherwise.

    Workers of a team may execute independent steps of one run at once.
    Each step writes only its own ``outputs``/``decisions`` keys, and its
    readers start after it settled. The lazy entries (``constants``,
    ``child_inputs``, ``child_outputs``) are filled once, under a lock taken
    only on a miss, so concurrent first readers share one entry.
    """

    session: ExecutionSession
    run_id: str
    inputs: Dict[str, Entry]
    pulse: Optional[PulseKey] = None
    ports: Dict[SourcePort, Entry] = field(default_factory=dict)
    causes: Tuple[PulseKey, ...] = ()
    coordination: Coordination = SERIAL
    ticket: Optional[Ticket] = None
    reactions: Optional[Reactions] = None
    cause: Optional[EventCause] = None
    handler: Optional[StepPath] = None
    origin: Optional[Tuple[Optional[SampleContext], Optional[TemporalContext]]] = None
    controls: Optional[ControlSnapshot] = None
    silent_operators: FrozenSet[str] = frozenset()
    outputs: Dict[Tuple[StepPath, str], Entry] = field(default_factory=dict)
    decisions: Dict[StepPath, Entry] = field(default_factory=dict)
    constants: Dict[int, Tuple[Constant, Entry]] = field(default_factory=dict)
    child_inputs: Dict[ChildInputPort, Entry] = field(default_factory=dict)
    child_outputs: Dict[ChildOutputPort, Entry] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[_recovery.FailureRecord] = field(default_factory=list)
    failed_ports: Dict[str, FrozenSet[Index]] = field(default_factory=dict)
    failed_steps: Dict[StepPath, FrozenSet[Index]] = field(default_factory=dict)
    _filling: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False, compare=False
    )

    @property
    def plan(self) -> CompiledWorkflow:
        """The executed plan."""
        return self.session.plan

    @property
    def observer(self) -> ExecutionObserver:
        """The session's observer; serialized with other callbacks when pipelined."""
        observer = self.coordination.observer(self.session)

        return observer

    @property
    def error_handler(self) -> Optional[ErrorHandler]:
        """The session's error handler; serialized like the observer."""
        handler = self.coordination.error_handler(self.session)

        return handler

    def entry_for(self, source: Source) -> Entry:
        """Return the entry of a bound or output source.

        A ``Constant`` (for example a literal cast into a group) is
        materialized once per run as a private copy that every consumer of
        that constant shares, so in-place changes reach neither the plan nor
        later runs and sessions. A nested workflow input is prepared once per
        run by ``_child_input_entry``, and a gated child output by
        ``_child_output_entry``.

        Args:
            source: Input port, source port, step port, constant or child
                boundary port.

        Returns:
            The entry holding the source's value.

        Raises:
            ContractError: For a wildcard port, which has no single entry,
                or a source port read outside a pulse of its source.
            WorkflowInputError: When a nested workflow input rejects its value.
        """
        if isinstance(source, SourcePort):
            if source not in self.ports:
                raise ContractError(
                    f"{source.describe()} is read outside a pulse of "
                    f"$sources.{source.source}; active plans run with start()"
                )
            return self.ports[source]
        if isinstance(source, Constant):
            cached = self.constants.get(id(source))
            if cached is None:
                cached = self._constant_entry(source)
            return cached[1]
        if isinstance(source, ChildInputPort):
            return self._child_input_entry(source)
        if isinstance(source, ChildOutputPort):
            return self._child_output_entry(source)
        if isinstance(source, InputPort):
            return self.inputs[source.name]
        if source.output == "*":
            raise ContractError(
                f"{source.describe()} selects several outputs and cannot be bound "
                "to one parameter"
            )

        return self.outputs[(source.step, source.output)]

    def _constant_entry(self, source: Constant) -> Tuple[Constant, Entry]:
        """Materialize a constant's private copy once per run."""
        with self._filling:
            cached = self.constants.get(id(source))
            if cached is None:
                value = copy.deepcopy(source.value)
                entry = scalar_entry(value, metadata=EntryMetadata())
                # The Constant is kept alive with its copy, so its id stays unique.
                cached = (source, entry)
                self.constants[id(source)] = cached

        return cached

    def _child_input_entry(self, port: ChildInputPort) -> Entry:
        """Prepare a nested workflow input once per run.

        A literal or default (``Constant`` source) is privately copied,
        decoded by the first successful declared kind decoder and checked. Any
        other source is an already prepared payload: every present leaf is
        checked against the child's kinds, and the source entry itself is
        returned, keeping identity, layout, metadata and filtered positions.
        An outer child input is prepared first, so deep chains decode once.
        """
        cached = self.child_inputs.get(port)
        if cached is not None:
            return cached

        with self._filling:
            entry = self._fill_child_input(port)

        return entry

    def _fill_child_input(self, port: ChildInputPort) -> Entry:
        if port in self.child_inputs:
            return self.child_inputs[port]

        planned = self.plan.child_input(port)
        kinds = kinds_named(self.plan, planned.kinds)
        location = f"Nested workflow input {port.describe()}"
        if isinstance(planned.source, Constant):
            value = copy.deepcopy(planned.source.value)
            payload = decode_payload(value, kinds=kinds, location=location)
            entry = scalar_entry(payload, metadata=EntryMetadata())
        else:
            entry = self.entry_for(planned.source)
            for index in sorted(entry.values):
                if entry.is_filtered(index):
                    continue
                where = f"{location} at index {list(index)}" if index else location
                check_payload(entry.values[index], kinds=kinds, location=where)
        self.child_inputs[port] = entry

        return entry

    def _child_output_entry(self, port: ChildOutputPort) -> Entry:
        """Apply the whole-child gates to a forwarded child output.

        The entry shares the source's payloads and metadata. Its structure is
        the source's, or, for a source shallower than the effective layout
        (a forwarded scalar under a batch gate), what the controllers at that
        layout know together; a value is broadcast from its source prefix. A
        position is filtered when its source position is unavailable or any
        gate denies it; a gate denies whole nodes at its own depth, and a
        broadcast keeps the source's unavailable prefixes, so a denied or
        filtered group is absent rather than a group of filtered children.
        Admitted genuine empty groups stay empty. Without gates the source entry itself
        is returned.
        """
        cached = self.child_outputs.get(port)
        if cached is not None:
            return cached

        with self._filling:
            entry = self._fill_child_output(port)

        return entry

    def _fill_child_output(self, port: ChildOutputPort) -> Entry:
        if port in self.child_outputs:
            return self.child_outputs[port]

        planned = self.plan.child_output(port)
        source = self.entry_for(planned.source)
        if not planned.gates:
            self.child_outputs[port] = source
            return source

        depth = planned.layout.depth
        if depth == source.depth:
            children, filtered, domain = source.children, source.filtered, None
        else:
            controllers = [
                self.decisions[gate.controller]
                for gate in planned.gates
                if gate.controller_layout.depth == depth
            ]
            children, filtered, domain = _merged_structure(controllers, depth=depth)
        values: Dict[Index, Any] = {}
        denied = set()
        for index in domain if domain is not None else sorted(source.values):
            prefix = index[: source.depth]
            if not source.has_value(prefix) or _denied(self, planned.gates, index):
                denied.add(index)
                continue
            values[index] = source.values[prefix]
        view = Entry(
            layout=planned.layout,
            metadata=source.metadata,
            children=children,
            values=values,
            filtered=frozenset(filtered) | frozenset(denied),
        )
        # A gate denies the node at its own depth, and a broadcast keeps the
        # source's unavailable prefixes, so a denied or filtered group is
        # filtered as a whole, even a genuinely empty one.
        denied_nodes = {
            node
            for gate in planned.gates
            for node in view.nodes_at(gate.controller_layout.depth)
            if _denied(self, (gate,), node)
        }
        if depth > source.depth:
            denied_nodes |= source.filtered
            denied_nodes |= {
                node
                for node in view.nodes_at(source.depth)
                if not source.has_value(node)
            }
        entry = dataclasses.replace(view, filtered=view.filtered | denied_nodes)
        self.child_outputs[port] = entry

        return entry

    def record(self, event: str, **details: Any) -> None:
        """Append a JSON-friendly trace event.

        Args:
            event: Event name.
            **details: JSON-friendly event details.
        """
        if self.session.record_trace:
            self.trace.append({"event": event, **details})

    def wanted_outputs(self, step: PlannedStep) -> FrozenSet[str]:
        """Return the outputs of ``step`` some reader of this run demands.

        The plan's compile-time demand (every output for a hand-built plan
        without one), narrowed by the run's control snapshot: an output whose
        readers are all omitted under a disabled control is not wanted. The
        answer is fixed for the run, so every phase of a call sees it.

        Args:
            step: The step about to be called.

        Returns:
            The demanded output names.
        """
        wanted = self.plan.wanted_outputs(step.path)
        if self.controls is not None:
            wanted = self.controls.wanted_outputs(step.path, default=wanted)

        return wanted

    def omitted_reason(self, step: PlannedStep) -> Optional[str]:
        """Why this run does not call ``step``; ``None`` when it runs."""
        if self.controls is None:
            return None

        return self.controls.omitted_reason(step.path)

    def omitted_outputs(self, group: Optional[str]) -> FrozenSet[str]:
        """Result fields a disabled control omits (``None``: the flat outputs)."""
        if self.controls is None:
            return frozenset()

        return self.controls.omitted_in(group)

    def group_omitted(self, group: Any) -> bool:
        """Whether every field of an output group is omitted in this run."""
        omitted = self.omitted_outputs(group.name)
        whole = bool(group.outputs) and all(
            output.name in omitted for output in group.outputs
        )

        return whole

    def control_view(self) -> Optional[ControlView]:
        """The result-facing view of the run's snapshot; ``None`` without controls."""
        if self.controls is None or self.plan.controls.is_empty:
            return None

        return self.controls.view()


@dataclass(frozen=True)
class _Structure:
    """Known index structure of a step's invocation layout ``P``."""

    children: Mapping[Index, Tuple[Index, ...]]
    filtered: FrozenSet[Index]
    domain: Tuple[Index, ...]
    invocable: FrozenSet[Index]


@dataclass(frozen=True)
class _Call:
    """One block call covering one invocation, or all of a batch step.

    A coalesced call has ``invocations``: the ``run`` arguments of each
    index, aligned with ``indices``; its ``arguments`` are unused.
    """

    indices: Tuple[Index, ...]
    arguments: Mapping[str, Any]
    batched: bool
    invocations: Optional[Tuple[Mapping[str, Any], ...]] = None


def execute_steps(run: RunState, schedule: StepSchedule) -> None:
    """Run every step of a schedule for one run.

    Serially, and on a worker without a team, the steps run one after
    another in plan order. A pipelined run on a worker leading a team runs
    independent steps on its workers at once; ``execute_step`` is unchanged.

    Args:
        run: State of the current run.
        schedule: ``plan.schedule()`` for a passive run, or the route of the
            pulse's domain.

    Raises:
        StepExecutionError: The first step failure; after it no step starts
            and running steps finish.
        RunAborted: When the run's pipelined coordination aborts.
    """
    team = team_for(run.coordination)
    if team is None:
        for step in schedule.steps:
            execute_step(run, step)
        return

    team.run(
        schedule,
        execute=lambda unit: execute_step(run, schedule.steps[unit]),
        stop=lambda: False,
    )


def execute_step(run: RunState, step: PlannedStep) -> None:
    """Run one step for every admitted invocation and record its outputs.

    Args:
        run: State of the current run.
        step: The planned step.

    Raises:
        StepExecutionError: When an argument violates the declaration, the
            block raises or the result violates the outputs.
        RunAborted: When the run's pipelined coordination aborts.
    """
    run.coordination.checkpoint()
    try:
        _execute_step(run, step)
    except BaseException as error:
        # Later pulses may wait for this one's turn; they must not wait forever.
        run.coordination.abort(error)
        raise


def _execute_step(run: RunState, step: PlannedStep) -> None:
    omitted = run.omitted_reason(step)
    if omitted is not None:
        # A disabled control: no call, no outputs, no placeholder. Readers
        # are omitted too (compile-time closure) or result fields that come
        # out "omitted". The pulse's turn at every stage retires at once.
        run.observer.on_step_omitted(step=step.path, reason=omitted)
        run.record("step_omitted", step=list(step.path), reason=omitted)
        run.coordination.retire_step(run, step)
        return

    if run.session.observer is NULL_OBSERVER:
        _run_started_step(run, step, counts=None)
        return
    counts = _StepCounts()
    error = None
    try:
        _run_started_step(run, step, counts=counts)
    except BaseException as failure:
        error = failure
        raise
    finally:
        try:
            settled = getattr(run.observer, "on_step_settled", None)
            if settled is not None:
                settled(
                    step=step.path,
                    rows=counts.rows,
                    calls=counts.calls,
                    skipped=counts.skipped,
                    error=error,
                )
        except Exception:
            logging.getLogger(__name__).warning("Step accounting callback failed")


@dataclass
class _StepCounts:
    rows: int = 0
    calls: int = 0
    skipped: int = 0


def _failed_inputs(run: RunState, step: PlannedStep) -> FrozenSet[Index]:
    """Carry invalid prefixes through child boundaries, expansions and reductions."""
    if not run.failed_steps and not run.failed_ports:
        return frozenset()

    paths = set()
    for binding in step.bindings:
        source = binding.source
        while isinstance(source, (ChildInputPort, ChildOutputPort)):
            if isinstance(source, ChildInputPort):
                source = run.plan.child_input(source).source
            else:
                source = run.plan.child_output(source).source

        invalid = (
            run.failed_ports.get(source.output, ())
            if isinstance(source, SourcePort)
            else run.failed_steps.get(getattr(source, "step", None), ())
        )
        for path in invalid:
            paths.add(path[: step.invocation_layout.depth])

    return frozenset(paths)


def _run_started_step(
    run: RunState, step: PlannedStep, *, counts: Optional[_StepCounts]
) -> None:
    observer = run.observer
    location = list(step.path)
    observer.on_step_started(step=step.path, block_type=step.block_type)
    run.record("step_started", step=location, block_type=step.block_type)

    structure = _invocation_structure(run, step)
    entries = [run.entry_for(binding.source) for binding in step.bindings]
    admitted: List[Index] = []
    leaves: Dict[Index, List[Leaf]] = {}
    skipped: Dict[Index, str] = {}
    failed = set(_failed_inputs(run, step))
    upstream = frozenset(failed)
    for index in structure.domain:
        resolved: List[Leaf] = []
        reason = _gate_denial(run, step, index)
        if upstream and any(
            index[:depth] in upstream for depth in range(len(index) + 1)
        ):
            reason = "failed_dependency"
        if reason is None and index not in structure.invocable:
            reason = "filtered_input"
        if reason is None:
            resolved = [
                resolve_leaf(binding, index, entry=entry, step=step)
                for binding, entry in zip(step.bindings, entries)
            ]
            reason = skip_reason(step, resolved, plan=run.plan)
        if reason is not None:
            skipped[index] = reason
            if counts is not None:
                counts.skipped += 1
            observer.on_invocation_skipped(step=step.path, index=index, reason=reason)
            if run.session.record_trace:
                run.record(
                    "invocation_skipped",
                    step=location,
                    index=list(index),
                    reason=reason,
                )
            continue
        admitted.append(index)
        leaves[index] = resolved

    _validate_invocations(run, step, leaves=leaves)
    calls = _prepare_calls(step, admitted=admitted, leaves=leaves, entries=entries)
    stages = run.coordination.step_stages(run, step, calls=len(calls))
    scope = _StepScope(run, step, leaves=leaves, entries=entries)
    wanted = run.wanted_outputs(step)
    results: Dict[Index, Any] = {}
    queried: Dict[Index, FrozenSet[str]] = {}
    with _guarded_calls(run, step, stages=stages, calls=len(calls)):
        for ordinal, call in enumerate(calls):
            if counts is not None:
                counts.rows += len(call.indices)
                counts.calls += 1
            split, asked = _invoke(
                run,
                step,
                call,
                stages=stages,
                scope=scope,
                wanted=wanted,
                ordinal=ordinal,
            )
            if len(split) != len(call.indices):
                for index in call.indices:
                    if index not in split:
                        failed.add(index)
                        skipped[index] = "execution_failed"
            results.update(split)
            queried.update(dict.fromkeys(split, asked))
    stages.finish()
    if failed:
        run.failed_steps[step.path] = frozenset(failed)

    _record_outputs(
        run,
        step,
        structure=structure,
        results=results,
        skipped=skipped,
        leaves=leaves,
        entries=entries,
        wanted=wanted,
        queried=queried,
    )
    observer.on_step_finished(
        step=step.path,
        invocations=len(admitted) if step.coalesces_invocations else len(calls),
        skipped=len(skipped),
    )
    run.record(
        "step_finished", step=location, invocations=len(calls), skipped=len(skipped)
    )


@contextmanager
def _guarded_calls(
    run: RunState, step: PlannedStep, *, stages: StepStages, calls: int
) -> Iterator[None]:
    """Hold the step's calls of this run; reset its instance first when due.

    Only a step a ``reset_on_enable`` control may reset has a guard; every
    other step pays nothing here. The pulse first takes its turn at the
    step (so the reset follows every earlier pulse of its domain; a static
    member also waits for older work of every domain), resets the instance
    once for the control's epoch while no other call of the step is in
    progress, then runs its calls holding the guard shared.
    """
    activity = run.session.activity(step.path)
    if activity is None or not calls:
        yield
        return

    def aborted() -> Optional[BaseException]:
        if run.coordination.aborted:
            return RunAborted(
                f"step {format_step_path(step.path)}: the run is aborting"
            )
        return None

    stages.wait_turn(step_stage_units(step)[0])
    _reset_if_due(run, step, activity=activity, aborted=aborted)
    with activity.shared(aborted):
        yield


def _reset_if_due(
    run: RunState,
    step: PlannedStep,
    *,
    activity: StepActivity,
    aborted: Callable[[], Optional[BaseException]],
) -> None:
    """Call ``reset_state()`` once for the newest enabling epoch the run carries."""
    snapshot = run.controls
    if snapshot is None:
        return
    controls = run.plan.controls
    epochs = {
        name: snapshot.epochs.get(name, 0)
        for name in controls.controls_of(step.path)
        if controls.controls[name].state == "reset_on_enable"
    }
    if not epochs:
        return
    control, epoch = max(epochs.items(), key=lambda item: item[1])
    session = run.session
    run.record(
        "state_epoch",
        step=list(step.path),
        epoch=epoch,
        instance_epoch=session.reset_epoch(step.path),
    )
    if session.reset_epoch(step.path) >= epoch:
        return

    _drain_before_static_reset(run, step, epoch=epoch, aborted=aborted)
    with activity.exclusive(aborted):
        if session.reset_epoch(step.path) >= epoch:
            return  # another pulse carrying this epoch reset it first
        instance = session.instances[step.path]
        context = ExecutionContext(
            step_path=step.path,
            block_type=step.block_type,
            session_id=session.session_id,
            run_id=run.run_id,
        )
        try:
            with use_execution_context(context):
                if step.selected.state_requirements is not None:
                    session._ownership.current.discard(step.path)
                else:
                    instance.reset_state()
        except Exception as error:
            _fail(
                run,
                step,
                f"reset_state() raised {type(error).__name__}: {error}",
                index=None,
                cause=error,
            )
        session.mark_reset(step.path, epoch)
        run.record("state_reset", step=list(step.path), control=control, epoch=epoch)
        run.observer.on_state_reset(step=step.path, control=control, epoch=epoch)


def _drain_before_static_reset(
    run: RunState,
    step: PlannedStep,
    *,
    epoch: int,
    aborted: Callable[[], Optional[BaseException]],
) -> None:
    """Rule 5 of ``controls``: let older work of every domain pass a static member.

    A static step (domain ``None``) runs in the route of every domain, while
    stage turns order pulses only within one domain. Work of another domain
    admitted under a version below ``epoch`` may still be on its way to the
    step, so the reset waits until no such work is in flight. The pulse holds
    only its own turn at this step, which older work never needs. A
    domain-bound step, or a plan with one domain, needs no wait (rule 3).
    """
    if step.domain is not None or len(run.plan.domains) < 2:
        return

    in_flight = run.session.controls.in_flight
    if in_flight.drained_below(epoch):
        return

    run.record(
        "reset_drain",
        step=list(step.path),
        epoch=epoch,
        in_flight=in_flight.describe(),
    )
    in_flight.wait_drained_below(epoch, aborted)
    error = aborted()
    if error is not None:
        raise error  # the older work ended because the run aborts: no reset


def _invocation_structure(run: RunState, step: PlannedStep) -> _Structure:
    depth = step.invocation_layout.depth
    items = [
        run.entry_for(binding.source)
        for binding in step.bindings
        if binding.mode == "element"
    ]
    groups = [
        run.entry_for(binding.source)
        for binding in step.bindings
        if binding.mode == "group"
    ]
    controllers = [
        run.decisions[gate.controller]
        for gate in step.gates
        if gate.controller_layout.depth == depth
    ]
    providers = items + groups or controllers
    if not providers and depth:
        raise ContractError(
            f"{format_step_path(step.path)} runs over "
            f"{list(step.invocation_layout.axis_ids)}, but no varying binding or "
            "gate at that layout supplies its indices"
        )
    if not providers:
        structure = _Structure(
            children={}, filtered=frozenset(), domain=((),), invocable=frozenset({()})
        )
        return structure

    children, filtered, level = _merged_structure(providers, depth=depth)

    # An item position exists even when filtered, but a group
    # whose parent was filtered before expansion never existed.
    item_positions = {index for item in items for index in item.nodes_at(depth)}
    invocable = {
        index
        for index in level
        if not (items or groups)
        or index in item_positions
        or any(has_group(group, index) for group in groups)
    }
    structure = _Structure(
        children=children,
        filtered=frozenset(filtered),
        domain=tuple(level),
        invocable=frozenset(invocable),
    )

    return structure


def _merged_structure(
    providers: Sequence[Entry], *, depth: int
) -> Tuple[Dict[Index, Tuple[Index, ...]], FrozenSet[Index], List[Index]]:
    """Merge the index structure several entries know over shared axes.

    Providers share the axes but may know different parts of them: a
    position filtered in one branch can be present in another. A node is
    filtered only when no provider knows it.

    Returns:
        Known children per node, filtered nodes, and the known nodes at
        ``depth`` in logical order.
    """
    children: Dict[Index, Tuple[Index, ...]] = {}
    filtered = set()
    level: List[Index] = [()]
    for _ in range(depth):
        deeper = set()
        for node in level:
            knowing = [
                provider
                for provider in providers
                if node in provider.children and not provider.is_filtered(node)
            ]
            if not knowing:
                filtered.add(node)
                continue
            known_children = sorted(
                {child for provider in knowing for child in provider.children[node]}
            )
            children[node] = tuple(known_children)
            deeper.update(known_children)
        level = sorted(deeper)

    return children, frozenset(filtered), level


def _gate_denial(run: RunState, step: PlannedStep, index: Index) -> Optional[str]:
    reason = "denied_by_gate" if _denied(run, step.gates, index) else None

    return reason


def _denied(run: RunState, gates: Sequence[Gate], index: Index) -> bool:
    """Whether a gate denies ``index``: every gate must admit its prefix."""
    for gate in gates:
        decisions = run.decisions[gate.controller]
        prefix = index[: gate.controller_layout.depth]
        if (
            not decisions.has_value(prefix)
            or gate.target not in decisions.values[prefix]
        ):
            return True

    return False


def _validate_invocations(
    run: RunState, step: PlannedStep, *, leaves: Mapping[Index, Sequence[Leaf]]
) -> None:
    """Check every admitted logical invocation before any call.

    Runs before batch packaging, so a batch-delivering step is checked per
    logical invocation exactly like a per-invocation step.
    """
    for index, invocation in leaves.items():
        arguments = validation_arguments(step, [leaf.value for leaf in invocation])
        try:
            step.spec.validate_resolved_arguments(step.params, arguments)
        except ContractError as error:
            _fail(run, step, str(error), index=index, cause=error)


def _prepare_calls(
    step: PlannedStep,
    *,
    admitted: Sequence[Index],
    leaves: Mapping[Index, Sequence[Leaf]],
    entries: Sequence[Entry],
) -> List[_Call]:
    if not step.delivers_batches:
        rows = [
            arguments_for(step, [leaf.value for leaf in leaves[index]])
            for index in admitted
        ]
        if not step.coalesces_invocations:
            calls = [
                _Call(indices=(index,), arguments=row, batched=False)
                for index, row in zip(admitted, rows)
            ]
            return calls
        if not admitted:
            return []

        coalesced_call = _Call(
            indices=tuple(admitted),
            arguments={},
            batched=True,
            invocations=tuple(rows),
        )
        return [coalesced_call]

    if not admitted:
        return []

    values = batch_values(
        step,
        indices=admitted,
        leaves=[leaves[index] for index in admitted],
        entries=entries,
    )
    batch_call = _Call(
        indices=tuple(admitted), arguments=arguments_for(step, values), batched=True
    )

    return [batch_call]


class _BlockFailure(Exception):
    """A block call failed; the cause is chained.

    ``position`` names the failing row of a coalesced call, already checked
    against its invocations; ``None`` fails the whole call.
    """

    def __init__(
        self,
        message: str,
        *,
        phase: Optional[str] = None,
        position: Optional[int] = None,
    ):
        super().__init__(message)
        self.phase = phase
        self.position = position


class _StepScope:
    """Source/time lookup and event emission for the calls of one step.

    Nothing is resolved until a block asks: a call's context at an index is
    ``common_or_none`` of its varying bindings' contexts there (the rule of
    step outputs), else the run's origin when no binding carries one.
    """

    __slots__ = ("_run", "_step", "_leaves", "_entries", "_resolved", "_field_resolved")

    def __init__(
        self,
        run: RunState,
        step: PlannedStep,
        *,
        leaves: Mapping[Index, Sequence[Leaf]],
        entries: Sequence[Entry],
    ):
        self._run = run
        self._step = step
        self._leaves = leaves
        self._entries = entries
        self._resolved: Optional[Dict[Index, Tuple[Any, Any]]] = None
        self._field_resolved: Optional[Dict[Tuple[str, Index], Tuple[Any, Any]]] = None

    def processing_event(self, lifecycle):
        """Emit one sanitized diagnostic when a step loses its private state."""
        run = self._run
        run.record("processing_state_lost", **lifecycle.payload())
        if run.reactions is not None and run.handler is None:
            run.reactions.system(
                "processing_state_lost", lifecycle=lifecycle, pulse=run.pulse
            )

    @property
    def cause(self) -> Optional[EventCause]:
        return self._run.cause

    def sample_at(
        self, index: Index, *, field: Optional[str] = None
    ) -> Optional[SampleContext]:
        return self._contexts_at(index, field=field)[0]

    def temporal_at(
        self, index: Index, *, field: Optional[str] = None
    ) -> Optional[TemporalContext]:
        return self._contexts_at(index, field=field)[1]

    def has_subscribers(self, event: str) -> bool:
        subscribed = has_subscribers(
            self._step_reactions(),
            events=self._step.spec.events,
            path=self._step.path,
            event=event,
        )

        return subscribed

    def wants(self, context: ExecutionContext, output: str) -> bool:
        wanted = answer_wants(context, output, declared=self._step.outputs)

        return wanted

    def emit(
        self,
        context: ExecutionContext,
        event: str,
        fields: Mapping[str, Any],
        *,
        at: Optional[Index],
    ) -> None:
        emit_event(
            self._step_reactions(),
            context=context,
            events=self._step.spec.events,
            event=event,
            fields=fields,
            at=at,
            pulse=self._run.pulse,
            parent=self._run.cause,
        )

    def set_machine_state(self, machine: str, transition: str, next_state: str) -> Any:
        run = self._run
        if run.handler is None or run.reactions is None:
            raise ContractError(
                f"{format_step_path(self._step.path)}: set_machine_state works "
                "only in a step of an event handler"
            )

        result = run.reactions.set_machine_state(
            handler=run.handler,
            cause=run.cause,
            machine=machine,
            transition=transition,
            next_state=next_state,
        )

        return result

    def _step_reactions(self) -> Optional[Reactions]:
        """Where this step's own events go: nowhere inside a handler run."""
        return self._run.reactions if self._run.handler is None else None

    def _contexts_at(
        self, index: Index, *, field: Optional[str] = None
    ) -> Tuple[Any, Any]:
        if field is None:
            if self._resolved is None:
                self._resolved = {}
            cache, key = self._resolved, index
        else:
            if not isinstance(field, str) or field not in self._step.spec.fields:
                raise ContractError(
                    f"{format_step_path(self._step.path)}: unknown Params field {field!r}"
                )
            if self._field_resolved is None:
                self._field_resolved = {}
            cache, key = self._field_resolved, (field, index)
        if key in cache:
            return cache[key]

        bindings = self._step.bindings
        if field is None:
            positions = [
                position
                for position, binding in enumerate(bindings)
                if binding.is_varying
            ] or list(range(len(bindings)))
        else:
            positions = [
                position
                for position, binding in enumerate(bindings)
                if binding.field == field
            ]
        origin = self._run.origin or _pulse_origin(self._run)
        resolved = []
        for kind, fallback in zip(("sample", "temporal"), origin):
            contexts = _binding_contexts(
                index,
                self._leaves[index],
                self._entries,
                positions=positions,
                kind=kind,
            )
            resolved.append(common_or_none(contexts) if contexts else fallback)
        cache[key] = (resolved[0], resolved[1])

        return cache[key]


def _pulse_origin(run: RunState) -> Tuple[Any, Any]:
    """A source pulse's own context, which its present ports carry at ``()``."""
    if run.pulse is None or run.causes:
        return None, None

    carried = [
        entry.metadata for entry in run.ports.values() if not entry.metadata.is_empty
    ]
    origin = (
        common_or_none(metadata.sample_at(()) for metadata in carried),
        common_or_none(metadata.temporal_at(()) for metadata in carried),
    )

    return origin


def _recovered(run, step, *, indices, code):
    record = _recovery.FailureRecord(step=step.path, indices=indices, code=code)
    run.failures.append(record)
    run.record(
        "invocation_failed",
        step=list(step.path),
        indices=[list(i) for i in indices],
        code=code,
    )
    for index in indices:
        run.observer.on_invocation_skipped(
            step=step.path, index=index, reason="execution_failed"
        )


def _invoke(
    run: RunState,
    step: PlannedStep,
    call: _Call,
    *,
    stages: StepStages,
    scope: _StepScope,
    wanted: FrozenSet[str],
    ordinal: int,
) -> Tuple[Dict[Index, Any], FrozenSet[str]]:
    """Call the block once and split the result per index.

    Returns the results by index and the outputs the call asked ``wants`` about.
    A coalesced call is traced once (physical), but reported to the observer
    per row (logical), only after its whole result is ready and well-sized.
    """
    index = None if call.batched else call.indices[0]
    if run.session.record_trace:
        details = {"run_many": True} if call.invocations is not None else {}
        run.record(
            "invocation",
            step=list(step.path),
            index=list(index) if index is not None else None,
            indices=[list(item) for item in call.indices],
            **details,
        )
    choice = step.implementation
    context = ExecutionContext(
        step_path=step.path,
        block_type=step.block_type,
        session_id=run.session.session_id,
        run_id=run.run_id,
        indices=call.indices,
        batched=call.batched,
        call_scope=scope,
        processing_state=(
            run.session._ownership.current
            if step.selected.state_requirements is not None
            else None
        ),
        wanted_outputs=wanted,
        quality=choice.quality_label if choice is not None else None,
    )
    try:
        if context.processing_state is not None:
            result = _stateful_result(run, step, call, context=context, stages=stages)
        elif gates_each_phase(step):
            result = _ready_result(
                run, step, call, context=context, around_phase=stages.call
            )
        else:
            with stages.call(WHOLE_CALL):
                result = _ready_result(run, step, call, context=context)
    except _BlockFailure as failure:
        cause = failure.__cause__
        if (
            isinstance(cause, _recovery.RecoverableExecutionError)
            and step.recovery_scope != _recovery.Recovery.NONE
            and (
                call.invocations is None
                or step.recovery_scope == _recovery.Recovery.CALL
            )
        ):
            stages.recover_call(ordinal)
            _recovered(run, step, indices=call.indices, code=cause.code)
            return {}, frozenset()

        if failure.position is not None:
            index = call.indices[failure.position]
        _fail(
            run,
            step,
            str(failure),
            index=index,
            cause=failure.__cause__,
            phase=failure.phase,
        )
    asked = frozenset(context.queried_outputs)
    if call.invocations is not None:
        split = _split_rows(run, step, call, result=result)
        return split, asked

    if call.batched and (
        not isinstance(result, (list, tuple)) or len(result) != len(call.indices)
    ):
        _fail(
            run,
            step,
            f"a batch-delivering block must return a list with one result per "
            f"invocation ({len(call.indices)}), got {type(result).__name__}",
            index=None,
        )
    run.observer.on_invocation(
        step=step.path, index=index, arguments=call.arguments, result=result
    )
    if not call.batched:
        return {index: result}, asked
    split = dict(zip(call.indices, result))

    return split, asked


def _split_rows(
    run: RunState, step: PlannedStep, call: _Call, *, result: Any
) -> Dict[Index, Any]:
    """Check a ready ``run_many`` result, then report and return it per row."""
    if not isinstance(result, (list, tuple)) or len(result) != len(call.indices):
        got = type(result).__name__
        if isinstance(result, (list, tuple)):
            got = f"{got} of {len(result)}"
        _fail(
            run,
            step,
            f"run_many() must return a list with one result per invocation "
            f"({len(call.indices)}), got {got}",
            index=None,
        )

    split = dict(zip(call.indices, result))
    for index, arguments in zip(call.indices, call.invocations):
        row = split[index]
        if isinstance(row, _recovery.InvocationFailure):
            if step.recovery_scope != _recovery.Recovery.INVOCATION:
                _fail(run, step, f"run_many invocation failed: {row.code}", index=index)

            del split[index]
            _recovered(run, step, indices=(index,), code=row.code)
            continue

        run.observer.on_invocation(
            step=step.path, index=index, arguments=arguments, result=split[index]
        )

    return split


def _stateful_result(run, step, call, *, context, stages):
    """Own mutable state only while holding its single ordered stage.

    A declared inclusive interval uses the first phase's ticket. The exit
    stack releases that ticket even if a later phase fails before the end.
    """
    phased = gates_each_phase(step)
    access = step.selected.state_requirements.access
    first = access.phase or access.start
    last = access.phase or access.end
    owner = context.processing_state

    if first is None or step.execution != "phases":
        with (
            stages.call(WHOLE_CALL),
            use_execution_context(context),
            owner.call(step, context) as binding,
        ):
            result = _checked_call(run, step, call)
            if call.invocations is not None and isinstance(result, (list, tuple)):
                for index, row in zip(call.indices, result):
                    if isinstance(row, _recovery.InvocationFailure):
                        binding.failed(index)
            return result

    with use_execution_context(context), ExitStack() as lifetime:
        if not phased:
            lifetime.enter_context(stages.call(WHOLE_CALL))
        interval = lifetime.enter_context(ExitStack())
        in_interval = False

        @contextmanager
        def around_phase(name):
            nonlocal in_interval
            if name == first:
                in_interval = True
                if phased:
                    interval.enter_context(stages.call(first))
                interval.enter_context(owner.call(step, context))
            if in_interval:
                yield
                if name == last:
                    interval.close()
                    in_interval = False
            else:
                with stages.call(name) if phased else nullcontext():
                    yield

        return _checked_call(run, step, call, around_phase=around_phase)


def _ready_result(
    run: RunState,
    step: PlannedStep,
    call: _Call,
    *,
    context: ExecutionContext,
    around_phase: Optional[Callable[[str], ContextManager[None]]] = None,
) -> Any:
    """Call the block and check its result inside the call's context."""
    with use_execution_context(context):
        return _checked_call(run, step, call, around_phase=around_phase)


def _checked_call(run, step, call, *, around_phase=None):
    try:
        raw = _call_block(run, step, call, around_phase=around_phase)
    except PhaseFailure as failure:
        original = failure.__cause__
        raise _BlockFailure(str(failure), phase=failure.phase) from original
    except InvocationBatchError as error:
        failure, cause = _invocation_failure(call, error)
        raise failure from cause
    except Exception as error:
        raise _BlockFailure(f"block raised {type(error).__name__}: {error}") from error
    try:
        require_ready(raw)
    except Exception as error:
        # The failure's traceback keeps this frame; it must not keep the result.
        raw = None
        raise _BlockFailure(
            f"invalid block result, {type(error).__name__}: {error}"
        ) from error

    return raw


def _invocation_failure(
    call: _Call, error: InvocationBatchError
) -> Tuple[_BlockFailure, BaseException]:
    """Attribute a synchronous ``InvocationBatchError`` to its row, when valid.

    Returns the failure and its cause: the row's original exception for a
    valid position of a coalesced call, else the error itself, failing the
    whole call (from ``run``, or with a position outside the invocations).
    """
    if call.invocations is None:
        failure = _BlockFailure(f"block raised {type(error).__name__}: {error}")
        return failure, error

    size = len(call.invocations)
    position = getattr(error, "position", None)
    if not _is_invocation_position(position, size=size):
        failure = _BlockFailure(
            f"run_many() raised InvocationBatchError for position {position!r}, "
            f"which is not a position of its {size} invocation(s)"
        )
        return failure, error

    original = error.__cause__ if error.__cause__ is not None else error
    failure = _BlockFailure(
        f"run_many() invocation {position} raised {type(original).__name__}: "
        f"{original}",
        position=position,
    )

    return failure, original


def _call_block(
    run: RunState,
    step: PlannedStep,
    call: _Call,
    *,
    around_phase: Optional[Callable[[str], ContextManager[None]]],
) -> Any:
    """Where execution modes differ: ``run()``, ``run_many()`` or the phase graph."""
    instance = run.session.instances[step.path]
    if call.invocations is not None:
        raw = instance.run_many(invocations=call.invocations)
        return raw
    if step.execution == "run":
        raw = instance.run(**call.arguments)
        return raw

    def record_phase(name: str) -> None:
        run.record(
            "phase",
            step=list(step.path),
            indices=[list(index) for index in call.indices],
            phase=name,
        )

    raw = run_phases(
        instance,
        step.selected.phases,
        call.arguments,
        on_phase=record_phase,
        around_phase=around_phase,
    )

    return raw


def _record_outputs(
    run: RunState,
    step: PlannedStep,
    *,
    structure: _Structure,
    results: Mapping[Index, Any],
    skipped: Mapping[Index, str],
    leaves: Mapping[Index, Sequence[Leaf]],
    entries: Sequence[Entry],
    wanted: FrozenSet[str],
    queried: Mapping[Index, FrozenSet[str]],
) -> None:
    filtered = structure.filtered | frozenset(skipped)
    if step.spec.is_control:
        decisions = {
            index: _decision(run, step, index=index, result=result)
            for index, result in results.items()
        }
        run.decisions[step.path] = Entry(
            layout=step.invocation_layout,
            metadata=EntryMetadata(),
            children=structure.children,
            values=decisions,
            filtered=filtered,
        )
        return

    produced = {
        index: _output_values(
            run,
            step,
            index=index,
            result=result,
            wanted=wanted,
            queried=queried.get(index, frozenset()),
        )
        for index, result in results.items()
    }
    # An output left out of any result has no entry: nobody reads it, and a
    # placeholder would turn "not computed" into a payload.
    omitted = {
        name
        for name in step.outputs
        for values in produced.values()
        if name not in values
    }
    if omitted:
        run.record("outputs_omitted", step=list(step.path), outputs=sorted(omitted))
    built = {
        output.name: _output_entry(
            run,
            step,
            output,
            structure=structure,
            filtered=filtered,
            produced=produced,
            leaves=leaves,
            entries=entries,
        )
        for output in step.outputs.values()
        if output.name not in omitted
    }
    _check_shared_expand_axes(run, step, built=built, invoked=list(produced))
    for name, entry in built.items():
        run.outputs[(step.path, name)] = entry


def _decision(
    run: RunState, step: PlannedStep, *, index: Index, result: Any
) -> FrozenSet[str]:
    if not isinstance(result, Select):
        _fail(
            run,
            step,
            f"a control block must return Select(...) or Stop(), got "
            f"{type(result).__name__}",
            index=index,
        )
    unknown = sorted(set(result.targets) - set(step.control_targets))
    if unknown:
        _fail(
            run,
            step,
            f"selected {unknown}, which are not targets of this step; targets: "
            f"{sorted(step.control_targets)}",
            index=index,
        )

    return frozenset(result.targets)


def _output_values(
    run: RunState,
    step: PlannedStep,
    *,
    index: Index,
    result: Any,
    wanted: FrozenSet[str],
    queried: FrozenSet[str],
) -> Mapping[str, Any]:
    if result is None and not step.outputs:
        return {}
    if isinstance(result, Batch) or not isinstance(result, Mapping):
        _fail(
            run,
            step,
            f"blocks return a mapping of output names to values, got "
            f"{type(result).__name__}; declared outputs: {sorted(step.outputs)}",
            index=index,
        )

    missing = set(step.outputs) - set(result)
    allowed = {name for name in missing if name in queried and name not in wanted}
    omitted = sorted(missing - allowed)
    unknown = sorted(set(result) - set(step.outputs))
    if omitted or unknown:
        reasons = []
        for name in omitted:
            if name in wanted:
                reasons.append(
                    f"{name!r} is wanted by a reader of this run"
                    + (
                        " and the call asked wants() about it"
                        if name in queried
                        else ""
                    )
                )
            else:
                reasons.append(f"{name!r} was never asked about with wants({name!r})")
        _fail(
            run,
            step,
            f"result keys do not match the declared outputs. Omitted: {omitted}; "
            f"unknown: {unknown}; declared: {sorted(step.outputs)}. Return None "
            "as the value of an output that has no payload; a key may be left "
            "out only after self.wants(name) returned False in this call"
            + (f" ({'; '.join(reasons)})" if reasons else ""),
            index=index,
        )

    return result


def _output_entry(
    run: RunState,
    step: PlannedStep,
    output: PlannedOutput,
    *,
    structure: _Structure,
    filtered: FrozenSet[Index],
    produced: Mapping[Index, Mapping[str, Any]],
    leaves: Mapping[Index, Sequence[Leaf]],
    entries: Sequence[Entry],
) -> Entry:
    kinds = kinds_named(run.plan, output.kinds)
    children = dict(structure.children)
    values: Dict[Index, Any] = {}
    chosen: Dict[Index, Optional[Index]] = {}
    output_filtered = set(filtered)
    for index, values_at in produced.items():
        value = values_at[output.name]
        if output.context_policy == "selected":
            group = _source_group(step, output, leaves[index])
            placed = _chosen_members(run, step, output, value, index=index, group=group)
            for placed_index, payload, member in placed:
                _check_output_value(
                    run, step, output, kinds, payload, index=placed_index
                )
                values[placed_index] = payload
                chosen[placed_index] = member
            if output.transform == "expand":
                children[index] = tuple(placed_index for placed_index, _, _ in placed)
            continue

        if isinstance(value, (Selected, Selection)):
            _fail(
                run,
                step,
                f"output {output.name!r} returned {type(value).__name__}, but "
                f"declares context_policy={output.context_policy!r}; declare "
                "context_policy='selected' with source=<Group field> to return "
                "chosen members",
                index=index,
            )
        if output.transform == "same":
            _check_output_value(run, step, output, kinds, value, index=index)
            values[index] = value
            continue

        if output.transform == "expand":
            pairs = _expanded_children(run, step, output, value, index=index)
            known = tuple(child_index for child_index, _ in pairs)
        else:
            pairs, known = _preserved_children(
                run,
                step,
                output,
                value,
                index=index,
                leaves=leaves[index],
                entries=entries,
            )
        if known is None:
            output_filtered.add(index)
            continue

        for child_index, child in pairs:
            _check_output_value(run, step, output, kinds, child, index=child_index)
            values[child_index] = child
        children[index] = known
        output_filtered.update(child for child in known if child not in values)

    entry = Entry(
        layout=output.layout,
        metadata=_output_metadata(
            step, output, leaves=leaves, entries=entries, chosen=chosen
        ),
        children=children,
        values=values,
        filtered=frozenset(output_filtered),
    )

    return entry


def _chosen_members(
    run: RunState,
    step: PlannedStep,
    output: PlannedOutput,
    value: Any,
    *,
    index: Index,
    group: Optional[Batch],
) -> List[Tuple[Index, Any, Optional[Index]]]:
    """Resolve a ``selected`` output's ``Selected`` / ``Selection`` result.

    Returns ``(output index, payload, chosen member)`` triples: one at
    ``index`` for ``Selected`` (``None`` chooses no member and emits a
    ``None`` payload), and one child ``index + (k,)`` per member, in the
    requested order, for ``Selection``. A member must be one of the group's
    delivered full logical indices.
    """
    wrapper = Selection if output.transform == "expand" else Selected
    if value is None and wrapper is Selected:
        return [(index, None, None)]
    if not isinstance(value, wrapper):
        _fail(
            run,
            step,
            f"output {output.name!r} declares context_policy='selected'; return "
            f"{wrapper.__name__}(...) with indices from "
            f"{output.source_field!r}.indices, got {type(value).__name__}",
            index=index,
        )

    members = dict(group.iter_with_indices()) if group is not None else {}
    selections = value.chosen() if isinstance(value, Selection) else [value]
    placed = []
    for position, selected in enumerate(selections):
        if selected.index not in members:
            _fail(
                run,
                step,
                f"output {output.name!r} selected {list(selected.index)}, which "
                f"{output.source_field!r} did not deliver here; delivered "
                f"{[list(member) for member in members]}",
                index=index,
            )
        payload = (
            members[selected.index]
            if selected.value is SAME_PAYLOAD
            else selected.value
        )
        placed_index = index + (position,) if isinstance(value, Selection) else index
        placed.append((placed_index, payload, selected.index))

    return placed


def _source_group(
    step: PlannedStep, output: PlannedOutput, invocation: Sequence[Leaf]
) -> Optional[Batch]:
    """Group the output's ``source_field`` delivered to one invocation, if any."""
    for position, binding in enumerate(step.bindings):
        if binding.field == output.source_field:
            return invocation[position].value

    return None


def _binding_position(step: PlannedStep, field_name: Optional[str]) -> int:
    """Position in ``step.bindings`` of the binding of a whole field."""
    position = next(
        position
        for position, binding in enumerate(step.bindings)
        if binding.field == field_name
    )

    return position


def _check_output_value(
    run: RunState,
    step: PlannedStep,
    output: PlannedOutput,
    kinds: Sequence[Any],
    value: Any,
    *,
    index: Index,
) -> None:
    if isinstance(value, Batch):
        _fail(
            run,
            step,
            f"output {output.name!r} holds a Batch where one payload is expected; "
            "only expand/preserve outputs return a Batch, and it holds payloads",
            index=index,
        )
    try:
        check_kinds(kinds, value)
    except ContractError as error:
        _fail(
            run,
            step,
            f"output {output.name!r} is not a valid {list(output.kinds)}: {error}",
            index=index,
            cause=error,
        )


def _expanded_children(
    run: RunState, step: PlannedStep, output: PlannedOutput, value: Any, *, index: Index
) -> List[Tuple[Index, Any]]:
    """Place the children of an expand output under the invocation index."""
    if not isinstance(value, Batch):
        _fail(
            run,
            step,
            f"expand output {output.name!r} must return a Batch of children, e.g. "
            f"Batch.of(children), got {type(value).__name__}; a list is one payload",
            index=index,
        )

    pairs = []
    for child_index, child in value.iter_with_indices():
        if len(child_index) == 1 and value.parent_index == ():
            full_index = index + child_index
        elif len(child_index) == len(index) + 1 and child_index[:-1] == index:
            full_index = child_index
        else:
            _fail(
                run,
                step,
                f"expand output {output.name!r} returned child index "
                f"{list(child_index)}; use local indices like (0,) or full indices "
                f"under {list(index)}",
                index=index,
            )
        pairs.append((full_index, child))

    ordered = sorted(pairs, key=lambda pair: pair[0])

    return ordered


def _preserved_children(
    run: RunState,
    step: PlannedStep,
    output: PlannedOutput,
    value: Any,
    *,
    index: Index,
    leaves: Sequence[Leaf],
    entries: Sequence[Entry],
) -> Tuple[List[Tuple[Index, Any]], Optional[Tuple[Index, ...]]]:
    """Align a preserve output with the group the block received.

    Returns the output children and the known child domain of ``index`` in
    the source group, which keeps children filtered upstream as filtered
    positions. The domain is ``None`` when the whole source group was
    unavailable, so the output position stays filtered too.
    """
    position = _binding_position(step, output.group_field)
    leaf = leaves[position]
    group = leaf.value
    if group is None:
        # An absent group: nothing to preserve at this index.
        if value is not None and not (isinstance(value, Batch) and not len(value)):
            _fail(
                run,
                step,
                f"preserve output {output.name!r} must be None or an empty Batch "
                f"when {output.group_field!r} is absent, got {type(value).__name__}",
                index=index,
            )
        return [], None

    if not isinstance(value, Batch):
        _fail(
            run,
            step,
            f"preserve output {output.name!r} must return a Batch aligned to "
            f"{output.group_field!r}, got {type(value).__name__}",
            index=index,
        )

    if len(value) != len(group):
        pairs = None
    elif set(value.indices) == set(group.indices):
        pairs = list(value.iter_with_indices())
    elif value.indices == Batch.of(value.content).indices:
        # Local positions of a Batch.of(...) result follow the delivered order.
        pairs = list(zip(group.indices, value.content))
    else:
        pairs = None
    if pairs is None:
        _fail(
            run,
            step,
            f"preserve output {output.name!r} returned indices "
            f"{[list(item) for item in value.indices]}, but {output.group_field!r} "
            f"delivered {[list(item) for item in group.indices]}",
            index=index,
        )

    entry = entries[position]
    if leaf.binding.mode == "constant_group":
        known = (index + (0,),) if leaf.unavailable is None else None
    elif entry.is_filtered(index):
        known = None
    else:
        known = entry.children.get(index)

    ordered = sorted(pairs, key=lambda pair: pair[0])

    return ordered, known


def _check_shared_expand_axes(
    run: RunState,
    step: PlannedStep,
    *,
    built: Mapping[str, Entry],
    invoked: Sequence[Index],
) -> None:
    """Expand outputs sharing one axis must produce corresponding children."""
    by_axis: Dict[str, List[str]] = {}
    for output in step.outputs.values():
        if output.transform == "expand" and output.name in built:
            by_axis.setdefault(output.layout.axis_ids[-1], []).append(output.name)

    for axis_id, names in by_axis.items():
        for index in invoked:
            domains = {name: built[name].children.get(index) for name in names}
            if len(set(domains.values())) > 1:
                _fail(
                    run,
                    step,
                    f"outputs {names} share axis {axis_id!r} but returned different "
                    f"child indices: "
                    f"{ {name: [list(item) for item in domain] for name, domain in domains.items()} }",
                    index=index,
                )


def _output_metadata(
    step: PlannedStep,
    output: PlannedOutput,
    *,
    leaves: Mapping[Index, Sequence[Leaf]],
    entries: Sequence[Entry],
    chosen: Mapping[Index, Optional[Index]],
) -> EntryMetadata:
    """Context of one output, following its ``source_field`` and policy.

    ``preserve`` keeps the group's own contexts. Otherwise each invocation
    takes ``common_or_none`` of the contributing bindings' contexts: the
    ``source_field`` bindings, else every varying binding (every binding
    when none varies). Children of ``expand`` inherit the invocation context.

    Member policies then replace contexts taken from the source group::

        first / last       temporal at i  = first / last delivered member's
        selected           both at i      = chosen member's
        selected + expand  temporal at i  = None (a collection has no one time)
                           both at i+(k,) = k-th chosen member's, explicitly

    No member (an empty or absent group, or ``Selected`` returned as
    ``None``) means temporal ``None``, never a stale inherited timestamp.
    """
    if output.transform == "preserve":
        position = _binding_position(step, output.group_field)
        metadata = entries[position].metadata
        return metadata

    positions = [
        position
        for position, binding in enumerate(step.bindings)
        if output.source_field in (None, binding.field)
    ]
    if output.source_field is None:
        varying = [
            position for position in positions if step.bindings[position].is_varying
        ]
        positions = varying or positions

    contexts = {
        kind: {
            index: common_or_none(
                _binding_contexts(
                    index, invocation, entries, positions=positions, kind=kind
                )
            )
            for index, invocation in leaves.items()
        }
        for kind in ("sample", "temporal")
    }
    children: Dict[str, Dict[Index, Any]] = {"sample": {}, "temporal": {}}
    if output.context_policy in MEMBER_POLICIES and step.bindings_for(
        output.source_field
    ):
        source = entries[_binding_position(step, output.source_field)].metadata
        for index, invocation in leaves.items():
            if output.context_policy == "selected":
                # No member at i for a Selection: its children hold them.
                member = chosen.get(index)
            else:
                member = _end_member(output, _source_group(step, output, invocation))
            contexts["temporal"][index] = (
                source.temporal_at(member) if member is not None else None
            )
            if output.context_policy == "selected" and member is not None:
                contexts["sample"][index] = source.sample_at(member)
        if output.transform == "expand" and output.context_policy == "selected":
            for placed_index, member in chosen.items():
                children["sample"][placed_index] = source.sample_at(member)
                children["temporal"][placed_index] = source.temporal_at(member)

    metadata = EntryMetadata(
        sample={**_compact(contexts["sample"]), **children["sample"]},
        temporal={**_compact(contexts["temporal"]), **children["temporal"]},
    )

    return metadata


def _end_member(output: PlannedOutput, group: Optional[Batch]) -> Optional[Index]:
    """First or last delivered member of a group, per the output's policy."""
    if not group:
        return None

    member = group.indices[0] if output.context_policy == "first" else group.indices[-1]

    return member


def _binding_contexts(
    index: Index,
    invocation: Sequence[Leaf],
    entries: Sequence[Entry],
    *,
    positions: Sequence[int],
    kind: str,
) -> List[Any]:
    """Context each available contributing leaf brings to invocation ``index``."""
    contexts = []
    for position in positions:
        leaf, entry = invocation[position], entries[position]
        if leaf.unavailable is not None:
            continue
        if not leaf.binding.is_varying and entry.metadata.is_empty:
            # A constant, literal or context-free parameter has no context.
            continue

        lookup = (
            entry.metadata.sample_at if kind == "sample" else entry.metadata.temporal_at
        )
        if leaf.binding.mode == "group" and len(leaf.value):
            contexts.append(
                common_or_none(lookup(child) for child in leaf.value.indices)
            )
        elif leaf.binding.mode == "group" and kind == "sample":
            # An empty group still belongs to its parent's source.
            contexts.append(lookup(index))
        elif leaf.binding.mode == "group":
            # No member was observed, so no timestamp describes the result;
            # the parent's inherited one (e.g. a root PTS) would be invented.
            contexts.append(None)
        else:
            contexts.append(lookup(index[: leaf.binding.source_layout.depth]))

    return contexts


def _compact(contexts: Mapping[Index, Any]) -> Dict[Index, Any]:
    """One key at the root when every invocation shares a context."""
    values = list(contexts.values())
    if values and all(value == values[0] for value in values[1:]):
        compact = {(): values[0]} if values[0] is not None else {}
        return compact

    return dict(contexts)


def _fail(
    run: RunState,
    step: PlannedStep,
    message: str,
    *,
    index: Optional[Index],
    cause: Optional[BaseException] = None,
    phase: Optional[str] = None,
) -> NoReturn:
    """Report a step failure to the host hooks, then raise it."""
    error = StepExecutionError(
        message,
        step_path=step.path,
        block_type=step.block_type,
        index=index,
        phase=phase,
    )
    error.__cause__ = cause
    run.record(
        "step_failed",
        step=list(step.path),
        index=list(index) if index is not None else None,
        phase=phase,
        error=str(error),
    )
    run.observer.on_error(error=error)
    error_handler = run.error_handler
    if error_handler is not None:
        error_handler(error)

    raise error
