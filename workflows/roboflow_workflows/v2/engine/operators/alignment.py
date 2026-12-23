"""``roboflow_core/align@v1``: pair each leader sample with the nearest follower samples.

Alignment is a declared correspondence, never inferred from equal clocks or
arrival order. Every input promises strictly increasing timestamps on the
declared clock; a leader sample is decided once every follower has reached
``leader + tolerance`` or ended::

    leader     L0 ........ L1 ............. L2
    follower   F0 . F1 . F2 . F3 . F4 ... (reached L1 + tolerance?)
                                            yes -> decide L1: nearest F within
                                            [L1 - tol, L1 + tol], ties -> earlier

Because timestamps strictly increase, a follower value at exactly
``leader + tolerance`` proves no better candidate can still arrive, so the
outcome does not depend on how the readers interleave, as long as the
declared ``max_pending`` holds what has to wait. Nothing ever blocks: an
undecided leader stays retained and the operator returns.

Retention per input is bounded by ``max_pending``. Overflow fails by default.
Live workflows can resolve early on overflow or a host-time deadline.
On reconnect a clock discontinuity requires a new common clock from the
declared preferences. Clock and leader changes clear retained samples. A filtered arrival
carries absence and no timestamp, so it never advances a timeline; the
input's end (EOF) resolves what waits for it.
"""

import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Deque, List, Literal, Mapping, Optional, Sequence, Tuple, Union

from pydantic import Field, model_validator
from roboflow_workflows.v2.data.batch import (
    AXIS_KIND_SAMPLE,
    Axis,
    EntryLayout,
    EntryMetadata,
    Timestamp,
)
from roboflow_workflows.v2.engine.errors import (
    OperatorError,
    OperatorInputError,
    WorkflowCompileError,
)
from roboflow_workflows.v2.engine.execution.entries import Entry
from roboflow_workflows.v2.engine.operators.contract import (
    Arrival,
    Operator,
    OperatorInput,
    OperatorParams,
    OperatorPort,
    OperatorPulse,
    TerminationReason,
    operator_step_path,
)

BATCH_PORT = "samples"
"""The one port of ``layout='batch'``: members in declared input order."""


TimeSource = Literal["capture", "media", "observation"]


class AlignmentPreference(OperatorParams):
    """One allowed timestamp source and its optional matching constraints."""

    source: TimeSource = Field(
        description="Timestamp origin shared by all aligned inputs."
    )
    clock: Optional[str] = Field(
        default=None, min_length=1, description="Required common clock identifier."
    )
    tolerance_ms: Optional[int] = Field(
        default=None,
        ge=0,
        strict=True,
        description="Override the operator tolerance for this origin, in milliseconds.",
    )


Preference = Union[TimeSource, AlignmentPreference]


class AlignParams(OperatorParams):
    """Parameters of ``roboflow_core/align@v1``."""

    align_by: Optional[Union[TimeSource, Tuple[Preference, ...]]] = Field(
        default=None,
        description="One timestamp source or an ordered list of sources with optional clock and tolerance overrides.",
        examples=[
            "observation",
            ["capture", "media", {"source": "observation", "tolerance_ms": 250}],
        ],
    )
    clock: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Clock id every compared timestamp must be on.",
        examples=["demo-media"],
    )
    coverage: Optional[Literal["media", "capture"]] = Field(
        default=None,
        description="Which coverage of each value's temporal context is compared.",
    )
    max_wait_ms: Optional[int] = Field(
        default=None,
        ge=0,
        strict=True,
        description="Maximum host wait for each leader in ms. Omit for deterministic alignment.",
    )
    on_overflow: Literal["fail", "resolve_oldest"] = Field(
        default="fail",
        description="Fail at the retention limit or resolve the oldest pending leader and evict excess followers.",
    )
    leader: Optional[Union[str, Tuple[str, ...]]] = Field(
        default=None,
        description="Reference input or ordered failover candidates. Defaults to the first input.",
    )
    tolerance_ms: int = Field(
        default=0,
        ge=0,
        strict=True,
        description="Largest accepted distance between leader and follower, in ms.",
    )
    missing: Literal["drop", "partial"] = Field(
        default="drop",
        description="Leader without a match on some follower: drop it, or emit "
        "with that follower absent.",
    )
    late: Literal["drop", "fail"] = Field(
        default="drop",
        description="Count non-increasing timestamps and discard them or fail the operator.",
    )
    consume: Literal["reuse", "once"] = Field(
        default="reuse",
        description="Whether one follower value may pair with several leaders.",
    )
    max_pending: int = Field(
        default=32,
        ge=1,
        strict=True,
        description="Maximum retained samples per input before applying on_overflow.",
    )
    layout: Literal["fields", "batch"] = Field(
        default="fields",
        description="One port per input, or one 'samples' port with a stationary "
        "member axis in declared input order.",
    )

    @model_validator(mode="after")
    def _validate_preferences(self):
        if self.align_by is not None and self.coverage is not None:
            raise ValueError("choose either align_by or legacy coverage")
        if self.align_by == ():
            raise ValueError("align_by requires at least one source")
        if (
            self.leader == ()
            or isinstance(self.leader, tuple)
            and len(set(self.leader)) != len(self.leader)
        ):
            raise ValueError("leader requires distinct nonempty input names")
        keys = [(p.source, p.clock) for p in self.preferences]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate align_by source and clock")
        return self

    @property
    def preferences(self) -> Tuple[AlignmentPreference, ...]:
        """Resolve shorthand and inherit clock and tolerance defaults."""
        value = self.align_by or self.coverage or "media"
        options = (value,) if isinstance(value, str) else value
        result = []
        for option in options:
            pref = (
                AlignmentPreference(source=option)
                if isinstance(option, str)
                else option
            )
            result.append(
                AlignmentPreference(
                    source=pref.source,
                    clock=pref.clock or self.clock,
                    tolerance_ms=(
                        self.tolerance_ms
                        if pref.tolerance_ms is None
                        else pref.tolerance_ms
                    ),
                )
            )
        return tuple(result)


@dataclass(frozen=True, eq=False)
class _Sample:
    """One timestamped value; compared by identity, never by payload."""

    time: Fraction
    arrival: Arrival
    deadline_ns: Optional[int]


class _Timeline:
    """Retained samples of one input and how far that input has advanced."""

    def __init__(self) -> None:
        self.samples: Deque[_Sample] = deque()
        self.reached: Optional[Fraction] = None
        self.ended = False
        self.offline = False

    def has_reached(self, time: Fraction) -> bool:
        return (
            self.ended
            or self.offline
            or (self.reached is not None and self.reached >= time)
        )


class Align(Operator):
    """Pair each leader sample with the nearest follower samples in tolerance.

    Emits one pulse per decided leader, without adding a time axis. With
    ``layout='fields'`` every input keeps its name, payload and context;
    with ``layout='batch'`` the members form one stationary ``samples`` axis
    in declared input order, whose root carries no sample or temporal
    context. A missing member stays absent (``fields``) or filtered at its
    position (``batch``).
    """

    type = "roboflow_core/align@v1"
    Params = AlignParams
    input_roles = ("input",)

    @classmethod
    def plan_ports(
        cls, name: str, params: AlignParams, inputs: Sequence[OperatorInput]
    ) -> Mapping[str, OperatorPort]:
        """Plan one port per input, or one ``samples`` port for ``batch``.

        Args:
            name: Declared operator name.
            params: Validated parameters.
            inputs: The ``input`` role inputs.

        Returns:
            Port name to planned port.

        Raises:
            WorkflowCompileError: With fewer than two inputs, an unknown
                leader or, for ``batch``, inputs of different kinds.
            OperatorInputError: For a grouped input; ``field_path`` is
                ``("input", name)``.
        """

        def fail(message: str) -> WorkflowCompileError:
            return WorkflowCompileError(
                f"$operators.{name} ({cls.type}): {message}",
                step_path=operator_step_path(name),
            )

        names = [item.name for item in inputs]
        if len(inputs) < 2:
            raise fail(f"alignment needs at least two inputs, got {names}")
        for item in inputs:
            if item.layout.depth:
                raise OperatorInputError(
                    f"$operators.{name} ({cls.type}) input {item.name!r} has axes "
                    f"{list(item.layout.axis_ids)}; this version aligns ungrouped "
                    "values only",
                    step_path=operator_step_path(name),
                    role=item.role,
                    input=item.name,
                    axis_id=item.layout.axis_ids[0],
                )
        candidates = (
            (params.leader,) if isinstance(params.leader, str) else params.leader
        )
        for candidate in candidates or ():
            if candidate not in names:
                raise fail(f"leader {candidate!r} is not one of the inputs {names}")

        if params.layout == "fields":
            ports = {item.name: OperatorPort(*item.kinds) for item in inputs}
            return ports

        kind_sets = {
            item.name: sorted(kind.name for kind in item.kinds) for item in inputs
        }
        if len({tuple(kinds) for kinds in kind_sets.values()}) > 1:
            raise fail(
                f"layout 'batch' puts every input on one axis and needs the same "
                f"kinds for all of them, got {kind_sets}"
            )
        ports = {BATCH_PORT: OperatorPort(*inputs[0].kinds, layout=_batch_layout(name))}

        return ports

    def __init__(
        self, *, name: str, params: AlignParams, inputs: Sequence[OperatorInput]
    ):
        super().__init__(name=name, params=params, inputs=inputs)
        self._names = [item.name for item in self.inputs]
        self._leaders = (
            (params.leader,)
            if isinstance(params.leader, str)
            else params.leader or (self._names[0],)
        )
        self._leader = self._leaders[0]
        self._preferences = params.preferences
        self._selected: Optional[AlignmentPreference] = None
        self._clock = None
        self._pending = {item: deque() for item in self._names}
        self._last_context = {}
        self._returning = set()
        self._excluded = set()
        self._generation = 0
        self._events = deque(maxlen=64)
        self._followers = [item for item in self._names if item != self._leader]
        self._tolerance = Fraction(params.tolerance_ms, 1000)
        self._timelines = {item: _Timeline() for item in self._names}
        self._last_leader: Optional[Fraction] = None
        self._layout = _batch_layout(name)

    def push(self, arrivals: Sequence[Arrival]) -> List[OperatorPulse]:
        """Ingest the inputs of one upstream pulse together, then decide.

        Args:
            arrivals: Arrivals of one upstream pulse.

        Returns:
            One pulse per leader decided now.

        Raises:
            OperatorError: When a present value has no usable timestamp, or
                an input retains more than ``max_pending`` values.
        """
        now = time.monotonic_ns() if self.params.max_wait_ms is not None else 0
        emitted = self.expire(now) if self.params.max_wait_ms is not None else []
        deadline = (
            None
            if self.params.max_wait_ms is None
            else now + self.params.max_wait_ms * 1_000_000
        )
        # A returning input can clear all queues. Resolve that transition
        # before admitting any member of the same upstream pulse.
        if self._returning:
            resumed = {}
            for arrival in arrivals:
                if not arrival.entry.is_effectively_filtered():
                    context = arrival.entry.metadata.temporal_at(())
                    self._last_context[arrival.input] = context
                    if arrival.input in self._returning:
                        resumed[arrival.input] = context
            for name in resumed:
                self._timelines[name].offline = False
            for name, context in resumed.items():
                self._resume(name, context)

        for arrival in arrivals:
            if arrival.entry.is_effectively_filtered():
                self.counters.filtered += 1
                continue

            name = arrival.input
            if self._timelines[name].offline:
                self.counters.evicted += 1
                continue

            context = arrival.entry.metadata.temporal_at(())
            self._last_context[name] = context
            if self._timelines[self._leader].offline:
                self.counters.evicted += 1
                continue

            if self._selected is None:
                self._pending[name].append((arrival, deadline))
            else:
                self._ingest(arrival, deadline)

        self._negotiate()
        emitted.extend(self._decide(now_ns=now))
        self._evict()
        emitted.extend(self._check_bounds())
        return emitted

    def end_input(self, name: str) -> List[OperatorPulse]:
        """Treat input ``name`` as advanced to infinity and decide again.

        Args:
            name: Input whose domain terminated.

        Returns:
            Pulses of leaders decidable now.
        """
        self._timelines[name].ended = True
        self._negotiate()
        emitted = self._decide()
        self._evict()

        return emitted

    def finish(self, reason: TerminationReason) -> List[OperatorPulse]:
        """Decide every retained leader with what is retained, then release.

        On ``stop`` the inputs are treated as ended, so ``missing`` decides
        leaders that still wait for a follower.

        Args:
            reason: ``eof`` or ``stop``.

        Returns:
            Pulses of the remaining leaders.
        """
        for timeline in self._timelines.values():
            timeline.ended = True
        self._negotiate()
        emitted = self._decide()
        self._evict()
        self._release()

        return emitted

    def close(self) -> None:
        """Release every retained value."""
        self._release()

    def drain_events(self) -> list:
        """Return and clear alignment lifecycle notifications in emission order."""
        events = list(self._events)
        self._events.clear()
        return events

    def _notify(self, event: str, reason: str) -> None:
        self._events.append(
            (
                event,
                {
                    "operator": self.name,
                    "reason": reason,
                    "leader": self._leader,
                    "timestamp_source": self._selected.source if self._selected else "",
                    "clock": self._clock or "",
                    "generation": self._generation,
                },
            )
        )

    def next_deadline_ns(self) -> Optional[int]:
        """Return the oldest leader's monotonic deadline, if any."""
        if self.params.max_wait_ms is None:
            return None

        queue = self._pending[self._leader]
        if queue:
            return queue[0][1]

        leaders = self._timelines[self._leader].samples
        return leaders[0].deadline_ns if leaders else None

    def expire(self, now_ns: int) -> List[OperatorPulse]:
        """Resolve due leaders using only observations already admitted.

        Args:
            now_ns: Current monotonic host time in nanoseconds.

        Returns:
            Aligned pulses ready at this deadline.
        """
        deadline = self.next_deadline_ns()
        if deadline is None or now_ns < deadline:
            return []

        self._negotiate(force=True)
        emitted = self._decide(now_ns=now_ns)
        self._evict()
        return emitted

    def _common(self, contexts):
        for pref in self._preferences:
            clock = pref.clock
            for context in contexts:
                stamp = getattr(context, _coverage(pref.source), None)
                if not isinstance(stamp, Timestamp):
                    break
                if clock is not None and clock != stamp.clock_id:
                    break
                clock = stamp.clock_id
            else:
                if clock is not None and (pref.source, clock) not in self._excluded:
                    return pref, clock

        raise OperatorError(
            "no common timestamp source and clock among align_by preferences",
            operator=self.name,
        )

    def _select(self, preference: AlignmentPreference, clock: str) -> None:
        self._clock = clock
        self._selected = preference
        self._tolerance = Fraction(preference.tolerance_ms, 1000)

    def _negotiate(self, *, force: bool = False) -> None:
        if self._selected is not None or not any(self._pending.values()):
            return

        if len(self._preferences) == 1 and self._preferences[0].clock:
            pref = self._preferences[0]
            self._select(pref, pref.clock)
        else:
            if not force and any(
                not self._pending[name] and not timeline.ended and not timeline.offline
                for name, timeline in self._timelines.items()
            ):
                return

            contexts = [
                arrival.entry.metadata.temporal_at(())
                for queue in self._pending.values()
                for arrival, _ in queue
            ]
            self._select(*self._common(contexts))
            self._returning.update(
                name
                for name, queue in self._pending.items()
                if not queue
                and not self._timelines[name].ended
                and not self._timelines[name].offline
            )

        self._notify("alignment_initialized", "clock_selected")
        if self._selected != self._preferences[0]:
            self._notify("alignment_degraded", "fallback_clock")

        for queue in self._pending.values():
            while queue:
                arrival, deadline = queue.popleft()
                self._ingest(arrival, deadline)

    def _clear_samples(self, name: str) -> None:
        timeline = self._timelines[name]
        count = len(timeline.samples) + len(self._pending[name])
        if name == self._leader:
            self.counters.dropped += count
        else:
            self.counters.evicted += count
        timeline.samples.clear()
        self._pending[name].clear()

    def _change_leader(self) -> None:
        candidate = next(
            (
                name
                for name in self._leaders
                if not self._timelines[name].offline and not self._timelines[name].ended
            ),
            None,
        )
        if candidate is None or candidate == self._leader:
            return

        for name in self._names:
            self._clear_samples(name)
        self._leader = candidate
        self._last_leader = None
        self._followers = [name for name in self._names if name != candidate]
        self._generation += 1
        self._notify("alignment_reset", "leader_changed")

    def source_status(self, inputs: Sequence[str], status: str) -> List[OperatorPulse]:
        """Process a source transition for all its alignment inputs together.

        Args:
            inputs: Operator input names supplied by the affected source.
            status: Source lifecycle event name.

        Returns:
            Decisions made possible by the source transition.
        """
        if status == "source_reconnected":
            self._returning.update(inputs)
            return []
        if status not in ("source_disconnected", "source_reconnect_exhausted"):
            return []

        self._returning.difference_update(inputs)
        changed = [name for name in inputs if not self._timelines[name].offline]
        if not changed:
            return []

        for name in changed:
            self._timelines[name].offline = True
        self._notify("alignment_degraded", status)
        self._negotiate(force=self._leader in changed)
        emitted = self._decide()
        if self._leader in changed:
            # Close the old reference interval before switching cadence.
            while self._timelines[self._leader].samples:
                emitted.extend(self._decide(force_one=True))
            for name in self._names:
                self._clear_samples(name)
        else:
            for name in changed:
                self._clear_samples(name)
        self._change_leader()
        self._evict()
        return emitted

    def _resume(self, name, context):
        timeline = self._timelines[name]
        self._returning.remove(name)
        if self._selected is not None:
            stamp = getattr(context, _coverage(self._selected.source), None)
            same = isinstance(stamp, Timestamp) and stamp.clock_id == self._clock
            rollback = (
                same
                and timeline.reached is not None
                and stamp.seconds <= timeline.reached
            )
            if not same or rollback:
                if rollback:
                    self._excluded.add((self._selected.source, self._clock))
                contexts = [
                    value
                    for key, value in self._last_context.items()
                    if not self._timelines[key].offline
                    and not self._timelines[key].ended
                ]
                self._select(*self._common(contexts))
                for key, item in self._timelines.items():
                    self._clear_samples(key)
                    item.reached = None
                self._last_leader = None
                self._generation += 1
                self._notify("alignment_reset", "clock_discontinuity")
                if self._selected != self._preferences[0]:
                    self._notify("alignment_degraded", "fallback_clock")

        self._change_leader()
        if not self._returning and not any(
            item.offline for item in self._timelines.values()
        ):
            self._notify("alignment_restored", "inputs_available")

    def _ingest(self, arrival: Arrival, deadline: Optional[int]) -> None:
        time = self._time_of(arrival)
        timeline = self._timelines[arrival.input]
        if timeline.reached is not None and time <= timeline.reached:
            self.counters.late += 1
            if self.params.late == "fail":
                raise OperatorError(
                    f"non-increasing timestamp {time} after {timeline.reached} on "
                    f"clock {self._clock!r}",
                    operator=self.name,
                    input=arrival.input,
                )
            return

        timeline.reached = time
        timeline.samples.append(
            _Sample(time=time, arrival=arrival, deadline_ns=deadline)
        )

    def _time_of(self, arrival: Arrival) -> Fraction:
        """Exact seconds of the arrival's coverage on the declared clock."""
        coverage_name = _coverage(self._selected.source)
        context = arrival.entry.metadata.temporal_at(())
        coverage = getattr(context, coverage_name) if context is not None else None
        origin = f"value of pulse {arrival.pulse.source}#{arrival.pulse.sequence}"
        if coverage is None:
            raise OperatorError(
                f"{origin} has no {coverage_name}; alignment needs a Timestamp on "
                f"clock {self._clock!r}",
                operator=self.name,
                input=arrival.input,
            )
        if not isinstance(coverage, Timestamp):
            raise OperatorError(
                f"{origin} has a {type(coverage).__name__} {coverage_name}; "
                "alignment compares Timestamp points",
                operator=self.name,
                input=arrival.input,
            )
        if coverage.clock_id != self._clock:
            raise OperatorError(
                f"{origin} is on clock {coverage.clock_id!r}, not the declared clock "
                f"{self._clock!r}; incompatible clocks are never compared",
                operator=self.name,
                input=arrival.input,
            )

        return coverage.seconds

    def _decide(self, *, now_ns=None, force_one=False) -> List[OperatorPulse]:
        emitted = []
        leaders = self._timelines[self._leader].samples
        while leaders:
            leader = leaders[0]
            horizon = leader.time + self._tolerance
            expired = (
                leader.deadline_ns is not None
                and now_ns is not None
                and now_ns >= leader.deadline_ns
            )
            if (
                not force_one
                and not expired
                and not all(
                    self._timelines[name].has_reached(horizon)
                    for name in self._followers
                )
            ):
                break

            force_one = False
            leaders.popleft()
            self._last_leader = leader.time
            matches = {
                name: self._nearest(name, leader.time) for name in self._followers
            }
            pulse = self._pair(leader, matches)
            if pulse is not None:
                emitted.append(pulse)

        return emitted

    def _nearest(self, name: str, time: Fraction) -> Optional[_Sample]:
        """The follower value closest to ``time`` within tolerance; earlier on ties."""
        candidates = [
            sample
            for sample in self._timelines[name].samples
            if abs(sample.time - time) <= self._tolerance
        ]
        nearest = min(
            candidates,
            key=lambda sample: (abs(sample.time - time), sample.time),
            default=None,
        )

        return nearest

    def _pair(
        self, leader: _Sample, matches: Mapping[str, Optional[_Sample]]
    ) -> Optional[OperatorPulse]:
        if self.params.missing == "drop" and any(
            sample is None for sample in matches.values()
        ):
            self.counters.dropped += 1
            return None

        if self.params.consume == "once":
            for name, sample in matches.items():
                if sample is not None:
                    self._timelines[name].samples.remove(sample)

        members = {**matches, self._leader: leader}
        present = {
            name: members[name].arrival
            for name in self._names
            if members[name] is not None
        }
        if self.params.layout == "fields":
            ports = {name: arrival.entry for name, arrival in present.items()}
        else:
            ports = {BATCH_PORT: self._batch_entry(present)}
        causes = dict.fromkeys(arrival.pulse for arrival in present.values())
        pulse = OperatorPulse(ports=ports, causes=tuple(causes))

        return pulse

    def _batch_entry(self, present: Mapping[str, Arrival]) -> Entry:
        """Members at their declared positions; a missing one stays filtered."""
        positions = [(position,) for position in range(len(self._names))]
        values, sample, temporal = {}, {(): None}, {(): None}
        for index, name in zip(positions, self._names):
            if name not in present:
                continue
            member = present[name].entry
            values[index] = member.values[()]
            sample[index] = member.metadata.sample_at(())
            temporal[index] = member.metadata.temporal_at(())
        entry = Entry(
            layout=self._layout,
            metadata=EntryMetadata(sample=sample, temporal=temporal),
            children={(): tuple(positions)},
            values=values,
            filtered=frozenset(index for index in positions if index not in values),
        )

        return entry

    def _evict(self) -> None:
        """Release follower values no pending or future leader can match."""
        leader = self._timelines[self._leader]
        for name in self._followers:
            samples = self._timelines[name].samples
            before = len(samples)
            if leader.samples:
                oldest = leader.samples[0].time - self._tolerance
                while samples and samples[0].time < oldest:
                    samples.popleft()
            elif leader.ended:
                samples.clear()
            elif self._last_leader is not None:
                # Future leaders are later than the last one decided.
                newest_useless = self._last_leader - self._tolerance
                while samples and samples[0].time <= newest_useless:
                    samples.popleft()
            self.counters.evicted += before - len(samples)

    def _check_bounds(self) -> List[OperatorPulse]:
        emitted = []
        limit = self.params.max_pending
        if (
            self.params.on_overflow == "resolve_oldest"
            and len(self._pending[self._leader]) > limit
        ):
            self._negotiate(force=True)
        for name, timeline in self._timelines.items():
            retained = len(timeline.samples) + len(self._pending[name])
            self.counters.peak_retained = max(self.counters.peak_retained, retained)
            if retained <= limit:
                continue

            if self.params.on_overflow == "resolve_oldest":
                if name == self._leader:
                    emitted.extend(self._decide(force_one=True))
                    self._evict()
                else:
                    queue = self._pending[name] or timeline.samples
                    while len(queue) > limit:
                        queue.popleft()
                        self.counters.evicted += 1
                continue

            raise OperatorError(
                f"retains {retained} values, above max_pending={limit}. "
                f"{self._waiting_reason(name)} Raise max_pending, or make the "
                "slower inputs emit more often",
                operator=self.name,
                input=name,
            )

        return emitted

    def _waiting_reason(self, name: str) -> str:
        if self._pending[name]:
            return "Waiting for a common timestamp source."
        leaders = self._timelines[self._leader].samples
        if name != self._leader:
            return (
                f"Its values are ahead of leader {self._leader!r} and wait for "
                "leaders that have not arrived."
            )

        horizon = leaders[0].time + self._tolerance
        waiting_for = [
            follower
            for follower in self._followers
            if not self._timelines[follower].has_reached(horizon)
        ]

        return (
            f"The oldest leader at {float(leaders[0].time)}s waits for {waiting_for} "
            f"to reach {float(horizon)}s."
        )

    def _release(self) -> None:
        for queue in self._pending.values():
            queue.clear()
        self._last_context.clear()
        for timeline in self._timelines.values():
            timeline.samples.clear()


def _coverage(source: str) -> str:
    return "observed_coverage" if source == "observation" else f"{source}_coverage"


def _batch_layout(operator_name: str) -> EntryLayout:
    axis = Axis(f"operators.{operator_name}:samples", AXIS_KIND_SAMPLE, stationary=True)
    layout = EntryLayout((axis,))

    return layout
