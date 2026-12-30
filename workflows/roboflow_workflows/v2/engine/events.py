"""Event declarations of V2 blocks and workflow signals.

A block declares the events it may emit next to its outputs::

    class ZoneCounter(Block):
        type = "demo/zone_counter@v1"
        outputs = {"count": Output(INTEGER_KIND)}
        events = {
            "threshold_crossed": Event(
                {"count": INTEGER_KIND, "frame": IMAGE_KIND},
                description="The per-source count reached the threshold.",
            )
        }

An ``Event`` names its payload fields and their kinds, as ``Output`` does for
step outputs. Workflow handlers subscribe with ``$steps.<step>.events.<name>``
and bind a subset of the fields with ``$event.<field>``. Workflow ``signals``
use the same ``Event`` shape for external ingress.

The module only imports kinds and errors, so the declaration, the compiler and
the runtime can all import it without cycles.
"""

import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from roboflow_workflows.v2.data.kinds import (
    INTEGER_KIND,
    STRING_KIND,
    WILDCARD_KIND,
    WILDCARD_KIND_NAME,
    Kind,
    normalize_kinds,
)
from roboflow_workflows.v2.engine.errors import ContractError

EVENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")


class EventPayloadError(ContractError):
    """An emitted event payload does not match its declaration.

    Args:
        message: Human-readable explanation.
        event: Name of the event.
    """

    def __init__(self, message: str, *, event: str):
        super().__init__(message)
        self.event = event


@dataclass(frozen=True)
class Event:
    """Declared payload of one event.

    Args:
        fields: Field name to one ``Kind`` or an iterable of kinds. An empty
            iterable means the wildcard kind. An event without fields is a
            pure notification.
        description: Human-readable meaning of the event.

    Raises:
        ContractError: On a field name that is not a selector segment, or on
            kinds that are not ``Kind`` objects.
    """

    fields: Mapping[str, Tuple[Kind, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.fields, Mapping):
            raise ContractError(
                f"Event fields must be a mapping of field name to kinds, got "
                f"{type(self.fields).__name__}"
            )
        if not isinstance(self.description, str):
            raise ContractError("Event description must be a string")

        normalized = {}
        for name, kinds in self.fields.items():
            if not isinstance(name, str) or not EVENT_NAME.fullmatch(name):
                raise ContractError(
                    f"Event field name {name!r} must be letters, digits, '_' or "
                    "'-', starting with a letter or '_'"
                )
            declared = (kinds,) if isinstance(kinds, Kind) else kinds
            if not isinstance(declared, Iterable) or isinstance(declared, str):
                raise ContractError(
                    f"Event field '{name}' must declare a Kind or a list of kinds, "
                    f"got {kinds!r}"
                )
            normalized[name] = normalize_kinds(
                declared, context=f"Event field '{name}'"
            )
        object.__setattr__(self, "fields", MappingProxyType(normalized))

    def kind_names(self, field_name: str) -> Tuple[str, ...]:
        """Kind names of one field.

        Args:
            field_name: Declared field name.

        Returns:
            Kind names in declaration order.
        """
        names = tuple(kind.name for kind in self.fields[field_name])

        return names

    def check_payload(self, name: str, values: Mapping[str, Any]) -> None:
        """Validate one emitted payload against this declaration.

        Every declared field must be present and no other field is allowed.
        Each value must pass at least one declared kind's check. An event
        field is explicit data, so ``None`` must also pass this check. Wildcards
        and kinds without a validator accept every value.

        Args:
            name: Event name, used in messages.
            values: Emitted field values.

        Raises:
            EventPayloadError: On missing or unknown fields or a value that no
                declared kind accepts.
        """
        missing = [item for item in self.fields if item not in values]
        unknown = [item for item in values if item not in self.fields]
        if missing or unknown:
            raise EventPayloadError(
                f"Event '{name}' declares fields {sorted(self.fields)}; "
                f"missing {sorted(missing)}, unknown {sorted(unknown)}",
                event=name,
            )
        for field_name, value in values.items():
            kinds = self.fields[field_name]
            if not any(_accepts(kind, value) for kind in kinds):
                raise EventPayloadError(
                    f"Event '{name}' field '{field_name}' got "
                    f"{type(value).__name__}, which none of the kinds "
                    f"{list(self.kind_names(field_name))} accepts",
                    event=name,
                )

    def describe(self) -> Mapping[str, Any]:
        """Describe the event as JSON-friendly data.

        Returns:
            ``{"fields": {name: [kind names]}, "description": ...}``.
        """
        description = {
            "fields": {name: list(self.kind_names(name)) for name in self.fields},
            "description": self.description,
        }

        return description


def _accepts(kind: Kind, value: Any) -> bool:
    if kind.name == WILDCARD_KIND_NAME or kind.validate is None:
        return True
    try:
        kind.check(value)
    except ContractError:
        return False

    return True


def validate_events(
    declared: Any, *, owner: str, fail: Optional[Any] = None
) -> Mapping[str, Event]:
    """Validate an ``events`` declaration of a block or a workflow.

    Args:
        declared: Mapping of event name to ``Event``.
        owner: Who declares the events, used in messages.
        fail: Optional ``message -> Exception`` factory; defaults to
            ``ContractError``.

    Returns:
        Read-only mapping of event name to ``Event``.

    Raises:
        ContractError: Or the exception built by ``fail``, on a declaration
            that is not a mapping, a bad event name or a value that is not an
            ``Event``.
    """
    make_error = fail if fail is not None else ContractError
    if not isinstance(declared, Mapping):
        raise make_error(
            f"{owner} events must be a mapping of name to Event, got "
            f"{type(declared).__name__}"
        )

    events = {}
    for name, event in declared.items():
        if not isinstance(name, str) or not EVENT_NAME.fullmatch(name):
            raise make_error(
                f"{owner} event name {name!r} must be letters, digits, '_' or "
                "'-', starting with a letter or '_'"
            )
        if not isinstance(event, Event):
            raise make_error(
                f"{owner} event '{name}' must be an Event, got "
                f"{type(event).__name__}"
            )
        events[name] = event

    return MappingProxyType(events)


HANDLER_FAILED = Event(
    fields={
        "handler": STRING_KIND,
        "mode": STRING_KIND,
        "origin": STRING_KIND,
        "category": STRING_KIND,
        "sequence": INTEGER_KIND,
    },
    description=(
        "An active workflow handler failed. The selector, scheduling mode, "
        "origin selector, failure category and triggering event sequence "
        "exclude exception text and input values."
    ),
)


SOURCE_EVENTS = MappingProxyType(
    {
        name: Event(
            fields={
                "source_id": STRING_KIND,
                "connection_generation": INTEGER_KIND,
                "attempt": INTEGER_KIND,
                "disconnection_duration_ms": INTEGER_KIND,
                "reason": STRING_KIND,
            },
            description=description,
        )
        for name, description in (
            ("source_disconnected", "A source lost its connection."),
            ("source_reconnecting", "A source is attempting to reconnect."),
            ("source_reconnected", "A source received data on a new connection."),
            ("source_reconnect_exhausted", "A source exhausted its recovery attempts."),
        )
    }
)


@dataclass(frozen=True)
class SourceLifecycle:
    """A source status change returned by read() independently of data pulses.

    Args:
        event: Name of one of the source system events.
        source_id: Stable logical member identifier.
        connection_generation: Number of successful recoveries in this run.
        attempt: One-based retry number, or zero at disconnection.
        disconnection_duration_ms: Elapsed outage in milliseconds.
        reason: Non-sensitive reason code for the outage.
    """

    event: str
    source_id: str
    connection_generation: int
    attempt: int
    disconnection_duration_ms: int
    reason: str

    def __post_init__(self) -> None:
        if self.event not in SOURCE_EVENTS or not self.source_id:
            raise ContractError("Expected a source lifecycle event and source ID")
        SOURCE_EVENTS[self.event].check_payload(self.event, self.payload())
        if (
            min(
                self.connection_generation, self.attempt, self.disconnection_duration_ms
            )
            < 0
        ):
            raise ContractError("Source lifecycle counters cannot be negative")

    def payload(self) -> Dict[str, Any]:
        """Return the fields exposed to handlers and state transitions."""
        fields = dict(vars(self))
        del fields["event"]

        return fields


ALIGNMENT_EVENTS = MappingProxyType(
    {
        name: Event(
            fields={
                "operator": STRING_KIND,
                "reason": STRING_KIND,
                "timestamp_source": STRING_KIND,
                "clock": STRING_KIND,
                "leader": STRING_KIND,
                "generation": INTEGER_KIND,
            },
            description=description,
        )
        for name, description in (
            (
                "alignment_initialized",
                "The operator established an alignment timeline.",
            ),
            (
                "alignment_degraded",
                "The operator cannot maintain its alignment policy.",
            ),
            ("alignment_reset", "The operator reset its alignment timeline."),
            ("alignment_restored", "The operator recovered from degraded alignment."),
        )
    }
)


@dataclass(frozen=True)
class AlignmentLifecycle:
    """A change to the shared timeline of an alignment operator.

    Args:
        event: Name of one of the alignment system events.
        operator: Declared operator name.
        reason: Non-sensitive reason code for the change.
        timestamp_source: Timestamp selection used to compare inputs.
        clock: Clock of the alignment timeline.
        leader: Input driving the timeline.
        generation: Non-negative alignment generation.
    """

    event: str
    operator: str
    reason: str
    timestamp_source: str
    clock: str
    leader: str
    generation: int

    def __post_init__(self) -> None:
        if self.event not in ALIGNMENT_EVENTS or not self.operator:
            raise ContractError("Expected an alignment lifecycle event and operator")
        ALIGNMENT_EVENTS[self.event].check_payload(self.event, self.payload())
        if self.generation < 0:
            raise ContractError("Alignment generation cannot be negative")

    def payload(self) -> Dict[str, Any]:
        """Return the fields exposed to handlers and global state machines."""
        fields = dict(vars(self))
        del fields["event"]

        return fields


PROCESSING_EVENT = Event(
    fields={"step": STRING_KIND, "reason": STRING_KIND, "source_id": WILDCARD_KIND},
    description="A step lost private state after a failed call, backend fallback or missing record.",
)


@dataclass(frozen=True)
class ProcessingLifecycle:
    """Sanitized notification of private state loss."""

    step: str
    reason: str
    source_id: Optional[str] = None

    def payload(self) -> Dict[str, Any]:
        """Return the step, loss reason and source ID when known.

        Returns:
            Event fields without the storage key or state contents.
        """
        return {"step": self.step, "reason": self.reason, "source_id": self.source_id}


MACHINE_EVENTS = MappingProxyType(
    {
        name: Event(
            fields={
                "machine": STRING_KIND,
                # The kind vocabulary has no nullable string. Validate this
                # field explicitly, preserving None for global instances.
                "source_id": WILDCARD_KIND,
                "state": STRING_KIND,
                "version": INTEGER_KIND,
                "generation": STRING_KIND,
                "reason": STRING_KIND,
            },
            description=description,
        )
        for name, description in (
            ("machine_state_lost", "An initialized machine lost its stored state."),
            (
                "machine_state_recovered",
                "A machine recovered according to its loss policy.",
            ),
            ("machine_state_reset", "A machine instance was explicitly reset."),
            (
                "machine_state_incompatible",
                "A stored record is incompatible with its machine.",
            ),
        )
    }
)


@dataclass(frozen=True)
class MachineLifecycle:
    """A machine record status change without the underlying record.

    Args:
        event: Name of one of the machine system events.
        machine: Scoped machine name.
        source_id: Logical source of the instance, or None for a global one.
        state: State name, empty when unknown.
        version: Transition version, zero when unknown.
        generation: Record generation, empty when unknown.
        reason: Non-sensitive reason code for the change.
    """

    event: str
    machine: str
    source_id: Optional[str]
    state: str
    version: int
    generation: str
    reason: str

    def __post_init__(self) -> None:
        if self.event not in MACHINE_EVENTS or not self.machine:
            raise ContractError("Expected a machine lifecycle event and machine name")
        MACHINE_EVENTS[self.event].check_payload(self.event, self.payload())
        if self.source_id is not None and (
            not isinstance(self.source_id, str) or not self.source_id
        ):
            raise ContractError("Machine source ID must be a non-empty string or None")
        if self.version < 0:
            raise ContractError("Machine version cannot be negative")

    def payload(self) -> Dict[str, Any]:
        """Return fields exposed to handlers and global state machines."""
        fields = dict(vars(self))
        del fields["event"]

        return fields
