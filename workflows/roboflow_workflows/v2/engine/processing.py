"""Block-local state declarations and compile-time storage negotiation."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Tuple, Union

from roboflow_workflows.v2.engine.errors import ContractError


class StatePartition(str, Enum):
    """Logical ownership of a step's state."""

    SOURCE = "source"
    GLOBAL = "global"


class StateLifetime(str, Enum):
    """How long the execution host retains state."""

    AUTO = "auto"
    INVOCATION = "invocation"
    SESSION = "session"


class StateStorage(str, Enum):
    """Storage requested by the host or selected for a step."""

    AUTO = "auto"
    NATIVE = "native"
    PERSISTENT = "persistent"


class StateOnError(str, Enum):
    """Disposition of an implementation's state after a failed call."""

    DISCARD = "discard"
    PRESERVE = "preserve"


class StorageFailure(str, Enum):
    """Host policy when persistent state becomes unavailable."""

    FAIL = "fail"
    RESTART_LOCAL = "restart_local"


@dataclass(frozen=True)
class OrderedAccess:
    """Ordered access for a whole invocation, one phase, or an inclusive phase range."""

    start: Optional[str] = None
    end: Optional[str] = None
    phase: Optional[str] = None

    def __post_init__(self) -> None:
        for name in (self.start, self.end, self.phase):
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise ContractError("OrderedAccess requires non-empty phase names")
        if (self.start is None) != (self.end is None) or (
            self.phase is not None and self.start is not None
        ):
            raise ContractError("OrderedAccess accepts phase or both start and end")

    def validate(self, graph, *, fail) -> None:
        """Check endpoints against the declared phase graph without running it."""
        first, last = self.phase or self.start, self.phase or self.end
        if first is None:
            return

        names = [phase.name for phase in graph.phases] if graph else []
        if first not in names or last not in names:
            raise fail(
                f"OrderedAccess {first!r} to {last!r} requires declared phases in {names}"
            )
        if names.index(first) > names.index(last):
            raise fail(f"OrderedAccess start {first!r} follows end {last!r}")


@dataclass(frozen=True)
class NativeState:
    """A local object created on first access to its partition."""

    factory: Callable[[], Any]
    storage = StateStorage.NATIVE

    def __post_init__(self) -> None:
        if not callable(self.factory):
            raise ContractError("NativeState factory must be callable")


@dataclass(frozen=True)
class SerializableState:
    """A versioned state object with explicit encoding and decoding."""

    factory: Callable[[], Any]
    serialize: Callable[[Any], Any]
    deserialize: Callable[[Any], Any]
    schema_version: int = 1
    storage = StateStorage.PERSISTENT

    def __post_init__(self) -> None:
        for name in ("factory", "serialize", "deserialize"):
            if not callable(getattr(self, name)):
                raise ContractError(f"SerializableState {name} must be callable")
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ContractError(
                "SerializableState schema_version must be a positive integer"
            )


StateRepresentation = Union[NativeState, SerializableState]
StorageRequest = Union[StateStorage, Tuple[StateStorage, ...]]


@dataclass(frozen=True)
class StateRequirements:
    """One implementation's state contract, in representation preference order."""

    partition: StatePartition
    representations: Tuple[StateRepresentation, ...]
    access: OrderedAccess = OrderedAccess()
    on_error: StateOnError = StateOnError.DISCARD

    def __post_init__(self) -> None:
        if not isinstance(self.partition, StatePartition):
            raise ContractError("partition must be a StatePartition")
        if not isinstance(self.on_error, StateOnError):
            raise ContractError("on_error must be a StateOnError")
        if not isinstance(self.access, OrderedAccess):
            raise ContractError("access must be OrderedAccess")
        if (
            not isinstance(self.representations, (list, tuple))
            or not self.representations
        ):
            raise ContractError(
                "representations must list at least one state representation"
            )
        reps = tuple(self.representations)
        if not all(isinstance(rep, (NativeState, SerializableState)) for rep in reps):
            raise ContractError(
                "representations must contain only NativeState or SerializableState"
            )
        if len({rep.storage for rep in reps}) != len(reps):
            raise ContractError("representations repeats a storage type")
        object.__setattr__(self, "representations", reps)

    def representation(self, storage: StateStorage) -> StateRepresentation:
        """Return the representation for a negotiated concrete storage type."""
        for rep in self.representations:
            if rep.storage == storage:
                return rep
        raise ContractError(f"No state representation for {storage!r}")

    def describe(self) -> dict:
        """Expose the declaration without exposing factories or invoking them."""
        return {
            "partition": self.partition.value,
            "representations": [
                (
                    {"storage": rep.storage.value, "schema_version": rep.schema_version}
                    if isinstance(rep, SerializableState)
                    else {"storage": rep.storage.value}
                )
                for rep in self.representations
            ],
            "access": {
                "phase": self.access.phase,
                "start": self.access.start,
                "end": self.access.end,
            },
            "on_error": self.on_error.value,
        }


def validate_storage_request(storage: StorageRequest, failure: StorageFailure) -> None:
    """Check deployment options even for workflows without stateful steps."""
    if not isinstance(failure, StorageFailure):
        raise ContractError("on_storage_failure must be a StorageFailure")
    if isinstance(storage, StateStorage):
        return
    if (
        not isinstance(storage, tuple)
        or not storage
        or not all(isinstance(value, StateStorage) for value in storage)
    ):
        raise ContractError(
            "state_storage must be a StateStorage or a non-empty tuple of StateStorage"
        )
    if len(set(storage)) != len(storage):
        raise ContractError("state_storage repeats a storage choice")


def resolve_storage(
    requirements: StateRequirements, request: StorageRequest, failure: StorageFailure
) -> Optional[Tuple[int, StateStorage]]:
    """Return preference rank and concrete storage, or None if incompatible."""
    preferences = request if isinstance(request, tuple) else (request,)
    supported = tuple(rep.storage for rep in requirements.representations)
    if failure is StorageFailure.RESTART_LOCAL and StateStorage.NATIVE not in supported:
        return None

    for rank, preference in enumerate(preferences):
        if preference is StateStorage.AUTO:
            return rank, supported[0]
        if preference in supported:
            return rank, preference
    return None
