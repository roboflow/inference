"""Public opt-in failure contracts for Workflows V2 block implementations."""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Tuple

from roboflow_workflows.v2.engine.errors import ContractError, WorkflowCompileError


ERROR_POLICIES = ("fail", "continue")
RECOVERY_MODES = ("strict", "best_effort")


class Recovery(str, Enum):
    """Finest safe boundary for a declared recoverable failure."""

    NONE = "none"
    CALL = "call"
    INVOCATION = "invocation"


@dataclass(frozen=True)
class RecoveryCapabilities:
    """Declare the safe recovery boundary of each implementation method.

    Args:
        run: Covers run and its equivalent phase graph, including native batches.
        run_many: INVOCATION requires returning individual InvocationFailure rows.
    """

    run: Recovery = Recovery.NONE
    run_many: Recovery = Recovery.NONE

    def __post_init__(self) -> None:
        if not all(isinstance(item, Recovery) for item in (self.run, self.run_many)):
            raise ContractError("Recovery capabilities must use Recovery members")


def _check_code(code: str) -> None:
    if not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
        raise ContractError("Expected a bounded lowercase failure code")


class RecoverableExecutionError(Exception):
    """Report a safe whole-call failure after restoring internal consistency.

    Args:
        code: Stable diagnostic identifier without request data or secrets.
    """

    def __init__(self, code: str):
        _check_code(code)
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class InvocationFailure:
    """Return in place of one failed result in an isolated run_many call.

    Args:
        code: Stable diagnostic identifier without request data or secrets.
    """

    code: str

    def __post_init__(self) -> None:
        _check_code(self.code)


@dataclass(frozen=True)
class FailureRecord:
    """One recovered call or row in a pulse.

    Args:
        step: Path of the producing block.
        indices: Logical indices invalidated by the failure.
        code: Bounded diagnostic identifier.
    """

    step: Tuple[str, ...]
    indices: Tuple[Tuple[int, ...], ...]
    code: str


@dataclass(frozen=True)
class Policy:
    """Resolved workflow or step recovery settings.

    Args:
        on_error: Propagate failures or continue where safe.
        recovery_mode: Whether the compiler must guarantee invocation isolation.
    """

    on_error: str = "fail"
    recovery_mode: str = "best_effort"

    @property
    def strict(self) -> bool:
        """Whether isolation is a compile-time requirement."""
        return self.on_error == "continue" and self.recovery_mode == "strict"

    def override(self, settings: dict, *, location: str) -> "Policy":
        """Resolve local overrides.

        Args:
            settings: Explicit execution settings.
            location: Location for definition diagnostics.

        Returns:
            Inherited policy with the supplied fields replaced.
        """
        action = settings.get("on_error", self.on_error)
        mode = settings.get("recovery_mode", self.recovery_mode)
        if action not in ERROR_POLICIES:
            raise WorkflowCompileError(f"{location}.on_error must be fail or continue")

        if mode not in RECOVERY_MODES:
            raise WorkflowCompileError(
                f"{location}.recovery_mode must be strict or best_effort"
            )

        policy = Policy(on_error=action, recovery_mode=mode)
        return policy


def _capabilities(owner: type, *, fail) -> RecoveryCapabilities:
    value = getattr(owner, "recovery", RecoveryCapabilities())
    if not isinstance(value, RecoveryCapabilities):
        raise fail("recovery must be a RecoveryCapabilities declaration")

    if value.run_many != Recovery.NONE and not hasattr(owner, "run_many"):
        raise fail("run_many recovery requires a run_many implementation")

    return value


def _coalescing_blocker(spec, selected, *, phased: bool):
    if not selected.run_many:
        return "implementation has no run_many"
    if phased:
        return "phased execution"
    if spec.accepts_batches:
        return "batch delivery"
    if not spec.prunable:
        return "block is not prunable"
    if spec.is_control:
        return "control block"
    if spec.mutates:
        return "mutates inputs"
    if spec.events:
        return "declares events"
    if spec.retains_inputs or spec.retains_outputs:
        return "retains inputs or outputs"
    if any(resource.name == "managed_state" for resource in selected.resources):
        return "uses managed state"

    return None
