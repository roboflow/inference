"""Shared lifecycle contract for active execution drivers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Protocol, Sequence, Tuple

from roboflow_workflows.v2.data.batch import Timestamp
from roboflow_workflows.v2.engine.active.pulses import OperatorSlot
from roboflow_workflows.v2.engine.controls import ControlSnapshot
from roboflow_workflows.v2.engine.errors import ActiveRunError
from roboflow_workflows.v2.engine.operators import OperatorPulse, TerminationReason
from roboflow_workflows.v2.engine.plan import PulseKey
from roboflow_workflows.v2.engine.sources import Emission

if TYPE_CHECKING:
    from roboflow_workflows.v2.engine.active.runtime import _SourceSlot


class _UpdateToken:
    """One reservation of a run's update boundary (``ActiveRun.apply_update``).

    ``acked`` and ``rejected`` are written under ``ActiveRun._lock`` and
    waited for on its condition: the driver acknowledges once every admitted
    pulse and domain end completed, or rejects when the run concluded first.
    """

    def __init__(self) -> None:
        self.acked = False
        self.rejected: Optional[str] = None
        # time.monotonic() when the driver paused admission.
        self.cut_at = 0.0


class _Driver(Protocol):
    """How an ``ActiveRun`` admits and executes pulses: serially or pipelined.

    ``ActiveRun`` and its readers call these methods. A driver may use
    from the run: ``run_id``, ``aborting``, ``pipeline_counters``,
    ``_slots``, ``_readers``, ``_owned`` (mark its own threads),
    ``_executor`` (pulses, seals and domain ends), ``_admitted`` (under its
    admission lock), ``_termination``, ``_fail``, ``_conclude``,
    ``_boundary_reached`` and ``_boundary_rejected``.

    Obligations of every driver:

    * call ``_conclude`` exactly once, after every reader called
      ``reader_finished`` and no pulse or domain end runs;
    * after an abort, close the operators (``_executor.close_operators()``)
      as soon as no work runs, without waiting for the readers;
    * call ``_conclude`` from its own thread. The pipelined driver concludes
      on its dispatcher after shutting down its workers and joining the
      readers. The serial driver concludes on its processor thread once
      every reader reported finished; it does not join the readers.

    A graph update pauses the driver (``pause``): admission of new pulses
    stops reversibly, nothing that was admitted is lost, a source that ends
    meanwhile is remembered but not sealed, and the driver reports
    ``_boundary_reached`` once no admitted pulse or domain end runs or
    waits. ``resume`` lifts the pause under whatever graph the session has
    then; a run that concluded before the boundary reports
    ``_boundary_rejected`` instead. Neither closes admission.
    """

    def start(self) -> None:
        """``ActiveRun._launch``, before any reader starts: start own threads."""

    def join(self, timeout: Optional[float]) -> bool:
        """Join the controller after logical completion; whether it exited."""

    def admit(
        self, slot: _SourceSlot, emission: Emission, *, observed: Timestamp
    ) -> bool:
        """A reader read ``emission``; ``False`` once admission is closed."""

    def source_status(self, source: str, status: str) -> None:
        """Sequence a connection transition between this reader's emissions."""

    def reader_finished(self, source: str) -> None:
        """Exactly once per reader: it closed its source or never started."""

    def close_admission(self) -> bool:
        """``ActiveRun._close_admission``; ``True`` only for the closing call."""

    def end_domain_later(self, domain: str, reason: TerminationReason) -> None:
        """The executor sealed and drained ``domain``: end it now or on a worker."""

    def hand_off(
        self,
        slot: OperatorSlot,
        emitted: Sequence[Tuple[PulseKey, OperatorPulse]],
        controls: ControlSnapshot,
    ) -> Optional[ActiveRunError]:
        """Queue emitted pulses for pipelining; serial execution stays inline."""

    def wake(self) -> None:
        """``ActiveRun._abort``: wake driver threads to observe the abort."""

    def pause(self, token: _UpdateToken) -> None:
        """Stop admitting new pulses reversibly; report the boundary for ``token``."""

    def resume(self, token: _UpdateToken) -> None:
        """Lift ``token``'s pause (another token's is left alone); admit again.

        Seals or sequences the sources that ended while paused.
        """

    def settle_workers(self, timeout: float) -> bool:
        """After the boundary: ``True`` once no worker thread executes work."""

    def readers_finished(self) -> bool:
        """Whether every reader reported finished (paused: sources ended)."""

    def frontiers(self) -> Dict[str, int]:
        """Next pulse sequence per source (under the admission lock)."""

    def restart_domains(self) -> None:
        """A reset's install: seal the sources that ended once more at ``resume``.

        Assignments only. The new processing's domain progress then learns
        about every ended source, and its operators get their input ends.
        """
