"""Serial active execution, including the pause barrier and deferred source ends."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple, Union

from roboflow_workflows.v2.data.batch import Timestamp
from roboflow_workflows.v2.engine.active.driver import _UpdateToken
from roboflow_workflows.v2.engine.active.pulses import (
    OperatorSignal,
    OperatorSlot,
    SourcePulse,
    attributed,
)
from roboflow_workflows.v2.engine.controls import ControlSnapshot
from roboflow_workflows.v2.engine.errors import ActiveRunError, ContractError
from roboflow_workflows.v2.engine.operators import OperatorPulse, TerminationReason
from roboflow_workflows.v2.engine.plan import PulseKey
from roboflow_workflows.v2.engine.sources import Emission

if TYPE_CHECKING:
    from roboflow_workflows.v2.engine.active.runtime import ActiveRun, _SourceSlot


@dataclass(frozen=True)
class _ReaderDone:
    source: str
    controls: Optional[ControlSnapshot] = None
    # The source ended before a reset: its end is told to the new processing.
    replay: bool = False


@dataclass(frozen=True)
class _Barrier:
    """Serial queue marker: everything queued before it has completed."""

    token: _UpdateToken


_QueueItem = Union[SourcePulse, _ReaderDone, _Barrier, OperatorSignal]


class _SerialDriver:
    """Readers queue admitted pulses; one processor thread runs them in order.

    The queue holds at most ``admission_bound`` pulses per source, because
    a reader takes one of its source's slots before admitting.

    A graph update pauses the driver: readers that hold a slot wait before
    admitting, a ``_Barrier`` is queued behind everything admitted so far,
    and the processor parks once it reaches it. A source that ends while
    paused is remembered and sequenced at ``resume``, so the run cannot
    conclude, nor an operator finish early, across the boundary.
    """

    def __init__(self, run: ActiveRun):
        self._run = run
        # Guards admission, the pause and the processor's parking.
        self._condition = threading.Condition()
        self._admission_open = True
        self._tick: Optional[OperatorSignal] = None
        self._paused = False
        self._token: Optional[_UpdateToken] = None
        self._finished: Set[str] = set()
        self._deferred: List[str] = []
        self._replayed: List[str] = []
        self._queue: "queue.Queue[_QueueItem]" = queue.Queue()
        # Snapshot of the source end being processed; chained domain ends
        # (an operator finishing) run under it.
        self._ending: Optional[ControlSnapshot] = None
        self._processor = threading.Thread(
            target=self._process,
            name=f"workflows-v2-run-{run.run_id[:8]}",
            daemon=True,
        )

    def hand_off(
        self,
        slot: OperatorSlot,
        emitted: Sequence[Tuple[PulseKey, OperatorPulse]],
        controls: ControlSnapshot,
    ) -> Optional[ActiveRunError]:
        raise ContractError("The serial driver executes emitted pulses inline")

    def start(self) -> None:
        self._processor.start()

    def join(self, timeout: Optional[float]) -> bool:
        if self._processor.ident is not None:
            self._processor.join(timeout)
        return not self._processor.is_alive()

    def admit(
        self, slot: _SourceSlot, emission: Emission, *, observed: Timestamp
    ) -> bool:
        """Take one of the source's slots and queue the pulse.

        Returns ``False`` once admission is closed; the emission is then
        counted unadmitted and the reader stops. While a graph update pauses
        the run, the reader keeps the slot and the emission and waits here.
        """
        slot.admission.acquire()
        with self._condition:
            while self._paused and self._admission_open:
                self._condition.wait()
            if not self._admission_open:
                slot.counters.unadmitted += 1
                return False
            self._queue.put(self._run._admitted(slot, emission, observed=observed))

        return True

    def source_status(self, source: str, status: str) -> None:
        with self._condition:
            while self._paused and self._admission_open:
                self._condition.wait()
            if not self._admission_open or not self._run._executor.tracks_status(
                source
            ):
                return
            signal = self._queue_signal(source, status)
        # One outstanding transition per reader, ordered behind its admitted frames.
        signal.done.wait()

    def _queue_signal(
        self, source: Optional[str] = None, status: Optional[str] = None
    ) -> OperatorSignal:
        controls = self._run.session.controls.current
        self._run.session.controls.in_flight.enter(controls.version)
        signal = OperatorSignal(controls=controls, source=source, status=status)
        self._queue.put(signal)

        return signal

    def _next_item(self) -> _QueueItem:
        """Wait for data or expiry, sequencing ticks behind earlier admissions."""
        while True:
            delay = None if self._tick else self._run._executor.deadline_delay()
            if delay == 0:
                with self._condition:
                    if (
                        not self._paused
                        and self._admission_open
                        and len(self._finished) < len(self._run._slots)
                    ):
                        self._tick = self._queue_signal()
                delay = None
            try:
                return self._queue.get(timeout=delay)
            except queue.Empty:
                continue

    def reader_finished(self, source: str) -> None:
        with self._condition:
            self._finished.add(source)
            if self._paused:
                # Sequenced at resume, under the graph published by then.
                self._deferred.append(source)
                return
            self._queue_done(source)

    def _queue_done(self, source: str, *, replay: bool = False) -> None:
        # The end of a source is sequenced like a pulse: its snapshot is taken
        # under the admission lock, so the queue stays version-monotonic.
        controls = self._run.session.controls.current
        self._run.session.controls.in_flight.enter(controls.version)
        self._queue.put(_ReaderDone(source, controls, replay=replay))

    def close_admission(self) -> bool:
        """Close admission; ``True`` only for the call that closed it."""
        with self._condition:
            if not self._admission_open:
                return False
            self._admission_open = False
            self._condition.notify_all()

        return True

    def end_domain_later(self, domain: str, reason: TerminationReason) -> None:
        # Serially there is no later: the processor ends the domain right away,
        # under the snapshot of the source end it is processing. Every serial
        # domain end is chained from a source end; taking the current snapshot
        # instead could carry a newer reset epoch and make this thread drain
        # (rule 4) for work it is itself running.
        if self._ending is None:
            raise ContractError(
                f"domain {domain!r} ended outside the processing of a source end; "
                "the serial driver has no admitted control snapshot for it"
            )
        self._run._executor.end_domain(domain, reason, controls=self._ending)

    def wake(self) -> None:
        """Wake parked readers and the processor so they observe the abort."""
        with self._condition:
            self._condition.notify_all()

    def pause(self, token: _UpdateToken) -> None:
        with self._condition:
            self._paused = True
            self._token = token
            self._queue.put(_Barrier(token))

    def resume(self, token: _UpdateToken) -> None:
        with self._condition:
            if self._token is not token:
                return
            self._paused = False
            self._token = None
            replayed, self._replayed = self._replayed, []
            for source in replayed:
                self._queue_done(source, replay=True)
            deferred, self._deferred = self._deferred, []
            for source in deferred:
                self._queue_done(source)
            self._condition.notify_all()

    def restart_domains(self) -> None:
        with self._condition:
            self._replayed = [
                name
                for name in self._run._slots
                if name in self._finished and name not in self._deferred
            ]

    def settle_workers(self, timeout: float) -> bool:
        """The processor is the only worker, and it is parked at the barrier."""
        return True

    def readers_finished(self) -> bool:
        with self._condition:
            finished = len(self._finished) == len(self._run._slots)

        return finished

    def frontiers(self) -> Dict[str, int]:
        with self._condition:
            frontiers = {
                name: slot.next_sequence for name, slot in self._run._slots.items()
            }

        return frontiers

    def _process(self) -> None:
        run = self._run
        run._owned.mark()
        executor = run._executor
        try:
            remaining = len(run._slots)
            in_flight = run.session.controls.in_flight
            while remaining:
                item = self._next_item()
                if isinstance(item, _Barrier):
                    self._park(item.token)
                    continue
                if isinstance(item, OperatorSignal):
                    try:
                        if not run.aborting:
                            executor.run_signal(item)
                    except BaseException as raised:
                        run._fail(attributed(raised, stage="engine"))
                    finally:
                        if item is self._tick:
                            self._tick = None
                        in_flight.leave(item.controls.version)
                        item.done.set()
                elif isinstance(item, _ReaderDone):
                    remaining -= 0 if item.replay else 1
                    self._ending = item.controls
                    try:
                        if not run.aborting:
                            executor.seal(item.source, run._termination(item.source))
                    except BaseException as raised:
                        run._fail(attributed(raised, stage="engine"))
                    finally:
                        self._ending = None
                        in_flight.leave(item.controls.version)
                else:
                    slot = run._slots[item.key.source]
                    try:
                        if run.aborting:
                            executor.count(slot.counters, "cancelled")
                        else:
                            executor.run_source_pulse(item, counters=slot.counters)
                    except BaseException as raised:
                        run._fail(attributed(raised, stage="engine"))
                    finally:
                        in_flight.leave(item.controls.version)
                        with self._condition:
                            slot.in_flight -= 1
                        slot.admission.release()
                if run.aborting:
                    # Release what operators retain now, not after the readers.
                    executor.close_operators()
            self._reject_pending_barriers()
        except BaseException as raised:
            run._fail(attributed(raised, stage="engine"))
        finally:
            run._conclude()

    def _park(self, token: _UpdateToken) -> None:
        """Everything queued before the barrier completed: report, then park.

        A withdrawn token (the update timed out or failed) is passed over.
        Parking ends at ``resume``; a stop or abort meanwhile is observed by
        the updater, which resumes the driver.
        """
        with self._condition:
            if self._token is not token:
                return
        self._run._boundary_reached(token)
        with self._condition:
            while self._paused and self._token is token:
                self._condition.wait()

    def _reject_pending_barriers(self) -> None:
        """Every source ended before a queued barrier: the run concludes instead."""
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, _Barrier):
                self._run._boundary_rejected(
                    item.token, "concluded before the update boundary"
                )
