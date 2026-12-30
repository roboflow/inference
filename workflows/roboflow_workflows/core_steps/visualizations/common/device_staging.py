"""Host-to-device staging shared by the tensor-native painters.

A pageable ``torch.from_numpy(...).to(device)`` follows cudaMemcpy semantics:
the driver waits for every kernel already queued on the stream before the
bytes move. The helpers here stage small per-frame tables through pinned
memory and a non-blocking copy instead, and keep the pinned host memory
intact until that copy has provably executed.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch

#: Slots in the per-block pinned staging ring for the per-frame packed tables.
#: Must be >= 2x the pipeline batch size: on slot reuse the previous copy from
#: that slot was enqueued a whole batch (one model step) earlier, so its event
#: has fired long before the slot comes around again — the reuse-wait below is
#: a pathological-backpressure guard, never the steady state.
_TABLE_RING_DEPTH = 8

#: Initial per-slot slab capacity (int64 elements). Covers 32 labels per frame
#: (2 table entries per label) for the label painter, the first user; grown
#: geometrically on capacity misses.
_TABLE_SLAB_MIN_CAPACITY = 64


def staged_upload(
    host_values: np.ndarray,
    device: torch.device,
    pending: Optional[List[Tuple[torch.Tensor, "torch.cuda.Event"]]] = None,
) -> torch.Tensor:
    """One-shot host→device upload that never drains the device queue.

    A pageable ``torch.from_numpy(...).to(device)`` follows cudaMemcpy
    semantics: the driver first waits for every kernel already queued on the
    stream before the bytes move (measured 55-65 ms per first label upload of
    a batch on Jetson, queued behind the mask-composite kernels). Staging
    through pinned memory with ``copy_(non_blocking=True)`` enqueues the
    transfer asynchronously instead.

    On CUDA the pinned staging tensor plus a recorded event is appended to
    ``pending`` so the caller provably keeps the host memory intact until the
    copy has executed (entries may be dropped only once ``event.query()`` is
    True). Callers that pass no ``pending`` (the ring-less direct-call paths of
    the painters) fall back on torch's caching host allocator,
    which event-guards a freed pinned block internally before reusing it —
    safe, just not explicit.

    On CPU devices there is nothing to pin and the copy is a plain memcpy,
    but the identical ``copy_(..., non_blocking=True)`` is still dispatched
    (a same-device ``.to`` would short-circuit without dispatching) so the op
    trace carries the flag on every platform — the viz-phase transfer audit
    asserts it on the CPU test host too.
    """
    source = torch.from_numpy(np.ascontiguousarray(host_values))
    if device.type == "cuda":
        source = source.pin_memory()
    staged = torch.empty(tuple(source.shape), dtype=source.dtype, device=device)
    staged.copy_(source, non_blocking=True)
    if device.type == "cuda" and pending is not None:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        pending.append((source, event))
    return staged


class _RingSlot:
    __slots__ = ("host_slab", "host_view", "device_slab", "event", "capacity")

    def __init__(self):
        self.host_slab: Optional[torch.Tensor] = None
        self.host_view: Optional[np.ndarray] = None
        self.device_slab: Optional[torch.Tensor] = None
        self.event = None
        self.capacity = 0


class PinnedSlabRing:
    """Reusable pinned staging ring for the per-frame packed painter tables.

    Every warm-path painter call uploads one small int64 table (the label
    painter's per-label paste offsets + lengths, the box painter's band
    rectangles). Uploading it as a pageable copy would synchronize the stream
    (see ``staged_upload``); allocating and pinning a fresh buffer per frame
    would thrash the pinned allocator. This ring keeps ``depth`` pre-pinned
    host slabs, each paired with a same-size device slab and a reuse event.
    ``upload_int64``:

    1. takes the next slot round-robin;
    2. waits on the slot's recorded event ONLY when the copy issued on the
       slot's previous use has not executed yet (``event.query()`` False) —
       with ``depth`` >= 2x the pipeline batch size that copy ran during an
       earlier model step, so the wait is a pathological-backpressure guard,
       never the steady state;
    3. grows the slab geometrically on a capacity miss (rare realloc, then
       re-pin — safe because step 2 just proved no copy is in flight from the
       old slab);
    4. writes the table into the pinned host slab (a plain numpy write, no
       torch dispatch) and enqueues ONE full-slab ``copy_(non_blocking=True)``
       into the device slab, then records the slot's event behind it.

    The returned device slab is safe for consumers enqueued later on the same
    stream (stream order puts the copy before them); the recorded event only
    guards the HOST slab against being overwritten while its copy is pending.
    On CPU devices pinning and events are skipped entirely — plain tensors and
    the same single ``copy_`` (still flagged ``non_blocking=True``), so the
    code runs identically on the CPU test host.
    """

    __slots__ = ("_depth", "_min_capacity", "_slots", "_cursor", "_initialised")

    def __init__(
        self,
        depth: int = _TABLE_RING_DEPTH,
        min_capacity: int = _TABLE_SLAB_MIN_CAPACITY,
    ):
        self._depth = int(depth)
        self._min_capacity = int(min_capacity)
        self._slots = [_RingSlot() for _ in range(self._depth)]
        self._cursor = 0
        self._initialised = False

    def _ensure_slot(self, slot: _RingSlot, needed: int, device: torch.device) -> None:
        if (
            slot.device_slab is not None
            and slot.capacity >= needed
            and slot.device_slab.device == device
        ):
            return
        capacity = max(self._min_capacity, slot.capacity)
        while capacity < needed:
            capacity *= 2
        pin = device.type == "cuda"
        slot.host_slab = torch.empty(capacity, dtype=torch.int64, pin_memory=pin)
        slot.host_view = slot.host_slab.numpy()
        slot.device_slab = torch.empty(capacity, dtype=torch.int64, device=device)
        slot.capacity = capacity
        slot.event = None

    def upload_int64(self, values: np.ndarray, device: torch.device) -> torch.Tensor:
        """Stage 1-D int64 ``values`` and return the slot's device slab (its
        first ``len(values)`` elements hold the table; callers slice it)."""
        slot = self._slots[self._cursor]
        self._cursor = (self._cursor + 1) % self._depth
        if slot.event is not None and not slot.event.query():
            # Pathological backpressure only (the device is more than a whole
            # ring — >= 2 batches — behind the host); steady state never waits.
            slot.event.synchronize()
        needed = int(values.shape[0])
        if not self._initialised:
            # First touch sizes EVERY slot so steady-state frames (any ring
            # phase) never dispatch an allocation.
            for other in self._slots:
                self._ensure_slot(other, needed, device)
            self._initialised = True
        else:
            self._ensure_slot(slot, needed, device)
        slot.host_view[:needed] = values
        slot.device_slab.copy_(slot.host_slab, non_blocking=True)
        if device.type == "cuda":
            if slot.event is None:
                slot.event = torch.cuda.Event()
            slot.event.record(torch.cuda.current_stream(device))
        return slot.device_slab
