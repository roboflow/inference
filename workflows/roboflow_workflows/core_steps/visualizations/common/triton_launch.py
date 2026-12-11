"""Optional Triton support for the tensor-native painters.

Triton ships with the CUDA builds of torch on Linux only, so everything here
degrades to "not available": importing this module never fails, and a painter
keeps its torch path whenever ``TRITON_AVAILABLE`` is False or its launcher
stops being ``usable``.
"""

import threading
from typing import Any, Dict, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from roboflow_workflows._compat_names import get_logger

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on optional GPU package
    triton = None
    tl = None
    TRITON_AVAILABLE = False

logger = get_logger(__name__)

#: Triton releases on which the direct launch below was verified against the
#: normal entry point (same pixels, same arguments). Any other release keeps
#: the normal entry point: the direct launch calls the compiled kernel's
#: launcher with Triton's internal argument layout, which is not a public API
#: and has changed between releases.
DIRECT_LAUNCH_VERIFIED_TRITON_VERSIONS = ("3.2.0",)


def _direct_launch_verified() -> bool:
    return (
        TRITON_AVAILABLE
        and getattr(triton, "__version__", None)
        in DIRECT_LAUNCH_VERIFIED_TRITON_VERSIONS
    )


def _current_device_index() -> int:
    return torch.cuda.current_device()


def _current_raw_stream(device_index: int) -> int:
    # The same lookup ``JITFunction.run`` does, so a direct launch lands on the
    # stream the normal entry point would have used.
    from triton.runtime import driver

    return driver.active.get_current_stream(device_index)


def frame_fits_fused_kernel(scene_chw: torch.Tensor) -> bool:
    """True for the frames the painters' kernels are written for: a
    contiguous CHW uint8 RGB tensor on the current CUDA device whose three
    planes can be indexed with int32."""
    if not scene_chw.is_cuda or scene_chw.dtype != torch.uint8:
        return False
    if scene_chw.dim() != 3 or int(scene_chw.shape[0]) != 3:
        return False
    if 3 * int(scene_chw.shape[1]) * int(scene_chw.shape[2]) >= 2**31:
        return False
    if not scene_chw.is_contiguous():
        return False  # the torch painters raise on these, as before
    return scene_chw.device.index == torch.cuda.current_device()


def overlap_bit_words(overlapping: np.ndarray) -> np.ndarray:
    """Pack an ``n x n`` boolean matrix into ``(n + 63) // 64`` int64 words
    per row, row after row: bit ``j % 64`` of word ``j // 64`` of row ``i`` is
    ``overlapping[i, j]``. The painters' kernels read "which later items can
    cover my pixels" from these words."""
    n = int(overlapping.shape[0])
    words = (n + 63) // 64
    packed = np.zeros(n * words, dtype=np.int64)
    bits = np.packbits(overlapping, axis=1, bitorder="little")
    packed.view(np.uint8).reshape(n, 8 * words)[:, : bits.shape[1]] = bits
    return packed


class FusedKernelLauncher:
    """Launches one ``@triton.jit`` kernel for a painter.

    ``launch(grid, pointers, scalars)`` runs the kernel on the current CUDA
    device and stream. The kernel's parameters must be ``pointers`` (CUDA
    tensors), then ``scalars`` (Python ints that fit int32, all listed in the
    kernel's ``do_not_specialize``), then its ``tl.constexpr`` parameters,
    which are fixed at construction.

    Normal entry point: ``kernel[grid](*pointers, *scalars, **constexprs)``.
    Triton rebuilds a cache key from every argument on each such call (about
    30 us of host CPU per launch, measured with Triton 3.2.0).

    Direct launch (the one place that relies on Triton internals): on a
    verified Triton release the compiled kernel returned by the normal entry
    point is kept per specialization, and later launches call its launcher
    directly. What Triton would have put into the cache key is covered here:
    the device, each pointer's dtype and its 16-byte alignment (Triton
    specializes on both), the scalars' types (int32 by contract) and the
    constexprs (fixed). Launch hooks installed on Triton's ``CompiledKernel``
    are not run by a direct launch, so while any hook is installed the normal
    entry point is used. If anything about a direct launch raises, direct
    launching is switched off for this launcher and the same launch goes
    through the normal entry point, so kernels launched here must be
    idempotent.

    A failure of the normal entry point (Triton cannot compile or launch the
    kernel) is raised to the caller and latches ``usable`` to False, so a
    painter falls back to its torch path once and does not retry a compile on
    every frame.
    """

    def __init__(self, kernel: Any, constexprs: Optional[Dict[str, Any]] = None):
        self._kernel = kernel
        self._constexprs = dict(constexprs or {})
        self._direct_enabled = _direct_launch_verified()
        self._direct_entries: Dict[tuple, tuple] = {}
        self._compiled_keys: Set[tuple] = set()
        self._lock = threading.Lock()
        self._failure: Optional[str] = None

    @property
    def usable(self) -> bool:
        return self._failure is None

    @property
    def failure(self) -> Optional[str]:
        return self._failure

    def disable(self, reason: str) -> None:
        """Latch ``usable`` to False (a painter does this when its fused path
        failed outside ``launch`` as well, e.g. in the table upload)."""
        if self._failure is None:
            self._failure = reason

    def launch(
        self,
        grid: Tuple[int, int, int],
        pointers: Sequence[torch.Tensor],
        scalars: Sequence[int],
    ) -> None:
        try:
            key = self._specialization_key(pointers)
        except Exception:
            key = None
        if key is not None and self._direct_enabled:
            entry = self._direct_entries.get(key)
            if entry is not None:
                try:
                    if self._launch_direct(entry, key[0], grid, pointers, scalars):
                        return
                except Exception as error:
                    self._disable_direct(error)
        try:
            if key is not None and key in self._compiled_keys:
                compiled = self._launch_normal(grid, pointers, scalars)
            else:
                # The first launch of a specialization compiles the kernel;
                # the lock keeps concurrent first launches from compiling it
                # twice.
                with self._lock:
                    compiled = self._launch_normal(grid, pointers, scalars)
                    if key is not None:
                        self._compiled_keys.add(key)
        except Exception as error:
            self._failure = f"{type(error).__name__}: {error}"
            raise
        if self._direct_enabled and key is not None and key not in self._direct_entries:
            self._remember_direct_entry(key, compiled)

    def _launch_normal(
        self,
        grid: Tuple[int, int, int],
        pointers: Sequence[torch.Tensor],
        scalars: Sequence[int],
    ) -> Any:
        return self._kernel[grid](*pointers, *scalars, **self._constexprs)

    @staticmethod
    def _specialization_key(pointers: Sequence[torch.Tensor]) -> tuple:
        # What Triton compiles a separate kernel for, given this launcher's
        # contract: the device and each pointer's dtype and alignment.
        return (
            _current_device_index(),
            *[(pointer.dtype, pointer.data_ptr() % 16 == 0) for pointer in pointers],
        )

    def _remember_direct_entry(self, key: tuple, compiled: Any) -> None:
        if not self._direct_enabled:
            return
        try:
            # ``run`` and ``function`` are resolved lazily by the compiled
            # kernel; reading them here also proves the attributes exist.
            entry = (
                compiled.run,
                compiled.function,
                compiled.packed_metadata,
                type(compiled),
            )
            if entry[0] is None or entry[1] is None or entry[2] is None:
                raise AttributeError("compiled kernel is missing its launcher")
            # Read once so a release without the hook attributes disables the
            # direct launch here, not on the per-frame path.
            entry[3].launch_enter_hook, entry[3].launch_exit_hook
            self._direct_entries[key] = entry
        except Exception as error:
            self._disable_direct(error)

    @staticmethod
    def _launch_direct(
        entry: tuple,
        device_index: int,
        grid: Tuple[int, int, int],
        pointers: Sequence[torch.Tensor],
        scalars: Sequence[int],
    ) -> bool:
        run, function, packed_metadata, compiled_type = entry
        if (
            compiled_type.launch_enter_hook is not None
            or compiled_type.launch_exit_hook is not None
        ):
            return False
        run(
            grid[0],
            grid[1],
            grid[2],
            _current_raw_stream(device_index),
            function,
            packed_metadata,
            None,
            None,
            None,
            *pointers,
            *scalars,
        )
        return True

    def _disable_direct(self, error: Exception) -> None:
        if self._direct_enabled:
            self._direct_enabled = False
            self._direct_entries = {}
            logger.warning(
                "Direct Triton kernel launch failed (%s: %s); using Triton's "
                "normal entry point from now on.",
                type(error).__name__,
                error,
            )
