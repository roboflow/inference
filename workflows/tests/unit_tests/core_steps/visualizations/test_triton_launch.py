"""Tests for the painters' Triton launcher.

Triton is not installed on CPU test hosts, so the launcher is driven with a
stand-in kernel that records how it was called: through the normal entry
point (``kernel[grid](*args, **options)``) or through the compiled kernel's
launcher (the direct launch).
"""

import pytest
import torch
from roboflow_workflows.core_steps.visualizations.common import triton_launch
from roboflow_workflows.core_steps.visualizations.common.triton_launch import (
    DIRECT_LAUNCH_VERIFIED_TRITON_VERSIONS,
    FusedKernelLauncher,
)

GRID = (8, 2, 3)
SCALARS = (2, 240, 320, 1)
STREAM = 0xBEEF


class _CompiledKernelStub:
    """The attributes of Triton's ``CompiledKernel`` the direct launch uses."""

    launch_enter_hook = None
    launch_exit_hook = None

    def __init__(self, direct_calls: list, fail_direct: bool = False):
        self.function = 0xF00D
        self.packed_metadata = (1, 1, 0, 1, 1, 1)
        self._direct_calls = direct_calls
        self._fail_direct = fail_direct

    def run(self, *args) -> None:
        if self._fail_direct:
            raise TypeError("simulated launcher signature mismatch")
        self._direct_calls.append(args)


class _KernelStub:
    """Stands in for a ``@triton.jit`` function."""

    def __init__(self, fail_direct: bool = False, fail_normal: bool = False):
        self.normal_calls = []
        self.direct_calls = []
        self.fail_normal = fail_normal
        self.compiled = _CompiledKernelStub(self.direct_calls, fail_direct)

    def __getitem__(self, grid):
        def launch(*args, **options):
            if self.fail_normal:
                raise RuntimeError("simulated compile failure")
            self.normal_calls.append((tuple(grid), args, options))
            return self.compiled

        return launch


@pytest.fixture
def pointers() -> tuple:
    return (
        torch.zeros((3, 4, 4), dtype=torch.uint8),
        torch.zeros(64, dtype=torch.int64),
    )


@pytest.fixture
def direct_launch_verified(monkeypatch) -> None:
    monkeypatch.setattr(triton_launch, "_direct_launch_verified", lambda: True)
    monkeypatch.setattr(triton_launch, "_current_device_index", lambda: 0)
    monkeypatch.setattr(triton_launch, "_current_raw_stream", lambda device: STREAM)
    # keep the compiled-kernel stub's hooks at their defaults between tests
    monkeypatch.setattr(_CompiledKernelStub, "launch_enter_hook", None)
    monkeypatch.setattr(_CompiledKernelStub, "launch_exit_hook", None)


def test_unverified_triton_release_always_uses_the_normal_entry_point(
    monkeypatch, pointers
) -> None:
    # given
    monkeypatch.setattr(triton_launch, "_direct_launch_verified", lambda: False)
    kernel = _KernelStub()
    launcher = FusedKernelLauncher(kernel, {"BLOCK": 256, "num_warps": 1})

    # when
    for _ in range(3):
        launcher.launch(GRID, pointers, SCALARS)

    # then
    assert kernel.direct_calls == []
    assert len(kernel.normal_calls) == 3
    grid, args, options = kernel.normal_calls[0]
    assert grid == GRID
    assert args == (*pointers, *SCALARS)
    assert options == {"BLOCK": 256, "num_warps": 1}
    assert launcher.usable


def test_verified_release_launches_directly_after_the_first_launch(
    direct_launch_verified, pointers
) -> None:
    # given
    kernel = _KernelStub()
    launcher = FusedKernelLauncher(kernel, {"BLOCK": 256})

    # when
    for _ in range(3):
        launcher.launch(GRID, pointers, SCALARS)

    # then - one launch through the normal entry point resolves the compiled
    # kernel; the next ones call its launcher with Triton's argument layout
    assert len(kernel.normal_calls) == 1
    assert len(kernel.direct_calls) == 2
    assert kernel.direct_calls[0] == (
        GRID[0],
        GRID[1],
        GRID[2],
        STREAM,
        kernel.compiled.function,
        kernel.compiled.packed_metadata,
        None,
        None,
        None,
        *pointers,
        *SCALARS,
    )


def test_failing_direct_launch_falls_back_to_the_normal_entry_point_for_good(
    direct_launch_verified, pointers
) -> None:
    # given
    kernel = _KernelStub(fail_direct=True)
    launcher = FusedKernelLauncher(kernel)

    # when
    for _ in range(4):
        launcher.launch(GRID, pointers, SCALARS)

    # then - the failed direct launch is repeated through the normal entry
    # point in the same call, and no later launch tries the direct one
    assert kernel.direct_calls == []
    assert len(kernel.normal_calls) == 4
    assert launcher.usable
    assert launcher._direct_enabled is False


def test_installed_launch_hooks_keep_the_normal_entry_point(
    direct_launch_verified, monkeypatch, pointers
) -> None:
    # given - a profiler hook on Triton's compiled kernels: a direct launch
    # would not run it
    kernel = _KernelStub()
    launcher = FusedKernelLauncher(kernel)
    launcher.launch(GRID, pointers, SCALARS)
    monkeypatch.setattr(_CompiledKernelStub, "launch_enter_hook", lambda meta: None)

    # when
    launcher.launch(GRID, pointers, SCALARS)

    # then
    assert kernel.direct_calls == []
    assert len(kernel.normal_calls) == 2

    # and when the hook is removed again
    monkeypatch.setattr(_CompiledKernelStub, "launch_enter_hook", None)
    launcher.launch(GRID, pointers, SCALARS)
    assert len(kernel.direct_calls) == 1


def test_each_pointer_specialization_is_resolved_through_the_normal_entry_point(
    direct_launch_verified, pointers
) -> None:
    # Triton compiles one kernel per pointer dtype and 16-byte alignment, so
    # a compiled kernel is reused only for the specialization it was built for.
    kernel = _KernelStub()
    launcher = FusedKernelLauncher(kernel)
    scene, table = pointers
    backing = torch.zeros(3 * 4 * 4 + 16, dtype=torch.uint8)
    shift = 1 if backing.data_ptr() % 16 == 0 else 0
    misaligned_scene = backing[shift + 1 : shift + 1 + 48].view(3, 4, 4)
    assert (scene.data_ptr() % 16 == 0) != (misaligned_scene.data_ptr() % 16 == 0)

    launcher.launch(GRID, (scene, table), SCALARS)
    launcher.launch(GRID, (scene, table), SCALARS)
    launcher.launch(GRID, (misaligned_scene, table), SCALARS)
    launcher.launch(GRID, (misaligned_scene, table), SCALARS)
    launcher.launch(GRID, (scene, table.to(torch.int32)), SCALARS)

    assert len(kernel.normal_calls) == 3
    assert len(kernel.direct_calls) == 2


def test_failing_normal_entry_point_raises_and_latches_unusable(
    direct_launch_verified, pointers
) -> None:
    # given
    kernel = _KernelStub(fail_normal=True)
    launcher = FusedKernelLauncher(kernel)

    # when / then
    with pytest.raises(RuntimeError, match="simulated compile failure"):
        launcher.launch(GRID, pointers, SCALARS)
    assert launcher.usable is False
    assert "simulated compile failure" in launcher.failure


def test_disable_keeps_the_first_reason() -> None:
    launcher = FusedKernelLauncher(_KernelStub())

    launcher.disable("first")
    launcher.disable("second")

    assert launcher.usable is False
    assert launcher.failure == "first"


def test_compiled_kernel_without_a_launcher_disables_the_direct_launch(
    direct_launch_verified, pointers
) -> None:
    # given - a release whose compiled kernel lacks what the direct launch needs
    kernel = _KernelStub()
    kernel.compiled.function = None
    launcher = FusedKernelLauncher(kernel)

    # when
    for _ in range(3):
        launcher.launch(GRID, pointers, SCALARS)

    # then
    assert kernel.direct_calls == []
    assert len(kernel.normal_calls) == 3
    assert launcher.usable


def test_direct_launch_is_limited_to_verified_triton_releases(monkeypatch) -> None:
    class _TritonStub:
        __version__ = DIRECT_LAUNCH_VERIFIED_TRITON_VERSIONS[0]

    monkeypatch.setattr(triton_launch, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(triton_launch, "triton", _TritonStub)
    assert triton_launch._direct_launch_verified() is True

    _TritonStub.__version__ = "999.0.0"
    assert triton_launch._direct_launch_verified() is False

    monkeypatch.setattr(triton_launch, "TRITON_AVAILABLE", False)
    _TritonStub.__version__ = DIRECT_LAUNCH_VERIFIED_TRITON_VERSIONS[0]
    assert triton_launch._direct_launch_verified() is False


def test_unreadable_pointer_still_launches_through_the_normal_entry_point(
    direct_launch_verified,
) -> None:
    # A pointer the specialization key cannot be read from (here: plain ints)
    # is left to Triton's normal entry point, which validates its arguments.
    kernel = _KernelStub()
    launcher = FusedKernelLauncher(kernel)

    launcher.launch(GRID, (1234, 5678), SCALARS)
    launcher.launch(GRID, (1234, 5678), SCALARS)

    assert kernel.direct_calls == []
    assert len(kernel.normal_calls) == 2
    assert launcher.usable
