import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from inference_models.errors import CorruptedModelPackageError, MissingDependencyError
from inference_models.models.common import executorch


class RecordingMethod:
    """Stand-in for an ExecuTorch method exported for a static batch size."""

    def __init__(self, batch_size: int):
        self.batch_size = batch_size
        self.calls = []
        self.devices = []

    def execute(self, inputs, clone_outputs):
        assert clone_outputs is True
        (chunk,) = inputs
        assert chunk.shape[0] == self.batch_size
        assert chunk.is_contiguous()
        self.calls.append(chunk.clone())
        self.devices.append(chunk.device)
        per_image_sum = chunk.flatten(start_dim=1).sum(dim=1)

        return [per_image_sum[:, None], per_image_sum[:, None, None] * 2]


def test_run_executorch_method_pads_last_chunk_and_drops_padding() -> None:
    # given
    method = RecordingMethod(batch_size=2)
    inputs = torch.arange(5, dtype=torch.float32)[:, None, None, None].expand(
        5, 3, 2, 2
    )

    # when
    first, second = executorch.run_executorch_method_with_static_batch_size(
        method,
        inputs=inputs,
        batch_size=2,
        input_device=torch.device("cpu"),
    )

    # then
    expected = torch.arange(5, dtype=torch.float32) * 12
    assert len(method.calls) == 3
    assert torch.equal(method.calls[-1][1], torch.zeros(3, 2, 2))
    assert torch.equal(first, expected[:, None])
    assert torch.equal(second, expected[:, None, None] * 2)


def test_load_executorch_program_raises_missing_dependency_without_executorch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    monkeypatch.setitem(sys.modules, "executorch.runtime", None)

    # when
    with pytest.raises(
        MissingDependencyError,
        match=re.escape('pip install inference-models "executorch>=1.6"'),
    ):
        executorch.load_executorch_program("weights.pte")


def _patch_runtime(
    monkeypatch: pytest.MonkeyPatch, executorch_version: str = "1.6.0"
) -> Mock:
    runtime = Mock()
    monkeypatch.setattr(
        executorch.importlib.metadata, "version", lambda name: executorch_version
    )
    monkeypatch.setitem(
        sys.modules,
        "executorch.runtime",
        SimpleNamespace(Runtime=SimpleNamespace(get=lambda: runtime)),
    )

    return runtime


@pytest.mark.parametrize("executorch_version", ["1.4.0", "1.5.1", "1.6.0.dev20261014"])
def test_load_executorch_program_rejects_executorch_older_than_1_6(
    monkeypatch: pytest.MonkeyPatch, executorch_version: str
) -> None:
    # given
    runtime = _patch_runtime(monkeypatch, executorch_version=executorch_version)

    # when
    with pytest.raises(MissingDependencyError, match=executorch_version):
        executorch.load_executorch_program("weights.pte")

    # then
    runtime.load_program.assert_not_called()


@pytest.mark.parametrize("executorch_version", ["1.6.0", "1.6.0+cu132", "1.7.0"])
def test_load_executorch_program_accepts_executorch_1_6_and_newer(
    tmp_path, monkeypatch: pytest.MonkeyPatch, executorch_version: str
) -> None:
    # given
    program_path = tmp_path / "weights.pte"
    program_path.write_bytes(b"program")
    runtime = _patch_runtime(monkeypatch, executorch_version=executorch_version)

    # when
    program = executorch.load_executorch_program(
        str(program_path), data_path="weights.ptd"
    )

    # then
    runtime.load_program.assert_called_once_with(b"program", data_path="weights.ptd")
    assert program is runtime.load_program.return_value


def test_load_executorch_method_registers_tensorrt_delegate_when_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    calls = []
    monkeypatch.setattr(executorch.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(executorch.importlib, "import_module", calls.append)
    program = SimpleNamespace(load_method=calls.append)

    # when
    executorch.load_executorch_method(program, "forward")

    # then
    assert calls == [executorch.TENSORRT_DELEGATE_MODULE, "forward"]


def _break_tensorrt_delegate(monkeypatch: pytest.MonkeyPatch) -> list:
    warnings = []

    def import_module(name):
        raise ImportError("libnvinfer.so.11: cannot open shared object file")

    monkeypatch.setattr(executorch.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(executorch.importlib, "import_module", import_module)
    monkeypatch.setattr(executorch.LOGGER, "warning", warnings.append)

    return warnings


def test_load_executorch_method_loads_other_programs_with_a_broken_tensorrt_delegate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    warnings = _break_tensorrt_delegate(monkeypatch)
    program = Mock()

    # when
    method = executorch.load_executorch_method(program, "forward")

    # then
    assert method is program.load_method.return_value
    assert len(warnings) == 1
    assert "libnvinfer" in warnings[0]


def test_load_executorch_method_explains_delegate_initialization_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    _break_tensorrt_delegate(monkeypatch)
    program = Mock()
    program.load_method.side_effect = RuntimeError("Failed to load method, error: 0x20")

    # when
    with pytest.raises(CorruptedModelPackageError, match="0x20.*libnvinfer"):
        executorch.load_executorch_method(program, "forward")


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("input_device", ["cpu", "cuda"])
def test_run_executorch_method_moves_gpu_batches_to_program_device(
    input_device: str,
) -> None:
    # given
    method = RecordingMethod(batch_size=2)
    inputs = torch.arange(3, dtype=torch.float32, device="cuda")[
        :, None, None, None
    ].expand(3, 3, 2, 2)
    stream = torch.cuda.Stream()

    # when
    first, second = executorch.run_executorch_method_with_static_batch_size(
        method,
        inputs=inputs,
        batch_size=2,
        input_device=torch.device(input_device),
        stream=stream,
    )

    # then
    expected = torch.arange(3, dtype=torch.float32) * 12
    assert [device.type for device in method.devices] == [input_device] * 2
    assert torch.equal(first.cpu(), expected[:, None])
    assert torch.equal(second.cpu(), expected[:, None, None] * 2)


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_run_executorch_method_orders_its_stream_with_the_callers_stream() -> None:
    # given
    class SlowMethod(RecordingMethod):
        def execute(self, inputs, clone_outputs):
            outputs = super().execute(inputs, clone_outputs=clone_outputs)
            torch.cuda._sleep(int(2e8))

            return [output.clone() for output in outputs]

    source = torch.ones((1, 3, 2, 2), device="cuda")
    inputs = torch.zeros_like(source)
    caller_stream = torch.cuda.Stream()
    torch.cuda.synchronize()

    # when
    with torch.cuda.stream(caller_stream):
        torch.cuda._sleep(int(2e8))
        inputs.copy_(source)
        result, _ = executorch.run_executorch_method_with_static_batch_size(
            SlowMethod(batch_size=1),
            inputs=inputs,
            batch_size=1,
            input_device=torch.device("cuda"),
            stream=torch.cuda.Stream(),
        )
        result = result.cpu()

    # then
    assert torch.equal(result, torch.tensor([[12.0]]))
