"""Load and run ExecuTorch programs (.pte model packages)."""

import importlib.metadata
import importlib.util
from pathlib import Path
from typing import Any, List, Optional

import torch
from packaging.version import Version

from inference_models.errors import CorruptedModelPackageError, MissingDependencyError
from inference_models.logger import LOGGER
from inference_models.models.common.torch import generate_batch_chunks

# The TensorRT delegate ships in its own wheel and registers with the runtime when imported.
TENSORRT_DELEGATE_MODULE = "torch_tensorrt_executorch_runtime"
# Program metadata devices and dtypes, and `execute(..., clone_outputs=...)`, first shipped in ExecuTorch 1.6.
MIN_EXECUTORCH_VERSION = Version("1.6.0")


def load_executorch_program(
    program_path: str,
    *,
    data_path: Optional[str] = None,
) -> Any:
    """Load an ExecuTorch program without initializing its methods.

    Delegates are initialized later, by ``load_executorch_method``.

    Args:
        program_path (str): Path to the ``.pte`` file.
        data_path (str, optional): Path to a ``.ptd`` file holding data the program
            keeps outside the ``.pte``, such as the weights of a CUDA export.

    Returns:
        executorch.runtime.Program: The loaded program.

    Raises:
        MissingDependencyError: If ExecuTorch is missing or older than 1.6.
    """
    try:
        from executorch.runtime import Runtime
    except ImportError as import_error:
        raise MissingDependencyError(
            message="Running a model with the ExecuTorch backend requires ExecuTorch. Install it with "
            '`pip install inference-models "torch_tensorrt[executorch]>=2.15"` for programs lowered to TensorRT, '
            'or with `pip install inference-models "executorch>=1.6"` for programs that run on XNNPACK. See: '
            "https://inference-models.roboflow.com/getting-started/backends/#executorch",
            help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
        ) from import_error

    executorch_version = Version(importlib.metadata.version("executorch"))
    if executorch_version < MIN_EXECUTORCH_VERSION:
        raise MissingDependencyError(
            message=f"Running a model with the ExecuTorch backend requires ExecuTorch {MIN_EXECUTORCH_VERSION} or "
            f"newer, but {executorch_version} is installed. See: "
            "https://inference-models.roboflow.com/getting-started/backends/#executorch",
            help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
        )

    # A file loaded by path stays mapped: overwriting it changes the model or crashes the process.
    # `load_program` takes the data file only as a path.
    program = Runtime.get().load_program(
        Path(program_path).read_bytes(), data_path=data_path
    )

    return program


def load_executorch_method(program: Any, method_name: str) -> Any:
    """Load a method of an ExecuTorch program and initialize its delegates.

    Registers the TensorRT delegate first when its package is installed, so programs
    lowered with Torch-TensorRT load the same way as XNNPACK or CUDA programs. A
    delegate that cannot be imported does not stop programs without TensorRT.

    Args:
        program (executorch.runtime.Program): The loaded program.
        method_name (str): Name of the method to load.

    Returns:
        executorch.runtime.Method: The loaded method.

    Raises:
        CorruptedModelPackageError: If a delegate cannot be initialized.
    """
    delegate_warning = ""
    if importlib.util.find_spec(TENSORRT_DELEGATE_MODULE) is not None:
        try:
            importlib.import_module(TENSORRT_DELEGATE_MODULE)
        except ImportError as import_error:
            delegate_warning = (
                "ExecuTorch runs without its TensorRT delegate, which cannot be imported: "
                f"{import_error} "
            )
            LOGGER.warning(delegate_warning)

    try:
        method = program.load_method(method_name)
    except RuntimeError as error:
        raise CorruptedModelPackageError(
            message=f"Could not initialize the ExecuTorch program: {error}. {delegate_warning}"
            'A program that uses TensorRT needs `pip install inference-models "torch_tensorrt[executorch]>=2.15"`, '
            "and its engines run only on the GPU and TensorRT version they were built for. A program that keeps "
            "data outside the `.pte` needs `weights.ptd` next to it.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        ) from error

    return method


def run_executorch_method_with_static_batch_size(
    method: Any,
    *,
    inputs: torch.Tensor,
    batch_size: int,
    input_device: torch.device,
    stream: Optional[torch.cuda.Stream] = None,
) -> List[torch.Tensor]:
    """Run a float32 method exported for one batch size on a batch of any size.

    The batch is split into chunks of ``batch_size``; a short last chunk is padded
    and its padding is dropped from the outputs.

    Args:
        method (executorch.runtime.Method): Loaded method.
        inputs (torch.Tensor): Input batch.
        batch_size (int): Batch size the program was exported with.
        input_device (torch.device): Device the program expects its input on.
        stream (torch.cuda.Stream, optional): Stream for the torch side of the call
            (input copies, padding and concatenation) when ``inputs`` or the program
            input are on a GPU. Defaults to the current stream. It first waits for
            the current stream, which may still be writing ``inputs``, and is
            synchronized after the outputs are assembled; ExecuTorch synchronizes the
            device around calls with GPU inputs or outputs.

    Returns:
        list[torch.Tensor]: Outputs in program order, on the devices the program
        returns them on.
    """
    if inputs.device.type != "cuda" and input_device.type != "cuda":
        results = _run_executorch_method_in_chunks(
            method, inputs=inputs, batch_size=batch_size, input_device=input_device
        )

        return results

    cuda_device = inputs.device if inputs.device.type == "cuda" else input_device
    if stream is None:
        stream = torch.cuda.current_stream(cuda_device)
    stream.wait_stream(torch.cuda.current_stream(cuda_device))
    with torch.cuda.stream(stream):
        results = _run_executorch_method_in_chunks(
            method, inputs=inputs, batch_size=batch_size, input_device=input_device
        )
    stream.synchronize()

    return results


def _run_executorch_method_in_chunks(
    method: Any,
    *,
    inputs: torch.Tensor,
    batch_size: int,
    input_device: torch.device,
) -> List[torch.Tensor]:
    # The runtime rejects device-resident inputs that are not laid out as exported.
    inputs = inputs.to(device=input_device, dtype=torch.float32).contiguous()
    chunk_outputs = []
    for chunk, padding_size in generate_batch_chunks(inputs, chunk_size=batch_size):
        # Cloned outputs survive the next chunk's execution, which reuses the method's memory.
        outputs = method.execute([chunk], clone_outputs=True)
        valid_size = batch_size - padding_size
        chunk_outputs.append([output[:valid_size] for output in outputs])

    results = [torch.cat(parts, dim=0) for parts in zip(*chunk_outputs)]

    return results
