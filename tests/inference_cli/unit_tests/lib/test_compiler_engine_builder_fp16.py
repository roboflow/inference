import json

import pytest

trt = pytest.importorskip(
    "tensorrt", reason="builds TensorRT engines; runs only where TensorRT is installed"
)
torch = pytest.importorskip("torch")
pytest.importorskip("onnxconverter_common")
if not torch.cuda.is_available():
    pytest.skip(
        "building a TensorRT engine needs a CUDA device", allow_module_level=True
    )

from inference_cli.lib.enterprise.inference_compiler.core.compilation_handlers.engine_builder import (
    EngineBuilder,
)
from tests.inference_cli.unit_tests.lib.test_compiler_onnx_fp16 import write_conv_model


def engine_output_types(engine_path: str) -> set:
    with open(engine_path, "rb") as engine_file:
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(
            engine_file.read()
        )
    return {
        engine.get_tensor_dtype(engine.get_tensor_name(index))
        for index in range(engine.num_io_tensors)
    }


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_engine_is_built_in_the_requested_precision(tmp_path, precision) -> None:
    onnx_path = write_conv_model(tmp_path / "model.onnx")
    engine_path = str(tmp_path / precision / "engine.plan")
    builder = EngineBuilder(workspace=1)
    builder.config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    builder.create_network(onnx_path=onnx_path, precision=precision)
    builder.create_engine(
        engine_path=engine_path, precision=precision, input_size=(8, 8)
    )

    with open(engine_path, "rb") as engine_file:
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(
            engine_file.read()
        )
    # DETAILED profiling verbosity stores the data type of every layer output
    layers_description = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert json.loads(layers_description)["Layers"]
    assert ("Half" in layers_description) == (precision == "fp16")
    # the package contract does not change: inputs and outputs stay FP32
    assert engine_output_types(engine_path) == {trt.DataType.FLOAT}
