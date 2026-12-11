import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

pytest.importorskip("onnxconverter_common")

from inference_cli.lib.enterprise.inference_compiler.core.compilation_handlers.onnx_fp16 import (
    convert_onnx_to_fp16,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    QuantizationNotSupportedError,
)


def write_conv_model(path) -> str:
    weights = numpy_helper.from_array(
        np.ones((4, 3, 3, 3), dtype=np.float32), name="weights"
    )
    graph = helper.make_graph(
        nodes=[
            helper.make_node("Conv", ["input", "weights"], ["output"], pads=[1] * 4)
        ],
        name="conv",
        inputs=[
            helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])
        ],
        outputs=[
            helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])
        ],
        initializer=[weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))
    return str(path)


def test_weights_become_fp16_and_io_stays_fp32(tmp_path) -> None:
    path = write_conv_model(tmp_path / "model.onnx")

    converted = onnx.load_from_string(convert_onnx_to_fp16(onnx_path=path))

    assert [i.data_type for i in converted.graph.initializer] == [TensorProto.FLOAT16]
    assert converted.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert converted.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT


def test_unreadable_model_raises_quantization_error(tmp_path) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"not an onnx file")

    with pytest.raises(QuantizationNotSupportedError):
        convert_onnx_to_fp16(onnx_path=str(path))
