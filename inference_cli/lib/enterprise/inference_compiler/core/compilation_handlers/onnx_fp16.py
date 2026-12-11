"""FP16 conversion of ONNX graphs for TensorRT releases without the FP16 builder flag.

TensorRT 11 removed `BuilderFlag.FP16` and weakly typed networks: every layer runs
in the precision written in the ONNX graph. An FP16 engine therefore needs an
FP16 graph. Inputs and outputs stay FP32, so the package contract is unchanged.
"""

import onnx

from inference_cli.lib.enterprise.inference_compiler.errors import (
    QuantizationNotSupportedError,
)


def convert_onnx_to_fp16(onnx_path: str) -> bytes:
    """Convert the floating point tensors of an ONNX graph to FP16.

    Args:
        onnx_path: Path to the FP32 ONNX file.

    Returns:
        The serialized FP16 model. Graph inputs and outputs keep their FP32 types.

    Raises:
        QuantizationNotSupportedError: When `onnxconverter-common` is not installed
            or the conversion fails.
    """
    try:
        from onnxconverter_common import float16
    except ImportError as error:
        raise QuantizationNotSupportedError(
            "FP16 compilation with this TensorRT version requires the "
            "`onnxconverter-common` package, which is not installed."
        ) from error
    try:
        model = onnx.load(onnx_path)
        converted = float16.convert_float_to_float16(model, keep_io_types=True)
        return converted.SerializeToString()
    except Exception as error:
        raise QuantizationNotSupportedError(
            f"Could not convert the ONNX graph to FP16: {error}"
        ) from error
