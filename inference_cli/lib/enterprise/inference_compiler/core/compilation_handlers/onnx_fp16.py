"""FP16 conversion of ONNX graphs for TensorRT releases without the FP16 builder flag.

TensorRT 11 removed `BuilderFlag.FP16` and weakly typed networks: every layer runs
in the precision written in the ONNX graph. An FP16 engine therefore needs an
FP16 graph. Inputs and outputs stay FP32, so the package contract is unchanged.
"""

import logging
import warnings
from typing import Iterator, Set

import onnx

from inference_cli.lib.enterprise.inference_compiler.errors import (
    QuantizationNotSupportedError,
)

logger = logging.getLogger("inference_cli.inference_compiler")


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
        float_casts = _hide_float_casts(model.graph)
        # The converter warns once per weight it clamps to the FP16 range. A model
        # has hundreds of them, so they are counted instead of printed.
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            converted = float16.convert_float_to_float16(model, keep_io_types=True)
        retargeted = _expose_float_casts_as_fp16(converted.graph, float_casts)
        if retargeted:
            logger.info(
                "FP16 conversion retargeted %d Cast nodes from FP32 to FP16", retargeted
            )
        clamped = 0
        for caught in caught_warnings:
            if "will be truncated" in str(caught.message):
                clamped += 1
            else:
                warnings.warn_explicit(
                    message=caught.message,
                    category=caught.category,
                    filename=caught.filename,
                    lineno=caught.lineno,
                )
        if clamped:
            logger.info(
                "FP16 conversion clamped %d weight values to the FP16 range", clamped
            )
        _refresh_type_annotations(converted)
        return converted.SerializeToString()
    except Exception as error:
        raise QuantizationNotSupportedError(
            f"Could not convert the ONNX graph to FP16: {error}"
        ) from error


def _sub_graphs(graph: onnx.GraphProto) -> Iterator[onnx.GraphProto]:
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                yield attribute.g
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                yield from attribute.graphs


def _casts(graph: onnx.GraphProto, to: int) -> Iterator[onnx.NodeProto]:
    for node in graph.node:
        if node.op_type == "Cast" and _cast_target(node).i == to:
            yield node
    for sub_graph in _sub_graphs(graph):
        yield from _casts(sub_graph, to=to)


def _cast_target(node: onnx.NodeProto) -> onnx.AttributeProto:
    return next(attribute for attribute in node.attribute if attribute.name == "to")


def _hide_float_casts(graph: onnx.GraphProto) -> Set[str]:
    """Hide the `Cast(to=FLOAT)` nodes of the source graph from the converter.

    The converter turns every float tensor into FP16 and adds its own casts at the
    graph inputs and around the operators it keeps in FP32. It does not update the
    casts that were already in the graph, and it removes each of them that follows
    one of its own casts, together with that cast. Both leave FP32 tensors next to
    FP16 ones, which TensorRT rejects.

    The casts are therefore pointed at DOUBLE, a type the converter ignores, and
    `_expose_float_casts_as_fp16` points them at FP16 after the conversion.

    Returns:
        Names of the hidden nodes. Unnamed nodes get a name.
    """
    names = set()
    for index, node in enumerate(list(_casts(graph, to=onnx.TensorProto.FLOAT))):
        if not node.name:
            node.name = f"inference_compiler_float_cast_{index}"
        _cast_target(node).i = onnx.TensorProto.DOUBLE
        names.add(node.name)
    return names


def _expose_float_casts_as_fp16(graph: onnx.GraphProto, names: Set[str]) -> int:
    """Point the casts hidden by `_hide_float_casts` at FP16. Returns their number."""
    exposed = 0
    for node in list(_casts(graph, to=onnx.TensorProto.DOUBLE)):
        if node.name in names:
            _cast_target(node).i = onnx.TensorProto.FLOAT16
            exposed += 1
    return exposed


def _refresh_type_annotations(model: onnx.ModelProto) -> None:
    """Replace the type annotations of intermediate tensors (`value_info`).

    The converter rewrites them for the graph it assumes, so the tensors behind
    the hidden casts are annotated DOUBLE while they hold FP16. Annotations are
    optional in ONNX: they are dropped and, when shape inference succeeds, written
    again from the converted graph.
    """
    _clear_value_info(model.graph)
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception as error:
        # For example a model above the 2 GB protobuf limit. No annotations is valid.
        logger.info("Type annotations of the FP16 graph were not rebuilt: %s", error)
        return
    model.graph.ClearField("value_info")
    model.graph.value_info.extend(inferred.graph.value_info)


def _clear_value_info(graph: onnx.GraphProto) -> None:
    graph.ClearField("value_info")
    for sub_graph in _sub_graphs(graph):
        _clear_value_info(sub_graph)
