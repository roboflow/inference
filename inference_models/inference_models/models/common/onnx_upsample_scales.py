"""Repair ``Upsample`` scales that ONNX Runtime 1.28+ rejects at session creation.

Old exporters (PyTorch 1.10, opset 9) write the scale of an ``Upsample`` node as
``float32(output_size / input_size)``. That value can sit just below the exact ratio:
``float32(35 / 18) * 18`` is ``34.9999995`` in exact arithmetic and ``35.0`` in float32
arithmetic. The ONNX Runtime kernel multiplies in float32 and produces 35. Up to ONNX
Runtime 1.27 nothing else looked at that size. From 1.28 on, shape inference at session
creation multiplies in higher precision, gets 34, and fails the load with
``[ShapeInferenceError] Incompatible dimensions`` on the node that consumes the result.

The repair moves such a scale up by the smallest float32 steps that make both
computations agree on the size the kernel has always produced.

A repaired scale is not free: it shifts the source coordinate of every output position
by a tiny amount, and with ``nearest`` interpolation that can move a position to the
neighbouring source pixel. So the repair is a fallback. Load the model file first and
repair only after ONNX Runtime refused it with a shape inference error (see
``is_shape_inference_failure``); runtimes that load the file keep their outputs.
"""

import math
from typing import Dict, List, Optional

import numpy as np

from inference_models.logger import LOGGER

# One pass repairs every `Upsample` whose input shape is known. A repaired node unblocks
# shape inference for the nodes behind it, so a chain of N broken nodes needs N passes.
MAX_REPAIR_PASSES = 16

# From this IR version on, a caller can feed its own value for an initializer that is
# also listed as a graph input. Older models list every initializer as a graph input,
# and ONNX Runtime treats all of them as constants.
FIRST_IR_VERSION_WITH_OVERRIDABLE_INITIALIZERS = 4


SHAPE_INFERENCE_ERROR_MARKER = "ShapeInferenceError"


def is_shape_inference_failure(error: BaseException) -> bool:
    """Tell whether ONNX Runtime refused a model because shape inference failed."""
    return SHAPE_INFERENCE_ERROR_MARKER in str(error)


def repair_upsample_scales(model_path: str) -> Optional[bytes]:
    """Return the serialized model with repaired ``Upsample`` scales, or None.

    Args:
        model_path: Path to the ONNX model the session would load.

    Returns:
        The repaired model, to be passed to ONNX Runtime in place of the file. None when
        no scale needs a repair or when the model could not be analysed; the caller then
        loads the file as it is.
    """
    try:
        import onnx

        model = onnx.load(model_path)
        repaired_nodes = _repair_in_place(model)
        if not repaired_nodes:
            return None
        LOGGER.info(
            "Repaired the scales of %d Upsample node(s) of %s (%s) so that ONNX Runtime "
            "shape inference agrees with the kernel on the output size.",
            len(repaired_nodes),
            model_path,
            ", ".join(repaired_nodes),
        )
        return model.SerializeToString()
    except Exception as error:
        LOGGER.warning(
            "Could not check the Upsample scales of %s (%s). Loading the model as it is.",
            model_path,
            error,
        )
        return None


def _repair_in_place(model) -> List[str]:
    from onnx import shape_inference

    repaired_nodes: List[str] = []
    for _ in range(MAX_REPAIR_PASSES):
        # Not strict: inference stops at the first broken node and still reports
        # the shapes in front of it.
        inferred = shape_inference.infer_shapes(model)
        shapes = _static_shapes(inferred)
        scale_tensors = _constant_tensors(model)
        repaired_in_pass = []
        for node in list(model.graph.node):
            if (
                node.op_type != "Upsample"
                or len(node.input) != 2
                or node.input[1] not in scale_tensors
            ):
                continue
            repaired_scales = _repaired_scales(
                scale_tensors[node.input[1]], input_shape=shapes.get(node.input[0])
            )
            if repaired_scales is None:
                continue
            _set_scales_of_node(model, node, repaired_scales)
            repaired_in_pass.append(node.name or node.output[0])
        if not repaired_in_pass:
            break
        repaired_nodes.extend(repaired_in_pass)

    return repaired_nodes


def _repaired_scales(
    scale_tensor, *, input_shape: Optional[List[Optional[int]]]
) -> Optional[np.ndarray]:
    """Return the scales the node needs, or None when the stored ones are fine."""
    from onnx import numpy_helper

    if input_shape is None:
        return None
    scales = numpy_helper.to_array(scale_tensor)
    if scales.dtype != np.float32 or scales.shape != (len(input_shape),):
        return None

    repaired = scales.copy()
    for axis, size in enumerate(input_shape):
        if size is None:
            continue
        kernel_output_size = math.floor(np.float32(size) * scales[axis])
        while math.floor(size * float(repaired[axis])) < kernel_output_size:
            repaired[axis] = np.nextafter(repaired[axis], np.float32(np.inf))
    if np.array_equal(repaired, scales):
        return None
    return repaired


def _set_scales_of_node(model, node, scales: np.ndarray) -> None:
    """Give `node` its own scale tensor holding `scales`.

    A scale tensor can feed several nodes, and a repair that suits one input size
    shifts the sampling positions of the others. The repaired scales therefore go
    to a new initializer that only `node` reads. The tensor the node read before
    stays as it was for its other consumers, and is dropped when it has none left.
    A tensor that is also a graph input always stays: without its initializer the
    input would lose its default value and become required.
    """
    from onnx import numpy_helper

    graph = model.graph
    previous_name = node.input[1]
    taken_names = (
        {initializer.name for initializer in graph.initializer}
        | {output for other in graph.node for output in other.output}
        | {value.name for value in graph.input}
    )
    name = f"{previous_name}_repaired"
    suffix = 0
    while name in taken_names:
        suffix += 1
        name = f"{previous_name}_repaired_{suffix}"
    graph.initializer.append(numpy_helper.from_array(scales, name=name))
    node.input[1] = name
    _remove_tensor_when_unused(graph, previous_name)


def _remove_tensor_when_unused(graph, name: str) -> None:
    still_used = any(name in other.input for other in graph.node) or any(
        name == output.name for output in graph.output
    )
    is_graph_input = any(name == value.name for value in graph.input)
    if still_used or is_graph_input or _has_sub_graphs(graph):
        return
    for initializer in list(graph.initializer):
        if initializer.name == name:
            graph.initializer.remove(initializer)
    for other in list(graph.node):
        if other.op_type == "Constant" and list(other.output) == [name]:
            graph.node.remove(other)
    for value in list(graph.value_info):
        if value.name == name:
            graph.value_info.remove(value)


def _has_sub_graphs(graph) -> bool:
    # A sub-graph can read a tensor of the outer graph by name; then nothing is removed.
    return any(
        attribute.HasField("g") or len(attribute.graphs) > 0
        for node in graph.node
        for attribute in node.attribute
    )


def _static_shapes(model) -> Dict[str, List[Optional[int]]]:
    graph = model.graph
    return {
        value.name: [
            dim.dim_value if dim.HasField("dim_value") else None
            for dim in value.type.tensor_type.shape.dim
        ]
        for value in [*graph.input, *graph.value_info]
        if value.type.tensor_type.HasField("shape")
    }


def _constant_tensors(model) -> Dict[str, object]:
    """Return the tensors whose value no caller can change at run time."""
    graph = model.graph
    overridable_names = (
        {value.name for value in graph.input}
        if model.ir_version >= FIRST_IR_VERSION_WITH_OVERRIDABLE_INITIALIZERS
        else set()
    )
    tensors = {
        initializer.name: initializer
        for initializer in graph.initializer
        if initializer.name not in overridable_names
    }
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attribute in node.attribute:
            if attribute.name == "value":
                tensors[node.output[0]] = attribute.t
    return tensors
