from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip(
    "onnx",
    reason="onnx is not installed (requires the onnx-* extra)",
)
onnxruntime = pytest.importorskip(
    "onnxruntime",
    reason="onnxruntime is not installed (requires the onnx-* extra)",
)

from onnx import TensorProto, helper, numpy_helper

from inference_models.models.common.onnx_upsample_scales import repair_upsample_scales

# float32(35 / 18) * 18 is 34.9999995 in exact arithmetic and 35.0 in float32 arithmetic.
INPUT_SIZE = 18
OUTPUT_SIZE = 35


def save_upsample_model(
    directory: Path, *, scale: float, scales_as_initializer: bool = False
) -> str:
    """Opset 9 model: Upsample(input) + lateral, the lateral fixing the expected size."""
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, scale, scale], dtype=np.float32), name="scales"
    )
    lateral = numpy_helper.from_array(
        np.ones((1, 1, OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.float32), name="lateral"
    )
    nodes = [
        helper.make_node(
            "Upsample", ["input", "scales"], ["upsampled"], mode="linear", name="up"
        ),
        helper.make_node("Add", ["upsampled", "lateral"], ["output"], name="add"),
    ]
    initializers = [lateral]
    if scales_as_initializer:
        initializers.append(scales)
    else:
        nodes.insert(0, helper.make_node("Constant", [], ["scales"], value=scales))
    graph = helper.make_graph(
        nodes,
        "upsample",
        [
            helper.make_tensor_value_info(
                "input", TensorProto.FLOAT, [1, 1, INPUT_SIZE, INPUT_SIZE]
            )
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 9)], ir_version=7
    )
    model_path = str(directory / "weights.onnx")
    onnx.save(model, model_path)
    return model_path


def run(model, input_tensor: np.ndarray) -> np.ndarray:
    session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
    return session.run(None, {"input": input_tensor})[0]


@pytest.mark.parametrize("scales_as_initializer", [False, True])
def test_repair_when_float32_scale_sits_below_the_exact_ratio(
    tmp_path: Path, scales_as_initializer: bool
) -> None:
    # given
    model_path = save_upsample_model(
        tmp_path,
        scale=OUTPUT_SIZE / INPUT_SIZE,
        scales_as_initializer=scales_as_initializer,
    )
    input_tensor = (
        np.random.default_rng(0)
        .random((1, 1, INPUT_SIZE, INPUT_SIZE))
        .astype(np.float32)
    )

    # when
    repaired = repair_upsample_scales(model_path=model_path)

    # then
    assert repaired is not None
    onnx.shape_inference.infer_shapes(onnx.load_from_string(repaired), strict_mode=True)
    result = run(repaired, input_tensor)
    assert result.shape == (1, 1, OUTPUT_SIZE, OUTPUT_SIZE)


def test_repair_changes_the_scale_by_single_float32_steps(tmp_path: Path) -> None:
    # given
    model_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    original = np.float32(OUTPUT_SIZE / INPUT_SIZE)

    # when
    repaired = onnx.load_from_string(repair_upsample_scales(model_path=model_path))

    # then
    constant = next(node for node in repaired.graph.node if node.op_type == "Constant")
    scales = numpy_helper.to_array(constant.attribute[0].t)
    assert scales.dtype == np.float32
    assert scales[:2].tolist() == [1.0, 1.0]
    assert scales[2] == scales[3] == np.nextafter(original, np.float32(np.inf))


def test_repair_when_scales_need_no_change(tmp_path: Path) -> None:
    # given
    # 2.0 * 18 = 36: the lateral input does not match, which is not a scale problem.
    model_path = save_upsample_model(tmp_path, scale=2.0)

    # when
    repaired = repair_upsample_scales(model_path=model_path)

    # then
    assert repaired is None


def test_repair_when_model_file_is_not_an_onnx_model(tmp_path: Path) -> None:
    # given
    model_path = tmp_path / "weights.onnx"
    model_path.write_bytes(b"not an onnx model")

    # when
    repaired = repair_upsample_scales(model_path=str(model_path))

    # then
    assert repaired is None
