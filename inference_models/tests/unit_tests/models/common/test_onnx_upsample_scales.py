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

from inference_models.models.common import onnx as onnx_module
from inference_models.models.common.onnx import (
    create_onnx_inference_session_repairing_upsample_scales,
)
from inference_models.models.common.onnx_upsample_scales import repair_upsample_scales

CPU_PROVIDERS = ["CPUExecutionProvider"]

# float32(35 / 18) * 18 is 34.9999995 in exact arithmetic and 35.0 in float32 arithmetic.
INPUT_SIZE = 18
OUTPUT_SIZE = 35


def save_upsample_model(
    directory: Path,
    *,
    scale: float,
    scales_as_initializer: bool = False,
    scales_as_graph_input: bool = False,
    ir_version: int = 7,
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
    inputs = [
        helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [1, 1, INPUT_SIZE, INPUT_SIZE]
        )
    ]
    if scales_as_graph_input:
        inputs.append(helper.make_tensor_value_info("scales", TensorProto.FLOAT, [4]))
    graph = helper.make_graph(
        nodes,
        "upsample",
        inputs,
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 9)], ir_version=ir_version
    )
    model_path = str(directory / "weights.onnx")
    onnx.save(model, model_path)
    return model_path


def scales_of_node(model, node_name: str) -> np.ndarray:
    node = next(node for node in model.graph.node if node.name == node_name)
    for initializer in model.graph.initializer:
        if initializer.name == node.input[1]:
            return numpy_helper.to_array(initializer)
    constant = next(
        other for other in model.graph.node if list(other.output) == [node.input[1]]
    )
    return numpy_helper.to_array(constant.attribute[0].t)


SHARED_SCALE_OTHER_INPUT_SIZE = 1000


def make_shared_scale_model(
    *, scales_as_initializer: bool, with_broken_branch: bool = True
):
    """Two nearest `Upsample` nodes reading one scale tensor.

    `up_broken` has width 18 and needs a repair. `up_fine` has width 1000, where
    both computations of the output size agree, so it must not change.
    """
    scale = OUTPUT_SIZE / INPUT_SIZE
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, 1.0, scale], dtype=np.float32), name="scales"
    )
    nodes = [
        helper.make_node(
            "Upsample",
            ["fine_input", "scales"],
            ["fine_output"],
            mode="nearest",
            name="up_fine",
        )
    ]
    inputs = [
        helper.make_tensor_value_info(
            "fine_input", TensorProto.FLOAT, [1, 1, 1, SHARED_SCALE_OTHER_INPUT_SIZE]
        )
    ]
    outputs = [helper.make_tensor_value_info("fine_output", TensorProto.FLOAT, None)]
    initializers = []
    if with_broken_branch:
        nodes.append(
            helper.make_node(
                "Upsample",
                ["broken_input", "scales"],
                ["broken_output"],
                mode="nearest",
                name="up_broken",
            )
        )
        inputs.append(
            helper.make_tensor_value_info(
                "broken_input", TensorProto.FLOAT, [1, 1, 1, INPUT_SIZE]
            )
        )
        outputs.append(
            helper.make_tensor_value_info("broken_output", TensorProto.FLOAT, None)
        )
    if scales_as_initializer:
        initializers.append(scales)
    else:
        nodes.insert(0, helper.make_node("Constant", [], ["scales"], value=scales))
    graph = helper.make_graph(
        nodes, "shared_scale", inputs, outputs, initializer=initializers
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 9)], ir_version=7
    )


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
    scales = scales_of_node(repaired, node_name="up")
    assert scales.dtype == np.float32
    assert scales[:2].tolist() == [1.0, 1.0]
    assert scales[2] == scales[3] == np.nextafter(original, np.float32(np.inf))


@pytest.mark.parametrize("scales_as_initializer", [False, True])
def test_repair_of_a_shared_scale_leaves_the_other_node_untouched(
    tmp_path: Path, scales_as_initializer: bool
) -> None:
    # given
    model_path = str(tmp_path / "weights.onnx")
    onnx.save(
        make_shared_scale_model(scales_as_initializer=scales_as_initializer),
        model_path,
    )
    original_scale = np.float32(OUTPUT_SIZE / INPUT_SIZE)
    fine_input = (
        np.random.default_rng(0)
        .random((1, 1, 1, SHARED_SCALE_OTHER_INPUT_SIZE))
        .astype(np.float32)
    )
    broken_input = np.ones((1, 1, 1, INPUT_SIZE), dtype=np.float32)
    # The same node in a model without the broken branch: the output it has always had.
    reference_session = onnxruntime.InferenceSession(
        make_shared_scale_model(
            scales_as_initializer=scales_as_initializer, with_broken_branch=False
        ).SerializeToString(),
        providers=CPU_PROVIDERS,
    )
    expected_fine_output = reference_session.run(None, {"fine_input": fine_input})[0]

    # when
    repaired_bytes = repair_upsample_scales(model_path=model_path)

    # then
    assert repaired_bytes is not None
    repaired = onnx.load_from_string(repaired_bytes)
    assert scales_of_node(repaired, node_name="up_fine")[3] == original_scale
    assert scales_of_node(repaired, node_name="up_broken")[3] == np.nextafter(
        original_scale, np.float32(np.inf)
    )
    session = onnxruntime.InferenceSession(repaired_bytes, providers=CPU_PROVIDERS)
    fine_output, broken_output = session.run(
        ["fine_output", "broken_output"],
        {"fine_input": fine_input, "broken_input": broken_input},
    )
    assert np.array_equal(fine_output, expected_fine_output)
    assert broken_output.shape == (1, 1, 1, OUTPUT_SIZE)


def test_repair_keeps_the_default_of_a_scale_listed_as_graph_input(
    tmp_path: Path,
) -> None:
    # given
    # IR version 3 lists initializers as graph inputs and they are still constants.
    model_path = save_upsample_model(
        tmp_path,
        scale=OUTPUT_SIZE / INPUT_SIZE,
        scales_as_initializer=True,
        scales_as_graph_input=True,
        ir_version=3,
    )
    input_tensor = np.ones((1, 1, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)

    # when
    repaired = repair_upsample_scales(model_path=model_path)

    # then
    assert repaired is not None
    onnx.shape_inference.infer_shapes(onnx.load_from_string(repaired), strict_mode=True)
    # The feed the model accepted before the repair: the image alone.
    result = run(repaired, input_tensor)
    assert result.shape == (1, 1, OUTPUT_SIZE, OUTPUT_SIZE)


def test_repair_skips_a_scale_the_caller_can_override(tmp_path: Path) -> None:
    # given
    # From IR version 4 on, a caller can feed its own value for such a scale.
    model_path = save_upsample_model(
        tmp_path,
        scale=OUTPUT_SIZE / INPUT_SIZE,
        scales_as_initializer=True,
        scales_as_graph_input=True,
        ir_version=7,
    )

    # when
    repaired = repair_upsample_scales(model_path=model_path)

    # then
    assert repaired is None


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


def test_session_creation_for_model_with_scale_below_the_exact_ratio(
    tmp_path: Path,
) -> None:
    # given
    # onnxruntime < 1.28 loads this file as it is, 1.28+ only after the repair.
    model_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    input_tensor = np.zeros((1, 1, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)

    # when
    session = create_onnx_inference_session_repairing_upsample_scales(
        model_path=model_path, providers=CPU_PROVIDERS
    )

    # then
    result = session.run(None, {"input": input_tensor})[0]
    assert result.shape == (1, 1, OUTPUT_SIZE, OUTPUT_SIZE)


def test_session_creation_does_not_repair_a_model_that_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    model_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    created_from = []

    def create_session(model_path: str, **kwargs):
        created_from.append(kwargs.get("model_bytes"))
        return "session"

    def fail_on_repair(model_path: str):
        raise AssertionError("a model that loads must not be repaired")

    monkeypatch.setattr(onnx_module, "create_onnx_inference_session", create_session)
    monkeypatch.setattr(onnx_module, "repair_upsample_scales", fail_on_repair)

    # when
    session = create_onnx_inference_session_repairing_upsample_scales(
        model_path=model_path, providers=CPU_PROVIDERS
    )

    # then
    assert session == "session"
    assert created_from == [None]


def test_session_creation_repairs_after_a_shape_inference_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    model_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    created_from = []

    def create_session(model_path: str, **kwargs):
        created_from.append(kwargs.get("model_bytes"))
        if kwargs.get("model_bytes") is None:
            raise RuntimeError(
                "Node (add) Op (Add) [ShapeInferenceError] Incompatible dimensions"
            )
        return "session"

    monkeypatch.setattr(onnx_module, "create_onnx_inference_session", create_session)

    # when
    session = create_onnx_inference_session_repairing_upsample_scales(
        model_path=model_path, providers=CPU_PROVIDERS
    )

    # then
    assert session == "session"
    assert created_from == [None, repair_upsample_scales(model_path=model_path)]


def test_session_creation_raises_other_errors_without_a_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    model_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)

    def create_session(model_path: str, **kwargs):
        raise RuntimeError("CUDA out of memory")

    def fail_on_repair(model_path: str):
        raise AssertionError("only a shape inference failure triggers the repair")

    monkeypatch.setattr(onnx_module, "create_onnx_inference_session", create_session)
    monkeypatch.setattr(onnx_module, "repair_upsample_scales", fail_on_repair)

    # when
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        create_onnx_inference_session_repairing_upsample_scales(
            model_path=model_path, providers=CPU_PROVIDERS
        )


def test_session_creation_raises_the_shape_inference_error_when_no_scale_is_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    # 2.0 * 18 = 36 against a 35x35 lateral: a real shape mismatch, not a scale problem.
    model_path = save_upsample_model(tmp_path, scale=2.0)

    def create_session(model_path: str, **kwargs):
        raise RuntimeError("[ShapeInferenceError] Incompatible dimensions")

    monkeypatch.setattr(onnx_module, "create_onnx_inference_session", create_session)

    # when
    with pytest.raises(RuntimeError, match="ShapeInferenceError"):
        create_onnx_inference_session_repairing_upsample_scales(
            model_path=model_path, providers=CPU_PROVIDERS
        )
