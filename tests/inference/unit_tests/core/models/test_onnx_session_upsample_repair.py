from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

from inference.core.models import roboflow
from inference.core.models.roboflow import create_onnx_session

pytest.importorskip(
    "inference_models.models.common.onnx_upsample_scales",
    reason="the installed inference-models has no Upsample scale repair",
)

# float32(35 / 18) * 18 is 34.9999995 in exact arithmetic and 35.0 in float32 arithmetic.
INPUT_SIZE = 18
OUTPUT_SIZE = 35
CPU_PROVIDERS = ["CPUExecutionProvider"]
SHAPE_INFERENCE_ERROR = (
    "Node (add) Op (Add) [ShapeInferenceError] Incompatible dimensions"
)


def save_upsample_model(directory: Path, *, scale: float) -> str:
    """Opset 9 model: Upsample(input) + lateral, the lateral fixing the expected size."""
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, scale, scale], dtype=np.float32), name="scales"
    )
    lateral = numpy_helper.from_array(
        np.ones((1, 1, OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.float32), name="lateral"
    )
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["scales"], value=scales),
            helper.make_node(
                "Upsample", ["input", "scales"], ["upsampled"], mode="linear", name="up"
            ),
            helper.make_node("Add", ["upsampled", "lateral"], ["output"], name="add"),
        ],
        "upsample",
        [
            helper.make_tensor_value_info(
                "input", TensorProto.FLOAT, [1, 1, INPUT_SIZE, INPUT_SIZE]
            )
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[lateral],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 9)], ir_version=7
    )
    weights_path = str(directory / "weights.onnx")
    onnx.save(model, weights_path)
    return weights_path


class FakeOnnxRuntime:
    """Stands in for the `onnxruntime` module: records what each session is created from."""

    def __init__(self, error_for_file: Exception) -> None:
        self.created_from = []
        self._error_for_file = error_for_file

    def InferenceSession(self, path_or_bytes, **kwargs):
        self.created_from.append(path_or_bytes)
        if isinstance(path_or_bytes, str) and self._error_for_file is not None:
            raise self._error_for_file
        return "session"


def test_create_onnx_session_for_model_with_scale_below_the_exact_ratio(
    tmp_path: Path,
) -> None:
    # given
    # onnxruntime < 1.28 loads this file as it is, 1.28+ only after the repair.
    weights_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    input_tensor = np.zeros((1, 1, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)

    # when
    session = create_onnx_session(
        weights_path=weights_path,
        providers=CPU_PROVIDERS,
        session_options=onnxruntime.SessionOptions(),
    )

    # then
    result = session.run(None, {"input": input_tensor})[0]
    assert result.shape == (1, 1, OUTPUT_SIZE, OUTPUT_SIZE)


def test_create_onnx_session_does_not_repair_a_model_that_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    weights_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    fake_onnxruntime = FakeOnnxRuntime(error_for_file=None)
    monkeypatch.setattr(roboflow, "onnxruntime", fake_onnxruntime)

    # when
    session = create_onnx_session(
        weights_path=weights_path, providers=CPU_PROVIDERS, session_options=None
    )

    # then
    assert session == "session"
    assert fake_onnxruntime.created_from == [weights_path]


def test_create_onnx_session_repairs_after_a_shape_inference_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    weights_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    fake_onnxruntime = FakeOnnxRuntime(
        error_for_file=RuntimeError(SHAPE_INFERENCE_ERROR)
    )
    monkeypatch.setattr(roboflow, "onnxruntime", fake_onnxruntime)

    # when
    session = create_onnx_session(
        weights_path=weights_path, providers=CPU_PROVIDERS, session_options=None
    )

    # then
    assert session == "session"
    assert fake_onnxruntime.created_from[0] == weights_path
    assert isinstance(fake_onnxruntime.created_from[1], bytes)
    assert len(fake_onnxruntime.created_from) == 2


def test_create_onnx_session_raises_other_errors_without_a_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    weights_path = save_upsample_model(tmp_path, scale=OUTPUT_SIZE / INPUT_SIZE)
    fake_onnxruntime = FakeOnnxRuntime(
        error_for_file=RuntimeError("CUDA out of memory")
    )
    monkeypatch.setattr(roboflow, "onnxruntime", fake_onnxruntime)

    # when
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        create_onnx_session(
            weights_path=weights_path, providers=CPU_PROVIDERS, session_options=None
        )

    # then
    assert fake_onnxruntime.created_from == [weights_path]


def test_create_onnx_session_raises_the_shape_inference_error_when_no_scale_is_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    # 2.0 * 18 = 36 against a 35x35 lateral: a real shape mismatch, not a scale problem.
    weights_path = save_upsample_model(tmp_path, scale=2.0)
    fake_onnxruntime = FakeOnnxRuntime(
        error_for_file=RuntimeError(SHAPE_INFERENCE_ERROR)
    )
    monkeypatch.setattr(roboflow, "onnxruntime", fake_onnxruntime)

    # when
    with pytest.raises(RuntimeError, match="ShapeInferenceError"):
        create_onnx_session(
            weights_path=weights_path, providers=CPU_PROVIDERS, session_options=None
        )

    # then
    assert fake_onnxruntime.created_from == [weights_path]
