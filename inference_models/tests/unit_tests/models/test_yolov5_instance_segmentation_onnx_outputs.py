from pathlib import Path

import numpy as np
import pytest
import torch

onnx = pytest.importorskip(
    "onnx",
    reason="onnx is not installed (requires the onnx-* extra)",
)
onnxruntime = pytest.importorskip(
    "onnxruntime",
    reason="onnxruntime is not installed (requires the onnx-* extra)",
)

from onnx import TensorProto, helper, numpy_helper

from inference_models.models.yolov5.yolov5_instance_segmentation_onnx import (
    YOLOv5ForInstanceSegmentationOnnx,
)

INPUT_SHAPE = [1, 3, 8, 8]


def build_model(
    directory: Path, *, outputs_count: int
) -> YOLOv5ForInstanceSegmentationOnnx:
    nodes, initializers, outputs = [], [], []

    for index in range(outputs_count):
        initializers.append(
            numpy_helper.from_array(
                np.array([index], dtype=np.float32), name=f"offset{index}"
            )
        )
        nodes.append(
            helper.make_node("Add", ["images", f"offset{index}"], [f"output{index}"])
        )
        outputs.append(
            helper.make_tensor_value_info(
                f"output{index}", TensorProto.FLOAT, INPUT_SHAPE
            )
        )

    graph = helper.make_graph(
        nodes,
        "yolov5-seg",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, INPUT_SHAPE)],
        outputs,
        initializer=initializers,
    )
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx_model.ir_version = 8
    weights_path = str(directory / "weights.onnx")
    onnx.save(onnx_model, weights_path)

    session = onnxruntime.InferenceSession(
        weights_path, providers=["CPUExecutionProvider"]
    )
    model = YOLOv5ForInstanceSegmentationOnnx(
        session=session,
        input_name="images",
        inference_config=None,
        class_names=["object"],
        device=torch.device("cpu"),
        input_batch_size=1,
    )
    return model


@pytest.mark.parametrize("outputs_count", [2, 5])
def test_forward_returns_first_two_graph_outputs(
    tmp_path: Path, outputs_count: int
) -> None:
    model = build_model(tmp_path, outputs_count=outputs_count)

    instances, protos = model.forward(torch.zeros(INPUT_SHAPE))

    assert torch.equal(instances, torch.zeros(INPUT_SHAPE))
    assert torch.equal(protos, torch.ones(INPUT_SHAPE))
