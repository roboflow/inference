import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from inference_models import AutoModel
from inference_models.errors import (
    CorruptedModelPackageError,
    InvalidModelInitParameterError,
    ModelPackageRestrictedError,
)
from inference_models.models.rfdetr import rfdetr_object_detection_executorch
from inference_models.models.rfdetr.rfdetr_object_detection_executorch import (
    RFDetrForObjectDetectionExecuTorch,
)
from inference_models.weights_providers.entities import RecommendedParameters


class FakeMethod:
    """ExecuTorch method stand-in: one box per image, class 2 if bright, else 1."""

    def __init__(self):
        self.inputs = []

    def execute(self, inputs, clone_outputs):
        (chunk,) = inputs
        self.inputs.append(chunk.clone())
        boxes = torch.zeros((chunk.shape[0], 300, 4))
        boxes[:, 0] = torch.tensor([0.5, 0.5, 0.2, 0.2])
        logits = torch.full((chunk.shape[0], 300, 4), -10.0)
        class_ids = 1 + (chunk.mean(dim=(1, 2, 3)) > 0).long()
        logits[torch.arange(chunk.shape[0]), 0, class_ids] = 10.0

        return [boxes, logits]


def _package(tmp_path, configured_size: int, with_data_file: bool = False) -> str:
    (tmp_path / "class_names.txt").write_text("background_class83422\negg\nchicken\n")
    (tmp_path / "inference_config.json").write_text(
        json.dumps(
            {
                "network_input": {
                    "training_input_size": {
                        "height": configured_size,
                        "width": configured_size,
                    },
                    "dynamic_spatial_size_supported": False,
                    "color_mode": "rgb",
                    "resize_mode": "stretch",
                    "input_channels": 3,
                    "scaling_factor": 255,
                    "normalization": [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
                },
                "class_names_operations": [
                    {
                        "type": "class_name_removal",
                        "class_name": "background_class83422",
                    }
                ],
            }
        )
    )
    (tmp_path / "model_config.json").write_text(
        json.dumps(
            {
                "model_architecture": "rfdetr",
                "task_type": "object-detection",
                "backend_type": "executorch",
            }
        )
    )
    (tmp_path / "weights.pte").write_bytes(b"pte")
    if with_data_file:
        (tmp_path / "weights.ptd").write_bytes(b"ptd")

    return str(tmp_path)


class FakeProgram:
    """ExecuTorch program stand-in that records when its method is loaded."""

    def __init__(
        self,
        input_shape,
        input_device="cpu",
        input_dtype_name="float32",
        num_inputs=1,
        output_shapes=((1, 300, 4), (1, 300, 4)),
    ):
        input_meta = SimpleNamespace(
            sizes=lambda: input_shape,
            device=lambda: input_device,
            dtype_name=lambda: input_dtype_name,
        )
        self.method = FakeMethod()
        self.loaded_methods = []
        self._meta = SimpleNamespace(
            input_tensor_meta=lambda index: input_meta,
            output_tensor_meta=lambda index: SimpleNamespace(
                sizes=lambda: output_shapes[index]
            ),
            num_inputs=lambda: num_inputs,
            num_outputs=lambda: len(output_shapes),
        )

    def metadata(self, method_name):
        return self._meta

    def load_method(self, method_name):
        self.loaded_methods.append(method_name)
        return self.method


def _patch_loader(monkeypatch, program: FakeProgram) -> list:
    load_calls = []

    def load_executorch_program(program_path, *, data_path=None):
        load_calls.append((program_path, data_path))
        return program

    monkeypatch.setattr(
        rfdetr_object_detection_executorch,
        "load_executorch_program",
        load_executorch_program,
    )

    return load_calls


@pytest.mark.parametrize("with_data_file", [False, True])
def test_executorch_loader_uses_program_input_size_and_data_file(
    tmp_path, monkeypatch, with_data_file
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=640, with_data_file=with_data_file)
    program = FakeProgram(input_shape=(1, 3, 384, 512))
    load_calls = _patch_loader(monkeypatch, program)

    # when
    model = RFDetrForObjectDetectionExecuTorch.from_pretrained(
        package_dir, device=torch.device("cpu")
    )

    # then
    size = model._inference_config.network_input.training_input_size
    assert (size.height, size.width) == (384, 512)
    assert load_calls == [
        (
            str(tmp_path / "weights.pte"),
            str(tmp_path / "weights.ptd") if with_data_file else None,
        )
    ]
    assert program.loaded_methods == ["forward"]


@pytest.mark.parametrize(
    "configured_size, program_size, rejected",
    [(384, 1024, True), (1024, 384, False)],
)
def test_executorch_loader_checks_size_limit_against_program_before_loading_it(
    tmp_path, monkeypatch, configured_size, program_size, rejected
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=configured_size)
    program = FakeProgram(input_shape=(1, 3, program_size, program_size))
    _patch_loader(monkeypatch, program)

    # when
    if rejected:
        with pytest.raises(ModelPackageRestrictedError):
            RFDetrForObjectDetectionExecuTorch.from_pretrained(
                package_dir,
                device=torch.device("cpu"),
                rf_detr_max_input_resolution=800,
            )
    else:
        RFDetrForObjectDetectionExecuTorch.from_pretrained(
            package_dir,
            device=torch.device("cpu"),
            rf_detr_max_input_resolution=800,
        )

    # then
    assert program.loaded_methods == ([] if rejected else ["forward"])


@pytest.mark.parametrize(
    "input_shape, input_dtype_name, input_device, device, error",
    [
        ((1, 3, 384), "float32", "cpu", "cpu", CorruptedModelPackageError),
        ((1, 384, 384, 3), "float32", "cpu", "cpu", CorruptedModelPackageError),
        ((1, 3, 384, 384), "float16", "cpu", "cpu", CorruptedModelPackageError),
        ((1, 3, 384, 384), "float32", "cuda:0", "cpu", InvalidModelInitParameterError),
        (
            (1, 3, 384, 384),
            "float32",
            "cuda:0",
            "cuda:1",
            InvalidModelInitParameterError,
        ),
    ],
)
def test_executorch_loader_rejects_programs_it_cannot_feed(
    tmp_path, monkeypatch, input_shape, input_dtype_name, input_device, device, error
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=384)
    program = FakeProgram(
        input_shape=input_shape,
        input_device=input_device,
        input_dtype_name=input_dtype_name,
    )
    _patch_loader(monkeypatch, program)

    # when
    with pytest.raises(error):
        RFDetrForObjectDetectionExecuTorch.from_pretrained(
            package_dir, device=torch.device(device)
        )

    # then
    assert program.loaded_methods == []


@pytest.mark.parametrize(
    "num_inputs, output_shapes",
    [
        (0, [(1, 300, 4), (1, 300, 3)]),
        (2, [(1, 300, 4), (1, 300, 3)]),
        (1, [(1, 300, 4), (1, 300, 3), (1, 300, 64, 64)]),
        (1, [(1, 300, 3), (1, 300, 4)]),
        (1, [(1, 300, 4), ()]),
    ],
)
def test_executorch_loader_rejects_programs_without_one_input_boxes_and_logits(
    tmp_path, monkeypatch, num_inputs, output_shapes
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=384)
    program = FakeProgram(
        input_shape=(1, 3, 384, 384),
        num_inputs=num_inputs,
        output_shapes=output_shapes,
    )
    _patch_loader(monkeypatch, program)

    # when
    with pytest.raises(CorruptedModelPackageError):
        RFDetrForObjectDetectionExecuTorch.from_pretrained(
            package_dir, device=torch.device("cpu")
        )

    # then
    assert program.loaded_methods == []


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "requested_device, expected_index",
    [
        ("cuda", 0),
        pytest.param(
            "cuda:1",
            1,
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="needs 2 GPUs"
            ),
        ),
    ],
)
def test_executorch_loader_loads_method_on_requested_gpu(
    tmp_path, monkeypatch, requested_device, expected_index
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=384)
    program = FakeProgram(
        input_shape=(1, 3, 384, 384), input_device=f"cuda:{expected_index}"
    )
    _patch_loader(monkeypatch, program)
    active_device_indices = []
    device_indices_at_load = []
    cuda_device = torch.cuda.device

    class RecordingCudaDevice(cuda_device):
        def __enter__(self):
            active_device_indices.append(self.idx)
            return super().__enter__()

        def __exit__(self, *args):
            active_device_indices.pop()
            return super().__exit__(*args)

    load_method = program.load_method

    def recording_load_method(method_name):
        device_indices_at_load.append(list(active_device_indices))
        return load_method(method_name)

    monkeypatch.setattr(torch.cuda, "device", RecordingCudaDevice)
    program.load_method = recording_load_method

    # when
    model = RFDetrForObjectDetectionExecuTorch.from_pretrained(
        package_dir, device=torch.device(requested_device)
    )

    # then
    assert device_indices_at_load == [[expected_index]]
    assert model._device == torch.device("cuda", expected_index)


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_executorch_model_returns_outputs_of_a_host_program_on_its_gpu(
    tmp_path, monkeypatch
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=64)
    _patch_loader(monkeypatch, FakeProgram(input_shape=(1, 3, 64, 64)))
    model = RFDetrForObjectDetectionExecuTorch.from_pretrained(
        package_dir, device=torch.device("cuda:0")
    )

    # when
    bboxes, logits = model.forward(torch.zeros((1, 3, 64, 64), device="cuda:0"))

    # then
    assert bboxes.device == logits.device == torch.device("cuda", 0)


@pytest.mark.parametrize(
    "failing_call, error",
    [
        (
            "load_executorch_program",
            RuntimeError("Failed to load program, error: 0x23"),
        ),
        (
            "input_tensor_meta",
            IndexError("Cannot get input tensor meta at 0: input: 0 is not Tensor"),
        ),
    ],
)
def test_executorch_loader_reports_unreadable_programs_as_corrupted(
    tmp_path, monkeypatch, failing_call, error
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=384)
    program = FakeProgram(input_shape=(1, 3, 384, 384))
    _patch_loader(monkeypatch, program)
    failing_object = (
        rfdetr_object_detection_executorch
        if failing_call == "load_executorch_program"
        else program.metadata("forward")
    )
    monkeypatch.setattr(failing_object, failing_call, Mock(side_effect=error))

    # when
    with pytest.raises(CorruptedModelPackageError, match=str(error)):
        RFDetrForObjectDetectionExecuTorch.from_pretrained(
            package_dir, device=torch.device("cpu")
        )


@pytest.mark.parametrize(
    "input_color_format, pixel", [(None, (30, 20, 10)), ("rgb", (10, 20, 30))]
)
def test_executorch_model_feeds_the_program_normalized_rgb_images(
    tmp_path, monkeypatch, input_color_format, pixel
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=64)
    program = FakeProgram(input_shape=(1, 3, 64, 64))
    _patch_loader(monkeypatch, program)
    model = RFDetrForObjectDetectionExecuTorch.from_pretrained(
        package_dir, device=torch.device("cpu")
    )
    image = np.full((100, 200, 3), pixel, dtype=np.uint8)

    # when
    model(image, input_color_format=input_color_format)

    # then
    (images,) = program.method.inputs
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    expected = (torch.tensor([10.0, 20.0, 30.0]) / 255 - mean) / std
    assert torch.allclose(
        images, expected[None, :, None, None].expand(1, 3, 64, 64), atol=1e-5
    )


def test_executorch_model_runs_batches_larger_than_program_batch_size(
    tmp_path, monkeypatch
) -> None:
    # given
    package_dir = _package(tmp_path, configured_size=64)
    program = FakeProgram(input_shape=(2, 3, 64, 64))
    _patch_loader(monkeypatch, program)
    model = RFDetrForObjectDetectionExecuTorch.from_pretrained(
        package_dir,
        device=torch.device("cpu"),
        recommended_parameters=RecommendedParameters(confidence=1.0),
    )
    dark = np.zeros((100, 200, 3), dtype=np.uint8)
    bright = np.full((100, 200, 3), 255, dtype=np.uint8)

    # when
    predictions = model([dark, bright, bright], confidence=0.5)

    # then
    assert model.class_names == ["egg", "chicken"]
    assert [len(chunk) for chunk in program.method.inputs] == [2, 2]
    assert [detections.class_id.tolist() for detections in predictions] == [
        [0],
        [1],
        [1],
    ]
    for detections in predictions:
        assert torch.allclose(
            detections.xyxy.float(), torch.tensor([[80.0, 40.0, 120.0, 60.0]])
        )
    assert model(dark, confidence="best")[0].class_id.tolist() == []


def test_executorch_model_runs_a_real_xnnpack_program(tmp_path) -> None:
    # given
    exir = pytest.importorskip("executorch.exir")
    xnnpack = pytest.importorskip(
        "executorch.backends.xnnpack.partition.xnnpack_partitioner"
    )

    class OneBoxDetector(torch.nn.Module):
        """One box per image, class 2 if the image is bright, else class 1."""

        def __init__(self, box):
            super().__init__()
            boxes = torch.zeros((1, 300, 4))
            boxes[:, 0] = torch.tensor(box)
            logits = torch.full((1, 300, 4), -10.0)
            logits[:, 0, 1:3] = 0.0
            class_shift = torch.zeros((1, 300, 4))
            class_shift[:, 0, 1:3] = torch.tensor([-10.0, 10.0])
            self.register_buffer("boxes", boxes)
            self.register_buffer("logits", logits)
            self.register_buffer("class_shift", class_shift)

        def forward(self, images):
            bright = (images.mean(dim=(1, 2, 3)) > 0).float()[:, None, None]
            sign = 2 * bright - 1

            return self.boxes + 0 * sign, self.logits + self.class_shift * sign

    def export(box):
        exported = torch.export.export(
            OneBoxDetector(box), (torch.zeros((2, 3, 64, 64)),)
        )
        program = exir.to_edge_transform_and_lower(
            exported, partitioner=[xnnpack.XnnpackPartitioner()]
        ).to_executorch()
        (tmp_path / "weights.pte").write_bytes(program.buffer)

    package_dir = _package(tmp_path, configured_size=640)
    export(box=[0.5, 0.5, 0.2, 0.2])
    model = AutoModel.from_pretrained(package_dir, device=torch.device("cpu"))
    # A new export written over the file must not change the loaded model.
    export(box=[0.1, 0.1, 0.2, 0.2])
    dark = np.zeros((100, 200, 3), dtype=np.uint8)
    bright = np.full((100, 200, 3), 255, dtype=np.uint8)

    # when
    pre_processed_images, pre_processing_meta = model.pre_process(
        [dark, bright, bright]
    )
    bboxes, logits = model.forward(pre_processed_images)
    predictions = model.post_process(
        (bboxes, logits), pre_processing_meta, confidence=0.5
    )

    # then
    assert bboxes.shape == (3, 300, 4)
    assert logits.shape == (3, 300, 4)
    assert [detections.class_id.tolist() for detections in predictions] == [
        [0],
        [1],
        [1],
    ]
    for detections in predictions:
        assert torch.allclose(
            detections.xyxy.float(), torch.tensor([[80.0, 40.0, 120.0, 60.0]])
        )
