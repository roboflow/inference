import contextlib
import importlib
import sys
import threading
import warnings
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from inference_models.errors import MissingDependencyError
from inference_models.models.common.roboflow.model_packages import (
    ColorMode,
    ImagePreProcessing,
    NetworkInputDefinition,
    ResizeMode,
    TrainingInputSize,
)
from inference_models.models.rfdetr.optimization.contracts import PreprocessRequest
from inference_models.models.rfdetr.optimization.segmentation_preprocessing import (
    _SegmentationUniversalPreprocessor,
)
from inference_models.models.rfdetr import triton_universal_preprocess_runtime
from inference_models.models.rfdetr.triton_preprocess import TRITON_AVAILABLE

_MODEL_MODULE = "inference_models.models.rfdetr.rfdetr_instance_segmentation_trt"
_TRT_DEPENDENCY_MODULES = (
    "inference_models.models.common.cuda",
    "inference_models.models.common.trt",
    _MODEL_MODULE,
)
_TARGET_H, _TARGET_W = 96, 128
_SOURCE_H, _SOURCE_W = 150, 200
_SLEEP_CYCLES = 500_000_000

_requires_cuda_and_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or not TRITON_AVAILABLE,
    reason="CUDA and Triton are required",
)


@pytest.fixture
def seg_module(monkeypatch: pytest.MonkeyPatch):
    try:
        return importlib.import_module(_MODEL_MODULE)
    except MissingDependencyError:
        pass
    fake_trt = ModuleType("tensorrt")
    fake_trt.__spec__ = ModuleSpec("tensorrt", loader=None)
    fake_trt.ILogger = type("ILogger", (), {"Severity": type("Severity", (), {})})
    fake_trt.ICudaEngine = type("ICudaEngine", (), {})
    fake_trt.IExecutionContext = type("IExecutionContext", (), {})
    fake_driver = ModuleType("pycuda.driver")
    fake_driver.__spec__ = ModuleSpec("pycuda.driver", loader=None)
    fake_driver.Context = type("Context", (), {})
    fake_driver.Device = type("Device", (), {})
    fake_pycuda = ModuleType("pycuda")
    fake_pycuda.__spec__ = ModuleSpec("pycuda", loader=None, is_package=True)
    fake_pycuda.__path__ = []
    fake_pycuda.driver = fake_driver
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setitem(sys.modules, "pycuda", fake_pycuda)
    monkeypatch.setitem(sys.modules, "pycuda.driver", fake_driver)
    for name in _TRT_DEPENDENCY_MODULES:
        parent_name, attribute = name.rsplit(".", 1)
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
        monkeypatch.setattr(
            importlib.import_module(parent_name), attribute, None, raising=False
        )
    return importlib.import_module(_MODEL_MODULE)


def _network_input(color_mode: ColorMode = ColorMode.RGB) -> NetworkInputDefinition:
    return NetworkInputDefinition(
        training_input_size=TrainingInputSize(height=_TARGET_H, width=_TARGET_W),
        dataset_version_resize_dimensions=None,
        dynamic_spatial_size_supported=False,
        color_mode=color_mode,
        resize_mode=ResizeMode.STRETCH_TO,
        input_channels=3,
        scaling_factor=255,
        normalization=[[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
    )


def _build_model(
    seg_module,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fast_enabled: bool = True,
    network_input: NetworkInputDefinition = None,
):
    monkeypatch.setattr(
        seg_module, "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_ENABLED", fast_enabled
    )
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "Stream", lambda device: None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    return seg_module.RFDetrForInstanceSegmentationTRT(
        engine=None,
        input_name="input",
        output_names=["dets", "labels", "masks"],
        class_names=["a"],
        classes_re_mapping=None,
        inference_config=SimpleNamespace(
            image_pre_processing=ImagePreProcessing(),
            network_input=network_input or _network_input(),
        ),
        trt_config=None,
        device=torch.device("cuda:0"),
        cuda_context=None,
        execution_context=None,
        trt_cuda_graph_cache=None,
    )


def _image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.integers(0, 256, size=(_SOURCE_H, _SOURCE_W, 3), dtype=np.uint8)


def _cuda_input(image: np.ndarray, layout: str) -> torch.Tensor:
    hwc = torch.from_numpy(image).to("cuda")
    if layout == "hwc":
        return hwc
    if layout == "chw_view":
        return hwc.permute(2, 0, 1)
    return hwc.permute(2, 0, 1).contiguous()


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@_requires_cuda_and_triton
@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("color_format", ["rgb", "bgr"])
@pytest.mark.parametrize("layout", ["hwc", "chw_view", "chw"])
def test_cuda_tensor_fast_path_matches_numpy_fast_path(
    seg_module,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    color_format: str,
    as_list: bool,
) -> None:
    model = _build_model(seg_module, monkeypatch)
    image = _image(seed=3)
    expected, expected_meta = model.pre_process(
        [image] if as_list else image, input_color_format=color_format
    )
    torch.cuda.synchronize()
    expected = expected.clone()
    cuda_image = _cuda_input(image, layout)

    actual, actual_meta = model.pre_process(
        [cuda_image] if as_list else cuda_image, input_color_format=color_format
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert actual_meta == expected_meta
    assert model.last_preprocessor_selection["effective_id"] == "triton-universal-v1"


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@_requires_cuda_and_triton
@pytest.mark.parametrize("fast_enabled", [True, False])
def test_pre_process_waits_for_producer_on_caller_stream(
    seg_module,
    monkeypatch: pytest.MonkeyPatch,
    fast_enabled: bool,
) -> None:
    model = _build_model(seg_module, monkeypatch, fast_enabled=fast_enabled)
    image = _image(seed=5)
    expected, _ = model.pre_process(image, input_color_format="rgb")
    model.pre_process(_cuda_input(_image(seed=6), "chw_view"), input_color_format="rgb")
    torch.cuda.synchronize()
    expected = expected.clone()
    src = torch.from_numpy(image).to("cuda")
    dst = torch.zeros_like(src)
    torch.cuda.synchronize()
    producer = torch.cuda.Stream()

    with torch.cuda.stream(producer):
        torch.cuda._sleep(_SLEEP_CYCLES)
        dst.copy_(src)
        actual, _ = model.pre_process(dst.permute(2, 0, 1), input_color_format="rgb")
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@_requires_cuda_and_triton
def test_fast_path_output_does_not_reuse_block_freed_by_pending_caller_work(
    seg_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model(seg_module, monkeypatch)
    image = _image(seed=7)
    expected, _ = model.pre_process(image, input_color_format="rgb")
    torch.cuda.synchronize()
    expected = expected.clone()
    caller = torch.cuda.Stream()
    execute = model._preprocessor._runtime._preprocess_validated

    def execute_after_pending_caller_work(**kwargs):
        with torch.cuda.stream(caller):
            pending = torch.empty_like(expected)
            torch.cuda._sleep(_SLEEP_CYCLES)
            pending.fill_(7.0)
            del pending
        return execute(**kwargs)

    monkeypatch.setattr(
        model._preprocessor._runtime,
        "_preprocess_validated",
        execute_after_pending_caller_work,
    )

    for _ in range(3):
        with torch.cuda.stream(caller):
            actual, _ = model.pre_process(image, input_color_format="rgb")
        torch.cuda.synchronize()
        assert torch.equal(actual, expected)


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@_requires_cuda_and_triton
@pytest.mark.parametrize("input_kind", ["numpy", "cuda"])
def test_four_concurrent_callers_keep_independent_outputs(
    seg_module,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    model = _build_model(seg_module, monkeypatch)
    images = [_image(seed=10 + index) for index in range(4)]
    if input_kind == "cuda":
        images = [_cuda_input(image, "chw_view") for image in images]
    expected = []
    for image in images:
        output, _ = model.pre_process(image, input_color_format="rgb")
        torch.cuda.synchronize()
        expected.append(output.clone())
    barrier = threading.Barrier(len(images))
    outputs = [None] * len(images)
    errors = []

    def call(index: int) -> None:
        try:
            barrier.wait()
            outputs[index], _ = model.pre_process(
                images[index], input_color_format="rgb"
            )
        except Exception as error:
            errors.append(error)

    threads = [
        threading.Thread(target=call, args=(index,)) for index in range(len(images))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    torch.cuda.synchronize()

    assert errors == []
    for output, expected_output in zip(outputs, expected):
        assert torch.equal(output, expected_output)
    assert model.last_preprocessor_selection["effective_id"] == "triton-universal-v1"


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@_requires_cuda_and_triton
@pytest.mark.parametrize("method", ["forward", "forward_async"])
def test_forward_waits_on_readiness_of_its_own_tensor(
    seg_module,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    model = _build_model(seg_module, monkeypatch)
    waited = []
    original_wait = torch.cuda.Stream.wait_event

    def track_wait(stream, event):
        if stream == model._inference_stream:
            waited.append(event)
        return original_wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", track_wait)
    model._trt_cuda_graph_cache = object() if method == "forward_async" else None
    monkeypatch.setattr(
        seg_module, "use_cuda_context", lambda context: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        seg_module,
        "infer_from_trt_engine",
        lambda **kwargs: (kwargs["pre_processed_images"],) * 3,
    )
    record = Mock(wraps=model._preprocess_readiness.record)
    monkeypatch.setattr(model._preprocess_readiness, "record", record)
    tensor_a, meta_a = model.pre_process(
        _image(seed=20), input_color_format="rgb", independent_stage_execution=False
    )
    model.pre_process(
        _image(seed=21), input_color_format="rgb", independent_stage_execution=False
    )
    event_a, event_b = [call.kwargs["ready_event"] for call in record.call_args_list]
    assert event_a is not event_b

    if method == "forward":
        model.forward(tensor_a)
    else:
        model.forward_async(tensor_a, meta_a)

    assert waited == [event_a]
    torch.cuda.synchronize()


def test_fast_path_disabled_uses_reference_path_without_warning(
    seg_module, monkeypatch
):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model = _build_model(seg_module, monkeypatch, fast_enabled=False)
    assert model.preprocessor_implementation_id == "base"
    assert not [item for item in recorded if item.category is RuntimeWarning]


@pytest.mark.parametrize(
    ("images", "color", "size", "reason"),
    [
        (torch.zeros((3, 0, 8), dtype=torch.uint8), "rgb", None, "empty"),
        (
            torch.empty((3, 8, 8), dtype=torch.uint8, device="meta"),
            "rgb",
            None,
            "device",
        ),
        (torch.zeros((3, 8, 8), dtype=torch.float32), "rgb", None, "dtype/device"),
        (torch.zeros((4, 8, 8), dtype=torch.uint8), "rgb", None, "three channels"),
        (np.zeros((8, 8, 1), dtype=np.uint8), "rgb", None, "three channels"),
        (_image(0), "rgb", (32, 32), "image_size"),
        (_image(0), None, None, "implicit color order"),
    ],
)
def test_unsupported_requests_use_reference_path(
    monkeypatch, images, color, size, reason
):
    monkeypatch.setattr(triton_universal_preprocess_runtime, "TRITON_AVAILABLE", True)
    stage = _SegmentationUniversalPreprocessor(device=torch.device("cuda:0"))
    request = PreprocessRequest(
        images=images,
        input_color_format=color,
        image_pre_processing=ImagePreProcessing(),
        network_input=_network_input(ColorMode.BGR),
        pre_processing_overrides=None,
        image_size_wh=size,
    )
    result = stage.check_request_compatibility(
        request=request, context=SimpleNamespace(device="cuda:0")
    )
    assert not result.supported and reason in result.reason


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@_requires_cuda_and_triton
def test_recognized_triton_jit_failure_falls_back_to_reference_path(
    seg_module, monkeypatch
):
    model = _build_model(seg_module, monkeypatch)
    executor = Mock(side_effect=RuntimeError("Failed to find C compiler"))
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "triton_preprocess_rfdetr_stretch_two_pass_preallocated",
        executor,
    )
    model.pre_process(_image(0), input_color_format="rgb")
    executor.assert_called_once()
    selection = model.last_preprocessor_selection
    assert selection["effective_id"] != "triton-universal-v1"
    assert "Failed to find C compiler" in selection["fallback_reason"]
