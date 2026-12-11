import importlib
import json
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from inference_models.errors import (
    CorruptedModelPackageError,
    ModelInputError,
    ModelRuntimeError,
)
from inference_models.models.auto_loaders.entities import BackendType
from inference_models.models.auto_loaders.models_registry import (
    REGISTERED_MODELS,
    TEXT_ONLY_OCR_TASK,
)

_MODEL_MODULE = "inference_models.models.fast_plate_ocr.fast_plate_ocr_trt"
_TRT_DEPENDENCY_MODULES = (
    "inference_models.models.common.cuda",
    "inference_models.models.common.trt",
    _MODEL_MODULE,
)
_MISSING = object()

ALPHABET = "AB7_"
REGIONS = ["North", "South"]
PLATE_CONFIG = f"""
max_plate_slots: 4
alphabet: '{ALPHABET}'
pad_char: '_'
img_height: 8
img_width: 16
image_color_mode: rgb
plate_regions: {REGIONS}
"""


class _DataType:
    UINT8 = "uint8"
    FLOAT = "float"
    HALF = "half"
    INT32 = "int32"


@pytest.fixture
def fast_plate_ocr_trt_module(monkeypatch):
    """Import the TRT model with inert TensorRT and PyCUDA doubles.

    The model eagerly imports TensorRT and PyCUDA, while these tests must run in
    the CPU-only unit-test job.
    """

    class ILogger:
        class Severity:
            pass

    fake_trt = ModuleType("tensorrt")
    fake_trt.__spec__ = ModuleSpec("tensorrt", loader=None)
    fake_trt.ILogger = ILogger
    fake_trt.ICudaEngine = type("ICudaEngine", (), {})
    fake_trt.IExecutionContext = type("IExecutionContext", (), {})
    fake_trt.DataType = _DataType

    fake_cuda = ModuleType("pycuda.driver")
    fake_cuda.__spec__ = ModuleSpec("pycuda.driver", loader=None)
    fake_cuda.Context = type("Context", (), {})
    fake_cuda.Device = type("Device", (), {})
    fake_cuda.init = lambda: None
    fake_pycuda = ModuleType("pycuda")
    fake_pycuda.__spec__ = ModuleSpec("pycuda", loader=None, is_package=True)
    fake_pycuda.__path__ = []
    fake_pycuda.driver = fake_cuda

    previous_parent_attributes = {}
    for name in _TRT_DEPENDENCY_MODULES:
        parent_name, attribute = name.rsplit(".", 1)
        parent = importlib.import_module(parent_name)
        previous_parent_attributes[name] = (
            parent,
            attribute,
            getattr(parent, attribute, _MISSING),
        )
    previous_modules = {
        name: sys.modules.pop(name, None) for name in _TRT_DEPENDENCY_MODULES
    }
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setitem(sys.modules, "pycuda", fake_pycuda)
    monkeypatch.setitem(sys.modules, "pycuda.driver", fake_cuda)

    try:
        module = importlib.import_module(_MODEL_MODULE)
        yield module
    finally:
        for name in _TRT_DEPENDENCY_MODULES:
            sys.modules.pop(name, None)
            previous = previous_modules[name]
            if previous is not None:
                sys.modules[name] = previous
            parent, attribute, previous_attribute = previous_parent_attributes[name]
            if previous_attribute is _MISSING:
                if hasattr(parent, attribute):
                    delattr(parent, attribute)
            else:
                setattr(parent, attribute, previous_attribute)


class _NullContext:
    def __init__(self, value):
        self._value = value

    def __enter__(self):
        return self._value

    def __exit__(self, exc_type, exc, tb):
        return False


def _fake_engine(
    input_shape=(-1, 8, 16, 3),
    input_dtype=_DataType.UINT8,
    profile=((1, 8, 16, 3), (4, 8, 16, 3), (16, 8, 16, 3)),
):
    shapes = {"input": input_shape, "plate": (-1, 4, 4), "region": (-1, 2)}
    engine = SimpleNamespace(
        get_tensor_shape=lambda name: shapes[name],
        get_tensor_dtype=lambda name: input_dtype,
        get_tensor_profile_shape=lambda name, index: profile,
    )
    engine.create_execution_context = MagicMock(return_value=object())
    return engine


def _write_package(
    package_dir: Path, trt_config=None, plate_config=PLATE_CONFIG
) -> Path:
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "engine.plan").write_bytes(b"fake-engine")
    (package_dir / "plate_config.yaml").write_text(plate_config)
    if trt_config is not None:
        (package_dir / "trt_config.json").write_text(json.dumps(trt_config))
    return package_dir


def _patch_runtime(module, monkeypatch, engine, outputs=("region", "plate")) -> None:
    monkeypatch.setattr(module.cuda, "init", lambda: None)
    monkeypatch.setattr(module.cuda, "Device", lambda index: object())
    monkeypatch.setattr(
        module,
        "use_primary_cuda_context",
        lambda cuda_device: _NullContext(object()),
    )
    monkeypatch.setattr(
        module,
        "load_trt_model",
        lambda model_path, engine_host_code_allowed=False: engine,
    )
    monkeypatch.setattr(
        module,
        "get_trt_engine_inputs_and_outputs",
        lambda engine: (["input"], list(outputs)),
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: object())


def _load(module, package_dir: Path):
    model = module.FastPlateOCRTRT.from_pretrained(
        str(package_dir),
        device=torch.device("cuda"),
        trt_cuda_graph_cache=None,
        default_trt_cuda_graph_cache_size=0,
    )
    return model


def _fake_heads(batch_size: int):
    plate = torch.full((batch_size, 4, 4), 0.01)
    plate[:, 0, 0] = 0.9  # A
    plate[:, 1, 0] = 0.9  # A
    plate[:, 2, 2] = 0.9  # 7
    plate[:, 3, 3] = 0.9  # _
    region = torch.tensor([[0.25, 0.75]]).repeat(batch_size, 1)
    return {"plate": plate, "region": region}


def test_fast_plate_ocr_trt_is_registered_as_text_only_ocr() -> None:
    entry = REGISTERED_MODELS[("fast-plate-ocr", TEXT_ONLY_OCR_TASK, BackendType.TRT)]

    assert entry._module_name == _MODEL_MODULE
    assert entry._class_name == "FastPlateOCRTRT"


def test_from_pretrained_rejects_non_cuda_device(fast_plate_ocr_trt_module) -> None:
    with pytest.raises(ModelRuntimeError):
        fast_plate_ocr_trt_module.FastPlateOCRTRT.from_pretrained(
            "/tmp/missing-package", device=torch.device("cpu")
        )


def test_from_pretrained_rejects_missing_package_files(
    fast_plate_ocr_trt_module, tmp_path
) -> None:
    with pytest.raises(CorruptedModelPackageError):
        fast_plate_ocr_trt_module.FastPlateOCRTRT.from_pretrained(
            str(tmp_path), device=torch.device("cuda")
        )


def test_from_pretrained_reads_batch_profile_and_outputs_by_name(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch
) -> None:
    _patch_runtime(fast_plate_ocr_trt_module, monkeypatch, _fake_engine())

    model = _load(fast_plate_ocr_trt_module, _write_package(tmp_path))

    assert model._output_names == ["region", "plate"]
    assert model._input_dtype == torch.uint8
    assert model._trt_config.static_batch_size is None
    assert (
        model._trt_config.dynamic_batch_size_min,
        model._trt_config.dynamic_batch_size_opt,
        model._trt_config.dynamic_batch_size_max,
    ) == (1, 4, 16)
    assert model.has_region_head


def test_from_pretrained_prefers_trt_config_json(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch
) -> None:
    _patch_runtime(fast_plate_ocr_trt_module, monkeypatch, _fake_engine())
    package_dir = _write_package(tmp_path, trt_config={"static_batch_size": 8})

    model = _load(fast_plate_ocr_trt_module, package_dir)

    assert model._trt_config.static_batch_size == 8


def test_from_pretrained_uses_static_engine_batch(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch
) -> None:
    engine = _fake_engine(input_shape=(4, 8, 16, 3))
    _patch_runtime(fast_plate_ocr_trt_module, monkeypatch, engine)

    model = _load(fast_plate_ocr_trt_module, _write_package(tmp_path))

    assert model._trt_config.static_batch_size == 4


def test_from_pretrained_rejects_channels_first_engine(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch
) -> None:
    engine = _fake_engine(input_shape=(-1, 3, 8, 16))
    _patch_runtime(fast_plate_ocr_trt_module, monkeypatch, engine)

    with pytest.raises(CorruptedModelPackageError):
        _load(fast_plate_ocr_trt_module, _write_package(tmp_path))


def test_from_pretrained_rejects_unsupported_input_dtype(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch
) -> None:
    engine = _fake_engine(input_dtype=_DataType.INT32)
    _patch_runtime(fast_plate_ocr_trt_module, monkeypatch, engine)

    with pytest.raises(CorruptedModelPackageError):
        _load(fast_plate_ocr_trt_module, _write_package(tmp_path))


@pytest.mark.parametrize(
    "outputs, plate_config",
    [
        (("plate",), PLATE_CONFIG),
        (
            ("region", "plate"),
            PLATE_CONFIG.replace(f"plate_regions: {REGIONS}\n", ""),
        ),
    ],
    ids=["plate-only-engine", "region-head-without-labels"],
)
def test_unusable_region_head_disables_regions_but_binds_every_output(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch, outputs, plate_config
) -> None:
    _patch_runtime(
        fast_plate_ocr_trt_module, monkeypatch, _fake_engine(), outputs=outputs
    )
    model = _load(
        fast_plate_ocr_trt_module,
        _write_package(tmp_path, plate_config=plate_config),
    )
    assert model._output_names == list(outputs)
    assert not model.has_region_head
    with pytest.raises(ModelInputError):
        model.recognize_plates(np.zeros((4, 8, 3), np.uint8), return_region=True)


def test_infer_and_recognize_plates_share_pre_and_post_processing(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch
) -> None:
    _patch_runtime(fast_plate_ocr_trt_module, monkeypatch, _fake_engine())
    model = _load(fast_plate_ocr_trt_module, _write_package(tmp_path))
    model._batch_to_device = lambda batch: torch.from_numpy(batch)
    monkeypatch.setattr(
        fast_plate_ocr_trt_module,
        "use_cuda_context",
        lambda context: _NullContext(context),
    )
    calls = []

    def fake_infer_from_trt_engine(**kwargs):
        calls.append(kwargs)
        heads = _fake_heads(kwargs["pre_processed_images"].shape[0])
        return [heads[name] for name in kwargs["outputs"]]

    monkeypatch.setattr(
        fast_plate_ocr_trt_module, "infer_from_trt_engine", fake_infer_from_trt_engine
    )
    crops = [np.zeros((20, 40, 3), np.uint8), np.zeros((10, 30, 3), np.uint8)]

    texts = model.infer(crops)
    recognitions = model.recognize_plates(
        crops, return_region=True, return_confidence=True
    )

    assert texts == ["AA7", "AA7"]
    assert [item["result"] for item in recognitions] == ["AA7", "AA7"]
    assert [item["region"] for item in recognitions] == ["South", "South"]
    assert recognitions[0]["char_probs"] == pytest.approx([0.9] * 4)
    assert recognitions[0]["region_prob"] == pytest.approx(0.75)
    assert calls[0]["input_name"] == "input"
    assert calls[0]["outputs"] == ["region", "plate"]
    assert calls[0]["stream"] is model._inference_stream
    assert calls[0]["pre_processed_images"].shape == (2, 8, 16, 3)
    assert calls[0]["pre_processed_images"].dtype == torch.uint8


def test_empty_batch_skips_engine(
    fast_plate_ocr_trt_module, tmp_path, monkeypatch
) -> None:
    _patch_runtime(fast_plate_ocr_trt_module, monkeypatch, _fake_engine())
    model = _load(fast_plate_ocr_trt_module, _write_package(tmp_path))
    model._batch_to_device = lambda batch: torch.from_numpy(batch)
    model._device = torch.device("cpu")
    monkeypatch.setattr(
        fast_plate_ocr_trt_module,
        "infer_from_trt_engine",
        MagicMock(side_effect=AssertionError("engine must not run")),
    )

    assert model.infer([]) == []
    assert model.recognize_plates([], return_region=True) == []


def test_trt_input_dtype_mapping(fast_plate_ocr_trt_module) -> None:
    to_torch = fast_plate_ocr_trt_module.trt_input_dtype_to_torch

    assert to_torch(_DataType.UINT8) == torch.uint8
    assert to_torch(_DataType.FLOAT) == torch.float32
    assert to_torch(_DataType.HALF) == torch.float16
    with pytest.raises(CorruptedModelPackageError):
        to_torch(_DataType.INT32)
