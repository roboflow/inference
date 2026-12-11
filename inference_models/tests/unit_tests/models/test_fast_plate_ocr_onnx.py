import json
from pathlib import Path

import numpy as np
import pytest
import torch

from inference_models import AutoModel
from inference_models.errors import CorruptedModelPackageError, ModelInputError
from inference_models.models.auto_loaders.entities import BackendType
from inference_models.models.auto_loaders.models_registry import (
    REGISTERED_MODELS,
    TEXT_ONLY_OCR_TASK,
)

onnx = pytest.importorskip("onnx", reason="requires the onnx package")
pytest.importorskip("onnxruntime", reason="requires the onnx-* extra")

from onnx import TensorProto, helper  # noqa: E402

from inference_models.models.fast_plate_ocr import fast_plate_ocr_onnx  # noqa: E402
from inference_models.models.fast_plate_ocr.fast_plate_ocr_onnx import (  # noqa: E402
    FastPlateOCROnnx,
)

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
SLOTS = 10
REGIONS = ["Red Land", "Blue Land"]
PLATE_CONFIG = f"""
max_plate_slots: {SLOTS}
alphabet: '{ALPHABET}'
pad_char: '_'
img_height: 64
img_width: 128
keep_aspect_ratio: false
interpolation: linear
image_color_mode: rgb
plate_regions: {REGIONS}
"""


def _plate_weights() -> tuple:
    # Logits = mean(R) * w_red + mean(B) * w_blue + bias, so a red crop reads
    # "AA7" and a blue crop reads "B", with every other slot padded.
    vocab = len(ALPHABET)
    w_red = np.zeros((SLOTS, vocab), dtype=np.float32)
    w_blue = np.zeros((SLOTS, vocab), dtype=np.float32)
    bias = np.zeros((SLOTS, vocab), dtype=np.float32)
    bias[:, ALPHABET.index("_")] = 1.0
    for slot, character in enumerate("AA7"):
        w_red[slot, ALPHABET.index(character)] = 0.1
    w_blue[0, ALPHABET.index("B")] = 0.1
    weights = np.stack(
        [w_red.reshape(-1), np.zeros(SLOTS * vocab, np.float32), w_blue.reshape(-1)]
    )
    return weights, bias.reshape(-1)


def _write_synthetic_package(
    package_dir: Path, input_shape=("batch", 64, 128, 3)
) -> Path:
    package_dir.mkdir(parents=True, exist_ok=True)
    plate_weights, plate_bias = _plate_weights()
    region_weights = np.array([[0.1, 0.0], [0.0, 0.0], [0.0, 0.1]], dtype=np.float32)
    region_bias = np.array([0.0, 0.0], dtype=np.float32)
    channel_axes = [1, 2] if input_shape[-1] == 3 else [2, 3]
    nodes = [
        helper.make_node("Cast", ["input"], ["pixels"], to=TensorProto.FLOAT),
        helper.make_node(
            "ReduceMean", ["pixels"], ["means"], axes=channel_axes, keepdims=0
        ),
        helper.make_node("MatMul", ["means", "plate_w"], ["plate_mm"]),
        helper.make_node("Add", ["plate_mm", "plate_b"], ["plate_flat"]),
        helper.make_node("Reshape", ["plate_flat", "plate_shape"], ["plate_logits"]),
        helper.make_node("Softmax", ["plate_logits"], ["plate"], axis=-1),
        helper.make_node("MatMul", ["means", "region_w"], ["region_mm"]),
        helper.make_node("Add", ["region_mm", "region_b"], ["region_logits"]),
        helper.make_node("Softmax", ["region_logits"], ["region"], axis=-1),
    ]
    initializers = [
        helper.make_tensor(
            "plate_w", TensorProto.FLOAT, plate_weights.shape, plate_weights.flatten()
        ),
        helper.make_tensor("plate_b", TensorProto.FLOAT, plate_bias.shape, plate_bias),
        helper.make_tensor(
            "plate_shape", TensorProto.INT64, [3], [-1, SLOTS, len(ALPHABET)]
        ),
        helper.make_tensor(
            "region_w",
            TensorProto.FLOAT,
            region_weights.shape,
            region_weights.flatten(),
        ),
        helper.make_tensor(
            "region_b", TensorProto.FLOAT, region_bias.shape, region_bias
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_fast_plate_ocr",
        [helper.make_tensor_value_info("input", TensorProto.UINT8, list(input_shape))],
        [
            helper.make_tensor_value_info(
                "region", TensorProto.FLOAT, ["batch", len(REGIONS)]
            ),
            helper.make_tensor_value_info(
                "plate", TensorProto.FLOAT, ["batch", SLOTS, len(ALPHABET)]
            ),
        ],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(package_dir / "weights.onnx"))
    (package_dir / "plate_config.yaml").write_text(PLATE_CONFIG)
    return package_dir


@pytest.fixture
def synthetic_model(tmp_path: Path) -> FastPlateOCROnnx:
    package_dir = _write_synthetic_package(tmp_path / "package")
    model = FastPlateOCROnnx.from_pretrained(
        str(package_dir),
        onnx_execution_providers=["CPUExecutionProvider"],
        device=torch.device("cpu"),
    )
    return model


def _crop(color_bgr) -> np.ndarray:
    crop = np.zeros((30, 90, 3), dtype=np.uint8)
    crop[:, :] = color_bgr
    return crop


RED_BGR = _crop((0, 0, 255))
BLUE_BGR = _crop((255, 0, 0))


def test_fast_plate_ocr_onnx_is_registered_as_text_only_ocr() -> None:
    entry = REGISTERED_MODELS[("fast-plate-ocr", TEXT_ONLY_OCR_TASK, BackendType.ONNX)]

    assert (
        entry._module_name
        == "inference_models.models.fast_plate_ocr.fast_plate_ocr_onnx"
    )
    assert entry._class_name == "FastPlateOCROnnx"


def test_infer_returns_one_string_per_crop_in_input_order(synthetic_model) -> None:
    assert synthetic_model.infer([RED_BGR, BLUE_BGR, RED_BGR]) == ["AA7", "B", "AA7"]
    assert synthetic_model(BLUE_BGR) == ["B"]
    assert synthetic_model.infer(RED_BGR, remove_pad_char=False) == ["AA7_______"]


def test_infer_respects_input_color_format_and_torch_inputs(synthetic_model) -> None:
    red_rgb = np.ascontiguousarray(RED_BGR[:, :, ::-1])
    red_torch_rgb = torch.from_numpy(red_rgb).permute(2, 0, 1)

    assert synthetic_model.infer(red_rgb) == ["B"]
    assert synthetic_model.infer(red_rgb, input_color_format="rgb") == ["AA7"]
    assert synthetic_model.infer(red_torch_rgb) == ["AA7"]
    assert synthetic_model.infer(torch.stack([red_torch_rgb] * 2)) == ["AA7", "AA7"]


def test_recognize_plates_returns_structured_upstream_fields(synthetic_model) -> None:
    default = synthetic_model.recognize_plates([RED_BGR])
    full = synthetic_model.recognize_plates(
        [RED_BGR, BLUE_BGR], return_region=True, return_confidence=True
    )

    assert default == [
        {"result": "AA7", "char_probs": None, "region": None, "region_prob": None}
    ]
    assert [item["result"] for item in full] == ["AA7", "B"]
    assert [item["region"] for item in full] == REGIONS
    assert len(full[0]["char_probs"]) == SLOTS
    assert all(isinstance(value, float) for value in full[0]["char_probs"])
    assert 0.5 < full[0]["region_prob"] <= 1.0
    assert synthetic_model.has_region_head


def test_batches_are_split_without_reordering(tmp_path: Path) -> None:
    package_dir = _write_synthetic_package(tmp_path / "package")
    model = FastPlateOCROnnx.from_pretrained(
        str(package_dir),
        onnx_execution_providers=["CPUExecutionProvider"],
        device=torch.device("cpu"),
        max_batch_size=2,
    )

    assert model.infer([RED_BGR, BLUE_BGR, BLUE_BGR, RED_BGR, BLUE_BGR]) == [
        "AA7",
        "B",
        "B",
        "AA7",
        "B",
    ]


def test_empty_batch_returns_empty_results(synthetic_model) -> None:
    assert synthetic_model.infer([]) == []
    assert synthetic_model.recognize_plates([], return_region=True) == []


def test_region_request_fails_without_region_labels(tmp_path: Path) -> None:
    package_dir = _write_synthetic_package(tmp_path / "package")
    config_path = package_dir / "plate_config.yaml"
    config_path.write_text(PLATE_CONFIG.replace(f"plate_regions: {REGIONS}", ""))
    model = FastPlateOCROnnx.from_pretrained(
        str(package_dir),
        onnx_execution_providers=["CPUExecutionProvider"],
        device=torch.device("cpu"),
    )

    assert model.infer(RED_BGR) == ["AA7"]
    with pytest.raises(ModelInputError):
        model.recognize_plates(RED_BGR, return_region=True)


def test_from_pretrained_rejects_missing_package_files(tmp_path: Path) -> None:
    package_dir = _write_synthetic_package(tmp_path / "package")
    (package_dir / "plate_config.yaml").unlink()

    with pytest.raises(CorruptedModelPackageError):
        FastPlateOCROnnx.from_pretrained(
            str(package_dir),
            onnx_execution_providers=["CPUExecutionProvider"],
            device=torch.device("cpu"),
        )


def test_from_pretrained_rejects_channels_first_graph(tmp_path: Path) -> None:
    package_dir = _write_synthetic_package(
        tmp_path / "package", input_shape=("batch", 3, 64, 128)
    )

    with pytest.raises(CorruptedModelPackageError):
        FastPlateOCROnnx.from_pretrained(
            str(package_dir),
            onnx_execution_providers=["CPUExecutionProvider"],
            device=torch.device("cpu"),
        )


def _record_delivered_providers(monkeypatch) -> list:
    # TensorRT is unavailable in unit tests: record the providers handed to
    # ONNX Runtime, then build the session on CPU.
    delivered = []
    create_session = fast_plate_ocr_onnx.create_onnx_inference_session

    def record(model_path, providers):
        delivered.extend(providers)
        session = create_session(
            model_path=model_path, providers=["CPUExecutionProvider"]
        )

        return session

    monkeypatch.setattr(fast_plate_ocr_onnx, "create_onnx_inference_session", record)

    return delivered


@pytest.mark.parametrize("loader", [FastPlateOCROnnx, AutoModel])
def test_default_tensorrt_options_keep_fp32(
    loader, tmp_path: Path, monkeypatch
) -> None:
    package_dir = _write_synthetic_package(tmp_path / "package")
    (package_dir / "model_config.json").write_text(
        json.dumps(
            {
                "model_architecture": "fast-plate-ocr",
                "task_type": TEXT_ONLY_OCR_TASK,
                "backend_type": "onnx",
            }
        )
    )
    delivered = _record_delivered_providers(monkeypatch)

    loader.from_pretrained(
        str(package_dir),
        onnx_execution_providers=["TensorrtExecutionProvider"],
        device=torch.device("cpu"),
    )

    assert delivered[0][0] == "TensorrtExecutionProvider"
    assert delivered[0][1]["trt_fp16_enable"] is False


@pytest.mark.parametrize(
    "provider, default_onnx_trt_options",
    [
        (("TensorrtExecutionProvider", {"trt_fp16_enable": True}), True),
        ("TensorrtExecutionProvider", False),
    ],
)
def test_caller_tensorrt_options_are_used_unchanged(
    provider, default_onnx_trt_options: bool, tmp_path: Path, monkeypatch
) -> None:
    package_dir = _write_synthetic_package(tmp_path / "package")
    delivered = _record_delivered_providers(monkeypatch)

    FastPlateOCROnnx.from_pretrained(
        str(package_dir),
        onnx_execution_providers=[provider],
        default_onnx_trt_options=default_onnx_trt_options,
        device=torch.device("cpu"),
    )

    assert delivered == [provider]
