import importlib
import sys
from types import ModuleType
from typing import Generator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

_SAM3_PACKAGE_MODULES = [
    "sam3",
    "sam3.eval",
    "sam3.eval.postprocessors",
    "sam3.model",
    "sam3.model.data_misc",
    "sam3.model.sam3_image_processor",
    "sam3.model.utils",
    "sam3.model.utils.misc",
    "sam3.train",
    "sam3.train.masks_ops",
    "sam3.train.data",
    "sam3.train.data.collator",
    "sam3.train.data.sam3_image_dataset",
    "sam3.train.transforms",
    "sam3.train.transforms.basic_for_api",
    "inference_models.models.sam3.chunked_postprocessing",
]

SAM3_TORCH_MODULE = "inference_models.models.sam3.sam3_torch"
IMAGE_SIZE = 1008

# Native deps must be imported before any sys.modules snapshot is restored.
try:
    importlib.import_module(SAM3_TORCH_MODULE)
except ImportError:
    pass

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.fixture()
def stubbed_sam3_torch_module() -> Generator[ModuleType, None, None]:
    stubs = {name: MagicMock() for name in _SAM3_PACKAGE_MODULES}
    with patch.dict(sys.modules, stubs):
        sys.modules.pop(SAM3_TORCH_MODULE, None)
        yield importlib.import_module(SAM3_TORCH_MODULE)


@pytest.fixture()
def real_sam3_torch_module() -> Generator[ModuleType, None, None]:
    pytest.importorskip("sam3")
    sys.modules.pop(SAM3_TORCH_MODULE, None)
    yield importlib.import_module(SAM3_TORCH_MODULE)


def _build_model(module: ModuleType, device: torch.device, transform=None):
    model = module.SAM3Torch.__new__(module.SAM3Torch)
    model._model = MagicMock()
    model._transform = transform if transform is not None else MagicMock()
    model._device = device
    model._image_size = IMAGE_SIZE
    return model


def _real_transform(module: ModuleType):
    return module.ComposeAPI(
        transforms=[
            module.RandomResizeAPI(
                sizes=IMAGE_SIZE,
                max_size=IMAGE_SIZE,
                square=True,
                consistent_transform=False,
            ),
            module.ToTensorAPI(),
            module.NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def _random_rgb(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _spy_cpu_path(module: ModuleType, monkeypatch: pytest.MonkeyPatch):
    from_array = MagicMock(side_effect=module.Image.fromarray)
    normalize = MagicMock(side_effect=module._normalize_to_hwc_uint8)
    monkeypatch.setattr(module.Image, "fromarray", from_array)
    monkeypatch.setattr(module, "_normalize_to_hwc_uint8", normalize)
    return from_array, normalize


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
@pytest.mark.parametrize("input_kind", ["cuda-tensor", "numpy"])
def test_input_is_prepared_on_device_without_the_pil_path(
    real_sam3_torch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    module = real_sam3_torch_module
    transform = MagicMock(side_effect=_real_transform(module))
    model = _build_model(module, torch.device("cuda"), transform=transform)
    monkeypatch.setattr(module, "ChunkedPostProcessImage", MagicMock())
    from_array, normalize = _spy_cpu_path(module, monkeypatch)
    rgb = _random_rgb(40, 60)
    image = (
        torch.from_numpy(rgb).cuda().permute(2, 0, 1)
        if input_kind == "cuda-tensor"
        else rgb
    )

    model.segment_with_text_prompts(
        images=image, prompts=[{"text": "person"}], mask_format="rle"
    )

    assert from_array.call_count == 0
    assert normalize.call_count == 0
    transform.assert_not_called()
    batch = model._model.call_args.args[0]
    assert batch.img_batch.is_cuda
    assert batch.img_batch.dtype == torch.float32
    assert tuple(batch.img_batch.shape) == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert batch.find_text_batch == ["person"]
    assert batch.find_metadatas[0].original_size.tolist() == [[40, 60]]


def _spy_device_path(module: ModuleType, monkeypatch: pytest.MonkeyPatch):
    on_device = MagicMock(side_effect=module._resize_and_normalize_on_device)
    monkeypatch.setattr(module, "_resize_and_normalize_on_device", on_device)
    return on_device


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
@pytest.mark.parametrize("input_kind", ["cuda-tensor", "numpy"])
def test_box_prompts_on_a_cuda_model_keep_the_pil_transform_path(
    stubbed_sam3_torch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    module = stubbed_sam3_torch_module
    model = _build_model(module, torch.device("cuda"))
    from_array, normalize = _spy_cpu_path(module, monkeypatch)
    on_device = _spy_device_path(module, monkeypatch)
    rgb = _random_rgb(20, 30)
    image = (
        torch.from_numpy(rgb).cuda().permute(2, 0, 1)
        if input_kind == "cuda-tensor"
        else rgb
    )

    model.segment_with_text_prompts(
        images=image,
        prompts=[{"boxes": [[1, 1, 5, 5]], "box_labels": [1]}],
        input_color_format="bgr",
    )

    assert on_device.call_count == 0
    assert isinstance(
        normalize.call_args.args[0],
        torch.Tensor if input_kind == "cuda-tensor" else np.ndarray,
    )
    assert from_array.call_count == 1
    model._transform.assert_called_once()


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
@pytest.mark.parametrize(
    "h, w", [(480, 640), (2203, 2938), (37, 1500), (4000, 777), (3000, 1009)]
)
def test_device_preparation_matches_the_cpu_transform(
    real_sam3_torch_module: ModuleType, h: int, w: int
) -> None:
    module = real_sam3_torch_module
    rgb = _random_rgb(h, w)
    datapoint = module.Sam3Datapoint(
        find_queries=[],
        images=[
            module.Sam3ImageDP(
                data=module.Image.fromarray(rgb), objects=[], size=(h, w)
            )
        ],
    )
    expected = _real_transform(module)(datapoint).images[0].data

    prepared = module._resize_and_normalize_on_device(
        torch.from_numpy(rgb).cuda().permute(2, 0, 1), IMAGE_SIZE
    )

    assert torch.equal(prepared.cpu(), expected)


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
@pytest.mark.parametrize("pixels", ["zeros", "ones", "mixed"])
def test_device_preparation_matches_the_old_path_for_binary_images(
    real_sam3_torch_module: ModuleType, pixels: str
) -> None:
    module = real_sam3_torch_module
    if pixels == "mixed":
        hwc = np.random.default_rng(0).integers(0, 2, (60, 80, 3), dtype=np.uint8)
    else:
        hwc = np.full((60, 80, 3), pixels == "ones", dtype=np.uint8)
    image = torch.from_numpy(hwc).cuda().permute(2, 0, 1)
    old_path_hwc = module._normalize_to_hwc_uint8(image)
    datapoint = module.Sam3Datapoint(
        find_queries=[],
        images=[
            module.Sam3ImageDP(
                data=module.Image.fromarray(old_path_hwc), objects=[], size=(60, 80)
            )
        ],
    )
    expected = _real_transform(module)(datapoint).images[0].data
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        prepared = module._resize_and_normalize_on_device(image, IMAGE_SIZE)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert torch.equal(prepared.cpu(), expected)


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
def test_device_preparation_is_ordered_after_the_callers_stream(
    stubbed_sam3_torch_module: ModuleType,
) -> None:
    module = stubbed_sam3_torch_module
    model = _build_model(module, torch.device("cuda"))
    source = torch.from_numpy(_random_rgb(600, 800)).cuda()
    expected = module._resize_and_normalize_on_device(
        source.permute(2, 0, 1), IMAGE_SIZE
    )
    target = torch.zeros_like(source)
    producer = torch.cuda.Stream()
    torch.cuda.synchronize()

    with torch.cuda.stream(producer):
        torch.cuda._sleep(int(2e8))
        target.copy_(source)
        model.segment_with_text_prompts(
            images=target.permute(2, 0, 1),
            prompts=[{"text": "person"}],
            mask_format="rle",
        )

    torch.cuda.synchronize()
    prepared = module.Sam3ImageDP.call_args.kwargs["data"]
    assert torch.equal(prepared, expected)


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
@pytest.mark.parametrize("color_format", ["bgr", "rgb"])
def test_numpy_input_on_a_cuda_model_is_prepared_on_device_in_rgb_chw(
    stubbed_sam3_torch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    color_format: str,
) -> None:
    module = stubbed_sam3_torch_module
    model = _build_model(module, torch.device("cuda"))
    from_array, normalize = _spy_cpu_path(module, monkeypatch)
    on_device = _spy_device_path(module, monkeypatch)
    hwc = _random_rgb(40, 60)
    expected_rgb = hwc[:, :, ::-1] if color_format == "bgr" else hwc

    model.segment_with_text_prompts(
        images=hwc,
        prompts=[{"text": "person"}],
        input_color_format=color_format,
    )

    assert from_array.call_count == 0
    assert normalize.call_count == 0
    model._transform.assert_not_called()
    prepared_input = on_device.call_args.args[0]
    assert prepared_input.is_cuda
    assert prepared_input.dtype == torch.uint8
    assert tuple(prepared_input.shape) == (3, 40, 60)
    assert np.array_equal(
        prepared_input.permute(1, 2, 0).cpu().numpy(), expected_rgb
    )


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
def test_chw_numpy_input_on_a_cuda_model_keeps_its_layout(
    stubbed_sam3_torch_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = stubbed_sam3_torch_module
    model = _build_model(module, torch.device("cuda"))
    on_device = _spy_device_path(module, monkeypatch)
    chw = np.ascontiguousarray(_random_rgb(40, 60).transpose(2, 0, 1))

    model.segment_with_text_prompts(
        images=chw, prompts=[{"text": "person"}], input_color_format="bgr"
    )

    prepared_input = on_device.call_args.args[0]
    assert np.array_equal(prepared_input.cpu().numpy(), chw[::-1])


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
def test_non_contiguous_numpy_input_is_prepared_on_device(
    stubbed_sam3_torch_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = stubbed_sam3_torch_module
    model = _build_model(module, torch.device("cuda"))
    on_device = _spy_device_path(module, monkeypatch)
    hwc = _random_rgb(40, 60)

    model.segment_with_text_prompts(
        images=hwc[:, :, ::-1], prompts=[{"text": "person"}]
    )

    assert np.array_equal(
        on_device.call_args.args[0].permute(1, 2, 0).cpu().numpy(), hwc[:, :, ::-1]
    )


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
@pytest.mark.parametrize(
    "image",
    [
        np.random.default_rng(0).random((20, 30, 3)).astype(np.float32),
        np.random.default_rng(0).integers(0, 256, (20, 30, 3)).astype(np.int64),
        np.random.default_rng(0).integers(0, 256, (20, 30), dtype=np.uint8),
        np.random.default_rng(0).integers(0, 256, (20, 30, 4), dtype=np.uint8),
    ],
    ids=["float32", "int64", "grayscale", "four-channel"],
)
def test_unsupported_numpy_input_on_a_cuda_model_keeps_the_cpu_path(
    stubbed_sam3_torch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    image: np.ndarray,
) -> None:
    module = stubbed_sam3_torch_module
    model = _build_model(module, torch.device("cuda"))
    _spy_cpu_path(module, monkeypatch)
    on_device = _spy_device_path(module, monkeypatch)
    normalize = MagicMock(return_value=_random_rgb(20, 30))
    monkeypatch.setattr(module, "_normalize_to_hwc_uint8", normalize)

    model.segment_with_text_prompts(images=image, prompts=[{"text": "person"}])

    assert on_device.call_count == 0
    assert normalize.call_args.args[0] is image
    model._transform.assert_called_once()


@pytest.mark.parametrize("color_format", ["bgr", "rgb"])
def test_numpy_input_on_a_cpu_model_never_uploads(
    stubbed_sam3_torch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    color_format: str,
) -> None:
    module = stubbed_sam3_torch_module
    model = _build_model(module, torch.device("cpu"))
    from_array, normalize = _spy_cpu_path(module, monkeypatch)
    on_device = _spy_device_path(module, monkeypatch)

    model.segment_with_text_prompts(
        images=_random_rgb(20, 30),
        prompts=[{"text": "person"}],
        input_color_format=color_format,
    )

    assert on_device.call_count == 0
    assert from_array.call_count == 1
    assert normalize.call_count == 1
    model._transform.assert_called_once()


@pytest.mark.gpu_only
@pytest.mark.torch_models
@requires_cuda
@pytest.mark.parametrize(
    "image",
    [
        np.random.default_rng(0).integers(0, 256, (1, 7, 3), dtype=np.uint8)[::-1],
        np.random.default_rng(0).integers(0, 256, (3, 1, 7), dtype=np.uint8)[:, ::-1],
    ],
    ids=["hwc-reversed-singleton", "chw-reversed-singleton"],
)
def test_reversed_singleton_axis_numpy_input_is_uploaded(
    stubbed_sam3_torch_module: ModuleType, image: np.ndarray
) -> None:
    model = _build_model(stubbed_sam3_torch_module, torch.device("cuda"))

    uploaded = model._upload_numpy_image(image)

    expected = image if image.shape[0] == 3 else image.transpose(2, 0, 1)
    assert np.array_equal(uploaded.cpu().numpy(), expected)
