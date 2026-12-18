import threading
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from inference_models import PreProcessingOverrides
from inference_models.errors import ModelRuntimeError
from inference_models.models.common.roboflow.model_packages import (
    ColorMode,
    Contrast,
    ContrastType,
    Grayscale,
    ImagePreProcessing,
    NetworkInputDefinition,
    ResizeMode,
    StaticCrop,
    TrainingInputSize,
)
from inference_models.models.optimization.errors import RecoverableStageExecutionError
from inference_models.models.rfdetr import triton_universal_preprocess_runtime
from inference_models.models.rfdetr.optimization.catalog import (
    RFDETR_PREPROCESSOR_IMPLEMENTATIONS,
)
from inference_models.models.rfdetr.optimization.ids import (
    RFDETR_PREPROCESSOR_TRITON_UNIVERSAL_V1,
)
from inference_models.models.rfdetr.pre_processing import pre_process_network_input
from inference_models.models.rfdetr.triton_preprocess import (
    PRECISION_BITS,
    ResampleTables,
)
from inference_models.models.rfdetr.triton_universal_preprocess_runtime import (
    UniversalFastPreprocessRuntime,
    _build_metadata_batch,
    _canonicalize_batch,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _network_input(
    *,
    resize_mode: ResizeMode = ResizeMode.STRETCH_TO,
) -> NetworkInputDefinition:
    return NetworkInputDefinition(
        training_input_size=TrainingInputSize(height=64, width=64),
        dataset_version_resize_dimensions=None,
        dynamic_spatial_size_supported=False,
        color_mode=ColorMode.RGB,
        resize_mode=resize_mode,
        input_channels=3,
        scaling_factor=255,
        normalization=[list(_IMAGENET_MEAN), list(_IMAGENET_STD)],
    )


@pytest.mark.parametrize(
    "images",
    [
        np.zeros((2, 8, 9, 3), dtype=np.uint8),
        [np.zeros((8, 9, 3), dtype=np.uint8) for _ in range(2)],
        torch.zeros((2, 3, 8, 9), dtype=torch.uint8),
        torch.zeros((2, 8, 9, 3), dtype=torch.uint8),
    ],
)
def test_canonicalize_uint8_cpu_batches(images) -> None:
    batch = _canonicalize_batch(images)

    assert batch.kind == "uint8"
    assert batch.shapes == ((8, 9), (8, 9))
    assert len(batch.items) == 2
    assert all(tuple(item.shape) == (8, 9, 3) for item in batch.items)


@pytest.mark.parametrize(
    "images",
    [
        torch.zeros((2, 3, 8, 9), dtype=torch.float32),
        torch.zeros((2, 8, 9, 3), dtype=torch.float16),
    ],
)
def test_canonicalize_float_cpu_batches(images) -> None:
    batch = _canonicalize_batch(images)

    assert batch.kind == "float"
    assert batch.shapes == ((8, 9), (8, 9))
    assert all(tuple(item.shape) == (3, 8, 9) for item in batch.items)


def test_canonicalize_float_numpy_matches_reference_uint8_conversion() -> None:
    image = np.array([[[0.0, 0.5, 1.5]]], dtype=np.float32)

    batch = _canonicalize_batch(image)

    np.testing.assert_array_equal(
        batch.items[0],
        np.array([[[0, 127, 255]]], dtype=np.uint8),
    )


def test_canonicalize_rejects_mixed_semantics() -> None:
    with pytest.raises(ModelRuntimeError, match="homogeneous batch"):
        _canonicalize_batch(
            [
                torch.zeros((3, 8, 9), dtype=torch.uint8),
                torch.zeros((3, 8, 9), dtype=torch.float32),
            ]
        )


def test_canonicalize_keeps_mixed_uint8_source_dimensions_in_batch_order() -> None:
    batch = _canonicalize_batch(
        [
            np.zeros((8, 9, 3), dtype=np.uint8),
            torch.zeros((3, 10, 12), dtype=torch.uint8),
            np.zeros((8, 9, 3), dtype=np.uint8),
        ]
    )

    assert batch.kind == "uint8"
    assert batch.shapes == ((8, 9), (10, 12), (8, 9))
    assert [tuple(item.shape) for item in batch.items] == [
        (8, 9, 3),
        (10, 12, 3),
        (8, 9, 3),
    ]


def test_canonicalize_keeps_mixed_float_source_dimensions_in_batch_order() -> None:
    batch = _canonicalize_batch(
        [
            torch.zeros((3, 8, 9), dtype=torch.float32),
            torch.zeros((10, 12, 3), dtype=torch.float32),
        ]
    )

    assert batch.kind == "float"
    assert batch.shapes == ((8, 9), (10, 12))
    assert [tuple(item.shape) for item in batch.items] == [(3, 8, 9), (3, 10, 12)]


def test_canonicalize_rejects_more_distinct_uint8_shapes_than_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES",
        2,
    )

    with pytest.raises(ModelRuntimeError, match="3 distinct uint8 shapes"):
        _canonicalize_batch(
            [
                np.zeros((8, 9, 3), dtype=np.uint8),
                np.zeros((10, 9, 3), dtype=np.uint8),
                np.zeros((12, 9, 3), dtype=np.uint8),
            ]
        )


def test_canonicalize_rejects_mixed_uint8_shapes_over_the_combined_pixel_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS",
        100,
    )

    with pytest.raises(ModelRuntimeError, match="hold 162 pixels together"):
        _canonicalize_batch(
            [
                np.zeros((8, 9, 3), dtype=np.uint8),
                np.zeros((10, 9, 3), dtype=np.uint8),
            ]
        )


def test_metadata_batch_describes_stretch() -> None:
    metadata = _build_metadata_batch(
        source_shapes=[(8, 10), (8, 10)],
        target_h=16,
        target_w=40,
    )

    assert len(metadata) == 2
    assert metadata[0] == metadata[1]
    assert metadata[0].scale_height == 2
    assert metadata[0].scale_width == 4
    assert metadata[0].static_crop_offset.crop_width == 10
    assert metadata[0].static_crop_offset.crop_height == 8


def test_metadata_batch_describes_each_source_shape() -> None:
    metadata = _build_metadata_batch(
        source_shapes=[(8, 10), (32, 20)],
        target_h=16,
        target_w=40,
    )

    assert [
        (item.original_size.height, item.original_size.width) for item in metadata
    ] == [
        (8, 10),
        (32, 20),
    ]
    assert [(item.scale_height, item.scale_width) for item in metadata] == [
        (2, 4),
        (0.5, 2),
    ]
    assert metadata[1].size_after_pre_processing == metadata[1].original_size
    assert metadata[1].static_crop_offset.crop_width == 20
    assert metadata[1].static_crop_offset.crop_height == 32
    assert metadata[1].inference_size == metadata[0].inference_size


def test_universal_candidate_is_explicitly_selectable() -> None:
    metadata = RFDETR_PREPROCESSOR_IMPLEMENTATIONS[
        RFDETR_PREPROCESSOR_TRITON_UNIVERSAL_V1
    ]
    assert metadata.validation_records == ()
    assert metadata.fallback_id == "pillow-simd-v1"


@pytest.mark.parametrize(
    ("image_pre_processing", "reason"),
    [
        (
            ImagePreProcessing.model_validate(
                {
                    "static-crop": StaticCrop(
                        enabled=True,
                        x_min=10,
                        x_max=90,
                        y_min=10,
                        y_max=90,
                    )
                }
            ),
            "static crop",
        ),
        (ImagePreProcessing(grayscale=Grayscale(enabled=True)), "grayscale"),
        (
            ImagePreProcessing(
                contrast=Contrast(
                    enabled=True,
                    type=ContrastType.CONTRAST_STRETCHING,
                )
            ),
            "contrast",
        ),
    ],
)
def test_model_compatibility_reports_base_supported_transformations(
    image_pre_processing: ImagePreProcessing,
    reason: str,
) -> None:
    compatibility = UniversalFastPreprocessRuntime.check_model_compatibility(
        image_pre_processing=image_pre_processing,
        network_input=_network_input(),
    )

    assert not compatibility.supported
    assert reason in compatibility.reasons


@pytest.mark.parametrize("dataset_size", [None, 32, 128])
def test_model_compatibility_reports_non_stretch_resize(
    dataset_size: int | None,
) -> None:
    """Keep non-stretch resize incompatible even with dataset resize metadata.

    Args:
        dataset_size: Optional dataset resize dimension.
    """
    network = _network_input(resize_mode=ResizeMode.LETTERBOX)
    if dataset_size is not None:
        network = network.model_copy(
            update={
                "dataset_version_resize_dimensions": TrainingInputSize(
                    height=dataset_size, width=dataset_size
                )
            }
        )
    compatibility = UniversalFastPreprocessRuntime.check_model_compatibility(
        image_pre_processing=ImagePreProcessing(),
        network_input=network,
    )

    assert not compatibility.supported
    assert any(reason.startswith("resize_mode=") for reason in compatibility.reasons)


@pytest.mark.parametrize(
    "images",
    [
        [
            np.zeros((8, 9, 3), dtype=np.uint8),
            np.zeros((10, 9, 3), dtype=np.uint8),
        ],
        [
            torch.zeros((3, 8, 9), dtype=torch.float32),
            torch.zeros((3, 10, 9), dtype=torch.float32),
        ],
    ],
)
def test_request_compatibility_accepts_mixed_source_dimensions(
    monkeypatch: pytest.MonkeyPatch,
    images,
) -> None:
    """Accept images of different sizes: each one is resized on its own."""
    monkeypatch.setattr(triton_universal_preprocess_runtime, "TRITON_AVAILABLE", True)

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=images,
        pre_processing_overrides=PreProcessingOverrides(disable_static_crop=True),
    )

    assert compatibility.supported, compatibility.reasons


def test_request_compatibility_rejects_more_distinct_uint8_shapes_than_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(triton_universal_preprocess_runtime, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES",
        2,
    )
    within_limit = [
        np.zeros((8, 9, 3), dtype=np.uint8),
        np.zeros((10, 9, 3), dtype=np.uint8),
        np.zeros((8, 9, 3), dtype=np.uint8),
    ]

    accepted = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=within_limit,
        pre_processing_overrides=None,
    )
    rejected = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=within_limit + [np.zeros((12, 9, 3), dtype=np.uint8)],
        pre_processing_overrides=None,
    )

    assert accepted.supported, accepted.reasons
    assert not rejected.supported
    assert rejected.reasons == (
        "heterogeneous source dimensions: 3 distinct uint8 shapes "
        "[(8, 9), (10, 9), (12, 9)] exceed the limit of 2 per batch",
    )


def test_request_compatibility_with_a_limit_of_one_shape_requires_equal_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A limit of one restores the earlier same-size rule for uint8 batches."""
    monkeypatch.setattr(triton_universal_preprocess_runtime, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES",
        1,
    )

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=[
            np.zeros((8, 9, 3), dtype=np.uint8),
            np.zeros((10, 9, 3), dtype=np.uint8),
        ],
        pre_processing_overrides=None,
    )

    assert not compatibility.supported
    assert any(
        reason.startswith("heterogeneous source dimensions")
        for reason in compatibility.reasons
    )


def test_request_compatibility_bounds_the_combined_pixels_of_mixed_uint8_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(triton_universal_preprocess_runtime, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS",
        100,
    )

    same_shape = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=[np.zeros((10, 9, 3), dtype=np.uint8) for _ in range(4)],
        pre_processing_overrides=None,
    )
    mixed_shapes = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=[
            np.zeros((8, 9, 3), dtype=np.uint8),
            np.zeros((10, 9, 3), dtype=np.uint8),
        ],
        pre_processing_overrides=None,
    )
    mixed_float_shapes = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=[
            torch.zeros((3, 8, 9), dtype=torch.float32),
            torch.zeros((3, 10, 9), dtype=torch.float32),
        ],
        pre_processing_overrides=None,
    )

    assert same_shape.supported, same_shape.reasons
    assert not mixed_shapes.supported
    assert mixed_shapes.reasons == (
        "heterogeneous source dimensions: distinct uint8 shapes [(8, 9), (10, 9)] "
        "hold 162 pixels together; maximum combined pixel count is 100",
    )
    assert mixed_float_shapes.supported, mixed_float_shapes.reasons


def _runtime_with_fake_uint8_states(
    monkeypatch: pytest.MonkeyPatch,
) -> UniversalFastPreprocessRuntime:
    """Build a runtime whose staging states are stand-ins, so no GPU is needed."""
    runtime = UniversalFastPreprocessRuntime.__new__(UniversalFastPreprocessRuntime)
    runtime._device = torch.device("cpu")
    runtime._uint8_states = OrderedDict()

    def build(src_h, src_w, target_h, target_w, device):
        del device
        return SimpleNamespace(
            key=(src_h, src_w, target_h, target_w),
            source_pixels=src_h * src_w,
            reuse_event=None,
        )

    monkeypatch.setattr(
        triton_universal_preprocess_runtime._Uint8State,
        "build",
        staticmethod(build),
    )
    # Building a state selects the caller's CUDA stream, which needs a GPU.
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    return runtime


def test_uint8_states_are_kept_per_source_shape_and_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime_with_fake_uint8_states(monkeypatch)

    first = runtime._acquire_uint8_states(
        source_shapes=((8, 9), (10, 12)), target_h=64, target_w=64, stream=None
    )
    for state in first.values():
        state.reuse_event = Mock()
    second = runtime._acquire_uint8_states(
        source_shapes=((10, 12), (8, 9)), target_h=64, target_w=64, stream=None
    )

    assert second[(8, 9)] is first[(8, 9)]
    assert second[(10, 12)] is first[(10, 12)]
    assert first[(8, 9)] is not first[(10, 12)]
    # A state is reused only after the call that last used it has finished.
    for state in second.values():
        state.reuse_event.synchronize.assert_called_once_with()
    assert len(runtime._uint8_states) == 2


def test_uint8_state_for_another_network_size_is_not_shared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime_with_fake_uint8_states(monkeypatch)

    small = runtime._acquire_uint8_states(
        source_shapes=((8, 9),), target_h=64, target_w=64, stream=None
    )
    large = runtime._acquire_uint8_states(
        source_shapes=((8, 9),), target_h=128, target_w=128, stream=None
    )

    assert small[(8, 9)] is not large[(8, 9)]
    assert large[(8, 9)].key == (8, 9, 128, 128)


def test_uint8_state_cache_evicts_the_least_recently_used_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES",
        2,
    )
    runtime = _runtime_with_fake_uint8_states(monkeypatch)

    def acquire(*shapes):
        return runtime._acquire_uint8_states(
            source_shapes=shapes, target_h=64, target_w=64, stream=None
        )

    oldest = acquire((8, 9))[(8, 9)]
    oldest.reuse_event = Mock()
    kept = acquire((10, 12))[(10, 12)]
    acquire((8, 9))
    oldest.reuse_event.synchronize.reset_mock()
    kept.reuse_event = Mock()
    acquire((14, 16))

    assert list(runtime._uint8_states) == [(8, 9, 64, 64), (14, 16, 64, 64)]
    # Its buffers may still be read on another stream, so the evicted state is
    # synchronized before it is dropped. The state that stays is left alone.
    kept.reuse_event.synchronize.assert_called_once_with()
    oldest.reuse_event.synchronize.assert_not_called()


def test_uint8_state_cache_stays_within_the_combined_pixel_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS",
        200,
    )
    runtime = _runtime_with_fake_uint8_states(monkeypatch)

    def acquire(*shapes):
        return runtime._acquire_uint8_states(
            source_shapes=shapes, target_h=64, target_w=64, stream=None
        )

    acquire((8, 9))
    acquire((10, 10))
    assert list(runtime._uint8_states) == [(8, 9, 64, 64), (10, 10, 64, 64)]

    acquire((5, 10))

    assert list(runtime._uint8_states) == [(10, 10, 64, 64), (5, 10, 64, 64)]
    assert sum(state.source_pixels for state in runtime._uint8_states.values()) == 150


def test_request_compatibility_accepts_no_op_overrides(monkeypatch) -> None:
    monkeypatch.setattr(
        "inference_models.models.rfdetr.triton_universal_preprocess_runtime."
        "TRITON_AVAILABLE",
        True,
    )

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=np.zeros((8, 9, 3), dtype=np.uint8),
        pre_processing_overrides=PreProcessingOverrides(),
    )

    assert compatibility.supported


@pytest.mark.parametrize(
    "pre_processing_overrides",
    [
        PreProcessingOverrides(disable_contrast_enhancement=True),
        PreProcessingOverrides(disable_grayscale=True),
        PreProcessingOverrides(disable_static_crop=True),
    ],
)
def test_request_compatibility_accepts_each_disable_override(
    monkeypatch: pytest.MonkeyPatch,
    pre_processing_overrides: PreProcessingOverrides,
) -> None:
    """Accept flags that cannot enable an unsupported model transformation.

    Args:
        monkeypatch: Fixture simulating Triton availability for compatibility checks.
        pre_processing_overrides: One transformation-disable override.
    """
    monkeypatch.setattr(
        "inference_models.models.rfdetr.triton_universal_preprocess_runtime."
        "TRITON_AVAILABLE",
        True,
    )

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=np.zeros((8, 9, 3), dtype=np.uint8),
        pre_processing_overrides=pre_processing_overrides,
    )

    assert compatibility.supported


@pytest.mark.parametrize("input_kind", ["numpy", "uint8_tensor", "float_tensor"])
@pytest.mark.parametrize("dataset_size", [32, 64, 128])
@pytest.mark.parametrize("disable_flags", list(product([False, True], repeat=3)))
def test_workspace_metadata_and_disable_flags_preserve_reference_pixels(
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
    dataset_size: int,
    disable_flags: tuple[bool, bool, bool],
) -> None:
    """Verify that accepted metadata and disable flags leave reference output intact.

    Args:
        monkeypatch: Fixture simulating availability for compatibility checks only.
        input_kind: Decoded NumPy, uint8 tensor, or floating tensor input.
        dataset_size: Dataset resize dimension, independent of the network size.
        disable_flags: Contrast, grayscale, and crop disable flags.
    """
    monkeypatch.setattr(triton_universal_preprocess_runtime, "TRITON_AVAILABLE", True)
    image = np.random.default_rng(7).integers(0, 256, (48, 80, 3), dtype=np.uint8)
    if input_kind != "numpy":
        image = torch.from_numpy(image).permute(2, 0, 1)
        if input_kind == "float_tensor":
            image = image.float() / 255

    network = _network_input()
    workspace_network = network.model_copy(
        update={
            "dataset_version_resize_dimensions": TrainingInputSize(
                height=dataset_size, width=dataset_size
            )
        }
    )
    transforms = ImagePreProcessing.model_validate({"auto-orient": {"enabled": True}})
    overrides = PreProcessingOverrides(
        disable_contrast_enhancement=disable_flags[0],
        disable_grayscale=disable_flags[1],
        disable_static_crop=disable_flags[2],
    )
    model_compatibility = UniversalFastPreprocessRuntime.check_model_compatibility(
        image_pre_processing=transforms,
        network_input=workspace_network,
    )
    request_compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=image,
        pre_processing_overrides=overrides,
    )
    assert model_compatibility.supported, model_compatibility.reasons
    assert request_compatibility.supported, request_compatibility.reasons

    expected, expected_metadata = pre_process_network_input(
        images=image,
        image_pre_processing=ImagePreProcessing(),
        network_input=network,
        target_device=torch.device("cpu"),
        input_color_format="bgr",
    )
    actual, actual_metadata = pre_process_network_input(
        images=image,
        image_pre_processing=transforms,
        network_input=workspace_network,
        target_device=torch.device("cpu"),
        input_color_format="bgr",
        pre_processing_overrides=overrides,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual_metadata == expected_metadata


def test_supported_uint8_request_is_compatible_when_triton_is_available(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "inference_models.models.rfdetr.triton_universal_preprocess_runtime."
        "TRITON_AVAILABLE",
        True,
    )
    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=np.zeros((2, 8, 9, 3), dtype=np.uint8),
        pre_processing_overrides=None,
    )

    assert compatibility.supported


@pytest.mark.parametrize(
    ("shape", "max_dimension", "max_pixels"),
    [
        ((9, 8, 3), 8, 1_000),
        ((8, 9, 3), 10, 64),
    ],
)
def test_uint8_request_exceeding_source_budget_is_incompatible(
    monkeypatch,
    shape,
    max_dimension: int,
    max_pixels: int,
) -> None:
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "TRITON_AVAILABLE",
        True,
    )
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION",
        max_dimension,
    )
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS",
        max_pixels,
    )

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=np.zeros(shape, dtype=np.uint8),
        pre_processing_overrides=None,
    )

    assert not compatibility.supported
    assert "exceed the Triton preprocessing budget" in compatibility.reason


def test_default_source_budget_accepts_full_8k_dci() -> None:
    assert not triton_universal_preprocess_runtime._source_shape_exceeds_triton_budget(
        height=4320,
        width=8192,
    )
    assert triton_universal_preprocess_runtime._source_shape_exceeds_triton_budget(
        height=4321,
        width=8192,
    )


def test_float_request_is_not_subject_to_uint8_staging_budget(monkeypatch) -> None:
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "TRITON_AVAILABLE",
        True,
    )
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION",
        1,
    )
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS",
        1,
    )

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=torch.zeros((3, 8, 9), dtype=torch.float32),
        pre_processing_overrides=None,
    )

    assert compatibility.supported


def test_uint8_request_reports_missing_triton(monkeypatch) -> None:
    monkeypatch.setattr(
        "inference_models.models.rfdetr.triton_universal_preprocess_runtime."
        "TRITON_AVAILABLE",
        False,
    )

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=np.zeros((8, 9, 3), dtype=np.uint8),
        pre_processing_overrides=None,
    )

    assert not compatibility.supported
    assert "Triton is not installed" in compatibility.reasons


def test_float_request_reports_missing_triton(monkeypatch) -> None:
    monkeypatch.setattr(
        "inference_models.models.rfdetr.triton_universal_preprocess_runtime."
        "TRITON_AVAILABLE",
        False,
    )

    compatibility = UniversalFastPreprocessRuntime.check_request_compatibility(
        images=torch.zeros((3, 8, 9), dtype=torch.float32),
        pre_processing_overrides=None,
    )

    assert not compatibility.supported
    assert "Triton is not installed" in compatibility.reasons


def _resample_last_axis(
    pixels: torch.Tensor,
    *,
    starts: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Run one pass of the fixed-point resize along the last axis of ``pixels``."""
    taps = starts.long()[:, None] + torch.arange(weights.shape[1])[None, :]
    taps = taps.clamp(max=pixels.shape[-1] - 1)

    accumulated = (pixels.long()[..., taps] * weights.long()).sum(dim=-1)
    rounded = (accumulated + (1 << (PRECISION_BITS - 1))) >> PRECISION_BITS
    resampled = rounded.clamp(0, 255).to(torch.uint8)

    return resampled


def _two_pass_kernel_on_cpu(
    *,
    src: torch.Tensor,
    out: torch.Tensor,
    tmp: torch.Tensor,
    tables: ResampleTables,
    target_h: int,
    target_w: int,
    means: tuple[float, float, float],
    stds: tuple[float, float, float],
    swap_rb: bool,
    launch_config: tuple[int, int, int, int],
) -> torch.Tensor:
    """Compute what the two Triton kernels compute, with plain tensor operations.

    Like the kernels it reads the resample tables of the staging state it is
    given, leaves the horizontally resized image in that state's scratch buffer
    and writes the normalized image into ``out``. A state built for another
    source shape therefore gives other pixels, or does not fit at all.
    """
    del launch_config
    channel_order = [2, 1, 0] if swap_rb else [0, 1, 2]
    planes = src.permute(2, 0, 1)[channel_order]

    horizontal = _resample_last_axis(
        planes,
        starts=tables.xmin_gpu,
        weights=tables.wx_gpu.view(target_w, tables.ksize_x),
    )
    tmp.copy_(horizontal)
    vertical = _resample_last_axis(
        tmp.transpose(1, 2),
        starts=tables.ymin_gpu,
        weights=tables.wy_gpu.view(target_h, tables.ksize_y),
    ).transpose(1, 2)

    scale = torch.tensor([1.0 / (255.0 * std) for std in stds]).view(3, 1, 1)
    offset = torch.tensor([-mean / std for mean, std in zip(means, stds)]).view(3, 1, 1)
    out.copy_((vertical.float() * scale + offset).unsqueeze(0))

    return out


def _runtime_executing_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> UniversalFastPreprocessRuntime:
    """Build a runtime that executes its preprocessing paths without a GPU.

    Only what needs CUDA is replaced: the Triton kernel launch, by the same
    arithmetic on the CPU, and the stream, event and page-locked memory calls.
    Batching, staging states, buffers and resample tables are the runtime's own.
    """
    runtime = UniversalFastPreprocessRuntime.__new__(UniversalFastPreprocessRuntime)
    runtime._device = torch.device("cpu")
    runtime._uint8_states = OrderedDict()
    runtime._state_lock = threading.Lock()
    runtime._uint8_jit_failure_reason = None
    runtime._uint8_jit_failure_lock = threading.Lock()

    monkeypatch.setattr(triton_universal_preprocess_runtime, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "triton_preprocess_rfdetr_stretch_two_pass_preallocated",
        _two_pass_kernel_on_cpu,
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    # Every event built by the runtime is a separate recording stand-in.
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    allocate = torch.empty

    # Page-locked host memory needs an accelerator; the staging buffers the
    # runtime builds are otherwise unchanged.
    def allocate_without_page_locking(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        buffer = allocate(*args, **kwargs)

        return buffer

    monkeypatch.setattr(torch, "empty", allocate_without_page_locking)

    return runtime


def _preprocess_on_cpu(
    images,
    *,
    runtime: UniversalFastPreprocessRuntime,
    stream: object,
):
    """Preprocess BGR images for the RGB test network, so channels are swapped."""
    result = runtime.preprocess(
        images=images,
        input_color_format=ColorMode.BGR,
        image_pre_processing=ImagePreProcessing(),
        network_input=_network_input(),
        pre_processing_overrides=None,
        stream=stream,
    )

    return result


def _reference_preprocess(image):
    """Preprocess one image with the base CPU preprocessor."""
    reference = pre_process_network_input(
        images=image,
        image_pre_processing=ImagePreProcessing(),
        network_input=_network_input(),
        target_device=torch.device("cpu"),
        input_color_format="bgr",
    )

    return reference


# Two source shapes, interleaved so each staging state is used more than once.
_INTERLEAVED_SHAPES = [(48, 80), (96, 70), (48, 80), (48, 80), (96, 70)]


def _interleaved_uint8_images() -> list[np.ndarray]:
    generator = np.random.default_rng(11)
    images = [
        generator.integers(0, 256, (height, width, 3), dtype=np.uint8)
        for height, width in _INTERLEAVED_SHAPES
    ]

    return images


@pytest.mark.parametrize("input_kind", ["numpy", "uint8_tensor"])
def test_mixed_size_uint8_batch_matches_each_image_alone_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    """Verify the pixels, metadata and reuse events of an interleaved uint8 batch.

    Args:
        monkeypatch: Fixture replacing the kernel launch and the CUDA-only calls.
        input_kind: Decoded NumPy images or CPU uint8 tensors.
    """
    images = _interleaved_uint8_images()
    if input_kind == "uint8_tensor":
        images = [torch.from_numpy(image).permute(2, 0, 1) for image in images]
    runtime = _runtime_executing_on_cpu(monkeypatch)
    stream = object()

    first = _preprocess_on_cpu(images, runtime=runtime, stream=stream)
    states = list(runtime._uint8_states.values())

    assert [(state.src_h, state.src_w) for state in states] == [(48, 80), (96, 70)]
    first.ready_event.record.assert_called_once_with(stream)
    # Every state used by the call waits for that call before it is reused.
    for state in states:
        assert state.reuse_event is first.ready_event

    # Again, so this pass runs on the staging buffers kept from the first.
    second = _preprocess_on_cpu(images, runtime=runtime, stream=stream)

    assert len(runtime._uint8_states) == len(states)
    assert first.ready_event.synchronize.call_count == len(states)
    for state in states:
        assert runtime._uint8_states[state.key] is state
        assert state.reuse_event is second.ready_event

    alone = [
        _preprocess_on_cpu(image, runtime=runtime, stream=stream) for image in images
    ]

    for mixed in (first, second):
        assert mixed.input_kind == "uint8-triton"
        assert tuple(mixed.tensor.shape) == (len(images), 3, 64, 64)
        assert [
            (item.original_size.height, item.original_size.width)
            for item in mixed.metadata
        ] == _INTERLEAVED_SHAPES
        for index, (image, single) in enumerate(zip(images, alone)):
            expected, expected_metadata = _reference_preprocess(image)
            actual = mixed.tensor[index : index + 1]
            torch.testing.assert_close(actual, single.tensor, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            assert mixed.metadata[index] == single.metadata[0]
            assert mixed.metadata[index] == expected_metadata[0]


def test_uint8_output_is_allocated_with_the_preprocessing_stream_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime_executing_on_cpu(monkeypatch)
    stream = object()
    selected_streams = [None]
    output_streams = []
    allocate = torch.empty

    @contextmanager
    def select_stream(selected):
        selected_streams.append(selected)
        yield
        selected_streams.pop()

    def allocate_and_record_stream(size, *args, **kwargs):
        if tuple(size) == (1, 3, 64, 64):
            output_streams.append(selected_streams[-1])
        buffer = allocate(size, *args, **kwargs)

        return buffer

    monkeypatch.setattr(torch.cuda, "stream", select_stream)
    monkeypatch.setattr(torch, "empty", allocate_and_record_stream)

    _preprocess_on_cpu(
        np.zeros((48, 80, 3), dtype=np.uint8), runtime=runtime, stream=stream
    )

    assert output_streams == [stream]


def test_mixed_size_float_batch_with_channel_swap_matches_each_image_alone_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the float path resizes each size on its own, with the channel swap.

    Args:
        monkeypatch: Fixture replacing the CUDA-only calls.
    """
    images = [
        torch.from_numpy(image).permute(2, 0, 1).float() / 255
        for image in _interleaved_uint8_images()
    ]
    runtime = _runtime_executing_on_cpu(monkeypatch)
    stream = object()

    mixed = _preprocess_on_cpu(images, runtime=runtime, stream=stream)
    alone = [
        _preprocess_on_cpu(image, runtime=runtime, stream=stream) for image in images
    ]

    assert mixed.input_kind == "float-torch-cuda"
    assert tuple(mixed.tensor.shape) == (len(images), 3, 64, 64)
    mixed.ready_event.record.assert_called_once_with(stream)
    assert [
        (item.original_size.height, item.original_size.width) for item in mixed.metadata
    ] == _INTERLEAVED_SHAPES
    for index, (image, single) in enumerate(zip(images, alone)):
        expected, expected_metadata = _reference_preprocess(image)
        actual = mixed.tensor[index : index + 1]
        torch.testing.assert_close(actual, single.tensor, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
        assert mixed.metadata[index] == single.metadata[0]
        assert mixed.metadata[index] == expected_metadata[0]


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("input_kind", ["numpy", "cuda_uint8_tensor", "float_tensor"])
def test_mixed_source_dimensions_match_each_image_preprocessed_alone(
    input_kind: str,
) -> None:
    """Verify a mixed-size batch yields the pixels and metadata of single images."""
    generator = np.random.default_rng(11)
    shapes = [(48, 80), (96, 64), (48, 80), (33, 70)]
    images = [
        generator.integers(0, 256, (height, width, 3), dtype=np.uint8)
        for height, width in shapes
    ]
    if input_kind == "cuda_uint8_tensor":
        images = [torch.from_numpy(image).cuda() for image in images]
    elif input_kind == "float_tensor":
        images = [
            torch.from_numpy(image).permute(2, 0, 1).float() / 255 for image in images
        ]
    runtime = UniversalFastPreprocessRuntime(device=torch.device("cuda"))
    stream = torch.cuda.Stream(device=torch.device("cuda"))

    def preprocess(batch):
        result = runtime.preprocess(
            images=batch,
            input_color_format=ColorMode.BGR,
            image_pre_processing=ImagePreProcessing(),
            network_input=_network_input(),
            pre_processing_overrides=None,
            stream=stream,
        )
        result.ready_event.synchronize()
        return result

    # Twice, so the second pass runs on staging buffers kept from the first.
    for _ in range(2):
        mixed = preprocess(images)
        alone = [preprocess(image) for image in images]

        assert tuple(mixed.tensor.shape) == (len(images), 3, 64, 64)
        for index, single in enumerate(alone):
            torch.testing.assert_close(
                mixed.tensor[index : index + 1], single.tensor, rtol=0, atol=0
            )
            assert mixed.metadata[index] == single.metadata[0]
        assert [
            (item.original_size.height, item.original_size.width)
            for item in mixed.metadata
        ] == shapes


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_uint8_output_does_not_reuse_memory_freed_on_the_caller_stream() -> None:
    device = torch.device("cuda")
    runtime = UniversalFastPreprocessRuntime(device=device)
    torch.cuda.empty_cache()
    freed = torch.empty((1, 3, 64, 64), dtype=torch.float32, device=device)
    freed_address = freed.data_ptr()
    del freed

    result = runtime.preprocess(
        images=np.zeros((48, 80, 3), dtype=np.uint8),
        input_color_format=ColorMode.BGR,
        image_pre_processing=ImagePreProcessing(),
        network_input=_network_input(),
        pre_processing_overrides=None,
        stream=torch.cuda.Stream(device=device),
    )
    result.ready_event.synchronize()

    assert result.tensor.data_ptr() != freed_address


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_runtime_disables_jit_after_recognized_compilation_failure(monkeypatch) -> None:
    runtime = UniversalFastPreprocessRuntime(device=torch.device("cuda"))
    stream = torch.cuda.Stream(device=torch.device("cuda"))

    def failing_kernel(*args, **kwargs):
        raise RuntimeError(
            "Failed to find C compiler. Please specify via CC environment variable."
        )

    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "triton_preprocess_rfdetr_stretch_two_pass_preallocated",
        failing_kernel,
    )

    with pytest.raises(
        RecoverableStageExecutionError,
        match="Failed to find C compiler",
    ):
        runtime.preprocess(
            images=np.zeros((8, 9, 3), dtype=np.uint8),
            input_color_format=ColorMode.BGR,
            image_pre_processing=ImagePreProcessing(),
            network_input=_network_input(),
            pre_processing_overrides=None,
            stream=stream,
        )

    compatibility = runtime.check_runtime_compatibility(
        images=np.zeros((8, 9, 3), dtype=np.uint8)
    )

    assert not compatibility.supported
    assert "Failed to find C compiler" in compatibility.reason
    assert "Category: missing_compiler" in compatibility.reason
    assert "Suggested action:" in compatibility.reason


def test_recorded_uint8_jit_failure_preserves_float_runtime_path() -> None:
    runtime = UniversalFastPreprocessRuntime.__new__(UniversalFastPreprocessRuntime)
    runtime._uint8_jit_failure_reason = "compiler unavailable"
    runtime._uint8_jit_failure_lock = threading.Lock()

    uint8_compatibility = runtime.check_runtime_compatibility(
        images=np.zeros((8, 9, 3), dtype=np.uint8)
    )
    float_compatibility = runtime.check_runtime_compatibility(
        images=torch.zeros((1, 3, 8, 9), dtype=torch.float32)
    )

    assert not uint8_compatibility.supported
    assert float_compatibility.supported


def test_standalone_runtime_retains_checks_and_selected_stage_does_not_repeat_them(
    monkeypatch,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from inference_models.models.optimization.contracts import (
        CompatibilityResult,
        ExecutionContext,
    )
    from inference_models.models.rfdetr.optimization.contracts import PreprocessRequest
    from inference_models.models.rfdetr.optimization.preprocessors.triton_universal import (
        TritonUniversalPreprocessor,
    )

    stage = TritonUniversalPreprocessor(device=torch.device("cuda"))
    runtime = stage._runtime
    model_check = Mock(return_value=CompatibilityResult.compatible())
    request_check = Mock(return_value=CompatibilityResult.compatible())
    execute = Mock(
        return_value=SimpleNamespace(
            tensor=torch.zeros((1, 3, 64, 64)),
            metadata=[],
            ready_event=None,
            input_kind="uint8",
        )
    )
    monkeypatch.setattr(runtime, "check_model_compatibility", model_check)
    monkeypatch.setattr(runtime, "check_request_compatibility", request_check)
    monkeypatch.setattr(runtime, "_preprocess_validated", execute)
    request = PreprocessRequest(
        images=np.zeros((8, 9, 3), dtype=np.uint8),
        input_color_format="rgb",
        image_pre_processing=ImagePreProcessing(),
        network_input=_network_input(),
        pre_processing_overrides=None,
    )
    stream = object()
    runtime.preprocess(
        images=request.images,
        input_color_format=request.input_color_format,
        image_pre_processing=request.image_pre_processing,
        network_input=request.network_input,
        pre_processing_overrides=None,
        stream=stream,
    )
    model_check.assert_called_once()
    request_check.assert_called_once()
    stage.preprocess(
        request,
        ExecutionContext(device_kind="gpu", device="cuda", current_stream=stream),
    )
    model_check.assert_called_once()
    request_check.assert_called_once()
    assert execute.call_count == 2
    model_check.return_value = CompatibilityResult.incompatible("unsupported model")
    with pytest.raises(ModelRuntimeError, match="unsupported model"):
        runtime.preprocess(
            images=request.images,
            input_color_format=request.input_color_format,
            image_pre_processing=request.image_pre_processing,
            network_input=request.network_input,
            pre_processing_overrides=None,
            stream=stream,
        )
    assert execute.call_count == 2


def test_runtime_compatibility_inspects_only_first_validated_batch_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = UniversalFastPreprocessRuntime.__new__(UniversalFastPreprocessRuntime)
    runtime._uint8_jit_failure_reason = "compiler unavailable"
    runtime._uint8_jit_failure_lock = threading.Lock()
    inspect_calls = 0
    original_inspect = triton_universal_preprocess_runtime._inspect_item_contract

    def inspect_item_contract(item):
        nonlocal inspect_calls
        inspect_calls += 1
        return original_inspect(item)

    monkeypatch.setattr(
        triton_universal_preprocess_runtime,
        "_inspect_item_contract",
        inspect_item_contract,
    )

    compatibility = runtime.check_runtime_compatibility(
        images=[np.zeros((8, 9, 3), dtype=np.uint8) for _ in range(8)]
    )

    assert not compatibility.supported
    assert inspect_calls == 1


def test_universal_runtime_requires_cuda_device() -> None:
    with pytest.raises(ModelRuntimeError, match="requires a CUDA target"):
        UniversalFastPreprocessRuntime(device=torch.device("cpu"))


@pytest.mark.parametrize("tensor_input", [False, True])
@pytest.mark.parametrize("dataset_size", [32, 64, 128])
def test_workspace_metadata_does_not_change_reference_decoded_pixel_contract(
    tensor_input, dataset_size
) -> None:
    image = np.random.default_rng(7).integers(0, 256, (48, 80, 3), dtype=np.uint8)
    if tensor_input:
        image = torch.from_numpy(image).permute(2, 0, 1)
    network = _network_input()
    workspace_network = network.model_copy(
        update={
            "dataset_version_resize_dimensions": TrainingInputSize(
                height=dataset_size, width=dataset_size
            )
        }
    )
    transforms = ImagePreProcessing.model_validate({"auto-orient": {"enabled": True}})
    compatibility = UniversalFastPreprocessRuntime.check_model_compatibility(
        image_pre_processing=transforms,
        network_input=workspace_network,
    )
    assert compatibility.supported, compatibility.reasons
    expected, expected_metadata = pre_process_network_input(
        images=image,
        image_pre_processing=ImagePreProcessing(),
        network_input=network,
        target_device=torch.device("cpu"),
        input_color_format="rgb",
    )
    actual, actual_metadata = pre_process_network_input(
        images=image,
        image_pre_processing=transforms,
        network_input=workspace_network,
        target_device=torch.device("cpu"),
        input_color_format="rgb",
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual_metadata == expected_metadata


@pytest.mark.gpu_only
@pytest.mark.trt_extras
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("tensor_input", [False, True])
@pytest.mark.parametrize("input_color_format", ["rgb", "bgr"])
@pytest.mark.parametrize("auto_orient", [False, True])
@pytest.mark.parametrize(
    "dataset_dimensions", [(32, 32), (64, 64), (128, 128), (96, 48), (48, 96)]
)
@pytest.mark.parametrize("image_shape", [(48, 80), (91, 37)])
def test_workspace_configs_execute_actual_triton_preprocessor(
    tensor_input, input_color_format, auto_orient, dataset_dimensions, image_shape
):
    """CUDA leg of the preprocessing compatibility matrix.

    The configurations exercised here are exactly the ones the widened
    `check_model_compatibility` gate started accepting: `STRETCH_TO` packages
    carrying `dataset_version_resize_dimensions` and/or an `auto-orient` flag.
    The CPU-executable half of the matrix lives in
    `test_preprocessor_compatibility_matrix.py`; this test is the only place the
    Triton kernel itself is compared against the reference, so it can only be
    trusted when it actually runs. Collecting it as SKIPPED proves nothing.
    """
    height, width = image_shape
    image = np.random.default_rng(7).integers(
        0, 256, (height, width, 3), dtype=np.uint8
    )
    if tensor_input:
        image = torch.from_numpy(image).permute(2, 0, 1).cuda()
    dataset_height, dataset_width = dataset_dimensions
    network = _network_input().model_copy(
        update={
            "dataset_version_resize_dimensions": TrainingInputSize(
                height=dataset_height, width=dataset_width
            )
        }
    )
    transforms = ImagePreProcessing.model_validate(
        {"auto-orient": {"enabled": auto_orient}}
    )
    expected, expected_metadata = pre_process_network_input(
        images=image,
        image_pre_processing=transforms,
        network_input=network,
        target_device=torch.device("cuda"),
        input_color_format=input_color_format,
    )
    runtime = UniversalFastPreprocessRuntime(device=torch.device("cuda"))
    stream = torch.cuda.Stream(device=torch.device("cuda"))
    actual = runtime.preprocess(
        images=image,
        input_color_format=ColorMode(input_color_format),
        image_pre_processing=transforms,
        network_input=network,
        pre_processing_overrides=None,
        stream=stream,
    )
    stream.synchronize()
    torch.testing.assert_close(actual.tensor, expected, rtol=1e-5, atol=1e-5)
    assert actual.metadata == expected_metadata
