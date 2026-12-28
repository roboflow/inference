import importlib

import numpy as np
import pytest
import torch

from inference_models.models.owlv2.reference_dataset import LazyImageWrapper
from inference_models.models.owlv2.reference_dataset import (
    compute_image_hash as owlv2_compute_image_hash,
)


@pytest.fixture(
    params=[
        "inference_models.models.sam2.sam2_torch",
        pytest.param(
            "inference_models.models.sam3.sam3_torch",
            marks=[pytest.mark.torch_models, pytest.mark.gpu_only],
        ),
        "inference_models.models.owlv2.reference_dataset",
    ]
)
def compute_image_hash(request):
    if "sam2" in request.param:
        pytest.importorskip("sam2")
    return importlib.import_module(request.param).compute_image_hash


def test_image_hash_differs_for_equal_bytes_with_different_shapes(
    compute_image_hash,
) -> None:
    data = np.arange(96, dtype=np.uint8)
    first, second = data.reshape(4, 8, 3), data.reshape(8, 4, 3)

    assert first.tobytes() == second.tobytes()
    assert compute_image_hash(image=first) != compute_image_hash(image=second)


def test_image_hash_differs_for_equal_bytes_with_different_dtypes(
    compute_image_hash,
) -> None:
    first = np.arange(12, dtype=np.int32).reshape(2, 2, 3)
    second = first.view(np.float32)

    assert first.tobytes() == second.tobytes()
    assert compute_image_hash(image=first) != compute_image_hash(image=second)


def test_image_hash_is_stable_for_equal_images(compute_image_hash) -> None:
    first = np.arange(96, dtype=np.uint8).reshape(4, 8, 3)

    assert compute_image_hash(image=first) == compute_image_hash(image=first.copy())
    assert compute_image_hash(image=first) == compute_image_hash(
        image=torch.from_numpy(first)
    )


def _wrapper(image: np.ndarray) -> LazyImageWrapper:
    return LazyImageWrapper(
        allow_url_input=False,
        allow_non_https_url=False,
        allow_url_without_fqdn=False,
        whitelisted_domains=None,
        blacklisted_domains=None,
        allow_local_storage_access=False,
        image_in_memory=image,
    )


def test_in_memory_wrapper_hash_differs_for_equal_bytes_with_different_shapes() -> None:
    data = np.arange(96, dtype=np.uint8)
    first, second = data.reshape(4, 8, 3), data.reshape(8, 4, 3)

    assert _wrapper(first).get_hash() != _wrapper(second).get_hash()


def test_in_memory_wrapper_hash_matches_image_hash() -> None:
    image = np.arange(96, dtype=np.uint8).reshape(4, 8, 3)

    assert _wrapper(image).get_hash() == owlv2_compute_image_hash(image=image)
