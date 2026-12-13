import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.torch_models, pytest.mark.gpu_only]


def test_image_hash_differs_for_equal_bytes_with_different_shapes() -> None:
    from inference_models.models.sam3.sam3_torch import compute_image_hash

    data = np.arange(96, dtype=np.uint8)
    first, second = data.reshape(4, 8, 3), data.reshape(8, 4, 3)

    assert first.tobytes() == second.tobytes()
    assert compute_image_hash(image=first) != compute_image_hash(image=second)


def test_image_hash_differs_for_equal_bytes_with_different_dtypes() -> None:
    from inference_models.models.sam3.sam3_torch import compute_image_hash

    first = np.arange(12, dtype=np.int32).reshape(2, 2, 3)
    second = first.view(np.float32)

    assert first.tobytes() == second.tobytes()
    assert compute_image_hash(image=first) != compute_image_hash(image=second)


def test_image_hash_is_stable_for_equal_images() -> None:
    from inference_models.models.sam3.sam3_torch import compute_image_hash

    first = np.arange(96, dtype=np.uint8).reshape(4, 8, 3)

    assert compute_image_hash(image=first) == compute_image_hash(image=first.copy())
    assert compute_image_hash(image=first) == compute_image_hash(
        image=torch.from_numpy(first)
    )
