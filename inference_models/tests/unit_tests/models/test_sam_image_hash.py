import numpy as np
import torch

from inference_models.models.sam.cache import SamImageEmbeddingsInMemoryCache
from inference_models.models.sam.sam_torch import SAMTorch, compute_image_hash


def _same_bytes_different_shapes():
    data = np.arange(96, dtype=np.uint8)
    return data.reshape(4, 8, 3), data.reshape(8, 4, 3)


def test_image_hash_differs_for_equal_bytes_with_different_shapes() -> None:
    first, second = _same_bytes_different_shapes()

    assert first.tobytes() == second.tobytes()
    assert compute_image_hash(image=first) != compute_image_hash(image=second)


def test_image_hash_differs_for_equal_bytes_with_different_dtypes() -> None:
    first = np.arange(12, dtype=np.int32).reshape(2, 2, 3)
    second = first.view(np.float32)

    assert compute_image_hash(image=first) != compute_image_hash(image=second)


def test_image_hash_is_stable_for_equal_images() -> None:
    first, _ = _same_bytes_different_shapes()

    assert compute_image_hash(image=first) == compute_image_hash(image=first.copy())
    assert compute_image_hash(image=first) == compute_image_hash(
        image=torch.from_numpy(first)
    )


class _IdentityTransform:
    def apply_image(self, image: np.ndarray) -> np.ndarray:
        return image


def test_sam_embed_does_not_reuse_embeddings_of_equal_bytes_with_another_shape(
    monkeypatch,
) -> None:
    model = SAMTorch(
        model=None,
        transform=_IdentityTransform(),
        device=torch.device("cpu"),
        max_batch_size=1,
        sam_image_embeddings_cache=SamImageEmbeddingsInMemoryCache.init(size_limit=10),
        sam_low_resolution_masks_cache=None,
        sam_allow_client_generated_hash_ids=False,
    )
    computed = []

    def forward_image_embeddings(model_input_images, **kwargs):
        computed.append(tuple(model_input_images.shape))
        return torch.zeros((model_input_images.shape[0], 2, 2, 2))

    monkeypatch.setattr(model, "forward_image_embeddings", forward_image_embeddings)
    first, second = _same_bytes_different_shapes()

    model.embed_images(images=first)
    result = model.embed_images(images=second)

    assert computed == [(1, 3, 4, 8), (1, 3, 8, 4)]
    assert tuple(result[0].image_size_hw) == (8, 4)
