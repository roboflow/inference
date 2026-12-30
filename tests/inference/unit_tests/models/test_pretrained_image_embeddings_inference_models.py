import json
import runpy
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from inference.core import env
from inference.core.entities.requests.embeddings import ImageEmbeddingRequest
from inference.core.entities.responses.embeddings import ImageEmbeddingResponse
from inference.core.registries import roboflow
from inference.models import utils
from inference.models.pretrained_image_embeddings import (
    pretrained_image_embeddings_inference_models,
)
from inference.models.pretrained_image_embeddings.pretrained_image_embeddings_inference_models import (
    InferenceModelsPretrainedImageEmbeddingAdapter,
)
from inference.usage_tracking.megapixel_buckets import get_fixed_model_input_hw
from inference_models.errors import ModelInputError
from inference_models.models.pretrained_image_embeddings.preprocessing import (
    image_processor_config_from_dict,
)

# Hugging Face `preprocessor_config.json` of DINOv2 small, DINOv3 ViT-S/16 and
# SigLIP2 base (patch16-224): a center crop and two plain resizes, all to
# 224 x 224.
DINOV2_SMALL_PREPROCESSOR_CONFIG = {
    "crop_size": {"height": 224, "width": 224},
    "do_center_crop": True,
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.485, 0.456, 0.406],
    "image_processor_type": "BitImageProcessor",
    "image_std": [0.229, 0.224, 0.225],
    "resample": 3,
    "rescale_factor": 0.00392156862745098,
    "size": {"shortest_edge": 256},
}
DINOV3_VITS16_PREPROCESSOR_CONFIG = {
    "crop_size": None,
    "data_format": "channels_first",
    "default_to_square": True,
    "device": None,
    "disable_grouping": None,
    "do_center_crop": None,
    "do_convert_rgb": None,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.485, 0.456, 0.406],
    "image_processor_type": "DINOv3ViTImageProcessorFast",
    "image_std": [0.229, 0.224, 0.225],
    "input_data_format": None,
    "resample": 2,
    "rescale_factor": 0.00392156862745098,
    "return_tensors": None,
    "size": {"height": 224, "width": 224},
}
SIGLIP2_BASE_PREPROCESSOR_CONFIG = {
    "do_convert_rgb": None,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "SiglipImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "SiglipProcessor",
    "resample": 2,
    "rescale_factor": 0.00392156862745098,
    "size": {"height": 224, "width": 224},
}
DINOV2_PREPROCESSING = {
    "image_processor_type": "BitImageProcessor",
    "do_resize": True,
    "size": {"shortest_edge": 256},
    "do_center_crop": True,
    "crop_size": {"height": 224, "width": 224},
    "image_mean": [0.485, 0.456, 0.406],
}


class FakePretrainedEmbeddingModel:
    def __init__(self, preprocessing):
        self._preprocessing = preprocessing
        self.embed_images = MagicMock(side_effect=self._embed)

    @staticmethod
    def _embed(images, output_type=None, input_color_format=None):
        batch_size = len(images) if isinstance(images, list) else images.shape[0]
        vectors = torch.arange(batch_size * 3, dtype=torch.float32)
        return vectors.reshape(batch_size, 3) - 2.5

    def get_embedding_info(self, output_type=None):
        return {
            "feature_definition": "dinov2-cls-token@v1",
            "output_type": "feature_vector",
            "normalization": "none",
            "preprocessing": self._preprocessing,
        }


def load_adapter(monkeypatch, model_id="dinov2/small", preprocessing=None, **kwargs):
    backend = FakePretrainedEmbeddingModel(preprocessing or DINOV2_PREPROCESSING)
    load_model = MagicMock(return_value=backend)
    monkeypatch.setattr(
        pretrained_image_embeddings_inference_models.AutoModel,
        "from_pretrained",
        load_model,
    )
    adapter = InferenceModelsPretrainedImageEmbeddingAdapter(
        model_id=model_id, api_key="key", **kwargs
    )
    return adapter, backend, load_model


@pytest.mark.parametrize(
    "raw_config, expected_hw",
    [
        (DINOV2_SMALL_PREPROCESSOR_CONFIG, (224, 224)),
        (DINOV3_VITS16_PREPROCESSOR_CONFIG, (224, 224)),
        (SIGLIP2_BASE_PREPROCESSOR_CONFIG, (224, 224)),
        (
            {
                **DINOV2_SMALL_PREPROCESSOR_CONFIG,
                "crop_size": {"height": 224, "width": 160},
            },
            (224, 160),
        ),
    ],
    ids=["dinov2", "dinov3", "siglip2", "non_square_crop"],
)
def test_usage_telemetry_reads_the_size_the_preprocessing_produces(
    monkeypatch, raw_config, expected_hw
) -> None:
    preprocessing = image_processor_config_from_dict(raw_config=raw_config)

    adapter, _, _ = load_adapter(monkeypatch, preprocessing=preprocessing)

    assert get_fixed_model_input_hw(adapter) == expected_hw


def test_usage_telemetry_has_no_size_without_the_package_preprocessing(
    monkeypatch,
) -> None:
    adapter, _, _ = load_adapter(monkeypatch)

    assert adapter.image_size is None
    assert get_fixed_model_input_hw(adapter) is None


def embedding_request(images, is_batch=True, **kwargs):
    request_images = [{"type": "numpy_object", "value": image} for image in images]
    return ImageEmbeddingRequest(
        model_id="dinov2/small",
        image=request_images if is_batch else request_images[0],
        **kwargs,
    )


@pytest.mark.parametrize("is_batch", [False, True])
def test_pretrained_embeddings_return_raw_vectors_with_model_preprocessing(
    monkeypatch, is_batch
) -> None:
    adapter, backend, load_model = load_adapter(
        monkeypatch,
        required_capabilities=["image_embeddings"],
        output_type="feature_vector",
    )
    images = [np.full((8, 6, 3), value, dtype=np.uint8) for value in (20, 50)]
    if not is_batch:
        images = images[:1]
    request = embedding_request(images, is_batch=is_batch)

    response = adapter.infer_embeddings_from_request(request)

    assert isinstance(response, ImageEmbeddingResponse)
    expected = backend._embed(images).tolist()
    assert response.embeddings == expected
    assert response.inference_id == request.id
    assert response.time >= 0
    info = response.embedding_info
    assert info.model_id == "dinov2/small"
    assert info.feature_definition == "dinov2-cls-token@v1"
    assert info.output_type == "feature_vector"
    assert info.normalization == "none"
    assert info.dimension == 3
    assert info.preprocessing == {
        **DINOV2_PREPROCESSING,
        "overrides": {"disable_preproc_auto_orient": False},
    }
    assert info.backend == "FakePretrainedEmbeddingModel"
    assert info.precision == "torch.float32"
    passed_images = backend.embed_images.call_args.args[0]
    assert len(passed_images) == len(images)
    for actual, image in zip(passed_images, images):
        np.testing.assert_array_equal(actual, image)
    assert backend.embed_images.call_args.kwargs["input_color_format"] == "bgr"
    assert load_model.call_args.kwargs["model_id_or_path"] == "dinov2/small"
    assert load_model.call_args.kwargs["required_capabilities"] == ["image_embeddings"]
    assert load_model.call_args.kwargs["output_type"] == "feature_vector"


def test_space_id_follows_model_and_preprocessing(monkeypatch) -> None:
    images = [np.zeros((4, 4, 3), dtype=np.uint8)]

    def space_id(model_id, preprocessing):
        adapter, _, _ = load_adapter(
            monkeypatch, model_id=model_id, preprocessing=preprocessing
        )
        response = adapter.infer_embeddings_from_request(embedding_request(images))
        return response.embedding_info.space_id

    reference = space_id("dinov2/small", DINOV2_PREPROCESSING)
    assert space_id("dinov2/small", dict(DINOV2_PREPROCESSING)) == reference
    assert (
        space_id(
            "dinov2/small",
            {**DINOV2_PREPROCESSING, "size": {"shortest_edge": 224}},
        )
        != reference
    )
    assert space_id("siglip2/base-patch16-224", DINOV2_PREPROCESSING) != reference


def test_tensor_native_embeddings_keep_model_tensors(monkeypatch) -> None:
    adapter, backend, _ = load_adapter(monkeypatch)
    images = [torch.zeros((3, 4, 4), dtype=torch.uint8) for _ in range(2)]
    http_response = adapter.infer_embeddings_from_request(
        embedding_request([np.zeros((4, 4, 3), dtype=np.uint8)] * 2)
    )
    vectors = backend._embed(images)
    backend.embed_images.side_effect = None
    backend.embed_images.return_value = vectors

    def reject_conversion(*args, **kwargs):
        raise AssertionError("CPU/Python conversion")

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "cpu", reject_conversion)
        guard.setattr(torch.Tensor, "tolist", reject_conversion)
        native = adapter.run_tensor_native_embeddings(
            images=images, input_color_format="rgb", disable_preproc_contrast=True
        )

    assert native["embeddings"].data_ptr() == vectors.data_ptr()
    assert native["embedding_info"] == http_response.embedding_info.model_dump(
        exclude_none=True
    )
    assert backend.embed_images.call_args.args[0] is images
    assert backend.embed_images.call_args.kwargs["input_color_format"] == "rgb"


def test_logits_are_rejected_as_bad_input_before_loading_weights(monkeypatch) -> None:
    load_model = MagicMock()
    monkeypatch.setattr(
        pretrained_image_embeddings_inference_models.AutoModel,
        "from_pretrained",
        load_model,
    )

    with pytest.raises(ModelInputError):
        InferenceModelsPretrainedImageEmbeddingAdapter(
            model_id="siglip2/base-patch16-224",
            api_key="key",
            required_capabilities=["image_embeddings"],
            output_type="logits",
        )

    load_model.assert_not_called()
    adapter, backend, _ = load_adapter(monkeypatch)
    images = [np.zeros((4, 4, 3), dtype=np.uint8)]
    with pytest.raises(ModelInputError):
        adapter.infer_embeddings_from_request(
            embedding_request(images, output_type="logits")
        )
    with pytest.raises(ModelInputError):
        adapter.run_tensor_native_embeddings(images=images, output_type="logits")
    backend.embed_images.assert_not_called()


@pytest.mark.parametrize("architecture", ["dinov2", "dinov3", "siglip2"])
def test_local_packages_resolve_to_the_adapter(
    monkeypatch, tmp_path, architecture
) -> None:
    # given a package laid out as the packaging script writes it
    model_config = {
        "model_architecture": architecture,
        "task_type": "embedding",
        "backend_type": "onnx",
    }
    (tmp_path / "model_config.json").write_text(json.dumps(model_config))
    monkeypatch.setattr(roboflow, "USE_INFERENCE_MODELS", True)
    monkeypatch.setattr(
        roboflow, "ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", True
    )
    monkeypatch.setattr(env, "USE_INFERENCE_MODELS", True)
    monkeypatch.setattr(env, "CORE_MODEL_PRETRAINED_IMAGE_EMBEDDINGS_ENABLED", True)
    registry = runpy.run_path(utils.__file__)["ROBOFLOW_MODEL_TYPES"]

    # when
    key = roboflow.get_model_type(model_id=str(tmp_path), api_key="k")

    # then
    assert key == ("embedding", architecture)
    assert registry._entries[key].path == (
        "inference.models.pretrained_image_embeddings."
        "pretrained_image_embeddings_inference_models:"
        "InferenceModelsPretrainedImageEmbeddingAdapter"
    )
