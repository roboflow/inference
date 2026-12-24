"""Unit tests for the Roboflow Inference DART model adapter."""

from datetime import datetime
from typing import Dict, Optional, Sequence
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import Sam3Config, Sam3Model

from inference.core.entities.requests.inference import (
    InferenceRequestImage,
    ObjectDetectionInferenceRequest,
)
from inference.core.entities.responses.inference import (
    ObjectDetectionInferenceResponse,
)
from inference.core.interfaces.camera.entities import VideoFrame
from inference.core.interfaces.stream.entities import ModelConfig
from inference.core.interfaces.stream.model_handlers.roboflow_models import (
    default_process_frame,
)
from inference.core.registries.roboflow import get_model_type
from inference.models.dart import (
    DART,
    DEFAULT_DART_VARIANT,
    resolve_dart_checkpoint,
)
from inference.models.utils import ROBOFLOW_MODEL_TYPES, get_model
from inference_models.errors import ModelInputError
from inference_models.models.dart.dart_hf import DARTHF, DEFAULT_DART_MODEL_ID


class _DeterministicWordTokenizer:
    def __init__(self, vocab_size: int = 128, max_length: int = 16):
        self.vocab_size = vocab_size
        self.max_length = max_length

    def __call__(
        self,
        texts: Sequence[str],
        *,
        return_tensors: str = "pt",
        padding: str = "max_length",
        truncation: bool = True,
        max_length: int = 16,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(texts, str):
            texts = [texts]

        seq_len = min(max_length, self.max_length)
        input_ids = torch.zeros((len(texts), seq_len), dtype=torch.long)
        attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long)

        for row_idx, text in enumerate(texts):
            tokens = [1]
            for word in text.lower().split():
                tokens.append(3 + (sum(ord(ch) for ch in word) % (self.vocab_size - 4)))
            tokens.append(2)
            tokens = tokens[:seq_len]
            input_ids[row_idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            attention_mask[row_idx, : len(tokens)] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _build_tiny_dart_adapter(
    classes: Sequence[str],
    *,
    freeze_classes: Optional[bool] = None,
) -> DART:
    torch.manual_seed(13)
    config = Sam3Config(
        vision_config={
            "backbone_config": {
                "model_type": "sam3_vit_model",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "image_size": 56,
                "pretrain_image_size": 28,
                "patch_size": 14,
                "window_size": 2,
                "global_attn_indexes": [1, 3],
            },
            "fpn_hidden_size": 32,
            "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
            "scale_factors": [4.0, 2.0, 1.0, 0.5],
        },
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 16,
            "projection_dim": 32,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        geometry_encoder_config={
            "hidden_size": 32,
            "num_layers": 1,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "roi_size": 2,
        },
        detr_encoder_config={
            "hidden_size": 32,
            "num_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
        },
        detr_decoder_config={
            "hidden_size": 32,
            "num_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "num_queries": 6,
        },
        mask_decoder_config={
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_upsampling_stages": 3,
        },
    )
    sam3_model = Sam3Model(config).eval()
    dart_hf = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=_DeterministicWordTokenizer(),
        classes=classes,
        device=torch.device("cpu"),
        use_amp=False,
        freeze_classes=freeze_classes,
    )
    adapter = DART.from_dart_hf(dart_hf, model_id=f"dart/{DEFAULT_DART_VARIANT}")

    return adapter


def test_resolve_dart_checkpoint() -> None:
    assert resolve_dart_checkpoint("dart") == DEFAULT_DART_MODEL_ID
    assert resolve_dart_checkpoint("dart/") == DEFAULT_DART_MODEL_ID
    assert resolve_dart_checkpoint("dart/sam3") == DEFAULT_DART_MODEL_ID
    assert resolve_dart_checkpoint("dart/sam3-base") == DEFAULT_DART_MODEL_ID
    assert resolve_dart_checkpoint("/tmp/local-sam3") == "/tmp/local-sam3"

    with pytest.raises(ValueError, match="Unknown DART variant"):
        resolve_dart_checkpoint("dart/nonexistent")


def test_dart_registry_resolution() -> None:
    assert get_model_type("dart", api_key=None) == ("object-detection", "dart")
    assert get_model_type("dart/sam3", api_key=None) == ("object-detection", "dart")
    assert ROBOFLOW_MODEL_TYPES[("object-detection", "dart")] is DART


def test_dart_adapter_batched_infer_and_class_filter() -> None:
    adapter = _build_tiny_dart_adapter(["person", "car", "dog"])

    rng = np.random.default_rng(42)
    img1 = rng.integers(0, 256, size=(80, 120, 3), dtype=np.uint8)
    img2 = rng.integers(0, 256, size=(100, 90, 3), dtype=np.uint8)

    responses = adapter.infer([img1, img2], confidence=0.05)

    assert len(responses) == 2
    assert all(isinstance(r, ObjectDetectionInferenceResponse) for r in responses)
    assert responses[0].image.width == 120
    assert responses[0].image.height == 80
    assert responses[1].image.width == 90
    assert responses[1].image.height == 100
    assert len(responses[0].predictions) > 0

    for pred in responses[0].predictions:
        assert pred.class_name in {"person", "car", "dog"}
        assert pred.class_id == adapter.class_names.index(pred.class_name)

    filtered = adapter.infer(img1, confidence=0.05, class_filter=["person"])[0]
    assert all(pred.class_name == "person" for pred in filtered.predictions)


def test_get_model_returns_fixed_class_detector_directly() -> None:
    tiny_adapter = _build_tiny_dart_adapter(["person", "car"])
    assert tiny_adapter.is_fixed_class is True
    assert tiny_adapter.class_names == ["person", "car"]

    with patch.object(
        DARTHF,
        "from_pretrained",
        return_value=tiny_adapter._model,
    ) as mock_from_pretrained:
        model = get_model("dart/sam3", classes=["person", "car"])

    assert isinstance(model, DART)
    assert model.is_fixed_class is True
    assert model.class_names == ["person", "car"]
    assert mock_from_pretrained.call_args.kwargs["classes"] == ["person", "car"]
    assert mock_from_pretrained.call_args.kwargs["freeze_classes"] is None

    with pytest.raises(ModelInputError):
        model.set_classes(["dog"])


def test_dart_adapter_export_fixed_class_and_tensor_native() -> None:
    adapter = _build_tiny_dart_adapter(["person", "car"], freeze_classes=False)
    assert adapter.is_fixed_class is False
    exported = adapter.export_fixed_class_detector(["person", "bicycle"])

    assert exported.is_fixed_class is True
    assert exported.class_names == ["person", "bicycle"]
    assert adapter.class_names == ["person", "car"]

    with pytest.raises(ModelInputError):
        exported.set_classes(["dog"])

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)

    native = exported.run_tensor_native_inference([img, img], confidence=0.05)
    assert len(native) == 2

    response = exported.infer(img, confidence=0.05)[0]
    assert len(response.predictions) == len(native[0])

    request = ObjectDetectionInferenceRequest(
        model_id="dart/sam3",
        image=InferenceRequestImage(type="numpy_object", value=img),
    )
    rendered = exported.draw_predictions(request, response)
    assert isinstance(rendered, bytes)
    assert len(rendered) > 0


def test_dart_infer_from_request() -> None:
    model = _build_tiny_dart_adapter(["person", "car"])
    rng = np.random.default_rng(19)
    img = rng.integers(0, 256, size=(80, 120, 3), dtype=np.uint8)
    request = ObjectDetectionInferenceRequest(
        model_id="dart/sam3",
        image=InferenceRequestImage(type="numpy_object", value=img),
        confidence=0.05,
    )

    response = model.infer_from_request(request)

    assert isinstance(response, ObjectDetectionInferenceResponse)
    assert response.image.width == 120
    assert response.image.height == 80
    assert len(response.predictions) > 0
    assert response.time is not None


def test_dart_works_with_inference_pipeline_default_process_frame() -> None:
    model = _build_tiny_dart_adapter(["person", "car"])
    frames = [
        VideoFrame(
            image=np.zeros((80, 120, 3), dtype=np.uint8),
            frame_id=idx + 1,
            frame_timestamp=datetime.now(),
            fps=30.0,
        )
        for idx in range(2)
    ]
    config = ModelConfig.init(confidence=0.05)

    serialized = default_process_frame(
        video_frame=frames,
        model=model,
        inference_config=config,
    )

    assert len(serialized) == 2
    for frame_out in serialized:
        assert frame_out["image"] == {"width": 120, "height": 80}
        assert len(frame_out["predictions"]) > 0
        for pred in frame_out["predictions"]:
            assert pred["class"] in {"person", "car"}
