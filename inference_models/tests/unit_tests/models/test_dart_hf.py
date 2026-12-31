"""Unit and numerical parity tests for DARTHF against Hugging Face Sam3Model."""

from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Sequence
from unittest.mock import patch

import numpy as np
import pytest
import supervision as sv
import torch
from filelock import FileLock
from PIL import Image
from transformers import Sam3Config, Sam3Model
from transformers.models.sam3.image_processing_sam3 import Sam3ImageProcessor

from inference_models.errors import ModelInputError
from inference_models.models.auto_loaders.entities import BackendType
from inference_models.models.auto_loaders.models_registry import (
    model_implementation_exists,
    resolve_model_class,
)
from inference_models.models.dart.dart_hf import (
    DARTHF,
    DARTForwardOutput,
    _resolve_download_lock,
)


class _DeterministicWordTokenizer:
    """Minimal deterministic tokenizer producing stable token IDs per class string."""

    def __init__(self, vocab_size: int = 128, max_length: int = 16):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self._bos = 1
        self._eos = 2
        self._pad = 0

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
        input_ids = torch.full((len(texts), seq_len), self._pad, dtype=torch.long)
        attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long)

        for row_idx, text in enumerate(texts):
            words = text.lower().split()
            tokens = [self._bos]
            for word in words:
                token_id = 3 + (sum(ord(ch) for ch in word) % (self.vocab_size - 4))
                tokens.append(token_id)
            tokens.append(self._eos)
            tokens = tokens[:seq_len]

            input_ids[row_idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            attention_mask[row_idx, : len(tokens)] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _build_tiny_sam3_model(
    *,
    image_size: int = 56,
    num_queries: int = 8,
    seed: int = 42,
) -> Sam3Model:
    torch.manual_seed(seed)
    patch_size = 14
    grid = image_size // patch_size
    config = Sam3Config(
        vision_config={
            "backbone_config": {
                "model_type": "sam3_vit_model",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "image_size": image_size,
                "pretrain_image_size": 28,
                "patch_size": patch_size,
                "window_size": 2,
                "global_attn_indexes": [1, 3],
            },
            "fpn_hidden_size": 32,
            "backbone_feature_sizes": [
                [grid * 4, grid * 4],
                [grid * 2, grid * 2],
                [grid, grid],
            ],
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
            "num_queries": num_queries,
        },
        mask_decoder_config={
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_upsampling_stages": 3,
        },
    )
    model = Sam3Model(config).eval()

    return model


def _run_hf_sam3_reference(
    sam3_model: Sam3Model,
    *,
    images_rgb: List[np.ndarray],
    classes: List[str],
    tokenizer: _DeterministicWordTokenizer,
    image_size: int,
    threshold: float,
) -> List[Dict[str, torch.Tensor]]:
    """Run baseline single-image, per-class HF Sam3Model forward + postprocess."""
    image_processor = Sam3ImageProcessor(
        size={"height": image_size, "width": image_size}
    )
    per_image_results: List[Dict[str, torch.Tensor]] = []

    with torch.inference_mode():
        for image_rgb in images_rgb:
            h, w = image_rgb.shape[:2]
            pixel_values = image_processor(images=image_rgb, return_tensors="pt")[
                "pixel_values"
            ]

            all_boxes: List[torch.Tensor] = []
            all_scores: List[torch.Tensor] = []
            all_class_ids: List[torch.Tensor] = []

            for class_idx, class_name in enumerate(classes):
                encoded = tokenizer([class_name], max_length=16)
                outputs = sam3_model(
                    pixel_values=pixel_values,
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                )
                post = image_processor.post_process_object_detection(
                    outputs,
                    threshold=threshold,
                    target_sizes=[(h, w)],
                )[0]
                if post["scores"].numel() > 0:
                    all_boxes.append(post["boxes"])
                    all_scores.append(post["scores"])
                    all_class_ids.append(
                        torch.full_like(post["scores"], class_idx, dtype=torch.int32)
                    )

            if all_scores:
                boxes = torch.cat(all_boxes, dim=0)
                scores = torch.cat(all_scores, dim=0)
                class_ids = torch.cat(all_class_ids, dim=0)
                order = torch.argsort(scores, descending=True)
                per_image_results.append(
                    {
                        "boxes": boxes[order],
                        "scores": scores[order],
                        "class_ids": class_ids[order],
                    }
                )
            else:
                per_image_results.append(
                    {
                        "boxes": torch.empty((0, 4), dtype=torch.float32),
                        "scores": torch.empty((0,), dtype=torch.float32),
                        "class_ids": torch.empty((0,), dtype=torch.int32),
                    }
                )

    return per_image_results


def test_dart_registered_in_models_registry() -> None:
    assert model_implementation_exists(
        model_architecture="dart",
        task_type="object-detection",
        backend=BackendType.HF,
    )
    resolved = resolve_model_class(
        model_architecture="dart",
        task_type="object-detection",
        backend=BackendType.HF,
    )
    assert resolved is DARTHF


def test_dart_batched_multiclass_matches_hf_sam3_exactly() -> None:
    """Batched multi-image × multi-class DART must match single-image per-class Sam3Model."""
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=8, seed=7)
    tokenizer = _DeterministicWordTokenizer()
    classes = ["person", "car", "bicycle", "traffic light"]

    rng = np.random.default_rng(123)
    images_rgb = [
        rng.integers(0, 256, size=(80, 100, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(120, 90, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8),
    ]

    threshold = 0.05
    ref_results = _run_hf_sam3_reference(
        sam3_model,
        images_rgb=images_rgb,
        classes=classes,
        tokenizer=tokenizer,
        image_size=56,
        threshold=threshold,
    )

    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=classes,
        device=torch.device("cpu"),
        image_size=56,
        use_amp=False,
    )

    # Disable NMS (iou_threshold=1.0) to compare raw per-query detections 1:1 with HF Sam3Model.
    dart_results = dart.infer(
        images_rgb,
        input_color_format="rgb",
        confidence=threshold,
        iou_threshold=1.0,
        max_detections=None,
    )

    assert len(dart_results) == len(ref_results)
    for det, ref in zip(dart_results, ref_results):
        assert len(det) == ref["scores"].numel()
        assert det.confidence.numel() > 0
        assert torch.allclose(det.confidence, ref["scores"], atol=1e-5)
        assert torch.allclose(det.xyxy, ref["boxes"], atol=1e-4)
        assert torch.equal(det.class_id, ref["class_ids"])


def test_dart_chunked_enc_dec_matches_unchunked() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=11)
    tokenizer = _DeterministicWordTokenizer()
    classes = ["person", "car", "dog", "cat"]

    rng = np.random.default_rng(99)
    images_bgr = [
        rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8) for _ in range(3)
    ]

    dart_full = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=classes,
        device=torch.device("cpu"),
        use_amp=False,
        max_enc_dec_batch_size=None,
    )
    dart_chunked = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=classes,
        device=torch.device("cpu"),
        use_amp=False,
        max_enc_dec_batch_size=5,
    )

    full_dets = dart_full.infer(images_bgr, confidence=0.05, iou_threshold=0.7)
    chunked_dets = dart_chunked.infer(images_bgr, confidence=0.05, iou_threshold=0.7)

    assert len(full_dets) == len(chunked_dets) == 3
    for d1, d2 in zip(full_dets, chunked_dets):
        assert torch.equal(d1.class_id, d2.class_id)
        assert torch.allclose(d1.confidence, d2.confidence, atol=1e-5)
        assert torch.allclose(d1.xyxy, d2.xyxy, atol=1e-4)


def test_from_sam3_model_with_classes_returns_fixed_class_detector_by_default() -> None:
    """Passing classes directly returns a stripped fixed-class detector by default."""
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=17)
    tokenizer = _DeterministicWordTokenizer()
    classes = ["person", "bicycle", "helmet"]

    detector = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=classes,
        device=torch.device("cpu"),
        use_amp=False,
    )

    assert detector.is_fixed_class is True
    assert detector.class_names == classes
    assert detector._text_encoder is None
    assert detector._tokenizer is None
    assert detector._dot_product_scoring is None

    # Fixed-class detector rejects set_classes.
    with pytest.raises(ModelInputError):
        detector.set_classes(["dog"])

    rng = np.random.default_rng(5)
    images_rgb = [
        rng.integers(0, 256, size=(70, 90, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(90, 70, 3), dtype=np.uint8),
    ]

    # Verify unused SAM3 modules are NEVER touched during fixed-class inference.
    with (
        patch.object(
            sam3_model.text_encoder,
            "forward",
            side_effect=AssertionError("text_encoder must not run during inference"),
        ),
        patch.object(
            sam3_model.mask_decoder,
            "forward",
            side_effect=AssertionError("mask_decoder must not run during inference"),
        ),
        patch.object(
            sam3_model.geometry_encoder,
            "forward",
            side_effect=AssertionError(
                "geometry_encoder must not run during inference"
            ),
        ),
        patch.object(
            sam3_model.vision_encoder.neck.fpn_layers[0],
            "forward",
            side_effect=AssertionError("4x FPN layer must not run during inference"),
        ),
        patch.object(
            sam3_model.vision_encoder.neck.fpn_layers[1],
            "forward",
            side_effect=AssertionError("2x FPN layer must not run during inference"),
        ),
        patch.object(
            sam3_model.vision_encoder.neck.fpn_layers[3],
            "forward",
            side_effect=AssertionError("0.5x FPN layer must not run during inference"),
        ),
    ):
        dets = detector.infer(
            images_rgb,
            input_color_format="rgb",
            confidence=0.05,
            iou_threshold=1.0,
            max_detections=None,
        )

    ref_results = _run_hf_sam3_reference(
        sam3_model,
        images_rgb=images_rgb,
        classes=classes,
        tokenizer=tokenizer,
        image_size=56,
        threshold=0.05,
    )

    for det, ref in zip(dets, ref_results):
        assert torch.allclose(det.confidence, ref["scores"], atol=1e-5)
        assert torch.allclose(det.xyxy, ref["boxes"], atol=1e-4)
        assert torch.equal(det.class_id, ref["class_ids"])


def test_export_fixed_class_detector_from_unfrozen_model() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=17)
    tokenizer = _DeterministicWordTokenizer()
    classes = ["person", "bicycle", "helmet"]

    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=["car"],
        device=torch.device("cpu"),
        use_amp=False,
        freeze_classes=False,
    )

    assert dart.is_fixed_class is False
    exported = dart.export_fixed_class_detector(classes)

    assert exported.is_fixed_class is True
    assert exported.class_names == classes
    assert exported._text_encoder is None
    assert exported._tokenizer is None
    assert exported._dot_product_scoring is None
    assert dart.is_fixed_class is False
    assert dart.class_names == ["car"]

    with pytest.raises(ModelInputError):
        exported.set_classes(["dog"])

    rng = np.random.default_rng(5)
    images_rgb = [
        rng.integers(0, 256, size=(70, 90, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(90, 70, 3), dtype=np.uint8),
    ]
    exported_dets = exported.infer(
        images_rgb,
        input_color_format="rgb",
        confidence=0.05,
        iou_threshold=1.0,
        max_detections=None,
    )
    ref_results = _run_hf_sam3_reference(
        sam3_model,
        images_rgb=images_rgb,
        classes=classes,
        tokenizer=tokenizer,
        image_size=56,
        threshold=0.05,
    )
    for det, ref in zip(exported_dets, ref_results):
        assert torch.allclose(det.confidence, ref["scores"], atol=1e-5)
        assert torch.allclose(det.xyxy, ref["boxes"], atol=1e-4)
        assert torch.equal(det.class_id, ref["class_ids"])


def test_strip_unused_sam3_modules_and_freeze_classes() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=19)
    tokenizer = _DeterministicWordTokenizer()

    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=["person", "car"],
        device=torch.device("cpu"),
        use_amp=False,
        freeze_classes=True,
        strip_unused_sam3_modules=True,
    )

    assert dart.is_fixed_class is True
    assert sam3_model.mask_decoder is None
    assert sam3_model.geometry_encoder is None
    assert sam3_model.text_encoder is None
    assert sam3_model.text_projection is None
    assert len(sam3_model.vision_encoder.neck.fpn_layers) == 1

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    dets = dart.infer([img, img], confidence=0.0)
    assert len(dets) == 2


def test_shared_encoder_runs_encoder_once_per_image_batch() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=23)
    tokenizer = _DeterministicWordTokenizer()
    classes = ["person", "car", "bicycle", "dog"]

    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=classes,
        device=torch.device("cpu"),
        use_amp=False,
        shared_encoder=True,
        generic_prompt="object",
    )

    encoder_batch_sizes: List[int] = []
    orig_encoder_forward = sam3_model.detr_encoder.forward

    def spy_encoder(*args, **kwargs):
        vision_features = kwargs["vision_features"]
        encoder_batch_sizes.append(int(vision_features[0].shape[0]))
        return orig_encoder_forward(*args, **kwargs)

    imgs = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(2)]
    with patch.object(sam3_model.detr_encoder, "forward", side_effect=spy_encoder):
        dets = dart.infer(imgs, confidence=0.05)

    assert len(dets) == 2
    # Encoder runs with batch=B (2), NOT batch=B*N (8).
    assert encoder_batch_sizes == [2]


def test_skip_blocks_validation_and_execution() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=29)
    tokenizer = _DeterministicWordTokenizer()

    # Global attention blocks are [1, 3]; skipping non-global blocks [0, 2] succeeds.
    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=["person", "car"],
        device=torch.device("cpu"),
        use_amp=False,
        skip_blocks=[0, 2],
    )
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    dets = dart.infer(img, confidence=0.05)
    assert len(dets) == 1

    # Skipping a global attention block must fail.
    with pytest.raises(ModelInputError):
        DARTHF.from_sam3_model(
            sam3_model,
            tokenizer=tokenizer,
            classes=["person"],
            device=torch.device("cpu"),
            skip_blocks=[1],
        )

    # Skipping an out-of-range block must fail.
    with pytest.raises(ModelInputError):
        DARTHF.from_sam3_model(
            sam3_model,
            tokenizer=tokenizer,
            classes=["person"],
            device=torch.device("cpu"),
            skip_blocks=[99],
        )


def test_input_formats_and_postprocess_controls() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=31)
    tokenizer = _DeterministicWordTokenizer()
    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=["person", "car"],
        device=torch.device("cpu"),
        use_amp=False,
    )

    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)
    bgr = rgb[:, :, ::-1].copy()
    pil_img = Image.fromarray(rgb)
    chw_tensor = torch.from_numpy(rgb).permute(2, 0, 1)
    bchw_tensor = chw_tensor.unsqueeze(0)

    det_rgb = dart.infer(rgb, input_color_format="rgb", confidence=0.05)[0]
    det_bgr = dart.infer(bgr, input_color_format="bgr", confidence=0.05)[0]
    det_pil = dart.infer(pil_img, confidence=0.05)[0]
    det_chw = dart.infer(chw_tensor, confidence=0.05)[0]
    det_bchw = dart.infer(bchw_tensor, confidence=0.05)[0]

    for other in (det_bgr, det_pil, det_chw, det_bchw):
        assert torch.allclose(det_rgb.xyxy, other.xyxy, atol=1e-5)
        assert torch.allclose(det_rgb.confidence, other.confidence, atol=1e-5)
        assert torch.equal(det_rgb.class_id, other.class_id)

    # Post-processing: presence gate & max_detections & class_agnostic_nms.
    raw = DARTForwardOutput(
        pred_logits=torch.tensor([[[2.0, 1.5, 0.0], [2.0, -5.0, -5.0]]]),
        pred_boxes=torch.tensor(
            [
                [
                    [[0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]],
                    [[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.4, 0.4], [0.3, 0.3, 0.5, 0.5]],
                ]
            ]
        ),
        presence_logits=torch.tensor([[[4.0], [-4.0]]]),
    )
    _, meta = dart.pre_process(rgb, input_color_format="rgb")

    # Class 1 has sigmoid(-4) ~= 0.018, gated out when presence_threshold=0.1.
    gated = dart.post_process(
        raw,
        meta,
        confidence=0.01,
        iou_threshold=0.5,
        presence_threshold=0.1,
    )[0]
    assert (gated.class_id == 0).all()
    # Two identical overlapping boxes in class 0 collapse to 1 via NMS; non-overlapping box stays -> 2 total.
    assert len(gated) == 2

    # max_detections truncates.
    capped = dart.post_process(
        raw,
        meta,
        confidence=0.01,
        iou_threshold=1.0,
        max_detections=1,
    )[0]
    assert len(capped) == 1

    # Class-agnostic NMS merges overlapping boxes across classes 0 and 1.
    raw_both_present = DARTForwardOutput(
        pred_logits=raw.pred_logits,
        pred_boxes=raw.pred_boxes,
        presence_logits=torch.tensor([[[4.0], [4.0]]]),
    )
    per_cls = dart.post_process(
        raw_both_present,
        meta,
        confidence=0.5,
        iou_threshold=0.5,
        class_agnostic_nms=False,
    )[0]
    agnostic = dart.post_process(
        raw_both_present,
        meta,
        confidence=0.5,
        iou_threshold=0.5,
        class_agnostic_nms=True,
    )[0]
    assert len(per_cls) == 2
    assert len(agnostic) == 1


def test_error_conditions() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=4, seed=37)
    tokenizer = _DeterministicWordTokenizer()

    # No classes set before forward -> ModelInputError.
    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        use_amp=False,
    )
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ModelInputError):
        dart.infer(img)

    # Empty class list -> ModelInputError.
    with pytest.raises(ModelInputError):
        dart.set_classes([])

    # Empty image batch -> ModelInputError.
    dart.set_classes(["person"])
    with pytest.raises(ModelInputError):
        dart.infer([])

    # Invalid image_size not divisible by patch size (14).
    with pytest.raises(ModelInputError):
        DARTHF.from_sam3_model(
            sam3_model,
            tokenizer=tokenizer,
            image_size=50,
            device=torch.device("cpu"),
        )

    # freeze_classes without classes.
    with pytest.raises(ModelInputError):
        DARTHF.from_sam3_model(
            sam3_model,
            tokenizer=tokenizer,
            freeze_classes=True,
            device=torch.device("cpu"),
        )

    # Confidence string literals ("default", "best") work; unknown strings raise.
    dart.infer(img, confidence="default")
    dart.infer(img, confidence="best")
    with pytest.raises(ModelInputError):
        dart.infer(img, confidence="invalid")


def test_to_supervision_contract() -> None:
    sam3_model = _build_tiny_sam3_model(image_size=56, num_queries=6, seed=41)
    tokenizer = _DeterministicWordTokenizer()
    dart = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=["person", "car"],
        device=torch.device("cpu"),
        use_amp=False,
    )
    img = np.zeros((64, 80, 3), dtype=np.uint8)

    det = dart.infer(img, confidence=0.05)[0]
    sv_det = det.to_supervision()

    assert isinstance(sv_det, sv.Detections)
    assert len(sv_det) == len(det)
    assert sv_det.xyxy.shape == (len(det), 4)
    np.testing.assert_allclose(sv_det.xyxy, det.xyxy.cpu().numpy())
    np.testing.assert_array_equal(sv_det.class_id, det.class_id.cpu().numpy())
    np.testing.assert_allclose(sv_det.confidence, det.confidence.cpu().numpy())


def test_download_lock_online_only(tmp_path: Path) -> None:
    offline_lock = _resolve_download_lock(
        model_name_or_path="facebook/sam3",
        cache_dir=tmp_path,
        local_files_only=True,
    )
    assert isinstance(offline_lock, nullcontext)
    assert not (tmp_path / ".locks").exists()

    online_lock = _resolve_download_lock(
        model_name_or_path="facebook/sam3",
        cache_dir=tmp_path,
        local_files_only=False,
    )
    assert isinstance(online_lock, FileLock)
    assert (tmp_path / ".locks").is_dir()
