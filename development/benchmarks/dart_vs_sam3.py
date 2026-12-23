"""Benchmark and parity comparison between DART and SAM3.

Compares DART's fixed-class batched detector (``DARTHF``) against:
1. Hugging Face ``Sam3Model`` single-image per-class baseline (with and without
   reusing image embeddings per image).
2. Roboflow Inference's ``SAM3`` model (``sam3/sam3_final``), when
   ``--compare-inference-sam3`` is enabled and the ``sam3`` package + weights
   are available.

Supports both ``--synthetic`` mode (runs offline on CPU or GPU with a real
scaled ``Sam3Model`` architecture for deterministic parity + speedup checks)
and real pretrained checkpoints (``facebook/sam3``).
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import click
import cv2
import numpy as np
import supervision as sv
import torch
from transformers import Sam3Config, Sam3Model, Sam3Processor
from transformers.models.sam3.image_processing_sam3 import Sam3ImageProcessor

from inference_models.models.base.object_detection import Detections
from inference_models.models.dart.dart_hf import (
    DARTHF,
    DEFAULT_DART_IMAGE_SIZE,
    DEFAULT_DART_MODEL_ID,
)

DEFAULT_REPO_IMAGES = (
    Path("tests/workflows/integration_tests/execution/assets/crowd.jpg"),
    Path("tests/inference/models_predictions_tests/assets/person_image.jpg"),
)


class _SyntheticTokenizer:
    """Deterministic tokenizer for offline synthetic SAM3/DART benchmarks."""

    def __init__(self, vocab_size: int = 256, max_length: int = 32):
        self.vocab_size = vocab_size
        self.max_length = max_length

    def __call__(
        self,
        texts: Sequence[str],
        *,
        return_tensors: str = "pt",
        padding: str = "max_length",
        truncation: bool = True,
        max_length: int = 32,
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


def _build_synthetic_sam3_model(
    *,
    image_size: int,
    device: torch.device,
) -> Sam3Model:
    torch.manual_seed(0)
    patch_size = 14
    grid = image_size // patch_size
    window_size = 4 if grid % 4 == 0 else 2
    config = Sam3Config(
        vision_config={
            "backbone_config": {
                "model_type": "sam3_vit_model",
                "hidden_size": 192,
                "intermediate_size": 384,
                "num_hidden_layers": 8,
                "num_attention_heads": 6,
                "image_size": image_size,
                "pretrain_image_size": patch_size * window_size,
                "patch_size": patch_size,
                "window_size": window_size,
                "global_attn_indexes": [1, 3, 5, 7],
            },
            "fpn_hidden_size": 128,
            "backbone_feature_sizes": [
                [grid * 4, grid * 4],
                [grid * 2, grid * 2],
                [grid, grid],
            ],
            "scale_factors": [4.0, 2.0, 1.0, 0.5],
        },
        text_config={
            "vocab_size": 256,
            "hidden_size": 192,
            "intermediate_size": 384,
            "num_hidden_layers": 4,
            "num_attention_heads": 6,
            "max_position_embeddings": 32,
            "projection_dim": 128,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        geometry_encoder_config={
            "hidden_size": 128,
            "num_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 256,
            "roi_size": 4,
        },
        detr_encoder_config={
            "hidden_size": 128,
            "num_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 256,
        },
        detr_decoder_config={
            "hidden_size": 128,
            "num_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 256,
            "num_queries": 64,
        },
        mask_decoder_config={
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_upsampling_stages": 3,
        },
    )
    model = Sam3Model(config).to(device=device).eval()

    return model


def _load_images_rgb(
    image_paths: Sequence[Path],
    *,
    batch_size: int,
    synthetic: bool,
) -> List[np.ndarray]:
    loaded: List[np.ndarray] = []
    for path in image_paths:
        if path.exists():
            bgr = cv2.imread(str(path))
            if bgr is not None:
                loaded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    if not loaded and not synthetic:
        for default_path in DEFAULT_REPO_IMAGES:
            if default_path.exists():
                bgr = cv2.imread(str(default_path))
                if bgr is not None:
                    loaded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    if not loaded:
        rng = np.random.default_rng(42)
        loaded = [
            rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
            for _ in range(max(batch_size, 2))
        ]

    batched = [loaded[i % len(loaded)] for i in range(batch_size)]

    return batched


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(
    fn: Any,
    *,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Tuple[float, float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    _sync_device(device)

    latencies_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        _sync_device(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    median_ms = float(np.median(latencies_ms))

    return mean_ms, median_ms, out


def _run_hf_sam3_single_image_loop(
    sam3_model: Sam3Model,
    *,
    image_processor: Sam3ImageProcessor,
    tokenizer: Any,
    images_rgb: List[np.ndarray],
    classes: List[str],
    device: torch.device,
    threshold: float,
    reuse_vision_embeds: bool,
    use_amp: bool,
) -> List[Detections]:
    results: List[Detections] = []
    with torch.inference_mode():
        for image_rgb in images_rgb:
            h, w = image_rgb.shape[:2]
            pixel_values = image_processor(images=image_rgb, return_tensors="pt")[
                "pixel_values"
            ].to(device=device)

            all_boxes: List[torch.Tensor] = []
            all_scores: List[torch.Tensor] = []
            all_class_ids: List[torch.Tensor] = []

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp and device.type == "cuda",
            ):
                vision_embeds = (
                    sam3_model.get_vision_features(pixel_values=pixel_values)
                    if reuse_vision_embeds
                    else None
                )

                for class_idx, class_name in enumerate(classes):
                    encoded = tokenizer(
                        [class_name],
                        return_tensors="pt",
                        padding="max_length",
                        truncation=True,
                        max_length=32,
                    )
                    input_ids = encoded["input_ids"].to(device=device)
                    attention_mask = encoded["attention_mask"].to(device=device)

                    if reuse_vision_embeds:
                        outputs = sam3_model(
                            vision_embeds=vision_embeds,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                        )
                    else:
                        outputs = sam3_model(
                            pixel_values=pixel_values,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                        )

                    post = image_processor.post_process_object_detection(
                        outputs,
                        threshold=threshold,
                        target_sizes=[(h, w)],
                    )[0]
                    if post["scores"].numel() > 0:
                        all_boxes.append(post["boxes"].float())
                        all_scores.append(post["scores"].float())
                        all_class_ids.append(
                            torch.full_like(
                                post["scores"],
                                class_idx,
                                dtype=torch.int32,
                            )
                        )

            if all_scores:
                boxes = torch.cat(all_boxes, dim=0)
                scores = torch.cat(all_scores, dim=0)
                class_ids = torch.cat(all_class_ids, dim=0)
                order = torch.argsort(scores, descending=True)
                results.append(
                    Detections(
                        xyxy=boxes[order],
                        class_id=class_ids[order],
                        confidence=scores[order],
                    )
                )
            else:
                results.append(
                    Detections(
                        xyxy=torch.empty((0, 4), dtype=torch.float32, device=device),
                        class_id=torch.empty((0,), dtype=torch.int32, device=device),
                        confidence=torch.empty(
                            (0,), dtype=torch.float32, device=device
                        ),
                    )
                )

    return results


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    iou = inter / union

    return iou


def _compute_detection_match(
    candidate: List[Detections],
    reference: List[Detections],
    *,
    iou_match_threshold: float = 0.5,
) -> Dict[str, float]:
    total_cand = 0
    total_ref = 0
    matched_count = 0
    matched_ious: List[float] = []
    score_diffs: List[float] = []
    box_diffs: List[float] = []

    for det_c, det_r in zip(candidate, reference):
        c_boxes = det_c.xyxy.detach().cpu().numpy()
        c_scores = det_c.confidence.detach().cpu().numpy()
        c_cls = det_c.class_id.detach().cpu().numpy()

        r_boxes = det_r.xyxy.detach().cpu().numpy()
        r_scores = det_r.confidence.detach().cpu().numpy()
        r_cls = det_r.class_id.detach().cpu().numpy()

        total_cand += len(c_scores)
        total_ref += len(r_scores)

        all_classes = set(c_cls.tolist()) | set(r_cls.tolist())
        for cls_id in all_classes:
            c_idx = np.where(c_cls == cls_id)[0]
            r_idx = np.where(r_cls == cls_id)[0]
            if c_idx.size == 0 or r_idx.size == 0:
                continue

            iou_mat = _box_iou_matrix(c_boxes[c_idx], r_boxes[r_idx])
            used_r = set()
            for local_c in range(c_idx.size):
                best_r = int(np.argmax(iou_mat[local_c]))
                best_iou = float(iou_mat[local_c, best_r])
                if best_iou >= iou_match_threshold and best_r not in used_r:
                    used_r.add(best_r)
                    matched_count += 1
                    matched_ious.append(best_iou)
                    score_diffs.append(
                        abs(float(c_scores[c_idx[local_c]] - r_scores[r_idx[best_r]]))
                    )
                    box_diffs.append(
                        float(
                            np.max(
                                np.abs(c_boxes[c_idx[local_c]] - r_boxes[r_idx[best_r]])
                            )
                        )
                    )

    precision = matched_count / total_cand if total_cand > 0 else 1.0
    recall = matched_count / total_ref if total_ref > 0 else 1.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 1.0
    max_score_diff = float(np.max(score_diffs)) if score_diffs else 0.0
    max_box_diff = float(np.max(box_diffs)) if box_diffs else 0.0

    summary = {
        "cand_dets": float(total_cand),
        "ref_dets": float(total_ref),
        "matched": float(matched_count),
        "precision": precision,
        "recall": recall,
        "mean_iou": mean_iou,
        "max_score_diff": max_score_diff,
        "max_box_diff_px": max_box_diff,
    }

    return summary


def _compare_against_inference_sam3(
    images_rgb: List[np.ndarray],
    *,
    classes: List[str],
    threshold: float,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Optional[Tuple[float, float, List[Detections]]]:
    try:
        from inference.core.entities.requests.sam3 import Sam3Prompt
        from inference.models.utils import get_model
    except Exception as exc:
        click.echo(f"Skipping inference SAM3 comparison (import failed: {exc})")
        return None

    try:
        sam3_adapter = get_model("sam3/sam3_final")
    except Exception as exc:
        click.echo(
            f"Skipping inference SAM3 comparison (could not load sam3/sam3_final: {exc})"
        )
        return None

    prompts = [Sam3Prompt(text=name) for name in classes]

    def run_inference_sam3() -> List[Detections]:
        per_image: List[Detections] = []
        for image_rgb in images_rgb:
            resp = sam3_adapter.segment_image(
                image=image_rgb,
                prompts=prompts,
                output_prob_thresh=threshold,
                format="rle",
            )
            boxes_list: List[np.ndarray] = []
            scores_list: List[float] = []
            cls_list: List[int] = []
            from pycocotools import mask as mask_utils

            for prompt_res in resp.prompt_results:
                cls_id = int(prompt_res.prompt_index)
                for pred in prompt_res.predictions:
                    rle = dict(pred.masks)
                    if isinstance(rle.get("counts"), str):
                        rle["counts"] = rle["counts"].encode("ascii")
                    binary_mask = mask_utils.decode(rle).astype(bool)
                    box = sv.mask_to_xyxy(binary_mask[None, ...])[0]
                    boxes_list.append(box)
                    scores_list.append(float(pred.confidence))
                    cls_list.append(cls_id)

            if boxes_list:
                per_image.append(
                    Detections(
                        xyxy=torch.tensor(
                            np.stack(boxes_list, axis=0), dtype=torch.float32
                        ),
                        class_id=torch.tensor(cls_list, dtype=torch.int32),
                        confidence=torch.tensor(scores_list, dtype=torch.float32),
                    )
                )
            else:
                per_image.append(
                    Detections(
                        xyxy=torch.empty((0, 4), dtype=torch.float32),
                        class_id=torch.empty((0,), dtype=torch.int32),
                        confidence=torch.empty((0,), dtype=torch.float32),
                    )
                )
        return per_image

    mean_ms, median_ms, dets = _time_fn(
        run_inference_sam3,
        device=device,
        warmup=warmup,
        runs=runs,
    )

    return mean_ms, median_ms, dets


@click.command()
@click.option(
    "--checkpoint",
    type=str,
    default=DEFAULT_DART_MODEL_ID,
    show_default=True,
    help="Hugging Face SAM3 repo ID or local path.",
)
@click.option(
    "--classes",
    type=str,
    default="person,car,bicycle,dog",
    show_default=True,
    help="Comma-separated list of zero-shot class names.",
)
@click.option(
    "--batch-sizes",
    type=str,
    default="1,2,4",
    show_default=True,
    help="Comma-separated image batch sizes to benchmark.",
)
@click.option(
    "--image-size",
    type=int,
    default=DEFAULT_DART_IMAGE_SIZE,
    show_default=True,
    help="Square input resolution (divisible by 14; overridden to 112 in --synthetic mode unless set).",
)
@click.option(
    "--confidence",
    type=float,
    default=0.3,
    show_default=True,
    help="Detection confidence threshold.",
)
@click.option(
    "--warmup",
    type=click.IntRange(
        min=0,
    ),
    default=2,
    show_default=True,
    help="Number of warmup iterations.",
)
@click.option(
    "--runs",
    type=click.IntRange(
        min=1,
    ),
    default=5,
    show_default=True,
    help="Number of timed iterations.",
)
@click.option(
    "--device",
    type=str,
    default=None,
    help="Torch device (defaults to cuda if available else cpu).",
)
@click.option(
    "--synthetic",
    is_flag=True,
    default=False,
    help="Run offline with a real scaled Sam3Model architecture (no HF weights required).",
)
@click.option(
    "--compare-inference-sam3",
    is_flag=True,
    default=False,
    help="Also benchmark and compare against inference's sam3/sam3_final model.",
)
@click.option(
    "--images",
    type=click.Path(
        path_type=Path,
    ),
    multiple=True,
    help="Optional image paths to benchmark on.",
)
def main(
    checkpoint: str,
    classes: str,
    batch_sizes: str,
    image_size: int,
    confidence: float,
    warmup: int,
    runs: int,
    device: Optional[str],
    synthetic: bool,
    compare_inference_sam3: bool,
    images: Tuple[Path, ...],
) -> None:
    """Benchmark DART fixed-class batched detector against SAM3 for speed and match."""
    target_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    class_list = [name.strip() for name in classes.split(",") if name.strip()]
    batch_list = [int(b.strip()) for b in batch_sizes.split(",") if b.strip()]
    use_amp = target_device.type == "cuda"

    effective_image_size = image_size
    if synthetic and image_size == DEFAULT_DART_IMAGE_SIZE:
        effective_image_size = 112

    click.echo(
        f"Device: {target_device} | Mode: {'synthetic' if synthetic else checkpoint} | "
        f"Image size: {effective_image_size} | Classes ({len(class_list)}): {class_list}"
    )

    if synthetic:
        sam3_model = _build_synthetic_sam3_model(
            image_size=effective_image_size,
            device=target_device,
        )
        tokenizer: Any = _SyntheticTokenizer()
        image_processor = Sam3ImageProcessor(
            size={"height": effective_image_size, "width": effective_image_size}
        )
        effective_conf = 0.05 if confidence == 0.3 else confidence
    else:
        sam3_model = Sam3Model.from_pretrained(checkpoint).to(target_device).eval()
        processor = Sam3Processor.from_pretrained(checkpoint)
        tokenizer = processor.tokenizer
        image_processor = processor.image_processor
        effective_conf = confidence

    dart_fixed = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=class_list,
        device=target_device,
        image_size=effective_image_size,
        use_amp=use_amp,
    )
    dart_shared_enc = DARTHF.from_sam3_model(
        sam3_model,
        tokenizer=tokenizer,
        classes=class_list,
        device=target_device,
        image_size=effective_image_size,
        use_amp=use_amp,
        shared_encoder=True,
    )

    click.echo(
        "\n| Batch (B) | Classes (N) | SAM3 Naive (ms/img) | SAM3 Cached-Vis (ms/img) | "
        "DART Fixed-Class (ms/img) | Speedup vs Naive | Speedup vs Cached-Vis | "
        "DART Shared-Enc (ms/img) | Match (P / R / Mean IoU / Max Box Diff / Max Score Diff) |"
    )
    click.echo("|---|---|---|---|---|---|---|---|---|")

    for batch_size in batch_list:
        images_rgb = _load_images_rgb(
            images,
            batch_size=batch_size,
            synthetic=synthetic,
        )

        naive_mean, _, ref_dets = _time_fn(
            lambda: _run_hf_sam3_single_image_loop(
                sam3_model,
                image_processor=image_processor,
                tokenizer=tokenizer,
                images_rgb=images_rgb,
                classes=class_list,
                device=target_device,
                threshold=effective_conf,
                reuse_vision_embeds=False,
                use_amp=use_amp,
            ),
            device=target_device,
            warmup=warmup,
            runs=runs,
        )

        cached_mean, _, _ = _time_fn(
            lambda: _run_hf_sam3_single_image_loop(
                sam3_model,
                image_processor=image_processor,
                tokenizer=tokenizer,
                images_rgb=images_rgb,
                classes=class_list,
                device=target_device,
                threshold=effective_conf,
                reuse_vision_embeds=True,
                use_amp=use_amp,
            ),
            device=target_device,
            warmup=warmup,
            runs=runs,
        )

        # Disable NMS during parity check to verify exact 1:1 raw match with HF Sam3Model.
        dart_mean, _, dart_dets = _time_fn(
            lambda: dart_fixed.infer(
                images_rgb,
                input_color_format="rgb",
                confidence=effective_conf,
                iou_threshold=1.0,
                max_detections=None,
            ),
            device=target_device,
            warmup=warmup,
            runs=runs,
        )

        shared_mean, _, _ = _time_fn(
            lambda: dart_shared_enc.infer(
                images_rgb,
                input_color_format="rgb",
                confidence=effective_conf,
                iou_threshold=1.0,
                max_detections=None,
            ),
            device=target_device,
            warmup=warmup,
            runs=runs,
        )

        match = _compute_detection_match(dart_dets, ref_dets)

        naive_per_img = naive_mean / batch_size
        cached_per_img = cached_mean / batch_size
        dart_per_img = dart_mean / batch_size
        shared_per_img = shared_mean / batch_size

        speedup_naive = naive_per_img / max(dart_per_img, 1e-6)
        speedup_cached = cached_per_img / max(dart_per_img, 1e-6)

        click.echo(
            f"| {batch_size} | {len(class_list)} | {naive_per_img:.1f} ms | "
            f"{cached_per_img:.1f} ms | {dart_per_img:.1f} ms | "
            f"**{speedup_naive:.2f}x** | **{speedup_cached:.2f}x** | "
            f"{shared_per_img:.1f} ms | "
            f"P={match['precision']:.3f} R={match['recall']:.3f} "
            f"IoU={match['mean_iou']:.4f} "
            f"box_diff={match['max_box_diff_px']:.4f}px "
            f"score_diff={match['max_score_diff']:.6f} |"
        )

        if compare_inference_sam3:
            inf_sam3 = _compare_against_inference_sam3(
                images_rgb,
                classes=class_list,
                threshold=effective_conf,
                device=target_device,
                warmup=warmup,
                runs=runs,
            )
            if inf_sam3 is not None:
                inf_mean, _, inf_dets = inf_sam3
                inf_per_img = inf_mean / batch_size
                dart_nms_dets = dart_fixed.infer(
                    images_rgb,
                    input_color_format="rgb",
                    confidence=effective_conf,
                    iou_threshold=0.7,
                )
                inf_match = _compute_detection_match(dart_nms_dets, inf_dets)
                click.echo(
                    f"  -> Inference SAM3 (`sam3/sam3_final`): {inf_per_img:.1f} ms/img "
                    f"(DART speedup: **{inf_per_img / max(dart_per_img, 1e-6):.2f}x**) | "
                    f"Match: P={inf_match['precision']:.3f}, R={inf_match['recall']:.3f}, "
                    f"Mean IoU={inf_match['mean_iou']:.4f}"
                )


if __name__ == "__main__":
    main()
