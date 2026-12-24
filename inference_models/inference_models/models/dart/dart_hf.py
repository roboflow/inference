"""DART: Detect Anything in Real Time backed by Hugging Face ``Sam3Model``.

Converts SAM3 into a fast, batched, fixed-class zero-shot object detector in
pure PyTorch without TensorRT or ONNX:

- Precomputes and caches text embeddings and dot-product scoring projections
  once for a fixed class list (never recomputed during inference).
- Strips unused SAM3 components (``mask_decoder``, ``geometry_encoder``,
  unused FPN upsampling levels, and—when exported—the CLIP ``text_encoder``).
- Runs the ViT vision backbone once per image batch ``(B, 3, H, W)`` and
  batches all ``B * N`` image-class pairs through the DETR encoder and
  decoder in a single forward pass (with optional chunking to cap peak VRAM).
- Computes box refinement and dot-product scoring on the final decoder layer
  only, followed by vectorized confidence filtering and ``batched_nms``.
- Supports exporting a stripped, fixed-class ``DARTHF`` detector via
  ``export_fixed_class_detector(classes=...)``.
"""

import hashlib
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torchvision.ops
import torchvision.transforms.v2.functional as tvf
from filelock import FileLock
from PIL import Image
from transformers import AutoConfig, Sam3Model, Sam3Processor
from transformers.models.sam3.modeling_sam3 import box_cxcywh_to_xyxy, inverse_sigmoid

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.entities import ColorFormat, Confidence, ImageDimensions
from inference_models.errors import ModelInputError
from inference_models.models.base.object_detection import (
    Detections,
    ObjectDetectionModel,
)
from inference_models.models.common.roboflow.model_packages import (
    PreProcessingMetadata,
    StaticCropOffset,
)
from inference_models.models.common.torch import torch_default_dtype_lock

DEFAULT_DART_MODEL_ID = "facebook/sam3"
DEFAULT_DART_IMAGE_SIZE = 1008
DEFAULT_DART_CONFIDENCE = 0.3
DEFAULT_DART_IOU_THRESHOLD = 0.7
DEFAULT_DART_MAX_DETECTIONS = 300
DEFAULT_DART_PRESENCE_THRESHOLD = 0.0
DEFAULT_DART_GENERIC_PROMPT = "object"
DEFAULT_TEXT_MAX_LENGTH = 32
TEXT_ENCODE_CHUNK_SIZE = 64

ImagesInput = Union[
    torch.Tensor,
    List[torch.Tensor],
    np.ndarray,
    List[np.ndarray],
    Image.Image,
    List[Image.Image],
]


@dataclass
class DARTForwardOutput:
    """Raw batched multi-image, multi-class detection tensors from DART.

    Attributes:
        pred_logits (torch.Tensor): Raw detection logits of shape ``(B, N, Q)``.
        pred_boxes (torch.Tensor): Normalized ``xyxy`` boxes in ``[0, 1]`` of
            shape ``(B, N, Q, 4)``.
        presence_logits (torch.Tensor): Per-class presence logits of shape
            ``(B, N, 1)``.
    """

    pred_logits: torch.Tensor
    pred_boxes: torch.Tensor
    presence_logits: torch.Tensor


def _resolve_confidence_threshold(confidence: Optional[Confidence]) -> float:
    if confidence is None or confidence in ("default", "best"):
        return DEFAULT_DART_CONFIDENCE

    if isinstance(confidence, str):
        raise ModelInputError(
            message='DART confidence must be a float, "best", or "default".',
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )

    threshold = float(confidence)

    return threshold


def _resolve_download_lock(
    *,
    model_name_or_path: str,
    cache_dir: Optional[Union[str, Path]],
    local_files_only: bool,
) -> Any:
    if local_files_only:
        return nullcontext()

    base_cache_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    )
    lock_dir = base_cache_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(model_name_or_path).encode("utf-8")).hexdigest()[:16]
    lock_path = lock_dir / f"dart-{digest}.lock"
    download_lock = FileLock(str(lock_path))

    return download_lock


def _normalize_class_names(classes: Sequence[str]) -> List[str]:
    if isinstance(classes, str):
        normalized = [classes.strip()] if classes.strip() else []
    else:
        normalized = [str(name).strip() for name in classes if str(name).strip()]

    if not normalized:
        raise ModelInputError(
            message="DART requires at least one non-empty class name.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )

    return normalized


def _validate_skip_blocks(
    skip_blocks: Optional[Sequence[int]],
    *,
    vision_backbone: nn.Module,
) -> Tuple[int, ...]:
    if not skip_blocks:
        return ()

    backbone_config = getattr(vision_backbone, "config", None)
    num_layers = len(vision_backbone.layers)
    global_attn_indexes: Set[int] = set(
        getattr(backbone_config, "global_attn_indexes", ()) or ()
    )

    parsed: Set[int] = set()
    for block_idx in skip_blocks:
        idx = int(block_idx)
        if idx < 0 or idx >= num_layers:
            raise ModelInputError(
                message=f"skip_blocks index {idx} is out of range for backbone "
                f"with {num_layers} layers.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )
        if idx in global_attn_indexes:
            raise ModelInputError(
                message=f"Cannot skip global attention block {idx}. "
                f"Global attention blocks are {sorted(global_attn_indexes)}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )
        parsed.add(idx)

    sorted_blocks = tuple(sorted(parsed))

    return sorted_blocks


def _to_chw_rgb_tensor(
    image: Union[np.ndarray, torch.Tensor, Image.Image],
    *,
    device: torch.device,
    input_color_format: Optional[ColorFormat],
) -> Tuple[torch.Tensor, ImageDimensions]:
    if isinstance(image, Image.Image):
        rgb_array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        dims = ImageDimensions(height=rgb_array.shape[0], width=rgb_array.shape[1])
        tensor = torch.from_numpy(rgb_array).to(device=device).permute(2, 0, 1)
        return tensor, dims

    if isinstance(image, torch.Tensor):
        color_format = input_color_format or "rgb"
        if image.ndim != 3:
            raise ModelInputError(
                message=f"DART expects 3D torch images, got shape {tuple(image.shape)}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        tensor = image.to(device=device)
        if tensor.shape[0] not in (1, 3) and tensor.shape[2] in (1, 3):
            tensor = tensor.permute(2, 0, 1)

        if tensor.shape[0] == 1:
            tensor = tensor.expand(3, -1, -1)

        if tensor.shape[0] != 3:
            raise ModelInputError(
                message=f"DART expects 3-channel images, got shape {tuple(image.shape)}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        if color_format == "bgr":
            tensor = tensor.flip(0)

        dims = ImageDimensions(height=int(tensor.shape[1]), width=int(tensor.shape[2]))
        return tensor, dims

    if isinstance(image, np.ndarray):
        color_format = input_color_format or "bgr"
        array = image
        if array.ndim == 2:
            array = array[:, :, None]

        if array.ndim != 3:
            raise ModelInputError(
                message=f"DART expects 3D NumPy images, got shape {array.shape}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        if array.shape[2] == 1:
            array = np.repeat(array, 3, axis=2)

        if array.shape[2] != 3:
            raise ModelInputError(
                message=f"DART expects 3-channel images, got shape {array.shape}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        if (
            not array.flags.c_contiguous
            or not array.flags.writeable
            or any(stride < 0 for stride in array.strides)
        ):
            array = np.array(array, copy=True, order="C")

        dims = ImageDimensions(height=int(array.shape[0]), width=int(array.shape[1]))
        tensor = torch.from_numpy(array).to(device=device).permute(2, 0, 1)
        if color_format == "bgr":
            tensor = tensor.flip(0)

        return tensor, dims

    raise ModelInputError(
        message=f"Unsupported image input type for DART: {type(image).__name__}.",
        help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
    )


def _resize_and_normalize_tensor(
    image_chw: torch.Tensor,
    *,
    image_size: int,
) -> torch.Tensor:
    # Match transformers Sam3ImageProcessor (TorchvisionBackend):
    # bilinear resize with antialias=True, rescale to [0, 1], mean=0.5, std=0.5.
    if image_chw.dtype == torch.uint8:
        resized = tvf.resize(
            image_chw,
            [image_size, image_size],
            interpolation=tvf.InterpolationMode.BILINEAR,
            antialias=True,
        )
        normalized = (resized.to(dtype=torch.float32) / 255.0 - 0.5) / 0.5
        return normalized

    tensor_float = image_chw.to(dtype=torch.float32)
    needs_rescale = tensor_float.numel() > 0 and float(tensor_float.amax().item()) > 1.0
    resized = tvf.resize(
        tensor_float,
        [image_size, image_size],
        interpolation=tvf.InterpolationMode.BILINEAR,
        antialias=True,
    )
    if needs_rescale:
        resized = resized / 255.0

    normalized = (resized - 0.5) / 0.5

    return normalized


def _build_preprocessing_metadata(
    original_size: ImageDimensions,
    *,
    image_size: int,
) -> PreProcessingMetadata:
    inference_size = ImageDimensions(height=image_size, width=image_size)
    metadata = PreProcessingMetadata(
        pad_left=0,
        pad_top=0,
        pad_right=0,
        pad_bottom=0,
        original_size=original_size,
        size_after_pre_processing=inference_size,
        inference_size=inference_size,
        scale_width=float(image_size) / max(original_size.width, 1),
        scale_height=float(image_size) / max(original_size.height, 1),
        static_crop_offset=StaticCropOffset(
            offset_x=0,
            offset_y=0,
            crop_width=original_size.width,
            crop_height=original_size.height,
        ),
    )

    return metadata


def _precompute_text_buffers(
    classes: Sequence[str],
    *,
    text_encoder: nn.Module,
    text_projection: nn.Module,
    dot_product_scoring: nn.Module,
    tokenizer: Any,
    device: torch.device,
    max_length: int = DEFAULT_TEXT_MAX_LENGTH,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    all_text_features: List[torch.Tensor] = []
    all_text_masks: List[torch.Tensor] = []
    all_scoring_proj: List[torch.Tensor] = []

    text_encoder_device = next(text_encoder.parameters()).device
    proj_dtype = next(text_projection.parameters()).dtype

    for start in range(0, len(classes), TEXT_ENCODE_CHUNK_SIZE):
        chunk = list(classes[start : start + TEXT_ENCODE_CHUNK_SIZE])
        encoded = tokenizer(
            chunk,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
        input_ids = encoded["input_ids"].to(device=text_encoder_device)
        attention_mask = encoded["attention_mask"].to(device=text_encoder_device)

        text_outputs = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        projected = text_projection(text_outputs.last_hidden_state.to(dtype=proj_dtype))
        mask_bool = attention_mask.bool()

        # Precompute Sam3DotProductScoring text branch once per class:
        # text_mlp + residual -> norm -> mean_pool -> text_proj.
        # In eval mode dropout is an identity op.
        scoring_device = next(dot_product_scoring.parameters()).device
        scoring_dtype = next(dot_product_scoring.parameters()).dtype
        projected_for_scoring = projected.to(device=scoring_device, dtype=scoring_dtype)
        mask_for_scoring = mask_bool.to(device=scoring_device)

        text_mlp_out = dot_product_scoring.text_mlp(projected_for_scoring)
        text_normed = dot_product_scoring.text_mlp_out_norm(
            text_mlp_out + projected_for_scoring
        )
        pooled_text = dot_product_scoring._pool_text_features(
            text_normed, mask_for_scoring
        )
        scoring_proj = dot_product_scoring.text_proj(pooled_text)

        all_text_features.append(projected.to(device=device).detach())
        all_text_masks.append(mask_bool.to(device=device).detach())
        all_scoring_proj.append(scoring_proj.to(device=device).detach())

    text_features = torch.cat(all_text_features, dim=0)
    text_mask = torch.cat(all_text_masks, dim=0)
    scoring_text_proj = torch.cat(all_scoring_proj, dim=0)

    return text_features, text_mask, scoring_text_proj


class DARTFixedClassModule(nn.Module):
    """Stripped fixed-class SAM3 detection module for batched multi-class inference.

    Holds only the vision ViT backbone, the single 1x detection FPN layer,
    positional encoding, DETR encoder, DETR decoder, query scoring projection,
    and frozen precomputed text buffers for a fixed class list. Skips the text
    encoder, geometry encoder, mask decoder, unused FPN upsampling layers, and
    auxiliary decoder layer scoring.
    """

    def __init__(
        self,
        *,
        vision_backbone: nn.Module,
        detection_fpn_layer: nn.Module,
        position_encoding: nn.Module,
        detr_encoder: nn.Module,
        detr_decoder: nn.Module,
        query_proj: nn.Module,
        scoring_scale: float,
        clamp_logits: bool,
        clamp_max_val: float,
        patch_size: int,
        text_features: torch.Tensor,
        text_mask: torch.Tensor,
        scoring_text_proj: torch.Tensor,
        shared_encoder: bool = False,
        generic_text_features: Optional[torch.Tensor] = None,
        generic_text_mask: Optional[torch.Tensor] = None,
        skip_blocks: Sequence[int] = (),
        max_enc_dec_batch_size: Optional[int] = None,
    ):
        """Initialize the stripped fixed-class detection module.

        Args:
            vision_backbone (nn.Module): SAM3 ``Sam3ViTModel`` trunk.
            detection_fpn_layer (nn.Module): Single 1x stride FPN layer feeding
                the DETR encoder.
            position_encoding (nn.Module): Sine 2D position embedding module.
            detr_encoder (nn.Module): SAM3 ``Sam3DetrEncoder`` module.
            detr_decoder (nn.Module): SAM3 ``Sam3DetrDecoder`` module.
            query_proj (nn.Module): Linear projection from
                ``Sam3DotProductScoring.query_proj``.
            scoring_scale (float): Dot-product logit scale factor.
            clamp_logits (bool): Whether to clamp detection logits.
            clamp_max_val (float): Maximum absolute detection logit when clamping.
            patch_size (int): Vision transformer patch stride (14 for SAM3 ViT-H).
            text_features (torch.Tensor): Precomputed class text embeddings of
                shape ``(N, L, D)``.
            text_mask (torch.Tensor): Boolean token validity mask of shape
                ``(N, L)`` where ``True`` marks valid tokens.
            scoring_text_proj (torch.Tensor): Precomputed projected class scoring
                vectors of shape ``(N, D)``.
            shared_encoder (bool): When True, run ``detr_encoder`` once per image
                with ``generic_text_features`` instead of ``N`` times per image.
            generic_text_features (Optional[torch.Tensor]): Precomputed generic
                scene prompt features ``(1, L, D)`` for shared-encoder mode.
            generic_text_mask (Optional[torch.Tensor]): Boolean token mask
                ``(1, L)`` for shared-encoder mode.
            skip_blocks (Sequence[int]): Optional ViT block indices to skip.
            max_enc_dec_batch_size (Optional[int]): Optional chunk size over
                ``B * N`` image-class pairs to bound peak GPU memory.
        """
        super().__init__()
        self.vision_backbone = vision_backbone
        self.detection_fpn_layer = detection_fpn_layer
        self.position_encoding = position_encoding
        self.detr_encoder = detr_encoder
        self.detr_decoder = detr_decoder
        self.query_proj = query_proj
        self.scoring_scale = float(scoring_scale)
        self.clamp_logits = bool(clamp_logits)
        self.clamp_max_val = float(clamp_max_val)
        self.patch_size = int(patch_size)
        self.shared_encoder = bool(shared_encoder)
        self.skip_blocks: Set[int] = set(int(idx) for idx in skip_blocks)
        self.max_enc_dec_batch_size = max_enc_dec_batch_size

        self.register_buffer("text_features", text_features, persistent=True)
        self.register_buffer("text_mask", text_mask, persistent=True)
        self.register_buffer("scoring_text_proj", scoring_text_proj, persistent=True)

        if self.shared_encoder:
            if generic_text_features is None or generic_text_mask is None:
                raise ModelInputError(
                    message="shared_encoder=True requires generic_text_features "
                    "and generic_text_mask.",
                    help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                )
            self.register_buffer(
                "generic_text_features", generic_text_features, persistent=True
            )
            self.register_buffer(
                "generic_text_mask", generic_text_mask, persistent=True
            )
        else:
            self.register_buffer("generic_text_features", None, persistent=False)
            self.register_buffer("generic_text_mask", None, persistent=False)

    @property
    def num_classes(self) -> int:
        """Return the number of baked fixed classes.

        Returns:
            int: Number of fixed classes ``N``.
        """
        return int(self.text_features.shape[0])

    def _run_vision_backbone(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if not self.skip_blocks:
            backbone_output = self.vision_backbone(pixel_values)
            return backbone_output.last_hidden_state

        hidden_states = self.vision_backbone.embeddings(pixel_values)
        batch_size = hidden_states.shape[0]
        feat_h = pixel_values.shape[-2] // self.patch_size
        feat_w = pixel_values.shape[-1] // self.patch_size
        hidden_size = hidden_states.shape[-1]

        hidden_states = hidden_states.view(batch_size, feat_h, feat_w, hidden_size)
        hidden_states = self.vision_backbone.layer_norm(hidden_states)

        for layer_idx, layer in enumerate(self.vision_backbone.layers):
            if layer_idx in self.skip_blocks:
                continue
            hidden_states = layer(hidden_states)

        flattened = hidden_states.view(batch_size, feat_h * feat_w, hidden_size)

        return flattened

    def _decode_and_score_chunk(
        self,
        *,
        vision_features: torch.Tensor,
        vision_pos_encoding: torch.Tensor,
        spatial_shapes: torch.Tensor,
        text_features: torch.Tensor,
        text_mask: torch.Tensor,
        scoring_text_proj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        decoder_outputs = self.detr_decoder(
            vision_features=vision_features,
            text_features=text_features,
            vision_pos_encoding=vision_pos_encoding,
            text_mask=text_mask,
            spatial_shapes=spatial_shapes,
        )

        # Evaluate box refinement and dot-product scoring on the final decoder
        # layer only (matches Sam3Model.forward's pred_boxes / pred_logits).
        last_hidden = decoder_outputs.intermediate_hidden_states[-1]
        last_ref_boxes = decoder_outputs.reference_boxes[-1]
        presence_logits = decoder_outputs.presence_logits[-1]

        box_offsets = self.detr_decoder.box_head(last_hidden)
        pred_boxes_cxcywh = (inverse_sigmoid(last_ref_boxes) + box_offsets).sigmoid()
        pred_boxes = box_cxcywh_to_xyxy(pred_boxes_cxcywh)

        proj_queries = self.query_proj(last_hidden)
        scoring_text = scoring_text_proj.to(dtype=proj_queries.dtype).unsqueeze(-1)
        pred_logits = torch.matmul(proj_queries, scoring_text).squeeze(-1)
        pred_logits = pred_logits * self.scoring_scale
        if self.clamp_logits:
            pred_logits = pred_logits.clamp(
                min=-self.clamp_max_val,
                max=self.clamp_max_val,
            )

        return pred_logits, pred_boxes, presence_logits

    def forward(self, pixel_values: torch.Tensor) -> DARTForwardOutput:
        """Run batched multi-image, multi-class object detection in one pass.

        Args:
            pixel_values (torch.Tensor): Preprocessed image batch of shape
                ``(B, 3, H, W)``.

        Returns:
            DARTForwardOutput: Batched logits ``(B, N, Q)``, normalized ``xyxy``
            boxes ``(B, N, Q, 4)``, and presence logits ``(B, N, 1)``.
        """
        batch_size = pixel_values.shape[0]
        num_classes = self.num_classes
        feat_h = pixel_values.shape[-2] // self.patch_size
        feat_w = pixel_values.shape[-1] // self.patch_size

        # 1. Run ViT backbone + single 1x detection FPN layer once for all B images.
        hidden_states = self._run_vision_backbone(pixel_values)
        spatial_feats = hidden_states.view(batch_size, feat_h, feat_w, -1).permute(
            0, 3, 1, 2
        )
        img_feat = self.detection_fpn_layer(spatial_feats)
        fpn_channels = img_feat.shape[1]

        # Compute sine position encoding with batch=1 so the internal LRU cache
        # hits regardless of dynamic image batch size B.
        img_pos_single = self.position_encoding(
            torch.Size((1, fpn_channels, feat_h, feat_w)),
            img_feat.device,
            img_feat.dtype,
        )

        # 2. Expand precomputed class embeddings across the B images.
        text_seq_len = self.text_features.shape[1]
        text_dim = self.text_features.shape[2]
        total_pairs = batch_size * num_classes

        text_feats_expanded = (
            self.text_features.to(dtype=img_feat.dtype)
            .unsqueeze(0)
            .expand(batch_size, num_classes, text_seq_len, text_dim)
            .reshape(total_pairs, text_seq_len, text_dim)
        )
        text_mask_expanded = (
            self.text_mask.unsqueeze(0)
            .expand(batch_size, num_classes, text_seq_len)
            .reshape(total_pairs, text_seq_len)
        )
        scoring_text_expanded = (
            self.scoring_text_proj.unsqueeze(0)
            .expand(batch_size, num_classes, text_dim)
            .reshape(total_pairs, text_dim)
        )

        chunk_size = (
            self.max_enc_dec_batch_size
            if self.max_enc_dec_batch_size is not None
            and self.max_enc_dec_batch_size > 0
            else total_pairs
        )

        if self.shared_encoder:
            generic_feats = self.generic_text_features.to(dtype=img_feat.dtype).expand(
                batch_size, -1, -1
            )
            generic_mask = self.generic_text_mask.expand(batch_size, -1)
            img_pos_batch = img_pos_single.expand(batch_size, -1, -1, -1)

            encoder_outputs = self.detr_encoder(
                vision_features=[img_feat],
                text_features=generic_feats,
                vision_pos_embeds=[img_pos_batch],
                text_mask=generic_mask,
            )

            seq_len = encoder_outputs.last_hidden_state.shape[1]
            enc_hidden_expanded = (
                encoder_outputs.last_hidden_state.unsqueeze(1)
                .expand(batch_size, num_classes, seq_len, fpn_channels)
                .reshape(total_pairs, seq_len, fpn_channels)
            )
            enc_pos_expanded = (
                encoder_outputs.pos_embeds_flattened.unsqueeze(1)
                .expand(batch_size, num_classes, seq_len, fpn_channels)
                .reshape(total_pairs, seq_len, fpn_channels)
            )
            spatial_shapes = encoder_outputs.spatial_shapes

            logits_chunks: List[torch.Tensor] = []
            boxes_chunks: List[torch.Tensor] = []
            presence_chunks: List[torch.Tensor] = []

            for start in range(0, total_pairs, chunk_size):
                end = min(start + chunk_size, total_pairs)
                chunk_logits, chunk_boxes, chunk_presence = (
                    self._decode_and_score_chunk(
                        vision_features=enc_hidden_expanded[start:end],
                        vision_pos_encoding=enc_pos_expanded[start:end],
                        spatial_shapes=spatial_shapes,
                        text_features=text_feats_expanded[start:end],
                        text_mask=text_mask_expanded[start:end],
                        scoring_text_proj=scoring_text_expanded[start:end],
                    )
                )
                logits_chunks.append(chunk_logits)
                boxes_chunks.append(chunk_boxes)
                presence_chunks.append(chunk_presence)
        else:
            img_feat_expanded = (
                img_feat.unsqueeze(1)
                .expand(batch_size, num_classes, fpn_channels, feat_h, feat_w)
                .reshape(total_pairs, fpn_channels, feat_h, feat_w)
            )
            img_pos_expanded = img_pos_single.expand(total_pairs, -1, -1, -1)

            logits_chunks = []
            boxes_chunks = []
            presence_chunks = []

            for start in range(0, total_pairs, chunk_size):
                end = min(start + chunk_size, total_pairs)
                chunk_text_feats = text_feats_expanded[start:end]
                chunk_text_mask = text_mask_expanded[start:end]

                encoder_outputs = self.detr_encoder(
                    vision_features=[img_feat_expanded[start:end]],
                    text_features=chunk_text_feats,
                    vision_pos_embeds=[img_pos_expanded[start:end]],
                    text_mask=chunk_text_mask,
                )
                chunk_logits, chunk_boxes, chunk_presence = (
                    self._decode_and_score_chunk(
                        vision_features=encoder_outputs.last_hidden_state,
                        vision_pos_encoding=encoder_outputs.pos_embeds_flattened,
                        spatial_shapes=encoder_outputs.spatial_shapes,
                        text_features=encoder_outputs.text_features,
                        text_mask=chunk_text_mask,
                        scoring_text_proj=scoring_text_expanded[start:end],
                    )
                )
                logits_chunks.append(chunk_logits)
                boxes_chunks.append(chunk_boxes)
                presence_chunks.append(chunk_presence)

        if len(logits_chunks) == 1:
            pred_logits = logits_chunks[0]
            pred_boxes = boxes_chunks[0]
            presence_logits = presence_chunks[0]
        else:
            pred_logits = torch.cat(logits_chunks, dim=0)
            pred_boxes = torch.cat(boxes_chunks, dim=0)
            presence_logits = torch.cat(presence_chunks, dim=0)

        num_queries = pred_logits.shape[1]
        output = DARTForwardOutput(
            pred_logits=pred_logits.view(batch_size, num_classes, num_queries),
            pred_boxes=pred_boxes.view(batch_size, num_classes, num_queries, 4),
            presence_logits=presence_logits.view(batch_size, num_classes, 1),
        )

        return output


class DARTHF(
    ObjectDetectionModel[torch.Tensor, List[PreProcessingMetadata], DARTForwardOutput]
):
    """DART fixed-class zero-shot object detector powered by Hugging Face SAM3.

    Given a list of zero-shot class names, precomputes class text embeddings
    once and executes batched multi-image, multi-class detection in a single
    forward pass—skipping mask decoding, geometry encoding, unused FPN
    upsampling, and per-call text encoding.

    Call ``export_fixed_class_detector(classes=...)`` to produce a stripped,
    fixed-class ``DARTHF`` instance whose text encoder is dropped so it runs as
    a pure fixed-class ``ObjectDetectionModel``.
    """

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = DEFAULT_DART_MODEL_ID,
        *,
        classes: Optional[Sequence[str]] = None,
        device: torch.device = DEFAULT_DEVICE,
        dtype: Optional[torch.dtype] = None,
        image_size: int = DEFAULT_DART_IMAGE_SIZE,
        use_amp: Optional[bool] = None,
        amp_dtype: Optional[torch.dtype] = None,
        shared_encoder: bool = False,
        generic_prompt: str = DEFAULT_DART_GENERIC_PROMPT,
        skip_blocks: Optional[Sequence[int]] = None,
        max_enc_dec_batch_size: Optional[int] = None,
        compile_mode: Optional[str] = None,
        freeze_classes: Optional[bool] = None,
        local_files_only: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
        token: Optional[str] = None,
        **kwargs,
    ) -> "DARTHF":
        """Load a Hugging Face SAM3 checkpoint as a DART object detector.

        Args:
            model_name_or_path (str): Hugging Face repository ID (default
                ``"facebook/sam3"``) or local directory path.
            classes (Optional[Sequence[str]]): Initial list of class names to
                precompute embeddings for. Can also be configured later via
                ``set_classes`` or ``export_fixed_class_detector``.
            device (torch.device): Target torch device.
            dtype (Optional[torch.dtype]): Optional parameter dtype override.
            image_size (int): Square input image resolution (must be divisible
                by the ViT patch size, 14). Defaults to ``1008``.
            use_amp (Optional[bool]): Enable CUDA autocast during inference.
                Defaults to ``True`` on CUDA devices and ``False`` on CPU.
            amp_dtype (Optional[torch.dtype]): Autocast dtype when ``use_amp``
                is enabled. Defaults to ``torch.float16`` on CUDA.
            shared_encoder (bool): If True, run the DETR encoder once per image
                with ``generic_prompt`` and fan out to ``N`` class decoders.
            generic_prompt (str): Scene prompt used when ``shared_encoder=True``.
            skip_blocks (Optional[Sequence[int]]): Optional non-global ViT block
                indices to skip for faster backbone inference.
            max_enc_dec_batch_size (Optional[int]): Optional chunk size across
                ``B * N`` image-class pairs to bound peak GPU memory.
            compile_mode (Optional[str]): Optional ``torch.compile`` mode (e.g.
                ``"default"``, ``"reduce-overhead"``, ``"max-autotune"``).
            freeze_classes (Optional[bool]): Drop the text encoder after
                precomputing class embeddings. Defaults to ``True`` when
                ``classes`` is provided (returning a fixed-class detector
                directly), and ``False`` when ``classes`` is omitted.
            local_files_only (bool): If True, load only from local files/cache.
            cache_dir (Optional[Union[str, Path]]): Optional HF cache directory.
            token (Optional[str]): Optional Hugging Face authentication token.
            **kwargs: Ignored extra arguments from auto-loaders.

        Returns:
            DARTHF: Initialized DART detector instance.

        Raises:
            ModelInputError: If ``image_size`` is not divisible by patch size or
                ``freeze_classes=True`` without ``classes``.
        """
        should_freeze = (
            classes is not None if freeze_classes is None else bool(freeze_classes)
        )
        if should_freeze and not classes:
            raise ModelInputError(
                message="freeze_classes=True requires providing `classes`.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        resolved_cache_dir = str(Path(cache_dir)) if cache_dir is not None else None
        hf_kwargs: dict = {"local_files_only": local_files_only}
        if resolved_cache_dir is not None:
            hf_kwargs["cache_dir"] = resolved_cache_dir
        if token is not None:
            hf_kwargs["token"] = token

        download_lock = _resolve_download_lock(
            model_name_or_path=model_name_or_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        with download_lock:
            config = AutoConfig.from_pretrained(model_name_or_path, **hf_kwargs)
            detector_cfg = (
                config.detector_config
                if hasattr(config, "detector_config")
                and config.detector_config is not None
                else config
            )
            backbone_cfg = detector_cfg.vision_config.backbone_config
            patch_size = int(backbone_cfg.patch_size)
            if image_size <= 0 or image_size % patch_size != 0:
                raise ModelInputError(
                    message=f"image_size must be a positive multiple of {patch_size}, "
                    f"got {image_size}.",
                    help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                )

            model_kwargs = dict(hf_kwargs)
            if image_size != int(backbone_cfg.image_size):
                backbone_cfg.image_size = image_size
                patch_grid = image_size // patch_size
                detector_cfg.vision_config.backbone_feature_sizes = [
                    [patch_grid * 4, patch_grid * 4],
                    [patch_grid * 2, patch_grid * 2],
                    [patch_grid, patch_grid],
                ]
                model_kwargs["config"] = config

            with torch_default_dtype_lock():
                sam3_model = Sam3Model.from_pretrained(
                    model_name_or_path,
                    **model_kwargs,
                )
                sam3_model = (
                    sam3_model.to(device=device, dtype=dtype)
                    if dtype is not None
                    else sam3_model.to(device=device)
                )
                sam3_model.eval()

            processor = Sam3Processor.from_pretrained(
                model_name_or_path,
                **hf_kwargs,
            )

        instance = cls.from_sam3_model(
            sam3_model,
            tokenizer=processor.tokenizer,
            classes=classes,
            device=device,
            image_size=image_size,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            shared_encoder=shared_encoder,
            generic_prompt=generic_prompt,
            skip_blocks=skip_blocks,
            max_enc_dec_batch_size=max_enc_dec_batch_size,
            compile_mode=compile_mode,
            freeze_classes=should_freeze,
            strip_unused_sam3_modules=True,
        )

        return instance

    @classmethod
    def from_sam3_model(
        cls,
        sam3_model: Sam3Model,
        *,
        tokenizer: Any,
        classes: Optional[Sequence[str]] = None,
        device: Optional[torch.device] = None,
        image_size: Optional[int] = None,
        use_amp: Optional[bool] = None,
        amp_dtype: Optional[torch.dtype] = None,
        shared_encoder: bool = False,
        generic_prompt: str = DEFAULT_DART_GENERIC_PROMPT,
        skip_blocks: Optional[Sequence[int]] = None,
        max_enc_dec_batch_size: Optional[int] = None,
        compile_mode: Optional[str] = None,
        freeze_classes: Optional[bool] = None,
        strip_unused_sam3_modules: bool = False,
    ) -> "DARTHF":
        """Wrap an already-loaded Hugging Face ``Sam3Model`` as a DART detector.

        Useful when comparing DART directly against a loaded ``Sam3Model`` using
        identical weights or when constructing from a custom/synthetic model.

        Args:
            sam3_model (Sam3Model): Loaded Hugging Face ``Sam3Model`` instance.
            tokenizer (Any): Tokenizer compatible with ``sam3_model.text_encoder``
                (e.g. ``Sam3Processor.tokenizer``).
            classes (Optional[Sequence[str]]): Optional initial class list.
            device (Optional[torch.device]): Target device; inferred from
                ``sam3_model`` parameters when omitted.
            image_size (Optional[int]): Input resolution; defaults to the
                backbone's configured ``image_size``.
            use_amp (Optional[bool]): Enable CUDA autocast. Defaults to ``True``
                on CUDA and ``False`` on CPU.
            amp_dtype (Optional[torch.dtype]): Autocast dtype (default
                ``torch.float16`` on CUDA).
            shared_encoder (bool): Run DETR encoder once per image with a
                generic prompt before fanning out to class decoders.
            generic_prompt (str): Generic prompt for ``shared_encoder=True``.
            skip_blocks (Optional[Sequence[int]]): Optional ViT blocks to skip.
            max_enc_dec_batch_size (Optional[int]): Optional chunk size across
                ``B * N`` image-class pairs.
            compile_mode (Optional[str]): Optional ``torch.compile`` mode.
            freeze_classes (Optional[bool]): Drop the text encoder after baking
                ``classes``. Defaults to ``True`` when ``classes`` is provided
                (returning a fixed-class detector directly), and ``False`` when
                ``classes`` is omitted.
            strip_unused_sam3_modules (bool): If True, removes unused SAM3
                submodules (``mask_decoder``, ``geometry_encoder``, unused FPN
                layers) from ``sam3_model`` to immediately reclaim memory.

        Returns:
            DARTHF: Initialized DART detector.

        Raises:
            ModelInputError: If ``image_size`` is invalid or ``freeze_classes``
                is True without ``classes``.
        """
        should_freeze = (
            classes is not None if freeze_classes is None else bool(freeze_classes)
        )
        if should_freeze and not classes:
            raise ModelInputError(
                message="freeze_classes=True requires providing `classes`.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        sam3_model.eval()
        resolved_device = (
            torch.device(device)
            if device is not None
            else next(sam3_model.parameters()).device
        )

        backbone_cfg = sam3_model.config.vision_config.backbone_config
        patch_size = int(backbone_cfg.patch_size)
        resolved_image_size = (
            int(image_size) if image_size is not None else int(backbone_cfg.image_size)
        )
        if resolved_image_size <= 0 or resolved_image_size % patch_size != 0:
            raise ModelInputError(
                message=f"image_size must be a positive multiple of {patch_size}, "
                f"got {resolved_image_size}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        vision_backbone = sam3_model.vision_encoder.backbone
        fpn_layers = sam3_model.vision_encoder.neck.fpn_layers
        detection_fpn_index = -2 if len(fpn_layers) >= 2 else -1
        detection_fpn_layer = fpn_layers[detection_fpn_index]
        position_encoding = sam3_model.vision_encoder.neck.position_encoding
        detr_encoder = sam3_model.detr_encoder
        detr_decoder = sam3_model.detr_decoder
        dot_product_scoring = sam3_model.dot_product_scoring
        text_encoder = sam3_model.text_encoder
        text_projection = sam3_model.text_projection
        text_max_length = int(
            getattr(
                getattr(sam3_model.config, "text_config", None),
                "max_position_embeddings",
                DEFAULT_TEXT_MAX_LENGTH,
            )
        )

        if strip_unused_sam3_modules:
            sam3_model.mask_decoder = None
            sam3_model.geometry_encoder = None
            sam3_model.vision_encoder.neck.fpn_layers = nn.ModuleList(
                [detection_fpn_layer]
            )

        instance = cls(
            vision_backbone=vision_backbone,
            detection_fpn_layer=detection_fpn_layer,
            position_encoding=position_encoding,
            detr_encoder=detr_encoder,
            detr_decoder=detr_decoder,
            query_proj=dot_product_scoring.query_proj,
            scoring_scale=float(dot_product_scoring.scale),
            clamp_logits=bool(dot_product_scoring.clamp_logits),
            clamp_max_val=float(dot_product_scoring.clamp_max_val),
            patch_size=patch_size,
            image_size=resolved_image_size,
            device=resolved_device,
            text_encoder=text_encoder,
            text_projection=text_projection,
            dot_product_scoring=dot_product_scoring,
            tokenizer=tokenizer,
            text_max_length=text_max_length,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            shared_encoder=shared_encoder,
            generic_prompt=generic_prompt,
            skip_blocks=skip_blocks,
            max_enc_dec_batch_size=max_enc_dec_batch_size,
            compile_mode=compile_mode,
        )

        if classes is not None:
            instance.set_classes(classes)

        if should_freeze:
            instance._drop_text_encoder()
            if strip_unused_sam3_modules:
                sam3_model.text_encoder = None
                sam3_model.text_projection = None

        return instance

    def __init__(
        self,
        *,
        vision_backbone: nn.Module,
        detection_fpn_layer: nn.Module,
        position_encoding: nn.Module,
        detr_encoder: nn.Module,
        detr_decoder: nn.Module,
        query_proj: nn.Module,
        scoring_scale: float,
        clamp_logits: bool,
        clamp_max_val: float,
        patch_size: int,
        image_size: int,
        device: torch.device,
        text_encoder: Optional[nn.Module] = None,
        text_projection: Optional[nn.Module] = None,
        dot_product_scoring: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        text_max_length: int = DEFAULT_TEXT_MAX_LENGTH,
        use_amp: Optional[bool] = None,
        amp_dtype: Optional[torch.dtype] = None,
        shared_encoder: bool = False,
        generic_prompt: str = DEFAULT_DART_GENERIC_PROMPT,
        skip_blocks: Optional[Sequence[int]] = None,
        max_enc_dec_batch_size: Optional[int] = None,
        compile_mode: Optional[str] = None,
        detector_module: Optional[DARTFixedClassModule] = None,
        class_names: Optional[List[str]] = None,
    ):
        """Initialize a DARTHF detector from extracted SAM3 submodules.

        Args:
            vision_backbone (nn.Module): SAM3 ViT backbone.
            detection_fpn_layer (nn.Module): 1x detection FPN projection layer.
            position_encoding (nn.Module): Sine 2D position embedding module.
            detr_encoder (nn.Module): SAM3 DETR encoder.
            detr_decoder (nn.Module): SAM3 DETR decoder.
            query_proj (nn.Module): Query projection linear layer for scoring.
            scoring_scale (float): Dot-product scoring scale factor.
            clamp_logits (bool): Whether to clamp scoring logits.
            clamp_max_val (float): Maximum absolute logit value when clamping.
            patch_size (int): ViT patch stride.
            image_size (int): Square inference image resolution.
            device (torch.device): Execution device.
            text_encoder (Optional[nn.Module]): CLIP text encoder (``None`` on
                stripped fixed-class exported detectors).
            text_projection (Optional[nn.Module]): Text-to-DETR linear projection.
            dot_product_scoring (Optional[nn.Module]): Full scoring module used
                to precompute class text projections.
            tokenizer (Optional[Any]): Tokenizer for encoding class prompts.
            text_max_length (int): Token sequence length (default ``32``).
            use_amp (Optional[bool]): Enable CUDA autocast (defaults to ``True``
                on CUDA, ``False`` on CPU).
            amp_dtype (Optional[torch.dtype]): Autocast dtype (defaults to
                ``torch.float16`` on CUDA).
            shared_encoder (bool): Enable shared-encoder mode.
            generic_prompt (str): Generic scene prompt for shared-encoder mode.
            skip_blocks (Optional[Sequence[int]]): Optional ViT blocks to skip.
            max_enc_dec_batch_size (Optional[int]): Optional chunk size over
                ``B * N`` image-class pairs.
            compile_mode (Optional[str]): Optional ``torch.compile`` mode.
            detector_module (Optional[DARTFixedClassModule]): Pre-built fixed-class
                module (used by ``export_fixed_class_detector``).
            class_names (Optional[List[str]]): Pre-bound class names corresponding
                to ``detector_module``.
        """
        self._vision_backbone = vision_backbone
        self._detection_fpn_layer = detection_fpn_layer
        self._position_encoding = position_encoding
        self._detr_encoder = detr_encoder
        self._detr_decoder = detr_decoder
        self._query_proj = query_proj
        self._scoring_scale = float(scoring_scale)
        self._clamp_logits = bool(clamp_logits)
        self._clamp_max_val = float(clamp_max_val)
        self._patch_size = int(patch_size)
        self._image_size = int(image_size)
        self._device = torch.device(device)

        self._text_encoder = text_encoder
        self._text_projection = text_projection
        self._dot_product_scoring = dot_product_scoring
        self._tokenizer = tokenizer
        self._text_max_length = int(text_max_length)

        self._use_amp = (
            self._device.type == "cuda" if use_amp is None else bool(use_amp)
        )
        self._amp_dtype = amp_dtype if amp_dtype is not None else torch.float16
        self._shared_encoder = bool(shared_encoder)
        self._generic_prompt = str(generic_prompt)
        self._skip_blocks = _validate_skip_blocks(
            skip_blocks,
            vision_backbone=vision_backbone,
        )
        self._max_enc_dec_batch_size = max_enc_dec_batch_size
        self._compile_mode = compile_mode

        self._class_names: List[str] = list(class_names) if class_names else []
        self._detector_module: Optional[DARTFixedClassModule] = detector_module
        self._compiled_forward: Optional[Any] = None
        self._lock = Lock()

    @property
    def class_names(self) -> List[str]:
        """Return the active fixed class names in class-ID order.

        Returns:
            List[str]: Ordered list of class names.
        """
        return list(self._class_names)

    @property
    def image_size(self) -> int:
        """Return the square input resolution expected by the detector.

        Returns:
            int: Input resolution in pixels.
        """
        return self._image_size

    @property
    def is_fixed_class(self) -> bool:
        """Return whether this detector is frozen to its current class list.

        Returns:
            bool: ``True`` when the text encoder has been dropped.
        """
        return self._text_encoder is None

    @property
    def detector_module(self) -> DARTFixedClassModule:
        """Return the stripped fixed-class PyTorch ``nn.Module``.

        Returns:
            DARTFixedClassModule: Underlying pure-PyTorch detection module.

        Raises:
            ModelInputError: If classes have not been configured yet.
        """
        if self._detector_module is None:
            raise ModelInputError(
                message="DART classes are not set. Call set_classes(classes) or "
                "pass `classes` when loading the model.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        return self._detector_module

    def _drop_text_encoder(self) -> None:
        self._text_encoder = None
        self._text_projection = None
        self._dot_product_scoring = None
        self._tokenizer = None

    def _build_fixed_class_module(
        self,
        classes: List[str],
        *,
        shared_encoder: bool,
        generic_prompt: str,
        skip_blocks: Tuple[int, ...],
        max_enc_dec_batch_size: Optional[int],
    ) -> DARTFixedClassModule:
        if (
            self._text_encoder is None
            or self._text_projection is None
            or self._dot_product_scoring is None
            or self._tokenizer is None
        ):
            raise ModelInputError(
                message="Cannot compute text embeddings on a fixed-class DART "
                "detector whose text encoder has been dropped.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        with torch.inference_mode():
            text_features, text_mask, scoring_text_proj = _precompute_text_buffers(
                classes,
                text_encoder=self._text_encoder,
                text_projection=self._text_projection,
                dot_product_scoring=self._dot_product_scoring,
                tokenizer=self._tokenizer,
                device=self._device,
                max_length=self._text_max_length,
            )

            generic_text_features: Optional[torch.Tensor] = None
            generic_text_mask: Optional[torch.Tensor] = None
            if shared_encoder:
                generic_text_features, generic_text_mask, _ = _precompute_text_buffers(
                    [generic_prompt],
                    text_encoder=self._text_encoder,
                    text_projection=self._text_projection,
                    dot_product_scoring=self._dot_product_scoring,
                    tokenizer=self._tokenizer,
                    device=self._device,
                    max_length=self._text_max_length,
                )

        module = DARTFixedClassModule(
            vision_backbone=self._vision_backbone,
            detection_fpn_layer=self._detection_fpn_layer,
            position_encoding=self._position_encoding,
            detr_encoder=self._detr_encoder,
            detr_decoder=self._detr_decoder,
            query_proj=self._query_proj,
            scoring_scale=self._scoring_scale,
            clamp_logits=self._clamp_logits,
            clamp_max_val=self._clamp_max_val,
            patch_size=self._patch_size,
            text_features=text_features,
            text_mask=text_mask,
            scoring_text_proj=scoring_text_proj,
            shared_encoder=shared_encoder,
            generic_text_features=generic_text_features,
            generic_text_mask=generic_text_mask,
            skip_blocks=skip_blocks,
            max_enc_dec_batch_size=max_enc_dec_batch_size,
        )
        module.eval()

        return module

    def set_classes(self, classes: Sequence[str]) -> None:
        """Precompute and bind text embeddings for a new fixed list of classes.

        Args:
            classes (Sequence[str]): Non-empty sequence of target class names.

        Raises:
            ModelInputError: If ``classes`` is empty or if the text encoder has
                been dropped (exported fixed-class detector).
        """
        normalized_classes = _normalize_class_names(classes)

        with self._lock:
            module = self._build_fixed_class_module(
                normalized_classes,
                shared_encoder=self._shared_encoder,
                generic_prompt=self._generic_prompt,
                skip_blocks=self._skip_blocks,
                max_enc_dec_batch_size=self._max_enc_dec_batch_size,
            )
            self._class_names = normalized_classes
            self._detector_module = module
            self._compiled_forward = None

    def export_fixed_class_detector(
        self,
        classes: Optional[Sequence[str]] = None,
        *,
        shared_encoder: Optional[bool] = None,
        generic_prompt: Optional[str] = None,
        skip_blocks: Optional[Sequence[int]] = None,
        max_enc_dec_batch_size: Optional[int] = None,
        compile_mode: Optional[str] = None,
        release_source_text_encoder: bool = False,
    ) -> "DARTHF":
        """Export an in-memory stripped fixed-class ``DARTHF`` detector.

        Precomputes text embeddings and scoring projections once for
        ``classes`` and returns a standalone fixed-class ``DARTHF`` instance
        that holds only the detection submodules (no ``text_encoder``,
        ``mask_decoder``, ``geometry_encoder``, or unused FPN layers).

        Args:
            classes (Optional[Sequence[str]]): Class names to bake into the
                exported detector. If omitted, reuses the currently bound
                ``class_names``.
            shared_encoder (Optional[bool]): Override shared-encoder mode on the
                exported detector.
            generic_prompt (Optional[str]): Override generic scene prompt for
                shared-encoder mode.
            skip_blocks (Optional[Sequence[int]]): Override ViT block pruning
                indices on the exported detector.
            max_enc_dec_batch_size (Optional[int]): Override enc-dec chunk size
                on the exported detector.
            compile_mode (Optional[str]): Optional ``torch.compile`` mode for
                the exported detector.
            release_source_text_encoder (bool): If True, also drop the text
                encoder from ``self`` to immediately free memory/VRAM.

        Returns:
            DARTHF: Stripped fixed-class ``ObjectDetectionModel`` ready for
            batched inference.

        Raises:
            ModelInputError: If no classes are provided or configured, or if new
                classes are requested on an already-frozen detector.
        """
        effective_shared_encoder = (
            self._shared_encoder if shared_encoder is None else bool(shared_encoder)
        )
        effective_generic_prompt = (
            self._generic_prompt if generic_prompt is None else str(generic_prompt)
        )
        effective_skip_blocks = (
            self._skip_blocks
            if skip_blocks is None
            else _validate_skip_blocks(
                skip_blocks,
                vision_backbone=self._vision_backbone,
            )
        )
        effective_max_enc_dec = (
            self._max_enc_dec_batch_size
            if max_enc_dec_batch_size is None
            else max_enc_dec_batch_size
        )
        effective_compile_mode = (
            self._compile_mode if compile_mode is None else compile_mode
        )

        with self._lock:
            if classes is not None:
                target_classes = _normalize_class_names(classes)
                reusable_buffers = (
                    self._detector_module is not None
                    and target_classes == self._class_names
                    and effective_shared_encoder == self._shared_encoder
                    and (
                        not effective_shared_encoder
                        or effective_generic_prompt == self._generic_prompt
                    )
                )
            elif self._class_names and self._detector_module is not None:
                target_classes = list(self._class_names)
                reusable_buffers = (
                    effective_shared_encoder == self._shared_encoder
                    and (
                        not effective_shared_encoder
                        or effective_generic_prompt == self._generic_prompt
                    )
                )
            else:
                raise ModelInputError(
                    message="Provide `classes` or call set_classes() before "
                    "export_fixed_class_detector().",
                    help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                )

            if reusable_buffers and self._detector_module is not None:
                source_module = self._detector_module
                exported_module = DARTFixedClassModule(
                    vision_backbone=self._vision_backbone,
                    detection_fpn_layer=self._detection_fpn_layer,
                    position_encoding=self._position_encoding,
                    detr_encoder=self._detr_encoder,
                    detr_decoder=self._detr_decoder,
                    query_proj=self._query_proj,
                    scoring_scale=self._scoring_scale,
                    clamp_logits=self._clamp_logits,
                    clamp_max_val=self._clamp_max_val,
                    patch_size=self._patch_size,
                    text_features=source_module.text_features.detach().clone(),
                    text_mask=source_module.text_mask.detach().clone(),
                    scoring_text_proj=source_module.scoring_text_proj.detach().clone(),
                    shared_encoder=effective_shared_encoder,
                    generic_text_features=(
                        source_module.generic_text_features.detach().clone()
                        if source_module.generic_text_features is not None
                        else None
                    ),
                    generic_text_mask=(
                        source_module.generic_text_mask.detach().clone()
                        if source_module.generic_text_mask is not None
                        else None
                    ),
                    skip_blocks=effective_skip_blocks,
                    max_enc_dec_batch_size=effective_max_enc_dec,
                )
                exported_module.eval()
            else:
                exported_module = self._build_fixed_class_module(
                    target_classes,
                    shared_encoder=effective_shared_encoder,
                    generic_prompt=effective_generic_prompt,
                    skip_blocks=effective_skip_blocks,
                    max_enc_dec_batch_size=effective_max_enc_dec,
                )

            if release_source_text_encoder:
                self._drop_text_encoder()

        exported = DARTHF(
            vision_backbone=self._vision_backbone,
            detection_fpn_layer=self._detection_fpn_layer,
            position_encoding=self._position_encoding,
            detr_encoder=self._detr_encoder,
            detr_decoder=self._detr_decoder,
            query_proj=self._query_proj,
            scoring_scale=self._scoring_scale,
            clamp_logits=self._clamp_logits,
            clamp_max_val=self._clamp_max_val,
            patch_size=self._patch_size,
            image_size=self._image_size,
            device=self._device,
            text_encoder=None,
            text_projection=None,
            dot_product_scoring=None,
            tokenizer=None,
            text_max_length=self._text_max_length,
            use_amp=self._use_amp,
            amp_dtype=self._amp_dtype,
            shared_encoder=effective_shared_encoder,
            generic_prompt=effective_generic_prompt,
            skip_blocks=effective_skip_blocks,
            max_enc_dec_batch_size=effective_max_enc_dec,
            compile_mode=effective_compile_mode,
            detector_module=exported_module,
            class_names=target_classes,
        )

        return exported

    def pre_process(
        self,
        images: ImagesInput,
        input_color_format: Optional[ColorFormat] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
        """Resize and normalize one or more images into a batched tensor.

        Args:
            images (ImagesInput): Single image or batch as NumPy array(s),
                PyTorch tensor(s), or PIL image(s).
            input_color_format (Optional[ColorFormat]): Channel order of input
                images (``"bgr"`` or ``"rgb"``). Defaults to ``"bgr"`` for NumPy
                arrays and ``"rgb"`` for PyTorch tensors.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Tuple[torch.Tensor, List[PreProcessingMetadata]]: Batched tensor of
            shape ``(B, 3, image_size, image_size)`` on the target device and
            per-image preprocessing metadata.

        Raises:
            ModelInputError: If ``images`` is empty or has an unsupported shape
                or type.
        """
        if isinstance(images, Image.Image):
            image_list: Sequence[Any] = [images]
        elif isinstance(images, (np.ndarray, torch.Tensor)):
            if images.ndim == 4:
                image_list = list(images)
            elif images.ndim == 3 or (
                isinstance(images, np.ndarray) and images.ndim == 2
            ):
                image_list = [images]
            else:
                raise ModelInputError(
                    message=f"DART expects 3D or 4D image inputs, got {images.ndim}D.",
                    help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                )
        elif isinstance(images, (list, tuple)):
            if not images:
                raise ModelInputError(
                    message="DART received an empty image batch.",
                    help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                )
            image_list = images
        else:
            raise ModelInputError(
                message=f"Unsupported image input type for DART: {type(images).__name__}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        processed_tensors: List[torch.Tensor] = []
        metadata_list: List[PreProcessingMetadata] = []

        for image in image_list:
            image_chw, original_size = _to_chw_rgb_tensor(
                image,
                device=self._device,
                input_color_format=input_color_format,
            )
            normalized = _resize_and_normalize_tensor(
                image_chw,
                image_size=self._image_size,
            )
            processed_tensors.append(normalized)
            metadata_list.append(
                _build_preprocessing_metadata(
                    original_size,
                    image_size=self._image_size,
                )
            )

        batched_pixel_values = torch.stack(processed_tensors, dim=0)

        return batched_pixel_values, metadata_list

    def _get_forward_callable(self) -> Any:
        if self._detector_module is None:
            raise ModelInputError(
                message="DART classes are not set. Call set_classes(classes) or "
                "pass `classes` when loading the model.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        if self._compiled_forward is not None:
            return self._compiled_forward

        if self._compile_mode is not None:
            self._compiled_forward = torch.compile(
                self._detector_module,
                mode=self._compile_mode,
            )
        else:
            self._compiled_forward = self._detector_module

        return self._compiled_forward

    def forward(
        self,
        pre_processed_images: torch.Tensor,
        **kwargs,
    ) -> DARTForwardOutput:
        """Run batched multi-image, multi-class detection forward pass.

        Args:
            pre_processed_images (torch.Tensor): Batched image tensor of shape
                ``(B, 3, image_size, image_size)``.
            **kwargs: Unused additional keyword arguments.

        Returns:
            DARTForwardOutput: Batched raw logits, normalized ``xyxy`` boxes,
            and presence logits.

        Raises:
            ModelInputError: If classes have not been configured yet.
        """
        pixel_values = pre_processed_images.to(device=self._device)
        autocast_ctx = (
            torch.autocast(
                device_type=self._device.type,
                dtype=self._amp_dtype,
                enabled=True,
            )
            if self._use_amp and self._device.type == "cuda"
            else nullcontext()
        )

        with self._lock, torch.inference_mode(), autocast_ctx:
            forward_fn = self._get_forward_callable()
            output = forward_fn(pixel_values)

        return output

    def post_process(
        self,
        model_results: DARTForwardOutput,
        pre_processing_meta: List[PreProcessingMetadata],
        confidence: Confidence = DEFAULT_DART_CONFIDENCE,
        iou_threshold: Optional[float] = DEFAULT_DART_IOU_THRESHOLD,
        class_agnostic_nms: bool = False,
        max_detections: Optional[int] = DEFAULT_DART_MAX_DETECTIONS,
        presence_threshold: float = DEFAULT_DART_PRESENCE_THRESHOLD,
        **kwargs,
    ) -> List[Detections]:
        """Convert batched DART logits and boxes into per-image ``Detections``.

        Args:
            model_results (DARTForwardOutput): Raw outputs from ``forward``.
            pre_processing_meta (List[PreProcessingMetadata]): Per-image sizing
                metadata from ``pre_process``.
            confidence (Confidence): Minimum detection probability threshold
                (or ``"default"``). Defaults to ``0.3``.
            iou_threshold (Optional[float]): IoU threshold for box NMS. Pass
                ``None`` or ``>= 1.0`` to disable NMS. Defaults to ``0.7``.
            class_agnostic_nms (bool): If True, apply NMS across all classes
                instead of per class. Defaults to ``False``.
            max_detections (Optional[int]): Maximum detections retained per
                image (``None`` or ``<= 0`` for uncapped). Defaults to ``300``.
            presence_threshold (float): Optional class-level presence gate;
                classes with ``sigmoid(presence_logit) <= presence_threshold``
                are suppressed. Defaults to ``0.0`` (disabled, exact SAM3 parity).
            **kwargs: Unused additional keyword arguments.

        Returns:
            List[Detections]: One ``Detections`` instance per input image with
            pixel-coordinate ``xyxy``, ``class_id``, and ``confidence`` tensors.
        """
        conf_threshold = _resolve_confidence_threshold(confidence)
        pred_logits = model_results.pred_logits.float()
        pred_boxes = model_results.pred_boxes.float()
        presence_logits = model_results.presence_logits.float()

        presence_probs = presence_logits.sigmoid()  # (B, N, 1)
        probs = pred_logits.sigmoid() * presence_probs  # (B, N, Q)

        if presence_threshold is not None and float(presence_threshold) > 0.0:
            present_mask = presence_probs > float(presence_threshold)
            probs = probs.masked_fill(~present_mask, 0.0)

        results: List[Detections] = []
        device = probs.device

        for image_idx, meta in enumerate(pre_processing_meta):
            image_probs = probs[image_idx]  # (N, Q)
            image_boxes = pred_boxes[image_idx]  # (N, Q, 4)

            keep_mask = image_probs > conf_threshold
            class_ids, query_ids = keep_mask.nonzero(as_tuple=True)

            if class_ids.numel() == 0:
                results.append(self._empty_detections(device=device))
                continue

            scores = image_probs[class_ids, query_ids]
            boxes = image_boxes[class_ids, query_ids]

            orig_h = float(meta.original_size.height)
            orig_w = float(meta.original_size.width)
            scale = torch.tensor(
                [orig_w, orig_h, orig_w, orig_h],
                dtype=torch.float32,
                device=device,
            )
            boxes_xyxy = boxes * scale

            if iou_threshold is not None and float(iou_threshold) < 1.0:
                nms_ids = (
                    torch.zeros_like(class_ids) if class_agnostic_nms else class_ids
                )
                nms_keep = torchvision.ops.batched_nms(
                    boxes_xyxy,
                    scores,
                    nms_ids,
                    float(iou_threshold),
                )
                boxes_xyxy = boxes_xyxy[nms_keep]
                scores = scores[nms_keep]
                class_ids = class_ids[nms_keep]

            sort_order = torch.argsort(scores, descending=True)
            if max_detections is not None and int(max_detections) > 0:
                sort_order = sort_order[: int(max_detections)]

            results.append(
                Detections(
                    xyxy=boxes_xyxy[sort_order].contiguous(),
                    class_id=class_ids[sort_order].to(dtype=torch.int32).contiguous(),
                    confidence=scores[sort_order].contiguous(),
                )
            )

        return results

    def _empty_detections(self, *, device: torch.device) -> Detections:
        empty = Detections(
            xyxy=torch.empty((0, 4), dtype=torch.float32, device=device),
            class_id=torch.empty((0,), dtype=torch.int32, device=device),
            confidence=torch.empty((0,), dtype=torch.float32, device=device),
        )

        return empty
