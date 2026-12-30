"""Memory-bounded variant of sam3's PostProcessImage for serving.

Upstream `sam3.eval.postprocessors.PostProcessImage` (pinned sam3==0.1.4) has
two serving-hostile behaviors (measured in development/sam3_debug/FINDINGS.md):

1. The `max_dets_per_img` topk runs in `process_results` AFTER every
   above-threshold mask has been interpolated to original resolution and
   (optionally) RLE-encoded, so the cap never bounds peak memory.
2. `_process_masks` interpolates ALL kept masks as one float32 batch
   (k x 1 x H x W); on GPU OOM a try/except silently falls back to CPU and
   materializes that batch in host RAM (+14 GiB observed at k=100 @ 4032²).

This subclass fixes both without modifying the pinned package:

- the detection cap is folded into the boolean `keep` mask inside
  `_process_boxes_and_labels` (applied even when thresholding is disabled),
  so boxes, scores, labels AND masks are truncated to the top
  `max_dets_per_img` detections by score BEFORE interpolation; the parent's
  late topk remains as a no-op safety net;
- mask interpolation + RLE encoding run in fixed-size chunks
  (`INFERENCE_MODELS_SAM3_MASK_PROCESSING_CHUNK_SIZE`, default 8), so neither device ever
  holds the full k x H x W float32 batch, and the GPU->CPU fallback is
  bounded to one chunk.

`keep` stays a boolean mask — the type the parent's code paths expect
(its `consistent=True` handling is version-dependent, so the canonical
type matters). Consequence: capped survivors keep query order; the top-k
SET matches what the parent's late topk would have selected, but not its
score-descending ordering. Callers (the concept adapter) threshold and
NMS order-independently.
"""

import threading
from typing import Optional

import torch
from pycocotools import mask as mask_util
from sam3.eval.postprocessors import PostProcessImage
from sam3.model import box_ops
from sam3.model.data_misc import interpolate
from sam3.train.masks_ops import robust_rle_encode

from inference_models.configuration import (
    INFERENCE_MODELS_SAM3_MASK_PROCESSING_CHUNK_SIZE,
)

# largest float32 x with sigmoid(x) <= 0.5: exhaustive on torch 2.6.0+cu124, sm_89
_CUDA_FLOAT32_SIGMOID_HALF_LOGIT = 8.26295760703033e-08
_SIGMOID_CUTOFF_HOLDS = {}
_SIGMOID_CUTOFF_LOCK = threading.Lock()
# nonzero's index output must stay below upstream's N x (HW + 1) bool matrix
_NONZERO_BYTES_PER_CHANGE = 24


def _check_sigmoid_cutoff(device: torch.device) -> bool:
    span = 4096
    cutoff = torch.tensor(_CUDA_FLOAT32_SIGMOID_HALF_LOGIT)
    cutoff_bits = cutoff.view(torch.int32).item()
    generator = torch.Generator().manual_seed(0)
    bits = torch.cat(
        [
            torch.arange(cutoff_bits - span, cutoff_bits + span + 1),
            torch.arange(0, 2 * span + 1),
            torch.arange(-(2**31), -(2**31) + 2 * span + 1),
            torch.randint(-(2**31), 2**31, (512,), generator=generator),
        ]
    ).to(torch.int32)
    specials = torch.tensor([float("inf"), float("-inf"), float("nan")])
    logits = torch.cat([bits.view(torch.float32), specials]).to(device)
    return torch.equal(
        logits.sigmoid() > 0.5, logits > _CUDA_FLOAT32_SIGMOID_HALF_LOGIT
    )


def _sigmoid_cutoff_holds(device: torch.device) -> bool:
    if torch.compiler.is_compiling():
        return False
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
    with _SIGMOID_CUTOFF_LOCK:
        holds = _SIGMOID_CUTOFF_HOLDS.get(device)
        if holds is None:
            try:
                holds = _check_sigmoid_cutoff(device)
            except Exception:
                holds = False
            _SIGMOID_CUTOFF_HOLDS[device] = holds
    return holds


def _binarize_logits(logits: torch.Tensor) -> torch.Tensor:
    if (
        logits.is_cuda
        and logits.dtype == torch.float32
        and _sigmoid_cutoff_holds(logits.device)
    ):
        return logits > _CUDA_FLOAT32_SIGMOID_HALF_LOGIT
    return logits.sigmoid() > 0.5


def _too_many_changes(changes: torch.Tensor, budget_bytes: int) -> bool:
    flat = changes.view(-1)
    whole = flat.numel() // 8 * 8
    words = torch.count_nonzero(flat[:whole].view(torch.int64))
    upper_bound = int(words * 8 + torch.count_nonzero(flat[whole:]))
    if upper_bound * _NONZERO_BYTES_PER_CHANGE <= budget_bytes:
        return False
    count = int(torch.count_nonzero(changes))
    return count * _NONZERO_BYTES_PER_CHANGE > budget_bytes


def _rle_encode_cuda(masks: torch.Tensor) -> Optional[list]:
    if masks.numel() == 0:
        return []
    n, h, w = masks.shape
    stride = h * w + 1
    changes = torch.empty(masks.shape, dtype=torch.bool, device=masks.device)
    torch.ne(masks[:, 1:], masks[:, :-1], out=changes[:, 1:])
    torch.ne(masks[:, 0, 1:], masks[:, -1, :-1], out=changes[:, 0, 1:])
    changes[:, 0, 0] = masks[:, 0, 0]
    if _too_many_changes(changes, n * stride):
        return None
    index, y, x = changes.nonzero(as_tuple=True)
    end_keys = torch.arange(1, n + 1, device=masks.device) * stride - 1
    keys = torch.cat([index * stride + x * h + y, end_keys]).sort().values
    positions = keys % stride
    previous = positions.roll(1)
    previous.masked_fill_(previous == stride - 1, 0)
    ends = torch.searchsorted(keys, end_keys, right=True)
    host = torch.cat([ends, positions - previous]).tolist()
    rles = []
    begin = n
    for end in host[:n]:
        rle = mask_util.frPyObjects(
            {"counts": host[begin : n + end], "size": [h, w]}, h, w
        )
        rle["counts"] = rle["counts"].decode("utf-8")
        rles.append(rle)
        begin = n + end
    return rles


def _rle_encode(masks: torch.Tensor) -> list:
    assert masks.ndim == 3, "Mask must be of shape (N, H, W)"
    assert masks.dtype == torch.bool, "Mask must have dtype=torch.bool"
    rles = None
    if masks.is_cuda:
        try:
            rles = _rle_encode_cuda(masks)
        except RuntimeError:
            pass
    if rles is None:
        rles = robust_rle_encode(masks)
    return rles


class ChunkedPostProcessImage(PostProcessImage):

    def __init__(
        self,
        *args,
        mask_chunk_size: int = INFERENCE_MODELS_SAM3_MASK_PROCESSING_CHUNK_SIZE,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._mask_chunk_size = max(1, int(mask_chunk_size))

    def _process_boxes_and_labels(
        self, target_sizes, forced_labels, out_bbox, out_probs
    ):
        # Mirrors the parent implementation; the only addition is folding
        # max_dets_per_img into `keep` so the cap applies before masks are
        # interpolated.
        if out_bbox is None:
            return None, None, None, None
        assert len(out_probs) == len(target_sizes)
        if self.to_cpu:
            out_probs = out_probs.cpu()
        scores, labels = out_probs.max(-1)
        if forced_labels is None:
            labels = torch.ones_like(labels)
        else:
            labels = forced_labels[:, None].expand_as(labels)

        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]
        if self.to_cpu:
            boxes = boxes.cpu()

        keep = None
        if self.detection_threshold > 0 or self.max_dets_per_img > 0:
            if self.detection_threshold > 0:
                keep = scores > self.detection_threshold
            else:
                # cap requested with thresholding disabled: every query is a
                # candidate, the top-k fold below still bounds the pipeline
                keep = torch.ones_like(scores, dtype=torch.bool)
            if self.max_dets_per_img > 0:
                # keep stays a boolean mask — the type the parent's own code
                # paths expect — so the top-k SELECTION is folded back into it;
                # capped survivors therefore retain query order (the top-k SET
                # is unchanged, and the parent's late topk only fires on
                # len > max_dets, i.e. never after this fold)
                for i in range(len(keep)):
                    kept_indices = keep[i].nonzero(as_tuple=False).squeeze(1)
                    if kept_indices.numel() > self.max_dets_per_img:
                        top = torch.topk(
                            scores[i][kept_indices], self.max_dets_per_img
                        ).indices
                        capped = torch.zeros_like(keep[i])
                        capped[kept_indices[top]] = True
                        keep[i] = capped
            assert len(keep) == len(boxes) == len(scores) == len(labels)
            boxes = [b[k.to(b.device)] for b, k in zip(boxes, keep)]
            scores = [s[k.to(s.device)] for s, k in zip(scores, keep)]
            labels = [l[k.to(l.device)] for l, k in zip(labels, keep)]

        return boxes, scores, labels, keep

    def _process_masks(self, target_sizes, pred_masks, consistent=True, keep=None):
        if pred_masks is None or consistent:
            # the consistent branch rejects RLE upstream and interpolates a
            # single uniform batch; leave it to the parent
            return super()._process_masks(
                target_sizes, pred_masks, consistent=consistent, keep=keep
            )
        if self.always_interpolate_masks_on_gpu:
            gpu_device = target_sizes.device
            assert gpu_device.type == "cuda"
            pred_masks = pred_masks.to(device=gpu_device)

        out_masks = [None] * len(pred_masks)
        assert keep is None or len(keep) == len(pred_masks)
        for i, mask in enumerate(pred_masks):
            h, w = target_sizes[i]
            if keep is not None:
                # keep is built on CPU when to_cpu=True while pred_masks may
                # be on CUDA — align explicitly, as the boxes/scores/labels
                # slicing does
                mask = mask[keep[i].to(mask.device)]
            pieces = []
            for start in range(0, mask.shape[0], self._mask_chunk_size):
                chunk = mask[start : start + self._mask_chunk_size]
                try:
                    interpolated = _binarize_logits(
                        interpolate(
                            chunk.unsqueeze(1),
                            (h, w),
                            mode="bilinear",
                            align_corners=False,
                        )
                    )
                except Exception:
                    chunk_cpu = chunk.cpu()
                    interpolated = (
                        interpolate(
                            chunk_cpu.unsqueeze(1),
                            (h, w),
                            mode="bilinear",
                            align_corners=False,
                        ).sigmoid()
                        > 0.5
                    )
                    interpolated = interpolated.to(chunk.device)
                if self.convert_mask_to_rle:
                    pieces.extend(_rle_encode(interpolated.squeeze(1)))
                else:
                    pieces.append(interpolated.cpu() if self.to_cpu else interpolated)
                del interpolated
            if self.convert_mask_to_rle:
                out_masks[i] = pieces
            else:
                if pieces:
                    out_masks[i] = torch.cat(pieces, dim=0)
                else:
                    empty = mask.new_zeros((0, 1, int(h), int(w)), dtype=torch.bool)
                    out_masks[i] = empty.cpu() if self.to_cpu else empty
        return out_masks
