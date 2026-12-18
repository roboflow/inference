"""Temporal pyramid and Gaussian boundary scoring for whole-video detection."""

import torch
from torch import nn
from torch.nn import functional as F

_WIDTH = 768


class _ChannelNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, _WIDTH, 1))
        self.bias = nn.Parameter(torch.zeros(1, _WIDTH, 1))

    def forward(self, x, mask):
        centered = x - x.mean(dim=1, keepdim=True)
        output = (
            centered
            / (centered.square().mean(dim=1, keepdim=True) + 1e-5).sqrt()
            * self.weight
            + self.bias
        )
        # A learned bias at an invalid position can enter the next temporal convolution.
        return output * mask


class _Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return x * self.scale


class _MaskedGroupNorm(nn.GroupNorm):
    """Compute group statistics over valid positions in each video."""

    def forward(self, x, mask):
        groups = x.float().unflatten(1, (self.num_groups, -1))
        invalid = ~mask.unsqueeze(2)
        count = mask.sum(-1, keepdim=True).unsqueeze(2).clamp_min(1) * groups.size(2)
        mean = groups.masked_fill(invalid, 0).sum((2, 3), keepdim=True) / count
        centered = (groups - mean).masked_fill(invalid, 0)
        variance = centered.square().sum((2, 3), keepdim=True) / count
        normalized = (centered * torch.rsqrt(variance + self.eps)).reshape_as(x)
        affine = normalized * self.weight[:, None] + self.bias[:, None]
        return affine.to(x.dtype).masked_fill(~mask, 0)


class _MLPBlock(nn.Module):
    def __init__(self, *, downsample):
        super().__init__()
        self.pool = nn.MaxPool1d(3, 2, 1) if downsample else None
        self.norm = _MaskedGroupNorm(16, _WIDTH)
        self.mlp = nn.Sequential(
            nn.Conv1d(_WIDTH, _WIDTH, 1), nn.GELU(), nn.Conv1d(_WIDTH, _WIDTH, 1)
        )

    def forward(self, x, mask):
        if self.pool is not None:
            x = self.pool(x)
            mask = mask[:, :, ::2]
        x = x * mask
        update = self.mlp(self.norm(x, mask)).masked_fill(~mask, 0)
        return x + update, mask


def _decode_offsets(raw, left, right):
    """Combine each candidate's Gaussian with its class-specific boundary scores."""
    center, precision = F.softplus(raw.float()).chunk(2, dim=-1)
    steps = torch.arange(left.shape[-1], device=raw.device, dtype=torch.float32)
    distances = torch.stack((steps.flip(0), steps))
    scores = torch.stack((left, right), dim=-2)
    logits = (
        scores - precision.unsqueeze(-1) * (distances - center.unsqueeze(-1)).square()
    )
    offsets = (logits.softmax(dim=-1) * distances).sum(dim=-1)
    return offsets


class _Conv(nn.Module):
    def __init__(self, inputs, outputs, *, bias):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, 3, padding=1, bias=bias)

    def forward(self, x, mask):
        return self.conv(x) * mask


class _Head(nn.Module):
    def __init__(self, outputs, *, layers, levels=0):
        super().__init__()
        self.head = nn.ModuleList(
            [_Conv(_WIDTH, _WIDTH, bias=False) for _ in range(layers - 1)]
        )
        self.norm = nn.ModuleList([_ChannelNorm() for _ in self.head])
        if levels:
            self.projection = nn.Conv1d(_WIDTH, 4 * outputs, 3, padding=1)
            self.scale = nn.ModuleList([_Scale() for _ in range(levels)])
        else:
            self.cls_head = _Conv(_WIDTH, outputs, bias=True)

    def forward(self, x, mask, level):
        for conv, norm in zip(self.head, self.norm):
            x = norm(conv(x, mask), mask).relu()
        if hasattr(self, "scale"):
            raw = self.scale[level](self.projection(x))
            output = raw.unflatten(1, (4, -1)).permute(0, 3, 2, 1)
        else:
            output = self.cls_head(x, mask)

        return output


class TemporalDetector(nn.Module):
    """Predict scored segments in feature-grid coordinates from one feature sequence."""

    def __init__(self, classes, config):
        super().__init__()
        self.config = config
        levels = config["levels"]
        self.backbone = nn.Module()
        self.backbone.embd = nn.ModuleList(
            [_Conv(_WIDTH, _WIDTH, bias=False) for _ in range(2)]
        )
        self.backbone.embd_norm = nn.ModuleList([_ChannelNorm(), _ChannelNorm()])
        self.backbone.stem = nn.ModuleList(
            [_MLPBlock(downsample=False) for _ in range(2)]
        )
        self.backbone.branch = nn.ModuleList(
            [_MLPBlock(downsample=True) for _ in range(levels - 1)]
        )
        self.neck = nn.Module()
        self.neck.fpn_norms = nn.ModuleList([_ChannelNorm() for _ in range(levels)])
        self.cls_head = _Head(classes, layers=config["head_layers"])
        self.start_head = _Head(classes, layers=config["head_layers"])
        self.end_head = _Head(classes, layers=config["head_layers"])
        self.reg_head = _Head(
            classes,
            layers=config["head_layers"],
            levels=levels,
        )

    def forward(self, features):
        """Decode one video's embeddings on the temporal pyramid.

        Args:
            features (torch.Tensor): Window embeddings in chronological order.

        Returns:
            tuple: Segment bounds in window coordinates, confidence scores, and class IDs.
        """
        length = len(features)
        multiple = 2 ** len(self.backbone.branch)
        padded = length + (-length % multiple)
        x = F.pad(features.T.unsqueeze(0), (0, padded - length))
        mask = (torch.arange(padded, device=x.device) < length)[None, None]
        for conv, norm in zip(self.backbone.embd, self.backbone.embd_norm):
            x = norm(conv(x, mask), mask).relu()
        for stem in self.backbone.stem:
            x, mask = stem(x, mask)

        segments, scores, labels = [], [], []
        for level, norm in enumerate(self.neck.fpn_norms):
            if level:
                x, mask = self.backbone.branch[level - 1](x, mask)
            y = norm(x, mask)
            logits = self.cls_head(y, mask, level)[0].T
            probs = (logits.sigmoid() * mask.flatten()[:, None]).flatten()
            selected = (probs > self.config["pre_nms_threshold"]).nonzero().flatten()
            prob, order = probs[selected].sort(descending=True)
            count = min(len(order), self.config["pre_nms_topk"])
            indices = selected[order[:count]]
            points = indices // logits.shape[1]
            classes = indices % logits.shape[1]
            bins = self.config["bins"]
            widths = bins + 1
            raw = self.reg_head(y, mask, level)[0, points, classes]
            left = F.pad(self.start_head(y, mask, level)[0], (bins, 0)).unfold(
                1, widths, 1
            )
            right = F.pad(self.end_head(y, mask, level)[0], (0, bins)).unfold(
                1, widths, 1
            )
            start, end = _decode_offsets(
                raw, left[classes, points], right[classes, points]
            ).unbind(-1)
            bounds = torch.stack((points - start, points + end), dim=1) * (2**level)
            keep = bounds[:, 1] - bounds[:, 0] > self.config["min_duration"]
            segments.append(bounds[keep])
            scores.append(prob[:count][keep])
            labels.append(classes[keep])

        return tuple(
            torch.cat(values).cpu().numpy() for values in (segments, scores, labels)
        )
