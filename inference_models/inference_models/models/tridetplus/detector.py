"""Inference layers for the multilabel SGP and Trident boundary heads."""

import torch
from torch import nn
from torch.nn import functional as F


class _ChannelNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, 512, 1))
        self.bias = nn.Parameter(torch.zeros(1, 512, 1))

    def forward(self, x):
        centered = x - x.mean(dim=1, keepdim=True)
        return (
            centered
            / (centered.square().mean(dim=1, keepdim=True) + 1e-5).sqrt()
            * self.weight
            + self.bias
        )


class _Scale(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(shape))

    def forward(self, x):
        return x * self.scale


class _SGP(nn.Module):
    def __init__(self, *, downsample, k):
        super().__init__()
        self.downsample = nn.MaxPool1d(3, 2, 1) if downsample else nn.Identity()
        self.ln = _ChannelNorm()
        self.gn = nn.GroupNorm(16, 512)
        for name in ("psi", "fc", "convw", "global_fc"):
            setattr(self, name, nn.Conv1d(512, 512, 1, groups=512))
        kernel = round(2 * k) | 1
        self.convkw = nn.Conv1d(512, 512, kernel, padding=kernel // 2, groups=512)
        self.drop_path_out = _Scale((1, 512, 1)) if downsample else nn.Identity()
        self.drop_path_mlp = _Scale((1, 512, 1)) if downsample else nn.Identity()
        self.mlp = nn.Sequential(
            nn.Conv1d(512, 768, 1), nn.GELU(), nn.Conv1d(768, 512, 1)
        )

    def forward(self, x, mask):
        x = self.downsample(x)
        mask = F.interpolate(mask.float(), size=x.shape[-1], mode="nearest").bool()
        y = self.ln(x)
        global_gate = self.global_fc(y.mean(dim=-1, keepdim=True)).relu()
        y = (
            self.fc(y) * global_gate
            + (self.convw(y) + self.convkw(y)) * self.psi(y)
            + y
        )
        x = x * mask + self.drop_path_out(y)
        return x + self.drop_path_mlp(self.mlp(self.gn(x))), mask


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
            [_Conv(512, 512, bias=False) for _ in range(layers - 1)]
        )
        self.norm = nn.ModuleList([_ChannelNorm() for _ in self.head])
        if levels:
            self.offset_head = _Conv(512, outputs, bias=True)
            self.scale = nn.ModuleList([_Scale(()) for _ in range(levels)])
        else:
            self.cls_head = _Conv(512, outputs, bias=True)

    def forward(self, x, mask, level):
        for conv, norm in zip(self.head, self.norm):
            x = norm(conv(x, mask)).relu()
        if hasattr(self, "scale"):
            return self.scale[level](self.offset_head(x, mask)).relu()
        return self.cls_head(x, mask)


class TemporalDetector(nn.Module):
    """Predict scored segments in feature-grid coordinates from one feature sequence."""

    def __init__(self, classes, config):
        super().__init__()
        self.config = config
        levels = config["levels"]
        self.backbone = nn.Module()
        self.backbone.embd = nn.ModuleList(
            [_Conv(768, 512, bias=False), _Conv(512, 512, bias=False)]
        )
        self.backbone.embd_norm = nn.ModuleList([_ChannelNorm(), _ChannelNorm()])
        self.backbone.stem = nn.ModuleList(
            [_SGP(downsample=False, k=config["k"]) for _ in range(2)]
        )
        self.backbone.branch = nn.ModuleList(
            [_SGP(downsample=True, k=config["k"]) for _ in range(levels - 1)]
        )
        self.neck = nn.Module()
        self.neck.fpn_norms = nn.ModuleList([_ChannelNorm() for _ in range(levels)])
        self.cls_head = _Head(classes, layers=config["head_layers"])
        self.start_head = _Head(classes, layers=config["head_layers"])
        self.end_head = _Head(classes, layers=config["head_layers"])
        self.reg_head = _Head(
            2 * classes * (config["bins"] + 1),
            layers=config["head_layers"],
            levels=levels,
        )

    def forward(self, features):
        length = len(features)
        multiple = 2 ** len(self.backbone.branch)
        padded = max(
            self.config["pad_to"], (length + multiple - 1) // multiple * multiple
        )
        x = F.pad(features.T.unsqueeze(0), (0, padded - length))
        mask = (torch.arange(padded, device=x.device) < length)[None, None]
        for conv, norm in zip(self.backbone.embd, self.backbone.embd_norm):
            x = norm(conv(x, mask)).relu()
        for stem in self.backbone.stem:
            x, mask = stem(x, mask)

        segments, scores, labels = [], [], []
        for level, norm in enumerate(self.neck.fpn_norms):
            if level:
                x, mask = self.backbone.branch[level - 1](x, mask)
            y = norm(x)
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
            reg = self.reg_head(y, mask, level)[0].T.reshape(
                len(logits), 2, logits.shape[1], widths
            )
            offsets = reg[points, :, classes]
            left = F.pad(self.start_head(y, mask, level)[0], (bins, 0)).unfold(
                1, widths, 1
            )
            right = F.pad(self.end_head(y, mask, level)[0], (0, bins)).unfold(
                1, widths, 1
            )
            grid = torch.arange(widths, device=x.device, dtype=x.dtype)
            start = (left[classes, points] + offsets[:, 0]).softmax(-1) @ grid.flip(0)
            end = (right[classes, points] + offsets[:, 1]).softmax(-1) @ grid
            bounds = torch.stack((points - start, points + end), dim=1) * (2**level)
            keep = bounds[:, 1] - bounds[:, 0] > self.config["min_duration"]
            segments.append(bounds[keep])
            scores.append(prob[:count][keep])
            labels.append(classes[keep])

        return tuple(
            torch.cat(values).cpu().numpy() for values in (segments, scores, labels)
        )
