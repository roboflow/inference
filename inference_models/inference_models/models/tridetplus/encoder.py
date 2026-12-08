"""VideoMAEv2 ViT-B encoder for 16-frame RGB clips."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(768))
        self.v_bias = nn.Parameter(torch.zeros(768))
        self.proj = nn.Linear(768, 768)

    def forward(self, x):
        batch, tokens, width = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.q_bias), self.v_bias))
        qkv = F.linear(x, self.qkv.weight, bias)
        q, k, v = qkv.reshape(batch, tokens, 3, 12, 64).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, width))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.attn = _Attention()
        self.mlp = nn.ModuleDict(
            {"fc1": nn.Linear(768, 3072), "fc2": nn.Linear(3072, 768)}
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class VideoMAEBase(nn.Module):
    """Encode a batch of normalized BCTHW clips into 768-dimensional vectors."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.patch_embed = nn.ModuleDict(
            {"proj": nn.Conv3d(3, 768, (2, 16, 16), stride=(2, 16, 16))}
        )
        self.backbone.blocks = nn.ModuleList([_Block() for _ in range(12)])
        self.backbone.fc_norm = nn.LayerNorm(768, eps=1e-6)
        angles = np.arange(8 * 14 * 14)[:, None] / np.power(
            10000.0, 2 * (np.arange(768) // 2) / 768
        )
        angles[:, ::2] = np.sin(angles[:, ::2])
        angles[:, 1::2] = np.cos(angles[:, 1::2])
        self.register_buffer(
            "positions", torch.from_numpy(angles).float(), persistent=False
        )

    def forward(self, x):
        x = self.backbone.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = x + self.positions.to(x.dtype)
        for block in self.backbone.blocks:
            x = block(x)
        return self.backbone.fc_norm(x.float().mean(dim=1))
