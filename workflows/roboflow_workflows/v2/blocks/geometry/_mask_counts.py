"""Exact foreground-pixel counts of ``(N, H, W)`` mask stacks at bounded memory.

A torch reduction casts its whole input to the result type first. Summing an
``(N, H, W)`` bool stack as int64 allocates 8 bytes per mask pixel on the CPU;
``torch.count_nonzero(..., dim=...)`` does the same. These helpers sum blocks
of at most 255 pixels along the reduced axis as uint8, so only one block is
cast at a time (1 byte per pixel of the block)::

    counts = 0 (int64)
    for block of <= 255 slices along dim:
        counts += (block != 0).sum(dim, dtype=uint8)   # cannot overflow

Non-bool masks count nonzero values, so a 0/255 uint8 mask counts 1 per pixel.
"""

import torch

COUNT_BLOCK = 255


def mask_pixel_counts(masks: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Count foreground pixels of ``(N, H, W)`` masks along one spatial axis.

    Args:
        masks: ``(N, H, W)`` masks of any dtype, on any device.
        dim: ``1`` gives per-column counts ``(N, W)``; ``2`` gives per-row
            counts ``(N, H)``.

    Returns:
        int64 counts on the masks' device.
    """
    length = masks.shape[dim]
    shape = masks.shape[:dim] + masks.shape[dim + 1 :]
    counts = torch.zeros(shape, dtype=torch.int64, device=masks.device)
    for start in range(0, length, COUNT_BLOCK):
        block = masks.narrow(dim, start, min(COUNT_BLOCK, length - start))
        if block.dtype != torch.bool:
            block = block != 0
        counts += block.sum(dim=dim, dtype=torch.uint8)

    return counts


def mask_areas(masks: torch.Tensor) -> torch.Tensor:
    """Count foreground pixels of each mask in an ``(N, H, W)`` stack.

    Args:
        masks: ``(N, H, W)`` masks of any dtype, on any device.

    Returns:
        ``(N,)`` int64 counts on the masks' device.
    """
    per_row = mask_pixel_counts(masks, dim=2)
    areas = per_row.sum(dim=1)

    return areas
