import torch
from roboflow_workflows.v2.blocks.geometry import overlap


def test_sparse_iou_counts_foreground_even_with_holes_and_empty_masks():
    masks = torch.zeros((5, 256, 512), dtype=torch.bool)
    masks[0, :20, :40] = True
    masks[1, 10:30, :40] = True
    masks[1, 10:15, 5:15] = False
    masks[2, -10:, -30:] = True
    masks[3] = masks[0]
    masks = masks[:, :, ::2]
    actual = overlap._sparse_cpu_iou(masks)
    flat = masks.flatten(1).float()
    intersection = flat @ flat.T
    area = flat.sum(1)
    expected = intersection / (area[:, None] + area - intersection).clamp(min=1)
    assert torch.equal(actual, expected)


def test_chunked_growth_keeps_order_and_rechecks_after_union(monkeypatch):
    masks = torch.zeros((4, 1, 8), dtype=torch.bool)
    masks[0, :, :4] = True
    masks[1, :, 1:5] = True
    masks[2, :, 3:7] = True
    masks[3] = masks[1]
    before = masks.clone()
    monkeypatch.setattr(overlap, "CHUNK_ELEMENTS", 8)
    assert overlap._grow_mask_group(masks, 0, [1, 2, 3], 0.25) == [3, 1, 2]
    assert torch.equal(masks, before)
