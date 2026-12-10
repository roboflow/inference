import numpy as np
from pycocotools import mask as mask_utils

from inference_server.legacy import translation

IMG = {"type": "base64", "value": "x"}


def make_masks(count, height=37, width=53, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        mask = np.zeros((height, width), dtype=np.uint8)
        y, x = rng.integers(0, height - 8), rng.integers(0, width - 8)
        mask[y : y + rng.integers(1, 8), x : x + rng.integers(1, 8)] = 1
        out.append(mask)
    return out


def encode_rle(mask, as_str=True):
    rle = mask_utils.encode(np.asfortranarray(mask))
    if as_str:
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def track_decode_encode(monkeypatch):
    calls = []
    original_decode_masks = translation._decode_coco_rle_masks
    original_decode = mask_utils.decode
    original_encode = mask_utils.encode

    def wrap(name, fn):
        def inner(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)

        return inner

    monkeypatch.setattr(
        translation,
        "_decode_coco_rle_masks",
        wrap("decode_masks", original_decode_masks),
    )
    monkeypatch.setattr(mask_utils, "decode", wrap("decode", original_decode))
    monkeypatch.setattr(mask_utils, "encode", wrap("encode", original_encode))
    return calls
