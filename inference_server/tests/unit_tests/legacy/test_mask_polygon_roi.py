import tracemalloc
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytest
from inference_models.models.base.types import InstancesRLEMasks
from pycocotools import mask as mask_utils

from inference_server.legacy import translation
from inference_server.legacy.translation import (
    _rle_masks_to_polygons,
    masks2multipoly,
    masks2poly,
)


def _oracle_masks2poly(masks: np.ndarray) -> List[np.ndarray]:
    segments = []
    for mask in masks:
        binary_mask = _oracle_as_binary_uint8(mask)
        if not np.any(binary_mask):
            segments.append(np.zeros((0, 2), dtype=np.float32))
            continue
        segments.append(_oracle_mask2poly(binary_mask))
    return segments


def _oracle_masks2multipoly(masks: np.ndarray) -> List[List[np.ndarray]]:
    segments = []
    for mask in masks:
        binary_mask = _oracle_as_binary_uint8(mask)
        if not np.any(binary_mask):
            segments.append([np.zeros((0, 2), dtype=np.float32)])
            continue
        segments.append(_oracle_mask2multipoly(binary_mask))
    return segments


def _oracle_mask2poly(mask: np.ndarray) -> np.ndarray:
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if contours:
        contours = np.array(
            contours[np.array([len(x) for x in contours]).argmax()]
        ).reshape(-1, 2)
    else:
        contours = np.zeros((0, 2))
    return contours.astype("float32")


def _oracle_mask2multipoly(mask: np.ndarray) -> List[np.ndarray]:
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if contours:
        return [contour.reshape(-1, 2).astype("float32") for contour in contours]
    return [np.zeros((0, 2)).astype("float32")]


def _oracle_as_binary_uint8(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == np.bool_:
        binary_mask = mask
        if not binary_mask.flags.c_contiguous:
            binary_mask = np.ascontiguousarray(binary_mask)
        return binary_mask.view(np.uint8)
    if mask.dtype == np.uint8:
        return mask if mask.flags.c_contiguous else np.ascontiguousarray(mask)
    binary_mask = mask > 0
    if not binary_mask.flags.c_contiguous:
        binary_mask = np.ascontiguousarray(binary_mask)
    return binary_mask.view(np.uint8)


def _oracle_rle_masks_to_polygons(masks: Any) -> List[np.ndarray]:
    height, width = masks.image_size
    segments = []
    for counts in masks.masks:
        decoded = np.ascontiguousarray(
            mask_utils.decode({"size": [height, width], "counts": counts})
        )
        if not np.any(decoded):
            segments.append(np.zeros((0, 2), dtype=np.float32))
        else:
            segments.append(_oracle_mask2poly(decoded))
    return segments


def _assert_same_polygons(actual: List[np.ndarray], expected: List[np.ndarray]):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        assert np.array_equal(got, want)


def _assert_same_multipolygons(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        _assert_same_polygons(got, want)


def _named_masks(height: int, width: int) -> Dict[str, np.ndarray]:
    def blank():
        return np.zeros((height, width), dtype=np.uint8)

    cases = {"empty": blank(), "full": np.ones((height, width), dtype=np.uint8)}
    for name, (y, x) in {
        "px_top_left": (0, 0),
        "px_top_right": (0, width - 1),
        "px_bottom_left": (height - 1, 0),
        "px_bottom_right": (height - 1, width - 1),
        "px_center": (height // 2, width // 2),
        "px_top_mid": (0, width // 2),
        "px_left_mid": (height // 2, 0),
    }.items():
        cases[name] = blank()
        cases[name][y, x] = 1
    for row in {0, height // 2, height - 1}:
        cases[f"hline_full_{row}"] = blank()
        cases[f"hline_full_{row}"][row, :] = 1
        stop = max(width // 4 + 1, width - 2)
        cases[f"hline_part_{row}"] = blank()
        cases[f"hline_part_{row}"][row, width // 4 : stop] = 1
    for col in {0, width // 2, width - 1}:
        cases[f"vline_full_{col}"] = blank()
        cases[f"vline_full_{col}"][:, col] = 1
        stop = max(height // 3 + 1, height - 1)
        cases[f"vline_part_{col}"] = blank()
        cases[f"vline_part_{col}"][height // 3 : stop, col] = 1
    diagonal = min(height, width)
    cases["diag"] = blank()
    cases["diag"][np.arange(diagonal), np.arange(diagonal)] = 1
    cases["anti_diag"] = blank()
    cases["anti_diag"][np.arange(diagonal), width - 1 - np.arange(diagonal)] = 1
    cases["checkerboard"] = (np.indices((height, width)).sum(axis=0) % 2).astype(
        np.uint8
    )
    cases["border_frame"] = blank()
    cases["border_frame"][[0, -1], :] = 1
    cases["border_frame"][:, [0, -1]] = 1
    cases["corners_only"] = blank()
    cases["corners_only"][[0, 0, -1, -1], [0, -1, 0, -1]] = 1
    if height >= 12 and width >= 12:
        cases["diag_pair"] = blank()
        cases["diag_pair"][5, 5] = 1
        cases["diag_pair"][6, 6] = 1
        cases["diag_pair"][4, 7] = 1
        ring = blank()
        ring[2:11, 2:11] = 1
        ring[4:9, 4:9] = 0
        cases["ring"] = ring.copy()
        ring[6, 6] = 1
        cases["ring_with_island"] = ring
        cases["tie_left_right"] = blank()
        cases["tie_left_right"][3:6, 1:4] = 1
        cases["tie_left_right"][3:6, width - 4 : width - 1] = 1
        cases["tie_top_bottom"] = blank()
        cases["tie_top_bottom"][1:4, 4:8] = 1
        cases["tie_top_bottom"][height - 4 : height - 1, 4:8] = 1
        cases["tie_staggered"] = blank()
        cases["tie_staggered"][6:9, 1:5] = 1
        cases["tie_staggered"][2:5, width - 5 : width - 1] = 1
        cases["tie_on_borders"] = blank()
        cases["tie_on_borders"][0:3, 0:3] = 1
        cases["tie_on_borders"][height - 3 :, width - 3 :] = 1
        cases["l_corners"] = blank()
        cases["l_corners"][0, 0:5] = 1
        cases["l_corners"][0:5, 0] = 1
        cases["l_corners"][height - 1, width - 5 :] = 1
        cases["l_corners"][height - 5 :, width - 1] = 1
    return cases


def _random_mask(rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    height = int(rng.integers(1, 90))
    width = int(rng.integers(1, 90))
    kind = int(rng.integers(0, 5))
    if kind == 0:
        noise = (rng.random((height, width)) < rng.uniform(0.01, 0.7)).astype(np.uint8)
        return noise, kind
    if kind == 1:
        block = int(rng.integers(2, 9))
        coarse = rng.random((height // block + 1, width // block + 1)) < 0.45
        fine = np.kron(coarse, np.ones((block, block), dtype=bool))
        return fine[:height, :width].astype(np.uint8), kind
    mask = np.zeros((height, width), dtype=np.uint8)
    for _ in range(int(rng.integers(1, 6))):
        y0, x0 = int(rng.integers(0, height)), int(rng.integers(0, width))
        y1 = int(rng.integers(y0, height)) + 1
        x1 = int(rng.integers(x0, width)) + 1
        mask[y0:y1, x0:x1] = 1
        if kind == 3 and y1 - y0 > 2 and x1 - x0 > 2:
            mask[y0 + 1 : y1 - 1, x0 + 1 : x1 - 1] = 0
            if y1 - y0 > 4 and x1 - x0 > 4:
                mask[(y0 + y1) // 2, (x0 + x1) // 2] = 1
    if kind == 4:
        mask &= (rng.random((height, width)) < 0.8).astype(np.uint8)
    return mask, kind


def _all_cases() -> Tuple[List[np.ndarray], List[int]]:
    masks = []
    forced = []
    for height, width in [
        (1, 1),
        (1, 7),
        (7, 1),
        (2, 3),
        (3, 2),
        (13, 12),
        (31, 47),
        (64, 64),
        (101, 77),
    ]:
        named = list(_named_masks(height, width).values())
        if (height, width) in [(1, 7), (7, 1), (13, 12)]:
            forced.extend(range(len(masks), len(masks) + len(named)))
        masks.extend(named)
    rng = np.random.default_rng(20261207)
    per_kind = {}
    for _ in range(400):
        mask, kind = _random_mask(rng)
        if len(per_kind.setdefault(kind, [])) < 8:
            per_kind[kind].append(len(masks))
        masks.append(mask)
    forced.extend(i for indexes in per_kind.values() for i in indexes)
    return masks, forced


ALL_CASES, FORCED_DECODE_CASES = _all_cases()


def _rle_masks(mask: np.ndarray, as_str: bool) -> InstancesRLEMasks:
    counts = mask_utils.encode(np.asfortranarray(mask))["counts"]
    if as_str:
        counts = counts.decode("ascii")
    return InstancesRLEMasks(image_size=mask.shape, masks=[counts])


def _force_rle_decode_path(monkeypatch, decode_path):
    if decode_path == "roi_decode":
        monkeypatch.setattr(translation, "_RLE_ROI_DECODE_MIN_PIXELS_PER_CHAR", 0)
        monkeypatch.setattr(
            translation, "_RLE_ROI_DECODE_MAX_WIDTH_SHARE", 1.0, raising=False
        )
    elif decode_path == "full_frame":
        monkeypatch.setattr(translation, "_RLE_ROI_DECODE_MIN_PIXELS_PER_CHAR", 2**62)


@pytest.fixture(params=["roi_decode", "full_frame", "default"])
def rle_decode_path(request, monkeypatch):
    _force_rle_decode_path(monkeypatch, request.param)


@pytest.mark.parametrize("index", range(len(ALL_CASES)))
def test_dense_polygons_match_full_frame_contours(index):
    masks = ALL_CASES[index][None]

    _assert_same_polygons(masks2poly(masks), _oracle_masks2poly(masks))
    _assert_same_multipolygons(masks2multipoly(masks), _oracle_masks2multipoly(masks))


@pytest.mark.parametrize("as_str", [True, False])
@pytest.mark.parametrize("index", range(len(ALL_CASES)))
def test_rle_polygons_match_full_frame_contours(index, as_str):
    masks = _rle_masks(ALL_CASES[index], as_str)

    _assert_same_polygons(
        _rle_masks_to_polygons(masks), _oracle_rle_masks_to_polygons(masks)
    )


@pytest.mark.parametrize("as_str", [True, False])
@pytest.mark.parametrize("index", FORCED_DECODE_CASES)
@pytest.mark.parametrize("decode_path", ["roi_decode", "full_frame"])
def test_rle_polygons_match_full_frame_contours_on_forced_decode_path(
    index, as_str, decode_path, monkeypatch
):
    _force_rle_decode_path(monkeypatch, decode_path)
    masks = _rle_masks(ALL_CASES[index], as_str)

    _assert_same_polygons(
        _rle_masks_to_polygons(masks), _oracle_rle_masks_to_polygons(masks)
    )


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize(
    "convert",
    [
        lambda m: m.astype(bool),
        lambda m: m,
        lambda m: m * np.uint8(255),
        lambda m: m.astype(np.float32) * 0.7,
        lambda m: m.astype(np.float64) - 0.5,
    ],
)
def test_dense_batch_inputs_match_full_frame_contours(convert, order):
    stacked = np.asarray(
        convert(np.stack(list(_named_masks(31, 47).values()))), order=order
    )

    _assert_same_polygons(masks2poly(stacked), _oracle_masks2poly(stacked))
    _assert_same_multipolygons(
        masks2multipoly(stacked), _oracle_masks2multipoly(stacked)
    )


@pytest.mark.parametrize("as_str", [True, False])
@pytest.mark.usefixtures("rle_decode_path")
def test_rle_batch_with_mixed_masks_matches_full_frame_contours(as_str):
    cases = list(_named_masks(101, 77).values())
    counts = [mask_utils.encode(np.asfortranarray(m))["counts"] for m in cases]
    if as_str:
        counts = [c.decode("ascii") for c in counts]
    masks = InstancesRLEMasks(image_size=(101, 77), masks=counts)

    _assert_same_polygons(
        _rle_masks_to_polygons(masks), _oracle_rle_masks_to_polygons(masks)
    )


@pytest.mark.parametrize("as_str", [True, False])
@pytest.mark.usefixtures("rle_decode_path")
def test_rle_large_frame_matches_full_frame_contours(as_str):
    height, width = 1501, 2099
    rng = np.random.default_rng(5)
    cases = [np.ones((height, width), dtype=np.uint8)]
    block = np.zeros((height, width), dtype=np.uint8)
    block[200:1400, 300:2000] = 1
    block[600:900, 700:1500] = 0
    cases.append(block)
    sparse = np.zeros((height, width), dtype=np.uint8)
    sparse[::97, ::89] = 1
    sparse[1000:1300, 1700:2099] = rng.random((300, 399)) < 0.3
    cases.append(sparse)
    edge = np.zeros((height, width), dtype=np.uint8)
    edge[height - 1, :] = 1
    edge[:, 0] = 1
    cases.append(edge)
    counts = [mask_utils.encode(np.asfortranarray(m))["counts"] for m in cases]
    if as_str:
        counts = [c.decode("ascii") for c in counts]
    masks = InstancesRLEMasks(image_size=(height, width), masks=counts)

    _assert_same_polygons(
        _rle_masks_to_polygons(masks), _oracle_rle_masks_to_polygons(masks)
    )


@pytest.mark.usefixtures("rle_decode_path")
def test_tied_contours_keep_the_first_one():
    mask = np.zeros((1, 20, 30), dtype=np.uint8)
    mask[0, 2:6, 2:6] = 1
    mask[0, 12:16, 20:24] = 1
    expected = _oracle_masks2poly(mask)[0]
    other = _oracle_mask2multipoly(mask[0])

    assert len(other) == 2 and len(other[0]) == len(other[1])
    _assert_same_polygons(masks2poly(mask), [expected])
    _assert_same_polygons(
        _rle_masks_to_polygons(_rle_masks(mask[0], as_str=True)), [expected]
    )


def test_empty_masks_keep_empty_float32_outputs():
    masks = np.zeros((2, 5, 6), dtype=np.uint8)

    polygons = masks2poly(masks)
    multipolygons = masks2multipoly(masks)
    rle_polygons = _rle_masks_to_polygons(_rle_masks(masks[0], as_str=False))

    for polygon in polygons + rle_polygons + [p[0] for p in multipolygons]:
        assert polygon.dtype == np.float32 and polygon.shape == (0, 2)
    assert [len(p) for p in multipolygons] == [1, 1]


def test_contours_are_searched_only_inside_the_mask_support(monkeypatch):
    find_contours = cv2.findContours
    searched_shapes = []

    def spy(image, *args, **kwargs):
        searched_shapes.append(image.shape)
        return find_contours(image, *args, **kwargs)

    monkeypatch.setattr(translation.cv2, "findContours", spy)
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[50:60, 100:120] = 1

    masks2poly(mask[None])
    masks2multipoly(mask[None])
    _rle_masks_to_polygons(_rle_masks(mask, as_str=True))

    assert searched_shapes == [(10, 20)] * 3


@pytest.mark.usefixtures("rle_decode_path")
@pytest.mark.parametrize("counts", [b"40", "40", b"004", "004"])
def test_non_canonical_empty_rle_returns_empty_polygon(counts):
    masks = InstancesRLEMasks(image_size=(2, 2), masks=[counts])

    _assert_same_polygons(
        _rle_masks_to_polygons(masks), _oracle_rle_masks_to_polygons(masks)
    )


def _record_calls(monkeypatch, name):
    calls = []
    original = getattr(translation, name)

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(translation, name, spy)
    return calls


@pytest.mark.parametrize(
    "heavy",
    [
        np.indices((256, 384))[0] % 2,
        np.random.default_rng(11).random((256, 384)) < 0.5,
    ],
)
def test_masks_with_many_runs_skip_the_roi_decoder(monkeypatch, heavy):
    roi_calls = _record_calls(monkeypatch, "_decode_coco_rle_roi")
    light = np.zeros((256, 384), dtype=np.uint8)
    light[100:200, 50:200] = 1

    _rle_masks_to_polygons(_rle_masks(heavy.astype(np.uint8), as_str=False))
    assert roi_calls == []
    _rle_masks_to_polygons(_rle_masks(light, as_str=False))
    assert len(roi_calls) == 1


def test_frames_beyond_32_bit_pixel_count_use_the_full_frame_path(monkeypatch):
    size = (65536, 65537)
    counts = mask_utils.frPyObjects(
        {"size": list(size), "counts": [0, 1, 4294967295, 65536]}, *size
    )["counts"]
    full_frame_calls = []
    sentinel = np.ones((1, 2), dtype=np.float32)

    def full_frame(rle):
        full_frame_calls.append(rle)
        return sentinel

    def must_not_run(*args, **kwargs):
        raise AssertionError("bbox shortcut used on a frame beyond 32-bit counts")

    monkeypatch.setattr(
        translation, "_rle_full_frame_polygon", full_frame, raising=False
    )
    monkeypatch.setattr(translation, "_decode_coco_rle_roi", must_not_run)
    monkeypatch.setattr(mask_utils, "toBbox", must_not_run)
    monkeypatch.setattr(mask_utils, "decode", must_not_run)

    polygons = _rle_masks_to_polygons(
        InstancesRLEMasks(image_size=size, masks=[counts])
    )

    assert len(polygons) == 1 and polygons[0] is sentinel
    assert full_frame_calls == [{"size": list(size), "counts": counts}]


def _outcome(convert, masks):
    try:
        return "returned", convert(masks)
    except Exception as error:
        return "raised", (type(error), str(error))


@pytest.mark.usefixtures("rle_decode_path")
@pytest.mark.parametrize("counts", [b"ah9", "ah9", b"01`h9", "01`h9", b"a", "a"])
def test_rle_not_covering_the_frame_behaves_like_full_frame_decode(counts):
    masks = InstancesRLEMasks(image_size=(100, 100), masks=[counts])

    got = _outcome(_rle_masks_to_polygons, masks)
    want = _outcome(_oracle_rle_masks_to_polygons, masks)

    assert got[0] == want[0]
    if want[0] == "raised":
        assert got[1] == want[1]
    else:
        _assert_same_polygons(got[1], want[1])


def test_wide_support_uses_the_full_frame_path(monkeypatch):
    roi_calls = _record_calls(monkeypatch, "_decode_coco_rle_roi")
    mask = np.zeros((4096, 4096), dtype=np.uint8)
    mask[::2, 2048:2111] = 1
    mask[0, 0] = 1
    mask[-1, -1] = 1
    masks = _rle_masks(mask, as_str=False)
    del mask

    _assert_same_polygons(
        _rle_masks_to_polygons(masks), _oracle_rle_masks_to_polygons(masks)
    )
    assert roi_calls == []


def _thin_masks(shape):
    full = np.ones(shape, dtype=np.uint8)
    mixed = np.zeros(shape, dtype=np.uint8).reshape(-1)
    mixed[[7, 9, 1000, 1_500_000]] = [1, 255, 3, 1]
    return [full, mixed.reshape(shape)]


@pytest.mark.parametrize("shape", [(1, 2_000_000), (2_000_000, 1)])
def test_thin_masks_match_and_skip_index_arrays(shape):
    for mask in _thin_masks(shape):
        masks = mask[None]
        _assert_same_polygons(masks2poly(masks), _oracle_masks2poly(masks))
        _assert_same_multipolygons(
            masks2multipoly(masks), _oracle_masks2multipoly(masks)
        )
        for convert in (masks2poly, masks2multipoly):
            tracemalloc.start()
            convert(masks)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert peak < 3 * mask.nbytes
