import copy
import tracemalloc
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytest
from pycocotools import mask as mask_utils

from inference_server.legacy import translation
from inference_server.legacy.entities import Sam3Prompt, Sam3SegmentationRequest
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.legacy.translation import (
    Sam3PromptResult,
    Sam3SegmentationPrediction,
    Sam3SegmentationResponse,
    _dense_mask_to_coco_rle,
    _passthrough_rle,
    _sam3_prompt_echo,
)

IMG = {"type": "base64", "value": "x"}


def _oracle_masks2multipoly(masks: np.ndarray) -> List[List[np.ndarray]]:
    segments = []
    for mask in masks:
        binary_mask = _oracle_as_binary_uint8(mask)
        if not np.any(binary_mask):
            segments.append([np.zeros((0, 2), dtype=np.float32)])
            continue
        segments.append(_oracle_mask2multipoly(binary_mask))
    return segments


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


def _oracle_repack_text_segmentation(
    prediction: Any, request: Any
) -> Sam3SegmentationResponse:
    prompt_outputs = prediction
    if isinstance(prompt_outputs, dict):
        prompt_outputs = [prompt_outputs]
    if not isinstance(prompt_outputs, list) or not all(
        isinstance(output, dict) for output in prompt_outputs
    ):
        raise LegacyHTTPError(
            500,
            "Unexpected SAM3 text-prompt prediction shape from the inference backend.",
        )
    prompts = list(getattr(request, "prompts", None) or [])
    response_format = getattr(request, "format", "polygon")
    nms_iou_threshold = getattr(request, "nms_iou_threshold", None)
    keep_rle = response_format == "rle" and not (
        nms_iou_threshold is not None and prompts
    )
    decoded: List[Tuple[int, Any, List[float]]] = []
    for output in prompt_outputs:
        index = int(output.get("prompt_index", len(decoded)))
        raw_masks = output.get("masks")
        if raw_masks is None:
            raw_masks = []
        if isinstance(raw_masks, list) and raw_masks and isinstance(raw_masks[0], dict):
            masks = raw_masks if keep_rle else _oracle_decode_coco_rle_masks(raw_masks)
        else:
            masks = np.asarray(raw_masks)
        scores = [float(score) for score in output.get("scores", [])]
        decoded.append((index, masks, scores))

    if nms_iou_threshold is not None and prompts:
        return _oracle_repack_text_segmentation_with_nms(
            decoded, prompts, request, response_format, float(nms_iou_threshold)
        )

    prompt_results = []
    for index, masks, scores in decoded:
        prompt = prompts[index] if index < len(prompts) else None
        prompt_threshold = getattr(prompt, "output_prob_thresh", None)
        if prompt_threshold is not None:
            kept = [i for i, score in enumerate(scores) if score >= prompt_threshold]
            if keep_rle and isinstance(masks, list):
                masks = [masks[i] for i in kept]
            else:
                masks = masks[kept] if len(kept) else masks[:0]
            scores = [scores[i] for i in kept]
        if keep_rle and isinstance(masks, list):
            predictions = [
                Sam3SegmentationPrediction(
                    masks=_passthrough_rle(mask), confidence=float(score), format="rle"
                )
                for mask, score in zip(masks, scores)
            ]
        else:
            predictions = _oracle_sam_masks_to_predictions(
                masks, scores, response_format, Sam3SegmentationPrediction
            )
        prompt_results.append(
            Sam3PromptResult(
                prompt_index=index,
                echo=_sam3_prompt_echo(index, prompt),
                predictions=predictions,
            )
        )
    return Sam3SegmentationResponse(prompt_results=prompt_results, time=0.0)


def _oracle_repack_text_segmentation_with_nms(
    decoded: List[Tuple[int, np.ndarray, List[float]]],
    prompts: List[Any],
    request: Any,
    response_format: Any,
    nms_iou_threshold: float,
) -> Sam3SegmentationResponse:
    default_threshold = float(getattr(request, "output_prob_thresh", None) or 0.5)
    collected: List[Tuple[int, np.ndarray, float]] = []
    for index, masks, scores in decoded:
        prompt = prompts[index] if index < len(prompts) else None
        prompt_threshold = getattr(prompt, "output_prob_thresh", None)
        if prompt_threshold is None:
            prompt_threshold = default_threshold
        if masks.ndim != 3 or 0 in masks.shape:
            continue
        for mask, score in zip(masks, scores):
            if score >= prompt_threshold:
                collected.append((index, mask, float(score)))
    collected = _oracle_apply_cross_prompt_nms(collected, nms_iou_threshold)
    regrouped: Dict[int, List[Tuple[np.ndarray, float]]] = {
        i: [] for i in range(len(prompts))
    }
    for index, mask, score in collected:
        regrouped[index].append((mask, score))
    prompt_results = []
    for index, prompt in enumerate(prompts):
        bucket = regrouped.get(index, [])
        if bucket:
            masks = np.stack([mask for mask, _ in bucket], axis=0)
            scores = [score for _, score in bucket]
        else:
            masks = np.zeros((0, 0, 0), dtype=np.uint8)
            scores = []
        prompt_results.append(
            Sam3PromptResult(
                prompt_index=index,
                echo=_sam3_prompt_echo(index, prompt),
                predictions=_oracle_sam_masks_to_predictions(
                    masks, scores, response_format, Sam3SegmentationPrediction
                ),
            )
        )
    return Sam3SegmentationResponse(prompt_results=prompt_results, time=0.0)


def _oracle_apply_cross_prompt_nms(
    collected: List[Tuple[int, np.ndarray, float]], iou_threshold: float
) -> List[Tuple[int, np.ndarray, float]]:
    from pycocotools import mask as mask_utils

    if not collected:
        return collected
    rles = [
        mask_utils.encode(np.asfortranarray((mask > 0).astype(np.uint8)))
        for _, mask, _ in collected
    ]
    confidences = np.array([score for _, _, score in collected])
    keep = _oracle_nms_greedy_pycocotools_rles(rles, confidences, iou_threshold)
    return [collected[i] for i in range(len(collected)) if keep[i]]


def _oracle_decode_coco_rle_masks(mask_dicts: List[dict]) -> np.ndarray:
    from pycocotools import mask as mask_utils

    decoded = []
    for mask_dict in mask_dicts:
        counts = mask_dict["counts"]
        if isinstance(counts, str):
            counts = counts.encode("utf-8")
        decoded.append(
            mask_utils.decode({"size": mask_dict["size"], "counts": counts}).astype(
                bool
            )
        )
    if not decoded:
        return np.zeros((0, 0, 0), dtype=bool)
    return np.stack(decoded)


def _oracle_nms_greedy_pycocotools_rles(
    rles: List[dict], confidences: np.ndarray, iou_threshold: float
) -> np.ndarray:
    from pycocotools import mask as mask_utils

    num_detections = len(rles)
    if num_detections == 0:
        return np.array([], dtype=bool)
    sort_index = np.argsort(confidences)[::-1]
    sorted_rles = [rles[i] for i in sort_index]
    ious = mask_utils.iou(sorted_rles, sorted_rles, [0] * num_detections)
    keep = np.ones(num_detections, dtype=bool)
    for i in range(num_detections):
        if keep[i]:
            condition = ious[i, :] > iou_threshold
            keep[i + 1 :] = np.where(condition[i + 1 :], False, keep[i + 1 :])
    return keep[np.argsort(sort_index)]


def _oracle_sam_masks_to_predictions(
    masks: np.ndarray, scores: List[float], response_format: Any, prediction_cls
) -> list:
    response_format = response_format or "polygon"
    if response_format in ("polygon", "json"):
        polygons = _oracle_masks2multipoly((np.asarray(masks) > 0).astype(np.uint8))
        return [
            prediction_cls(
                masks=[polygon.tolist() for polygon in mask_polygons],
                confidence=float(score),
                format="polygon",
            )
            for mask_polygons, score in zip(polygons, scores)
        ]
    if response_format == "rle":
        predictions = []
        for mask, score in zip(np.asarray(masks), scores):
            rle = _dense_mask_to_coco_rle(mask > 0)
            rle["counts"] = rle["counts"].decode("utf-8")
            predictions.append(
                prediction_cls(masks=rle, confidence=float(score), format="rle")
            )
        return predictions
    raise LegacyHTTPError(
        501, f"format={response_format!r} is not supported on inference_server."
    )


def _rle(mask: np.ndarray, as_str: bool = True) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    if as_str:
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def _output(index: int, masks: List[np.ndarray], scores: List[float], as_str: bool):
    return {
        "prompt_index": index,
        "masks": [_rle(mask, as_str) for mask in masks],
        "scores": scores,
    }


def _box(y0: int, y1: int, x0: int, x1: int, shape=(20, 30)) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _request(prompts, response_format, nms=0.5, **kwargs):
    return Sam3SegmentationRequest(
        image=IMG,
        prompts=prompts,
        format=response_format,
        nms_iou_threshold=nms,
        **kwargs,
    )


def _outcome(repack, prediction, request):
    try:
        return "returned", repack(copy.deepcopy(prediction), request)
    except Exception as error:
        return "raised", (type(error), str(error))


@pytest.fixture(autouse=True)
def density_guard(monkeypatch):
    production = getattr(translation, "_SAM3_RLE_NMS_MIN_PIXELS_PER_CHAR", None)
    monkeypatch.setattr(
        translation, "_SAM3_RLE_NMS_MIN_PIXELS_PER_CHAR", 0, raising=False
    )
    return production


@pytest.fixture(params=["roi_decode", "default"])
def polygon_decode_path(request, monkeypatch):
    if request.param == "roi_decode":
        monkeypatch.setattr(translation, "_RLE_ROI_DECODE_MIN_PIXELS_PER_CHAR", 0)
        monkeypatch.setattr(translation, "_RLE_ROI_DECODE_MAX_WIDTH_SHARE", 1.0)


def _record_rle_path(monkeypatch) -> list:
    rle_path = translation._repack_text_segmentation_with_rle_nms
    used = []

    def spy(*args, **kwargs):
        try:
            response = rle_path(*args, **kwargs)
        except Exception:
            used.append("raised")
            raise
        used.append(response is not None)
        return response

    monkeypatch.setattr(translation, "_repack_text_segmentation_with_rle_nms", spy)
    return used


def _assert_same_response(prediction, request):
    got = _outcome(translation._repack_text_segmentation, prediction, request)
    want = _outcome(_oracle_repack_text_segmentation, prediction, request)
    assert got[0] == want[0]
    if want[0] == "raised":
        assert got[1] == want[1]
    else:
        assert got[1].model_dump_json() == want[1].model_dump_json()


A = _box(2, 10, 2, 12)
A_SHIFTED = _box(2, 10, 3, 13)
B = _box(12, 18, 15, 28)
SMALL = _box(2, 3, 2, 4)
SMALL_CONTAINER = _box(2, 3, 2, 6)
EMPTY = np.zeros((20, 30), dtype=bool)
FULL = np.ones((20, 30), dtype=bool)
BORDER = FULL.copy()
BORDER[1:-1, 1:-1] = False
TWO_ISLANDS = _box(14, 17, 1, 4) | _box(14, 17, 6, 9)


def _prompts(*thresholds):
    return [
        Sam3Prompt(text=f"p{i}", output_prob_thresh=threshold)
        for i, threshold in enumerate(thresholds)
    ]


def _named_cases(as_str: bool) -> Dict[str, Tuple[list, list, dict]]:
    def out(index, masks, scores):
        return _output(index, masks, scores, as_str)

    return {
        "one_prompt_overlap": (
            [out(0, [A, A_SHIFTED, B], [0.9, 0.8, 0.7])],
            _prompts(None),
            {},
        ),
        "cross_prompt_suppression": (
            [out(0, [A, B], [0.6, 0.9]), out(1, [A_SHIFTED], [0.95])],
            _prompts(None, None),
            {},
        ),
        "per_prompt_thresholds": (
            [
                out(0, [A, B, SMALL], [0.9, 0.4, 0.6]),
                out(1, [A_SHIFTED, SMALL_CONTAINER], [0.3, 0.8]),
                out(2, [TWO_ISLANDS], [0.55]),
            ],
            _prompts(0.5, 0.25, None),
            {},
        ),
        "confidence_ties": (
            [out(0, [A, A_SHIFTED], [0.8, 0.8]), out(1, [A, B], [0.8, 0.8])],
            _prompts(None, None),
            {},
        ),
        "iou_exactly_at_threshold": (
            [out(0, [SMALL, SMALL_CONTAINER], [0.9, 0.8])],
            _prompts(None),
            {"nms": 0.5},
        ),
        "all_but_one_suppressed": (
            [out(0, [A, A, A_SHIFTED], [0.9, 0.8, 0.7]), out(1, [A], [0.6])],
            _prompts(None, None),
            {"nms": 0.0},
        ),
        "none_above_threshold": (
            [out(0, [A, B], [0.1, 0.2]), out(1, [B], [0.3])],
            _prompts(0.9, None),
            {},
        ),
        "empty_prompt_outputs": (
            [
                {"prompt_index": 0, "masks": [], "scores": []},
                {"prompt_index": 1, "masks": None, "scores": []},
                out(2, [B], [0.9]),
            ],
            _prompts(None, None, None),
            {},
        ),
        "missing_prompt_index": (
            [
                {"masks": [_rle(A, as_str)], "scores": [0.9]},
                {"masks": [_rle(B, as_str)], "scores": [0.8]},
            ],
            _prompts(None, None),
            {},
        ),
        "unsorted_survivors": (
            [out(0, [B, A, TWO_ISLANDS], [0.6, 0.9, 0.7])],
            _prompts(None),
            {},
        ),
        "empty_full_border_masks": (
            [out(0, [EMPTY, BORDER, FULL], [0.9, 0.8, 0.7])],
            _prompts(None),
            {"nms": 0.9},
        ),
        "request_threshold_zero": (
            [out(0, [A, B], [0.3, 0.6])],
            _prompts(None),
            {"output_prob_thresh": 0.0},
        ),
        "request_threshold_low": (
            [out(0, [A, B], [0.3, 0.6])],
            _prompts(None),
            {"output_prob_thresh": 0.25},
        ),
        "nms_threshold_one_keeps_duplicates": (
            [out(0, [A, A], [0.9, 0.8]), out(1, [A], [0.7])],
            _prompts(None, None),
            {"nms": 1.0},
        ),
        "more_scores_than_masks": (
            [out(0, [A], [0.9, 0.8, 0.7])],
            _prompts(None),
            {},
        ),
        "fewer_scores_than_masks": (
            [out(0, [A, B, SMALL], [0.9])],
            _prompts(None),
            {},
        ),
        "out_of_range_prompt_index": (
            [out(0, [A], [0.9]), out(5, [B], [0.9])],
            _prompts(None, None),
            {},
        ),
        "negative_prompt_index": (
            [out(-1, [A], [0.9])],
            _prompts(None, 0.95),
            {},
        ),
    }


NAMED = sorted(_named_cases(True))


@pytest.mark.usefixtures("polygon_decode_path")
@pytest.mark.parametrize("as_str", [True, False])
@pytest.mark.parametrize("response_format", ["polygon", "rle", "json"])
@pytest.mark.parametrize("name", NAMED)
def test_named_cases_match_decode_reencode_path(
    monkeypatch, name, response_format, as_str
):
    prediction, prompts, options = _named_cases(as_str)[name]
    nms = options.pop("nms", 0.5)
    used = _record_rle_path(monkeypatch)

    _assert_same_response(
        prediction, _request(prompts, response_format, nms=nms, **options)
    )
    assert used in ([True], ["raised"])


def _fallback_cases() -> Dict[str, Tuple[list, list]]:
    return {
        "dense_masks": (
            [{"prompt_index": 0, "masks": np.stack([A, B]), "scores": [0.9, 0.8]}],
            _prompts(None),
        ),
        "rle_longer_than_frame": (
            [
                {
                    "prompt_index": 0,
                    "masks": [{"size": [100, 100], "counts": "ah9"}],
                    "scores": [0.9],
                }
            ],
            _prompts(None),
        ),
        "rle_with_zero_length_run": (
            [
                {
                    "prompt_index": 0,
                    "masks": [{"size": [2, 2], "counts": b"103"}],
                    "scores": [0.9],
                }
            ],
            _prompts(None),
        ),
        "rle_with_padded_run_encoding": (
            [
                {
                    "prompt_index": 0,
                    "masks": [{"size": [2, 2], "counts": "Q03"}],
                    "scores": [0.9],
                }
            ],
            _prompts(None),
        ),
        "mixed_sizes": (
            [
                _output(0, [A], [0.9], True),
                _output(1, [np.ones((10, 10), dtype=bool)], [0.8], True),
            ],
            _prompts(None, None),
        ),
        "zero_height_mask": (
            [
                {
                    "prompt_index": 0,
                    "masks": [{"size": [0, 5], "counts": b"0"}],
                    "scores": [0.9],
                }
            ],
            _prompts(None),
        ),
        "non_dict_mask": (
            [{"prompt_index": 0, "masks": [_rle(A), "x"], "scores": [0.9, 0.8]}],
            _prompts(None),
        ),
        "missing_counts": (
            [{"prompt_index": 0, "masks": [{"size": [20, 30]}], "scores": [0.9]}],
            _prompts(None),
        ),
        "bad_prompt_index_before_unencodable_counts": (
            [
                {
                    "prompt_index": "bad",
                    "masks": [{"size": [20, 30], "counts": "\ud800"}],
                    "scores": [0.9],
                }
            ],
            _prompts(None),
        ),
        "bad_score_before_unencodable_counts": (
            [
                {"prompt_index": 0, "masks": [_rle(A)], "scores": ["bad"]},
                {
                    "prompt_index": 1,
                    "masks": [{"size": [20, 30], "counts": "\ud800"}],
                    "scores": [0.9],
                },
            ],
            _prompts(None, None),
        ),
    }


@pytest.mark.parametrize("response_format", ["polygon", "rle", "binary"])
@pytest.mark.parametrize("name", sorted(_fallback_cases()))
def test_inputs_outside_canonical_rle_match_original_path(
    monkeypatch, name, response_format
):
    prediction, prompts = _fallback_cases()[name]
    request = _request(prompts, response_format)
    used = _record_rle_path(monkeypatch)

    got = _outcome(translation._repack_text_segmentation, prediction, request)
    want = _outcome(_oracle_repack_text_segmentation, prediction, request)

    assert got[0] == want[0]
    if want[0] == "raised":
        assert got[1] == want[1]
    else:
        assert got[1].model_dump_json() == want[1].model_dump_json()
    assert used == [False]


def _random_case(rng: np.random.Generator, index: int):
    height, width = int(rng.integers(6, 40)), int(rng.integers(6, 40))
    pool = []
    for _ in range(3):
        y0, x0 = int(rng.integers(0, height)), int(rng.integers(0, width))
        y1, x1 = int(rng.integers(y0, height)) + 1, int(rng.integers(x0, width)) + 1
        mask = np.zeros((height, width), dtype=bool)
        mask[y0:y1, x0:x1] = True
        pool.append(mask)
    outputs, prompts = [], []
    as_str = bool(index % 2)
    for prompt_index in range(int(rng.integers(1, 5))):
        masks = []
        for _ in range(int(rng.integers(0, 6))):
            kind = int(rng.integers(0, 4))
            base = pool[int(rng.integers(0, len(pool)))]
            if kind == 0:
                masks.append(base)
            elif kind == 1:
                masks.append(np.roll(base, int(rng.integers(-2, 3)), axis=1))
            elif kind == 2:
                masks.append(base & (rng.random((height, width)) < 0.7))
            else:
                masks.append(rng.random((height, width)) < 0.3)
        scores = [float(rng.choice([0.2, 0.5, 0.55, 0.7, 0.9])) for _ in masks]
        outputs.append(_output(prompt_index, masks, scores, as_str))
        prompts.append(
            Sam3Prompt(
                text=f"p{prompt_index}",
                output_prob_thresh=[None, 0.3, 0.6][int(rng.integers(0, 3))],
            )
        )
    request = _request(
        prompts,
        ["polygon", "rle", "json"][index % 3],
        nms=float(rng.choice([0.0, 0.3, 0.5, 0.9, 1.0])),
        output_prob_thresh=float(rng.choice([0.0, 0.4, 0.5])),
    )
    return outputs, request


RANDOM_CASES = 200


@pytest.mark.usefixtures("polygon_decode_path")
@pytest.mark.parametrize("index", range(RANDOM_CASES))
def test_random_cases_match_decode_reencode_path(monkeypatch, index):
    rng = np.random.default_rng(20261208 + index)
    used = _record_rle_path(monkeypatch)

    _assert_same_response(*_random_case(rng, index))
    assert used == [True]


@pytest.mark.parametrize("response_format", ["polygon", "rle"])
def test_canonical_rle_skips_full_frame_decoding(monkeypatch, response_format):
    decode = mask_utils.decode
    decoded_masks = []

    def counting_decode(*args, **kwargs):
        decoded_masks.append(args)
        return decode(*args, **kwargs)

    monkeypatch.setattr(mask_utils, "decode", counting_decode)
    shape = (64, 96)
    first, overlapping = _box(5, 20, 5, 30, shape), _box(6, 21, 5, 30, shape)
    prediction = [
        _output(0, [first, overlapping], [0.9, 0.8], True),
        _output(1, [_box(40, 60, 50, 70, shape)], [0.7], False),
    ]

    response = translation._repack_text_segmentation(
        prediction, _request(_prompts(None, None), response_format)
    )

    assert [len(r.predictions) for r in response.prompt_results] == [1, 1]
    assert decoded_masks == []


def _traced_peak(repack, prediction, request) -> int:
    prediction = copy.deepcopy(prediction)
    tracemalloc.start()
    repack(prediction, request)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def test_run_heavy_masks_keep_the_original_memory_profile(monkeypatch, density_guard):
    monkeypatch.setattr(
        translation, "_SAM3_RLE_NMS_MIN_PIXELS_PER_CHAR", density_guard, raising=False
    )
    checkerboard = np.indices((1024, 1024)).sum(axis=0) % 2 == 0
    masks = [checkerboard if i % 2 else ~checkerboard for i in range(8)]
    prediction = [
        _output(0, masks[:4], [0.9, 0.8, 0.7, 0.6], False),
        _output(1, masks[4:], [0.9, 0.8, 0.7, 0.6], True),
    ]
    request = _request(_prompts(None, None), "rle")

    _assert_same_response(prediction, request)
    old_peak = _traced_peak(_oracle_repack_text_segmentation, prediction, request)
    new_peak = _traced_peak(translation._repack_text_segmentation, prediction, request)

    assert new_peak < 1.25 * old_peak


def _ellipse(center, axes, shape=(1024, 1536)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
    return mask.astype(bool)


@pytest.mark.parametrize("as_str", [True, False])
@pytest.mark.parametrize("response_format", ["polygon", "rle"])
def test_large_blob_masks_use_the_rle_path_with_production_guard(
    monkeypatch, density_guard, response_format, as_str
):
    monkeypatch.setattr(
        translation, "_SAM3_RLE_NMS_MIN_PIXELS_PER_CHAR", density_guard, raising=False
    )
    used = _record_rle_path(monkeypatch)
    first = _ellipse((400, 300), (180, 120))
    overlapping = _ellipse((410, 305), (180, 120))
    second = _ellipse((1100, 700), (250, 200))
    prediction = [
        _output(0, [first, second], [0.9, 0.6], as_str),
        _output(1, [overlapping, _ellipse((1300, 200), (90, 60))], [0.8, 0.7], as_str),
    ]

    _assert_same_response(prediction, _request(_prompts(None, None), response_format))
    assert used == [True]
