import numpy as np
import pytest
from pycocotools import mask as mask_utils

from inference_server.legacy import translation
from inference_server.legacy.entities import Sam3Prompt, Sam3SegmentationRequest
from inference_server.legacy.translation import (
    repack_interactive_segmentation_response,
)
from tests.unit_tests.legacy._sam3_rle_helpers import (
    IMG,
    encode_rle,
    make_masks,
    track_decode_encode,
)

OP = "segment_with_text_prompts"


def _output(index, count, scores, as_str=True, seed=0):
    return {
        "prompt_index": index,
        "masks": [encode_rle(m, as_str) for m in make_masks(count, seed=seed + index)],
        "scores": scores,
    }


def _reference(prediction, request):
    prompts = list(request.prompts)
    results = []
    for output in prediction:
        index = output["prompt_index"]
        raw = output["masks"]
        if raw:
            masks = translation._decode_coco_rle_masks(raw)
        else:
            masks = np.asarray(raw)
        scores = [float(s) for s in output["scores"]]
        threshold = prompts[index].output_prob_thresh
        if threshold is not None:
            kept = [i for i, s in enumerate(scores) if s >= threshold]
            masks = masks[kept] if len(kept) else masks[:0]
            scores = [scores[i] for i in kept]
        results.append(
            translation.Sam3PromptResult(
                prompt_index=index,
                echo=translation._sam3_prompt_echo(index, prompts[index]),
                predictions=translation._sam_masks_to_predictions(
                    masks, scores, "rle", translation.Sam3SegmentationPrediction
                ),
            )
        )
    return translation.Sam3SegmentationResponse(prompt_results=results, time=0.0)


def _request(prompts, **kwargs):
    return Sam3SegmentationRequest(image=IMG, prompts=prompts, format="rle", **kwargs)


CASES = {
    "no_masks": ([_output(0, 0, [])], [Sam3Prompt(text="a")]),
    "one_mask": ([_output(0, 1, [0.7])], [Sam3Prompt(text="a")]),
    "many_masks": (
        [_output(0, 6, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4])],
        [Sam3Prompt(text="a")],
    ),
    "straddle_threshold": (
        [_output(0, 5, [0.95, 0.5, 0.49, 0.51, 0.1])],
        [Sam3Prompt(text="a", output_prob_thresh=0.5)],
    ),
    "all_below_threshold": (
        [_output(0, 3, [0.1, 0.2, 0.3])],
        [Sam3Prompt(text="a", output_prob_thresh=0.9)],
    ),
    "multi_prompt_thresholds": (
        [
            _output(0, 4, [0.9, 0.6, 0.3, 0.2]),
            _output(1, 4, [0.9, 0.6, 0.3, 0.2]),
            _output(2, 2, [0.4, 0.8]),
        ],
        [
            Sam3Prompt(text="a", output_prob_thresh=0.25),
            Sam3Prompt(text="b", output_prob_thresh=0.7),
            Sam3Prompt(text="c"),
        ],
    ),
    "bytes_counts": (
        [_output(0, 3, [0.9, 0.2, 0.8], as_str=False)],
        [Sam3Prompt(text="a", output_prob_thresh=0.5)],
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_rle_response_matches_decode_reencode_reference(name):
    prediction, prompts = CASES[name]
    request = _request(prompts)
    expected = _reference(prediction, request)
    actual = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert actual.model_dump() == expected.model_dump()
    assert actual.model_dump_json() == expected.model_dump_json()


def test_rle_counts_are_returned_unchanged():
    prediction = [_output(0, 4, [0.9, 0.8, 0.7, 0.6])]
    request = _request([Sam3Prompt(text="a")])
    actual = repack_interactive_segmentation_response(OP, prediction, request, None)
    got = [p.masks for p in actual.prompt_results[0].predictions]
    assert got == [
        {"size": m["size"], "counts": m["counts"]} for m in prediction[0]["masks"]
    ]
    assert all(isinstance(m["counts"], str) for m in got)


def test_rle_matches_model_side_encoder():
    torch = pytest.importorskip("torch")
    masks_ops = pytest.importorskip("sam3.train.masks_ops")
    edge_masks = [np.zeros((37, 53)), np.ones((37, 53))]
    dense = torch.from_numpy(np.stack(make_masks(6, seed=3) + edge_masks) > 0)
    rles = masks_ops.rle_encode(dense)
    prediction = [{"prompt_index": 0, "masks": rles, "scores": [0.9] * len(rles)}]
    request = _request([Sam3Prompt(text="a")])
    expected = _reference(prediction, request)
    actual = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert actual.model_dump_json() == expected.model_dump_json()
    assert [p.masks["counts"] for p in actual.prompt_results[0].predictions] == [
        r["counts"] for r in rles
    ]


@pytest.fixture
def spies(monkeypatch):
    return track_decode_encode(monkeypatch)


def test_rle_without_nms_does_not_decode_or_encode(spies):
    prediction = [_output(0, 4, [0.9, 0.8, 0.2, 0.6])]
    request = _request([Sam3Prompt(text="a", output_prob_thresh=0.5)])
    spies.clear()
    resp = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert len(resp.prompt_results[0].predictions) == 3
    assert spies == []


def test_polygon_format_still_decodes(spies):
    prediction = [_output(0, 2, [0.9, 0.8])]
    request = Sam3SegmentationRequest(
        image=IMG, prompts=[Sam3Prompt(text="a")], format="polygon"
    )
    repack_interactive_segmentation_response(OP, prediction, request, None)
    assert "decode_masks" in spies


def _spy_rle_nms_path(monkeypatch):
    rle_path = translation._repack_text_segmentation_with_rle_nms
    used = []

    def spy(*args, **kwargs):
        response = rle_path(*args, **kwargs)
        used.append(response is not None)
        return response

    monkeypatch.setattr(translation, "_repack_text_segmentation_with_rle_nms", spy)
    return used


def test_nms_on_canonical_rle_skips_the_full_decode(spies, monkeypatch):
    used = _spy_rle_nms_path(monkeypatch)
    prediction = [_output(0, 2, [0.9, 0.8])]
    request = _request([Sam3Prompt(text="a")], nms_iou_threshold=0.5)
    repack_interactive_segmentation_response(OP, prediction, request, None)
    assert used == [True]
    assert "decode_masks" not in spies


def _pad_first_short_run(counts):
    chars, start = list(counts), 0
    for i, char in enumerate(chars):
        if ord(char) - 48 & 0x20:
            continue
        if i == start and ord(char) - 48 < 16:
            return "".join(chars[:i]) + chr(ord(char) + 32) + "0" + counts[i + 1 :]
        start = i + 1
    raise AssertionError("no short run to pad")


def test_nms_on_non_canonical_rle_still_decodes(spies, monkeypatch):
    used = _spy_rle_nms_path(monkeypatch)
    masks = _output(0, 2, [0.9, 0.8])["masks"]
    original = masks[0]
    padded = {
        "size": original["size"],
        "counts": _pad_first_short_run(original["counts"]),
    }
    assert padded["counts"] != original["counts"]
    assert (mask_utils.decode(padded) == mask_utils.decode(original)).all()
    spies.clear()
    prediction = [
        {"prompt_index": 0, "masks": [padded, masks[1]], "scores": [0.9, 0.8]}
    ]
    request = _request([Sam3Prompt(text="a")], nms_iou_threshold=0.5)
    repack_interactive_segmentation_response(OP, prediction, request, None)
    assert used == [False]
    assert "decode_masks" in spies
