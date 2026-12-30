from types import SimpleNamespace

import numpy as np
import pytest

from inference_server.legacy import translation
from inference_server.legacy.entities import Sam2SegmentationRequest
from inference_server.legacy.translation import (
    repack_interactive_segmentation_response,
)
from tests.unit_tests.legacy._sam3_rle_helpers import (
    IMG,
    encode_rle,
    make_masks,
    track_decode_encode,
)

OP = "segment_with_visual_prompts"


def _output(count, scores, as_str=True, seed=0):
    return {
        "masks": [encode_rle(m, as_str) for m in make_masks(count, seed=seed)],
        "scores": scores,
    }


def _reference(prediction, request):
    result = translation.unwrap_single_prediction(prediction)
    if isinstance(result, dict):
        masks = translation._decode_coco_rle_masks(result.get("masks") or [])
        scores = [float(score) for score in result.get("scores") or []]
    else:
        masks, scores = translation._choose_most_confident_sam_masks(
            result.masks, result.scores
        )
    predictions = translation._sam_masks_to_predictions(
        masks,
        scores,
        getattr(request, "format", "polygon"),
        translation.Sam2SegmentationPrediction,
    )
    return translation.Sam2SegmentationResponse(predictions=predictions, time=0.0)


def _request(fmt="rle"):
    return Sam2SegmentationRequest(image=IMG, format=fmt)


CASES = {
    "no_masks": _output(0, []),
    "one_mask": _output(1, [0.7]),
    "many_masks": _output(6, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]),
    "bytes_counts": _output(3, [0.9, 0.2, 0.8], as_str=False),
    "no_scores_key": {"masks": [encode_rle(m) for m in make_masks(2)]},
    "masks_none": {"masks": None, "scores": None},
    "extra_format_key": {
        "masks": [dict(encode_rle(m), format="rle") for m in make_masks(2)],
        "scores": [0.5, 0.6],
    },
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("wrap", [False, True])
def test_rle_response_matches_decode_reencode_reference(name, wrap):
    prediction = CASES[name]
    if wrap:
        prediction = [prediction]
    request = _request()
    expected = _reference(prediction, request)
    actual = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert actual.model_dump() == expected.model_dump()
    assert actual.model_dump_json() == expected.model_dump_json()


def test_rle_counts_are_returned_unchanged():
    prediction = _output(4, [0.9, 0.8, 0.7, 0.6])
    actual = repack_interactive_segmentation_response(OP, prediction, _request(), None)
    got = [p.masks for p in actual.predictions]
    assert got == [
        {"size": m["size"], "counts": m["counts"]} for m in prediction["masks"]
    ]
    assert all(isinstance(m["counts"], str) for m in got)


def test_rle_matches_model_side_encoder():
    edge_masks = [np.zeros((37, 53), np.uint8), np.ones((37, 53), np.uint8)]
    rles = [
        {"format": "rle", **encode_rle(mask)}
        for mask in make_masks(6, seed=3) + edge_masks
    ]
    prediction = {"masks": rles, "scores": [0.9] * len(rles)}
    request = _request()
    expected = _reference(prediction, request)
    actual = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert actual.model_dump_json() == expected.model_dump_json()
    assert [p.masks["counts"] for p in actual.predictions] == [
        r["counts"] for r in rles
    ]


@pytest.fixture
def spies(monkeypatch):
    return track_decode_encode(monkeypatch)


def test_rle_does_not_decode_or_encode(spies):
    prediction = _output(4, [0.9, 0.8, 0.2, 0.6])
    request = _request()
    spies.clear()
    resp = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert len(resp.predictions) == 4
    assert spies == []


@pytest.mark.parametrize("fmt", ["polygon", "json"])
def test_polygon_format_still_decodes(spies, fmt):
    prediction = _output(2, [0.9, 0.8])
    request = _request(fmt)
    expected = _reference(prediction, request)
    spies.clear()
    actual = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert "decode_masks" in spies
    assert actual.model_dump_json() == expected.model_dump_json()


def test_object_branch_unchanged(spies):
    dense = np.stack(make_masks(3)).astype(np.float32)
    dense = np.where(dense > 0, 1.0, -1.0)
    prediction = SimpleNamespace(masks=dense, scores=np.array([0.2, 0.9, 0.5]))
    request = _request()
    expected = _reference(prediction, request)
    spies.clear()
    actual = repack_interactive_segmentation_response(OP, prediction, request, None)
    assert "decode_masks" not in spies
    assert actual.model_dump_json() == expected.model_dump_json()


def _outcome(fn, *args):
    try:
        fn(*args)
    except Exception as error:
        return type(error)
    return None


ERROR_CASES = {
    "missing_counts_empty_scores": {"masks": [{"size": [2, 2]}], "scores": []},
    "missing_counts_none_score": {"masks": [{"size": [2, 2]}], "scores": [None]},
    "missing_size_empty_scores": {"masks": [{"counts": "0"}], "scores": []},
    "tuple_masks_none_score": {"masks": ({"size": [2, 2]},), "scores": [None]},
    "tuple_masks_empty_scores": {"masks": ({"size": [2, 2]},), "scores": []},
    "valid_mask_none_score": {
        "masks": [encode_rle(make_masks(1)[0])],
        "scores": [None],
    },
    "non_dict_mask": {"masks": [1], "scores": []},
}


@pytest.mark.parametrize("fmt", ["rle", "polygon", "json"])
@pytest.mark.parametrize("name", list(ERROR_CASES))
def test_error_behaviour_matches_reference(name, fmt):
    prediction = ERROR_CASES[name]
    request = _request(fmt)
    expected = _outcome(_reference, prediction, request)
    actual = _outcome(
        repack_interactive_segmentation_response, OP, prediction, request, None
    )
    assert actual is expected
