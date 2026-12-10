import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest
import supervision as sv
import supervision.detection.utils.internal as sv_internal
from roboflow_workflows.core_steps.common import utils
from roboflow_workflows.core_steps.common.utils import (
    convert_inference_detections_batch_to_sv_detections,
)

WIDTH, HEIGHT = 140, 100


def _points(*xy: float) -> List[Dict[str, float]]:
    return [{"x": x, "y": y} for x, y in zip(xy[::2], xy[1::2])]


def _prediction(idx: int, points: Any = None, **extra: Any) -> Dict[str, Any]:
    prediction = {
        "x": 40.5 + idx,
        "y": 30.25 + idx,
        "width": 20.0 + idx,
        "height": 15.5,
        "confidence": 0.5 + idx / 100,
        "class": f"class_{idx}",
        "class_id": idx,
        "detection_id": f"det_{idx}",
    }
    if points is not None:
        prediction["points"] = points
    prediction.update(extra)
    return prediction


def _response(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image": {"width": WIDTH, "height": HEIGHT},
        "predictions": predictions,
        "inference_id": "inference",
    }


def _rle(mask: np.ndarray) -> Dict[str, Any]:
    from pycocotools import mask as mask_utils

    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _rle_mask() -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[10:30, 20:60] = True
    return mask


RESPONSES: Dict[str, Dict[str, Any]] = {
    "overlapping_polygons": _response(
        [
            _prediction(0, _points(10, 10, 90, 12, 85, 70, 12, 60)),
            _prediction(1, _points(40.5, 20.5, 120.49, 25.51, 100.5, 90.5)),
            _prediction(2, _points(60, 30, 70, 30, 70, 40, 60, 40)),
        ]
    ),
    "sub_pixel_and_half_coordinates": _response(
        [
            _prediction(0, _points(0.5, 1.5, 2.5, 3.5, 4.4999, 0.5001, 9.5, 9.5)),
            _prediction(1, _points(10.49, 10.51, 30.5, 11.5, 20.5, 40.5)),
        ]
    ),
    "polygons_outside_image": _response(
        [
            _prediction(0, _points(-20, -10, 60, -5, 50, 40, -30, 50)),
            _prediction(1, _points(100, 50, 200, 60, 180, 150, 90, 120)),
            _prediction(2, _points(300, 300, 400, 300, 400, 400)),
        ]
    ),
    "concave_and_self_intersecting": _response(
        [
            _prediction(
                0, _points(10, 10, 60, 10, 35, 40, 60, 80, 10, 80, 30, 40, 10, 10)
            ),
            _prediction(1, _points(70, 10, 130, 80, 130, 10, 70, 80)),
        ]
    ),
    "degenerate_polygons": _response(
        [
            _prediction(0, _points(5, 5, 5, 5, 5, 5)),
            _prediction(1, _points(10, 10, 50, 10, 90, 10)),
            _prediction(2, _points(20, 20, 20, 60, 20, 90, 20, 95)),
        ]
    ),
    "with_tracker_ids": _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50), tracker_id=7),
            _prediction(1, _points(60, 60, 90, 60, 90, 90), tracker_id=3),
        ]
    ),
    "with_partial_tracker_ids": _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50), tracker_id=7),
            _prediction(1, _points(60, 60, 90, 60, 90, 90)),
        ]
    ),
    "with_invalid_rle_payload": _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50), rle={"size": [1, 1]}),
            _prediction(1, _points(60, 60, 90, 60, 90, 90)),
        ]
    ),
    "mixed_with_valid_rle": _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50)),
            _prediction(1, rle=_rle(_rle_mask())),
        ]
    ),
    "polygon_with_valid_rle": _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50), rle=_rle(_rle_mask())),
            _prediction(1, _points(60, 60, 90, 60, 90, 90)),
        ]
    ),
    "mixed_with_box_only": _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50)),
            _prediction(1),
        ]
    ),
    "box_only": _response([_prediction(0), _prediction(1)]),
    "string_coordinates": _response(
        [
            _prediction(
                0,
                [
                    {"x": "10.5", "y": "10"},
                    {"x": "50", "y": "12"},
                    {"x": "30", "y": "40.5"},
                ],
            )
        ]
    ),
    "tuple_points": _response([_prediction(0, tuple(_points(10, 10, 50, 10, 50, 50)))]),
    "empty": _response([]),
}


def _assert_same_detections(result: sv.Detections, expected: sv.Detections) -> None:
    for field in ("xyxy", "confidence", "class_id", "tracker_id", "mask"):
        value, expected_value = getattr(result, field), getattr(expected, field)
        if expected_value is None:
            assert value is None, field
            continue
        assert value.dtype == expected_value.dtype, field
        assert value.shape == expected_value.shape, field
        assert value.flags.c_contiguous == expected_value.flags.c_contiguous, field
        assert np.array_equal(value, expected_value), field
    assert result.data.keys() == expected.data.keys()
    for key, expected_value in expected.data.items():
        assert result.data[key].dtype == expected_value.dtype, key
        assert np.array_equal(result.data[key], expected_value), key
    assert result.metadata == expected.metadata


def _outcome(
    function: Callable[..., Any], *args: Any
) -> Tuple[Any, Optional[Tuple[type, str]]]:
    try:
        return function(*args), None
    except Exception as error:
        return None, (type(error), str(error))


def _assert_same_outcome(
    result: Tuple[Any, Optional[Tuple[type, str]]],
    expected: Tuple[Any, Optional[Tuple[type, str]]],
) -> None:
    assert result[1] == expected[1]
    if expected[1] is None:
        _assert_same_detections(result[0], expected[0])


@pytest.mark.parametrize("name", list(RESPONSES))
def test_detections_from_inference_matches_supervision(name: str) -> None:
    # given
    response = RESPONSES[name]

    # when
    result = _outcome(utils._detections_from_inference, response)

    # then
    _assert_same_outcome(result, _outcome(sv.Detections.from_inference, response))


@pytest.mark.parametrize("name", list(RESPONSES))
def test_convert_inference_detections_matches_supervision_conversion(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # given
    responses = [RESPONSES[name], RESPONSES["overlapping_polygons"]]

    # when
    result = _outcome(convert_inference_detections_batch_to_sv_detections, responses)
    monkeypatch.setattr(
        utils, "_detections_from_inference", sv.Detections.from_inference
    )
    expected = _outcome(convert_inference_detections_batch_to_sv_detections, responses)

    # then
    assert result[1] == expected[1]
    if expected[1] is None:
        assert len(result[0]) == len(expected[0])
        for result_detections, expected_detections in zip(result[0], expected[0]):
            _assert_same_detections(result_detections, expected_detections)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_detections_from_inference_matches_supervision_for_non_finite_vertex(
    bad_value: float,
) -> None:
    # given
    response = _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50)),
            _prediction(1, _points(10, 10, bad_value, 10, 50, 50)),
        ]
    )

    # when
    result = _outcome(utils._detections_from_inference, response)

    # then
    _assert_same_outcome(result, _outcome(sv.Detections.from_inference, response))


def test_detections_from_inference_matches_supervision_for_missing_coordinate() -> None:
    # given
    response = _response(
        [
            _prediction(0, _points(10, 10, 50, 10, 50, 50)),
            _prediction(1, [{"x": 1, "y": 2}, {"x": 3}, {"x": 5, "y": 6}]),
        ]
    )

    # when
    result = _outcome(utils._detections_from_inference, response)

    # then
    _assert_same_outcome(result, _outcome(sv.Detections.from_inference, response))


@pytest.mark.skipif(
    sv.__version__ != utils._VERIFIED_SUPERVISION_VERSION,
    reason="fast path is enabled only for the verified supervision release",
)
def test_convert_inference_detections_bypasses_supervision_polygon_to_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    response = RESPONSES["overlapping_polygons"]
    expected = sv.Detections.from_inference(response)

    def _fail(*args, **kwargs):
        raise AssertionError("supervision polygon_to_mask called")

    monkeypatch.setattr(sv_internal, "polygon_to_mask", _fail)

    # when
    result = convert_inference_detections_batch_to_sv_detections([response])

    # then
    assert np.array_equal(result[0].mask, expected.mask)


def test_convert_inference_detections_delegates_to_supervision_for_unverified_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # given
    response = RESPONSES["overlapping_polygons"]
    expected = sv.Detections.from_inference(response)
    from_inference = sv.Detections.from_inference
    calls: List[Dict[str, Any]] = []

    def _recording_from_inference(roboflow_result, *args, **kwargs):
        calls.append(roboflow_result)
        return from_inference(roboflow_result, *args, **kwargs)

    monkeypatch.setattr(utils, "_SUPERVISION_VERSION", "0.30.6", raising=False)
    monkeypatch.setattr(sv.Detections, "from_inference", _recording_from_inference)

    # when
    result = convert_inference_detections_batch_to_sv_detections([response])

    # then
    assert len(calls) == 1
    assert all("points" in p for p in calls[0]["predictions"])
    assert np.array_equal(result[0].mask, expected.mask)
