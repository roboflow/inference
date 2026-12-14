from types import SimpleNamespace

import numpy as np
import pytest

from tests.integration_tests.backends.test_model_manager_e2e import _assert_detections

IMAGE = np.zeros((100, 200, 3), dtype=np.uint8)


def _compact(**overrides):
    body = {
        "type": "roboflow-object-detection-compact-v1",
        "xyxy": np.array([[10.0, 10.0, 50.0, 60.0], [100.0, 20.0, 190.0, 95.0]]),
        "class_id": np.array([0, 1]),
        "confidence": np.array([0.9, 0.5]),
    }
    body.update(overrides)
    return body


def test_validator_accepts_well_formed_compact_dict():
    _assert_detections(_compact(), IMAGE)


def test_validator_accepts_well_formed_batch_dict():
    batch = [{"xyxy": _compact()["xyxy"], "class_id": [0, 1], "confidence": [0.9, 0.5]}]
    _assert_detections(
        {"type": "roboflow-object-detection-compact-v1", "batch": batch}, IMAGE
    )


def test_validator_accepts_detections_object_list():
    detections = SimpleNamespace(
        xyxy=_compact()["xyxy"],
        class_id=np.array([0, 1]),
        confidence=np.array([0.9, 0.5]),
    )
    _assert_detections([detections], IMAGE)


def test_validator_accepts_well_formed_empty_result_by_default():
    _assert_detections(
        _compact(
            xyxy=np.zeros((0, 4), dtype=np.int32),
            class_id=np.zeros(0, dtype=np.int32),
            confidence=np.zeros(0, dtype=np.float32),
        ),
        IMAGE,
    )


def test_validator_accepts_int32_boxes():
    _assert_detections(
        _compact(
            xyxy=np.array([[10, 10, 50, 60]], dtype=np.int32),
            class_id=np.array([0], dtype=np.int32),
            confidence=np.array([0.9], dtype=np.float32),
        ),
        IMAGE,
    )


def test_validator_rejects_zero_detections_when_minimum_is_one():
    empty = _compact(
        xyxy=np.zeros((0, 4)), class_id=np.zeros(0), confidence=np.zeros(0)
    )
    with pytest.raises(AssertionError):
        _assert_detections(empty, IMAGE, min_detections=1)


@pytest.mark.parametrize(
    "result",
    [
        pytest.param([], id="empty-list"),
        pytest.param(
            {"type": "roboflow-object-detection-compact-v1", "batch": []},
            id="empty-batch",
        ),
        pytest.param(_compact(xyxy=np.zeros((2, 3))), id="wrong-box-width"),
        pytest.param(_compact(xyxy=np.zeros(8)), id="flat-boxes"),
        pytest.param(_compact(confidence=np.array([0.9])), id="confidence-count"),
        pytest.param(_compact(class_id=np.array([0, 1, 2])), id="class-id-count"),
        pytest.param(
            _compact(xyxy=np.array([[10.0, np.nan, 50.0, 60.0], [1, 1, 20, 20]])),
            id="nan-box",
        ),
        pytest.param(
            _compact(xyxy=np.array([[10.0, 10.0, np.inf, 60.0], [1, 1, 20, 20]])),
            id="inf-box",
        ),
        pytest.param(_compact(confidence=np.array([np.nan, 0.5])), id="nan-confidence"),
        pytest.param(_compact(confidence=np.array([1.5, 0.5])), id="confidence-high"),
        pytest.param(_compact(confidence=np.array([-0.1, 0.5])), id="confidence-low"),
        pytest.param(_compact(class_id=np.array([-1, 1])), id="negative-class"),
        pytest.param(_compact(class_id=np.array([0.5, 1.0])), id="fractional-class"),
        pytest.param(
            _compact(xyxy=np.array([[10.0, 10.0, 50.0, 60.0], [100, 20, 400, 95]])),
            id="box-right-of-image",
        ),
        pytest.param(
            _compact(xyxy=np.array([[10.0, 10.0, 50.0, 60.0], [100, 20, 190, 300]])),
            id="box-below-image",
        ),
        pytest.param(
            _compact(xyxy=np.array([[-30.0, 10.0, 50.0, 60.0], [100, 20, 190, 95]])),
            id="box-left-of-image",
        ),
        pytest.param(
            _compact(xyxy=np.array([[10.0, 10.0, 50.0, 60.0], [150, 20, 120, 95]])),
            id="inverted-box",
        ),
        pytest.param(
            _compact(xyxy=np.array([[10.0, 10.0, 50.0, 60.0], [100, 20, 100, 95]])),
            id="zero-width-box",
        ),
        pytest.param(_compact(xyxy=None), id="missing-boxes"),
        pytest.param({"xyxy": _compact()["xyxy"]}, id="missing-type"),
        pytest.param(
            _compact(type="object-detection"),
            id="foreign-type",
        ),
    ],
)
def test_validator_rejects_corrupt_output(result):
    with pytest.raises(AssertionError):
        _assert_detections(result, IMAGE)


def _detections(xyxy):
    return SimpleNamespace(
        xyxy=np.array(xyxy, dtype=float),
        class_id=np.arange(len(xyxy)),
        confidence=np.full(len(xyxy), 0.8),
    )


_GOOD = [[10.0, 10.0, 50.0, 60.0]]
_BAD_OUTSIDE = [[10.0, 10.0, 500.0, 60.0]]
_BAD_NAN = [[np.nan, 10.0, 50.0, 60.0]]


def _batch_item(xyxy):
    return {
        "xyxy": np.array(xyxy, dtype=float),
        "class_id": np.zeros(len(xyxy), dtype=int),
        "confidence": np.full(len(xyxy), 0.8),
    }


def _batch(*items):
    return {"type": "roboflow-object-detection-compact-v1", "batch": list(items)}


def test_validator_accepts_two_valid_batch_items():
    _assert_detections(_batch(_batch_item(_GOOD), _batch_item(_GOOD)), IMAGE)


@pytest.mark.parametrize("bad", [_BAD_OUTSIDE, _BAD_NAN])
def test_validator_rejects_corrupt_second_batch_item(bad):
    with pytest.raises(AssertionError):
        _assert_detections(_batch(_batch_item(_GOOD), _batch_item(bad)), IMAGE)


def test_validator_accepts_two_valid_detections_in_list():
    _assert_detections([_detections(_GOOD), _detections(_GOOD)], IMAGE)


@pytest.mark.parametrize("bad", [_BAD_OUTSIDE, _BAD_NAN])
def test_validator_rejects_corrupt_second_detections_in_list(bad):
    with pytest.raises(AssertionError):
        _assert_detections([_detections(_GOOD), _detections(bad)], IMAGE)
