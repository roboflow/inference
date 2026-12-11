import itertools
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from inference_server.legacy import entities, translation
from inference_server.legacy.common import orjson_response
from inference_server.legacy.entities import (
    InferenceResponseImage,
    InstanceSegmentationInferenceResponse,
    InstanceSegmentationPrediction,
    Point,
)

_FLOAT32 = np.finfo(np.float32)


def _polygon_cases():
    rng = np.random.default_rng(3)
    random_float = rng.random((50, 2)) * 4000 - 100
    random_int = rng.integers(-100, 4000, size=(50, 2))
    special = np.array(
        [
            [np.nan, np.inf],
            [-np.inf, -0.0],
            [_FLOAT32.max, _FLOAT32.tiny],
            [1e308, -1e308],
            [5e-324, 0.0],
        ]
    )
    return {
        "float32": random_float.astype(np.float32),
        "float64": random_float,
        "int32": random_int.astype(np.int32),
        "int64": random_int.astype(np.int64),
        "tuples": [tuple(p) for p in random_float.astype(np.float32)],
        "special_float32": special.astype(np.float32),
        "special_float64": special,
        "empty": np.zeros((0, 2), dtype=np.float32),
    }


POLYGONS = _polygon_cases()


def _detections(count: int) -> SimpleNamespace:
    xy = np.arange(count * 2, dtype=float).reshape(count, 2) * 10 + 1
    return SimpleNamespace(
        xyxy=np.concatenate([xy, xy + 20], axis=1),
        confidence=np.full(count, 0.5),
        class_id=np.zeros(count, dtype=int),
        mask=np.zeros((count, 4, 4), dtype=bool),
    )


def _old_points(polygon: Any) -> list:
    return [Point(x=float(point[0]), y=float(point[1])) for point in polygon]


def _response_bytes(prediction: InstanceSegmentationPrediction) -> bytes:
    response = InstanceSegmentationInferenceResponse(
        predictions=[prediction], image=InferenceResponseImage(width=640, height=480)
    )
    return orjson_response(response).body


def _fields_set(prediction: InstanceSegmentationPrediction) -> list:
    return [(type(p), sorted(p.model_fields_set)) for p in prediction.points]


@pytest.fixture
def fixed_ids(monkeypatch: pytest.MonkeyPatch):
    counter = itertools.count()
    monkeypatch.setattr(entities, "uuid4", lambda: f"id-{next(counter)}")


def _repack(monkeypatch, polygons, class_names=None):
    monkeypatch.setattr(translation, "masks2poly", lambda masks: polygons)
    return translation.repack_instance_segmentation_response(
        _detections(len(polygons)),
        (640, 480),
        class_names,
        SimpleNamespace(response_mask_format="polygon"),
    )


@pytest.mark.parametrize("kind", POLYGONS)
def test_points_from_dicts_match_per_vertex_construction(monkeypatch, fixed_ids, kind):
    polygon = POLYGONS[kind]
    new = _repack(monkeypatch, [polygon]).predictions[0]
    old = InstanceSegmentationPrediction(
        **new.model_dump(by_alias=True, exclude={"points"}),
        points=_old_points(polygon),
    )

    assert len(new.points) == len(polygon)
    assert new.model_dump_json() == old.model_dump_json()
    assert repr(new.model_dump()) == repr(old.model_dump())
    assert _fields_set(new) == _fields_set(old)
    for point in new.points:
        assert type(point) is Point
        assert type(point.x) is float and type(point.y) is float
    assert _response_bytes(new) == _response_bytes(old)


def _block_detections() -> SimpleNamespace:
    masks = np.zeros((3, 4, 6), dtype=bool)
    masks[0, 1:3, 1:4] = True
    masks[1, 0:1, 2:6] = True
    masks[2, 2:4, 0:2] = True
    return SimpleNamespace(
        xyxy=np.array([[0, 2, 10, 6], [4, 4, 5, 9], [1, 1, 3, 2.5]]),
        confidence=np.array([0.9, 0.5, 0.25]),
        class_id=np.array([2, 0, 1]),
        mask=masks,
    )


def _repack_blocks(response_mask_format, class_filter=None):
    return translation.repack_instance_segmentation_response(
        _block_detections(),
        (6, 4),
        ["a", "b"],
        SimpleNamespace(
            response_mask_format=response_mask_format, class_filter=class_filter
        ),
    )


def _prediction(x, y, width, height, confidence, name, class_id, detection_id):
    return {
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "confidence": confidence,
        "class": name,
        "class_id": class_id,
        "detection_id": detection_id,
        "parent_id": None,
    }


def test_polygon_response_keeps_order_and_metadata(fixed_ids):
    response = _repack_blocks("polygon")

    dumped = response.model_dump(
        by_alias=True,
        exclude={"predictions": {"__all__": {"points", "class_confidence"}}},
    )
    assert dumped == {
        "visualization": None,
        "inference_id": None,
        "frame_id": None,
        "time": None,
        "resolved_model": None,
        "original_image": None,
        "mask_metadata": None,
        "image": {"width": 6, "height": 4},
        "predictions": [
            _prediction(5.0, 4.0, 10.0, 4.0, 0.9, "2", 2, "id-0")
            | {"mask_format": "polygon"},
            _prediction(4.5, 6.5, 1.0, 5.0, 0.5, "a", 0, "id-1")
            | {"mask_format": "polygon"},
            _prediction(2.0, 1.75, 2.0, 1.5, 0.25, "b", 1, "id-2")
            | {"mask_format": "polygon"},
        ],
    }
    assert [
        [(p.x, p.y) for p in prediction.points] for prediction in response.predictions
    ] == [
        [(1.0, 1.0), (1.0, 2.0), (3.0, 2.0), (3.0, 1.0)],
        [(2.0, 0.0), (5.0, 0.0)],
        [(0.0, 2.0), (0.0, 3.0), (1.0, 3.0), (1.0, 2.0)],
    ]


def test_class_filter_drops_predictions_and_their_ids(fixed_ids):
    response = _repack_blocks("polygon", class_filter=["b", "2"])

    kept = [(p.class_name, p.class_id, p.detection_id) for p in response.predictions]
    assert kept == [("2", 2, "id-0"), ("b", 1, "id-1")]


def test_response_models_set_only_the_supplied_fields(fixed_ids):
    response = _repack_blocks("polygon")

    assert response.model_fields_set == {"predictions", "image"}
    assert response.image.model_fields_set == {"width", "height"}
    for prediction in response.predictions:
        assert prediction.model_fields_set == {
            "x",
            "y",
            "width",
            "height",
            "confidence",
            "class_name",
            "class_id",
            "points",
        }
        assert all(p.model_fields_set == {"x", "y"} for p in prediction.points)


def test_dense_masks_to_rle_response_body(fixed_ids):
    detections = _block_detections()
    detections.mask = detections.mask[:1]

    response = translation.repack_instance_segmentation_response(
        detections,
        (6, 4),
        ["a", "b"],
        SimpleNamespace(response_mask_format="rle"),
    )

    assert orjson_response(response).body == (
        b'{"image":{"width":6,"height":4},"predictions":[{"x":5.0,"y":4.0,'
        b'"width":10.0,"height":4.0,"confidence":0.9,"class":"2","class_id":2,'
        b'"detection_id":"id-0","rle":{"size":[4,6],"counts":"5220007"},'
        b'"mask_format":"rle"}]}'
    )


def test_points_are_validated_without_per_vertex_python_construction(monkeypatch):
    calls = []
    original_init = Point.__init__

    def counting_init(self, *args, **kwargs):
        calls.append(1)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(Point, "__init__", counting_init)

    response = _repack(monkeypatch, [POLYGONS["float32"]] * 5)

    assert sum(len(p.points) for p in response.predictions) > 0
    assert calls == []
