from typing import Any

import numpy as np

_BOX_MARGIN = 2.0


def _as_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _detection_fields(result: Any) -> list[tuple[Any, Any, Any]]:
    if isinstance(result, dict):
        assert "type" in result
        assert "roboflow-" in result["type"]
        items = result["batch"] if "batch" in result else [result]
        return [
            (item.get("xyxy"), item.get("confidence"), item.get("class_id"))
            for item in items
        ]
    items = result if isinstance(result, list) else [result]
    return [
        (
            getattr(item, "xyxy", None),
            getattr(item, "confidence", None),
            getattr(item, "class_id", None),
        )
        for item in items
    ]


def assert_detections(result: Any, image: np.ndarray) -> None:
    """Assert detection output is well formed and lies on the given image."""
    height, width = image.shape[:2]
    fields = _detection_fields(result)
    assert len(fields) > 0
    for xyxy, confidence, class_id in fields:
        assert xyxy is not None and confidence is not None and class_id is not None
        xyxy, confidence, class_id = (
            _as_array(xyxy),
            _as_array(confidence),
            _as_array(class_id),
        )
        assert xyxy.ndim == 2 and xyxy.shape[1] == 4, xyxy.shape
        count = xyxy.shape[0]
        assert confidence.shape == (count,), confidence.shape
        assert class_id.shape == (count,), class_id.shape
        assert ((confidence >= 0) & (confidence <= 1)).all()
        assert np.issubdtype(class_id.dtype, np.integer) or (
            np.isfinite(class_id.astype(float)).all()
            and (class_id == np.floor(class_id)).all()
        )
        assert (class_id >= 0).all()
        assert (xyxy[:, 2] > xyxy[:, 0]).all() and (xyxy[:, 3] > xyxy[:, 1]).all()
        assert (xyxy[:, [0, 1]] >= -_BOX_MARGIN).all()
        assert (xyxy[:, 2] <= width + _BOX_MARGIN).all()
        assert (xyxy[:, 3] <= height + _BOX_MARGIN).all()
