"""End-to-end ModelManager tests with real YOLOv8n model.

Loads model artifact from GCS, runs inference through ModelManager,
validates predictions. Covers the direct backend, multi-instance routing,
lifecycle, and observability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inference_model_manager.model_manager import ModelManager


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


def _assert_detections(
    result: Any, image: np.ndarray, margin: float = 2.0, min_detections: int = 0
) -> None:
    """Validate detection output against the image it was produced from.

    Args:
        result: Serialized detections dict, a Detections object or a list of them.
        image: Input image (H, W, C) used to bound the boxes.
        margin: Tolerated overshoot of boxes beyond the image edges, in pixels.
        min_detections: Minimum total number of detections required.

    Raises:
        AssertionError: If the output is empty, malformed, non-finite or the boxes
            do not lie on the image.
    """
    height, width = image.shape[:2]
    fields = _detection_fields(result)
    assert len(fields) > 0
    total = 0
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
        assert np.isfinite(xyxy.astype(float)).all()
        assert np.isfinite(confidence.astype(float)).all()
        assert ((confidence >= 0) & (confidence <= 1)).all()
        assert np.issubdtype(class_id.dtype, np.integer) or (
            np.isfinite(class_id.astype(float)).all()
            and (class_id == np.floor(class_id)).all()
        )
        assert (class_id >= 0).all()
        assert (xyxy[:, 2] > xyxy[:, 0]).all() and (xyxy[:, 3] > xyxy[:, 1]).all()
        assert (xyxy[:, [0, 1]] >= -margin).all()
        assert (xyxy[:, 2] <= width + margin).all()
        assert (xyxy[:, 3] <= height + margin).all()
        total += count
    assert total >= min_detections, total


@pytest.mark.slow
@pytest.mark.torch_models
class TestModelManagerDirectE2E:
    """ModelManager + DirectBackend with real model artifact."""

    def test_load_and_infer_numpy(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        mm = ModelManager()
        mm.load(yolov8n_model_path, api_key="", backend="direct")

        result = mm.process(yolov8n_model_path, images=dog_image_numpy)

        _assert_detections(result, dog_image_numpy)

        mm.shutdown()

    def test_load_and_infer_jpeg_bytes(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        import cv2

        mm = ModelManager()
        mm.load(yolov8n_model_path, api_key="", backend="direct")

        import imagecodecs

        _, buf = cv2.imencode(".jpg", dog_image_numpy)
        jpeg_bytes = buf.tobytes()
        # DirectBackend has no worker-side decode — must pass decoded array
        decoded = imagecodecs.imread(jpeg_bytes)
        result = mm.process(yolov8n_model_path, images=decoded)

        _assert_detections(result, dog_image_numpy)

        mm.shutdown()

    def test_submit_future(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        mm = ModelManager()
        mm.load(yolov8n_model_path, api_key="", backend="direct")

        future = mm.submit(yolov8n_model_path, images=dog_image_numpy)
        result = future.result(timeout=30)

        _assert_detections(result, dog_image_numpy)

        mm.shutdown()

    def test_process_async(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        import asyncio

        mm = ModelManager()
        mm.load(yolov8n_model_path, api_key="", backend="direct")

        result = asyncio.run(
            mm.process_async(yolov8n_model_path, images=dog_image_numpy)
        )

        _assert_detections(result, dog_image_numpy)

        mm.shutdown()

    def test_stats_after_inference(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        mm = ModelManager()
        mm.load(yolov8n_model_path, api_key="", backend="direct")
        mm.process(yolov8n_model_path, images=dog_image_numpy)
        mm.process(yolov8n_model_path, images=dog_image_numpy)

        s = mm.stats()

        assert len(s["models"]) == 1
        model_s = s["models"][0]
        assert model_s["model_id"] == yolov8n_model_path
        assert model_s["state"] == "loaded"
        assert model_s["inference_count"] == 2

        mm.shutdown()

    def test_unload_then_infer_raises(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        mm = ModelManager()
        mm.load(yolov8n_model_path, api_key="", backend="direct")
        mm.unload(yolov8n_model_path)

        with pytest.raises(KeyError, match="not loaded"):
            mm.process(yolov8n_model_path, images=dog_image_numpy)


@pytest.mark.slow
@pytest.mark.torch_models
class TestModelManagerMultiInstance:
    """Multiple instances of same model under different routing keys."""

    def test_two_instances_same_model(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        mm = ModelManager()
        mm.load(
            "yolov8n:0",
            api_key="",
            backend="direct",
            model_id_or_path=yolov8n_model_path,
        )
        mm.load(
            "yolov8n:1",
            api_key="",
            backend="direct",
            model_id_or_path=yolov8n_model_path,
        )

        assert "yolov8n:0" in mm
        assert "yolov8n:1" in mm
        assert len(mm) == 2

        r0 = mm.process("yolov8n:0", images=dog_image_numpy)
        r1 = mm.process("yolov8n:1", images=dog_image_numpy)

        _assert_detections(r0, dog_image_numpy)
        _assert_detections(r1, dog_image_numpy)

        mm.shutdown()

    def test_unload_one_instance_keeps_other(
        self, yolov8n_model_path: str, dog_image_numpy: np.ndarray
    ) -> None:
        mm = ModelManager()
        mm.load(
            "yolov8n:0",
            api_key="",
            backend="direct",
            model_id_or_path=yolov8n_model_path,
        )
        mm.load(
            "yolov8n:1",
            api_key="",
            backend="direct",
            model_id_or_path=yolov8n_model_path,
        )

        mm.unload("yolov8n:0")

        assert "yolov8n:0" not in mm
        assert "yolov8n:1" in mm

        result = mm.process("yolov8n:1", images=dog_image_numpy)
        _assert_detections(result, dog_image_numpy)

        mm.shutdown()


@pytest.mark.slow
@pytest.mark.torch_models
class TestModelManagerWarmup:
    """Warmup runs synthetic inference during load."""

    def test_warmup_iters(self, yolov8n_model_path: str) -> None:
        mm = ModelManager()
        mm.load(yolov8n_model_path, api_key="", backend="direct", warmup_iters=2)

        s = mm.model_stats(yolov8n_model_path)
        assert s["inference_count"] == 2

        mm.shutdown()
