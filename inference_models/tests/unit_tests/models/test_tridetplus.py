import json

import numpy as np
import pytest

from inference_models.models.base.action_recognition import WHOLE_VIDEO_MODE
from inference_models.models.tridetplus import video
from inference_models.models.tridetplus.model import TriDetPlus
from inference_models.models.tridetplus.postprocess import feature_times, soft_nms


def test_native_windows_and_trailing_frames(monkeypatch):
    monkeypatch.setattr(video, "MAX_STEPS", 2)
    pixels = np.zeros((224, 224, 3), np.uint8)
    frames = [(i / 30, pixels + i) for i in range(24)]
    reader = video.ClipWindows(
        30, options={"resize": "pil_bilinear", "clock": "presentation"}
    )
    (batch,) = list(reader.batches(frames[:23]))
    np.testing.assert_array_equal(batch[:, :, 0, 0, 0], [range(16), range(4, 20)])
    assert reader.frame_count == 23
    assert reader.edges[-1] == pytest.approx(23 / 30)

    reader = video.ClipWindows(
        30, options={"resize": "pil_bilinear", "clock": "presentation"}
    )
    with pytest.raises(video.VideoLimitError):
        list(reader.batches(frames))
    reader = video.ClipWindows(
        30, options={"resize": "pil_bilinear", "clock": "presentation"}
    )
    assert list(reader.batches(frames[:15])) == []


def test_grid_uses_observed_end_of_each_window():
    edges = np.r_[np.arange(16, dtype=float) / 30, 0.7 + np.arange(5) / 30]
    centers = (edges[[0, 4]] + edges[[16, 20]]) / 2
    step = centers[1] - centers[0]
    coordinates = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    np.testing.assert_allclose(
        feature_times(coordinates, edges), centers[0] + coordinates * step
    )
    np.testing.assert_allclose(feature_times(np.array([0.0]), edges[:17]), centers[:1])


def test_soft_nms_preserves_overlapping_classes_and_separate_instances():
    bounds = np.array([[0, 1], [0, 1], [0, 1], [2, 3]], np.float32)
    keep, scores = soft_nms(
        bounds,
        np.array([0.9, 0.8, 0.7, 0.6], np.float32),
        np.array([0, 0, 1, 0]),
        {"sigma": 0.5, "min_score": 0.2, "max_segments": 20},
        check_cancelled=lambda: None,
    )
    assert keep.tolist() == [0, 2, 3]
    np.testing.assert_allclose(scores, [0.9, 0.7, 0.6])


def test_metadata_contract_is_whole_video_and_limits_architecture(tmp_path):
    config = {
        "schema_version": 1,
        "architecture": "tridetplus-videomaev2-vitb",
        "clock": "presentation",
        "resize": "tensor_bilinear_noaa",
        "confidence": 0.5,
        "clip_frames": 16,
        "stride_frames": 4,
        "normalization": "imagenet",
        "pooling": "mean_then_norm",
        "detector": {
            "levels": 6,
            "head_layers": 4,
            "bins": 16,
            "pad_to": 2304,
            "k": 1.5,
            "pre_nms_topk": 8000,
            "max_segments": 8000,
            "pre_nms_threshold": 0.001,
            "min_duration": 0.05,
            "sigma": 0.5,
            "min_score": 0.001,
        },
    }
    path = tmp_path / "inference_config.json"
    path.write_text(json.dumps(config))
    (tmp_path / "class_names.txt").write_text("hold\npour\n")
    contract = TriDetPlus.contract_from_package(str(tmp_path))
    assert contract.video_sampling.mode == WHOLE_VIDEO_MODE
    assert contract.class_names == ["hold", "pour"]
    config["detector"]["pad_to"] = 8192
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="dimensions"):
        TriDetPlus.contract_from_package(str(tmp_path))
