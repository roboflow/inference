import json

import numpy as np
import pytest

from inference_models import DenseClipSampling, VideoSampling
from inference_models.errors import ModelInputError, VideoLimitError
from inference_models.models.base.action_recognition import (
    WHOLE_VIDEO_MODE,
    plan_windows,
)
from inference_models.models.common.video_clips import DenseClipWindows
from inference_models.models.tridetplus.model import TriDetPlus
from inference_models.models.tridetplus.postprocess import feature_times, soft_nms


def _sampling(**overrides) -> DenseClipSampling:
    values = dict(
        clip_frames=16,
        stride_frames=4,
        frame_side=224,
        resize="pil_bilinear",
        clock="presentation",
        max_clips=2,
        clips_per_batch=2,
    )
    values.update(overrides)
    return DenseClipSampling(**values)


def test_native_windows_and_trailing_frames():
    pixels = np.zeros((224, 224, 3), np.uint8)
    frames = [(i / 30, pixels + i) for i in range(24)]
    reader = DenseClipWindows(30, sampling=_sampling())
    (batch,) = list(reader.batches(frames[:23]))
    np.testing.assert_array_equal(batch[:, :, 0, 0, 0], [range(16), range(4, 20)])
    assert reader.frame_count == 23
    assert reader.edges[-1] == pytest.approx(23 / 30)

    reader = DenseClipWindows(30, sampling=_sampling())
    with pytest.raises(VideoLimitError):
        list(reader.batches(frames))
    reader = DenseClipWindows(30, sampling=_sampling())
    assert list(reader.batches(frames[:15])) == []


def test_windows_honour_the_batch_size_and_duration_limit():
    pixels = np.zeros((224, 224, 3), np.uint8)
    frames = [(i / 30, pixels) for i in range(24)]
    reader = DenseClipWindows(30, sampling=_sampling(max_clips=8, clips_per_batch=1))
    assert [len(batch) for batch in reader.batches(frames)] == [1, 1, 1]

    reader = DenseClipWindows(
        30, sampling=_sampling(max_clips=8), duration_limit_seconds=0.5
    )
    with pytest.raises(VideoLimitError):
        list(reader.batches(frames))


def test_windows_reject_frames_out_of_presentation_order():
    pixels = np.zeros((224, 224, 3), np.uint8)
    reader = DenseClipWindows(30, sampling=_sampling())
    with pytest.raises(ModelInputError):
        list(reader.batches([(0.0, pixels), (0.0, pixels)]))


def test_dense_clip_contract_survives_the_dict_it_crosses_processes_as():
    from dataclasses import asdict

    sampling = VideoSampling(mode=WHOLE_VIDEO_MODE, dense_clips=_sampling())
    assert VideoSampling(**asdict(sampling)) == sampling
    assert _sampling(max_clips=4096).max_frames == 16399
    with pytest.raises(ValueError, match="every frame"):
        plan_windows(frame_count=100, source_fps=30.0, sampling=sampling)


def test_grid_uses_observed_end_of_each_window():
    edges = np.r_[np.arange(16, dtype=float) / 30, 0.7 + np.arange(5) / 30]
    centers = (edges[[0, 4]] + edges[[16, 20]]) / 2
    step = centers[1] - centers[0]
    coordinates = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    grid = dict(clip_frames=16, stride_frames=4)
    np.testing.assert_allclose(
        feature_times(coordinates, edges, **grid), centers[0] + coordinates * step
    )
    np.testing.assert_allclose(
        feature_times(np.array([0.0]), edges[:17], **grid), centers[:1]
    )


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
    assert contract.video_sampling.dense_clips == _sampling(
        resize="tensor_bilinear_noaa", max_clips=4096
    )
    assert contract.supports_confidence
    assert contract.class_names == ["hold", "pour"]
    config["detector"]["pad_to"] = 8192
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="dimensions"):
        TriDetPlus.contract_from_package(str(tmp_path))
