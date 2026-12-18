import json

import numpy as np
import pytest
import torch

from inference_models import DenseClipSampling, VideoSampling
from inference_models.errors import ModelInputError, VideoLimitError
from inference_models.models.base.action_recognition import (
    WHOLE_VIDEO_MODE,
    plan_windows,
)
from inference_models.models.common.video_clips import DenseClipWindows
from inference_models.models.tridetplus.model import TriDetPlus, _encoder
from inference_models.models.tridetplus.postprocess import feature_times, soft_nms


def _sampling(**overrides) -> DenseClipSampling:
    values = dict(
        clip_frames=16,
        stride_frames=4,
        frame_side=224,
        resize="pil_bilinear",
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


@pytest.mark.parametrize(
    ("rate", "expected"), [(2, [0, 2]), (8, [0, 1, 1, 2, 2, 3, 3, 3])]
)
def test_dense_windows_use_the_configured_rate_and_retain_source_times(rate, expected):
    reader = DenseClipWindows(
        4,
        sampling=_sampling(
            clip_frames=2, stride_frames=2, frame_side=16, max_clips=8, sample_fps=rate
        ),
    )
    frames = [(5 + i / 4, np.full((16, 16, 3), i, np.uint8)) for i in range(4)]
    clips = np.concatenate(list(reader.batches(frames)))
    assert clips[:, :, 0, 0, 0].flatten().tolist() == expected
    assert reader.edges == pytest.approx([0, 0.25, 0.5, 0.75, 1])
    assert reader.frame_count == 4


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


def test_reader_preserves_uneven_frame_intervals():
    pixels = np.zeros((224, 224, 3), np.uint8)
    reader = DenseClipWindows(25, sampling=_sampling())
    list(reader.batches((pts, pixels) for pts in (5.0, 5.04, 5.10)))
    assert reader.edges == pytest.approx([0.0, 0.04, 0.10, 0.16])


def test_reader_encodes_overlapping_windows_from_a_reused_decoder_buffer():
    buffer = np.empty((16, 16, 3), np.uint8)

    def decoded_frames():
        for index in range(6):
            buffer.fill(index)
            yield index / 30, buffer

    reader = DenseClipWindows(
        30, sampling=_sampling(clip_frames=4, stride_frames=2, frame_side=16)
    )
    (clips,) = reader.batches(decoded_frames())
    np.testing.assert_array_equal(clips[:, :, 0, 0, 0], [[0, 1, 2, 3], [2, 3, 4, 5]])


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


@pytest.fixture
def package_config():
    return {
        "schema_version": 1,
        "architecture": "tridetplus-videomaev2-vitb",
        "resize": "tensor_bilinear_noaa",
        "confidence": 0.5,
        "clip_frames": 16,
        "stride_frames": 4,
        "frame_side": 224,
        "normalization": "imagenet",
        "pooling": "mean_then_norm",
        "detector": {
            "levels": 6,
            "head_layers": 4,
            "bins": 16,
            "pre_nms_topk": 8000,
            "max_segments": 8000,
            "pre_nms_threshold": 0.001,
            "min_duration": 0.05,
            "sigma": 0.5,
            "min_score": 0.001,
        },
    }


@torch.no_grad()
def test_detector_uses_class_specific_gaussians_in_both_directions(package_config):
    from inference_models.models.tridetplus.detector import TemporalDetector

    config = dict(package_config["detector"], levels=1, head_layers=2, bins=4)
    model = TemporalDetector(2, config).eval()
    for head in (model.cls_head, model.start_head, model.end_head):
        head.cls_head.conv.weight.zero_()
        head.cls_head.conv.bias.zero_()

    # Each class has a different start and end. High precision concentrates
    # both distributions on one bin, even when the boundary evidence is flat.
    model.reg_head.projection.weight.zero_()
    centers = torch.tensor([1.0, 3.0, 4.0, 1.0])
    model.reg_head.projection.bias.copy_(
        torch.cat((centers.expm1().log(), torch.full((4,), 40.0)))
    )
    bounds, scores, labels = model(torch.zeros(5, 768))
    for label, width in enumerate((5, 4)):
        spans = bounds[labels == label]
        np.testing.assert_allclose(spans[:, 1] - spans[:, 0], width)
        np.testing.assert_allclose(
            np.sort(spans[:, 0]), np.arange(5) - centers[label].item(), atol=1e-5
        )
    np.testing.assert_allclose(scores, 0.5)


@pytest.mark.parametrize(
    "levels, length, expected", [(1, 5, 5), (3, 8, 8), (6, 33, 64), (8, 1, 128)]
)
@torch.no_grad()
def test_detector_pads_to_coarsest_stride(package_config, levels, length, expected):
    from inference_models.models.tridetplus.detector import TemporalDetector

    config = dict(package_config["detector"], levels=levels, head_layers=2)
    model = TemporalDetector(2, config).eval()
    sizes = []
    model.backbone.embd[0].register_forward_pre_hook(
        lambda module, args: sizes.append(args[0].size(-1))
    )
    model(torch.zeros(length, 768))
    assert sizes == [expected]


@torch.no_grad()
def test_channel_norm_keeps_invalid_positions_zero_with_learned_bias():
    from inference_models.models.tridetplus.detector import _ChannelNorm

    norm = _ChannelNorm()
    norm.bias.fill_(0.5)
    output = norm(torch.zeros(1, 768, 2), torch.tensor([[[True, False]]]))
    assert (output[..., 0] == 0.5).all()
    assert not output[..., 1].any()


def test_metadata_contract_is_whole_video_and_limits_architecture(
    tmp_path, package_config
):
    config = package_config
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
    config["detector"]["levels"] = 9
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="dimensions"):
        TriDetPlus.contract_from_package(str(tmp_path))


@pytest.mark.parametrize(
    "geometry",
    [
        {"clip_frames": 7},
        {"clip_frames": 2.0},
        {"clip_frames": 258},
        {"stride_frames": 0},
        {"stride_frames": True},
        {"stride_frames": 17},
        {"frame_side": 0},
        {"frame_side": 225},
        {"frame_side": 224.0},
        {"frame_side": 48},
        {"frame_side": 1088},
        {"clip_frames": 162, "frame_side": 512},
    ],
)
def test_package_rejects_invalid_geometry(tmp_path, package_config, geometry):
    (tmp_path / "class_names.txt").write_text("action\n")
    (tmp_path / "inference_config.json").write_text(
        json.dumps(package_config | geometry)
    )
    with pytest.raises(ValueError, match="clip_frames|stride_frames|frame_side|tokens"):
        TriDetPlus.contract_from_package(str(tmp_path))


@pytest.mark.parametrize("frames, side", [(64, 384), (160, 512), (256, 384)])
def test_longer_clips_bound_batch_size_and_decoded_frames(
    tmp_path, package_config, frames, side
):
    package_config.update(clip_frames=frames, stride_frames=64, frame_side=side)
    (tmp_path / "class_names.txt").write_text("action\n")
    (tmp_path / "inference_config.json").write_text(json.dumps(package_config))
    sampling = TriDetPlus.contract_from_package(str(tmp_path)).video_sampling
    assert sampling.min_frames == frames
    dense = sampling.dense_clips
    assert dense.clips_per_batch == 1
    assert dense.max_frames <= 16399 < dense.max_frames + dense.stride_frames


def test_non_native_geometry_encodes_and_localizes(
    tmp_path, package_config, monkeypatch
):
    from safetensors.torch import save_file
    from transformers import VideoMAEConfig
    from transformers.models.videomae.modeling_videomae import (
        get_sinusoid_encoding_table,
    )

    from inference_models.models.tridetplus import model as tridet

    def small_encoder_config(**kwargs):
        return VideoMAEConfig(**(kwargs | {"num_hidden_layers": 1}))

    class KnownBounds(torch.nn.Module):
        def __init__(self, classes, config):
            super().__init__()

        def forward(self, features):
            end = len(features)
            return np.array([[end - 2.0, float(end)]]), np.array([0.9]), np.array([0])

    monkeypatch.setattr(tridet, "VideoMAEConfig", small_encoder_config)
    monkeypatch.setattr(tridet, "TemporalDetector", KnownBounds)
    package_config.update(clip_frames=8, stride_frames=3, frame_side=112)
    (tmp_path / "class_names.txt").write_text("action\n")
    (tmp_path / "inference_config.json").write_text(json.dumps(package_config))
    contract = TriDetPlus.contract_from_package(str(tmp_path))
    network = torch.nn.Module()
    network.encoder = _encoder(contract.video_sampling.dense_clips)
    save_file(network.state_dict(), str(tmp_path / "model.safetensors"))
    model = TriDetPlus.from_pretrained(str(tmp_path), device=torch.device("cpu"))
    native = get_sinusoid_encoding_table(8 * 14 * 14, 768).reshape(8, 14, 14, 768)
    positions = model.network.encoder.videomae.embeddings.position_embeddings
    assert positions.shape == (1, 4 * 7 * 7, 768)
    torch.testing.assert_close(positions[0, 0], native[:2, :2, :2].mean((0, 1, 2)))
    frames = [np.zeros((128, 128, 3), np.uint8)] * 13
    assert model.infer(frames[:7], fps=1) == []
    (prediction,) = model.infer(frames[:10], fps=1)
    assert (prediction.start_frame_idx, prediction.end_frame_idx) == (1, 6)
    encode_clips = model.encode_clips
    encoded = []

    def encode_batch(clips, **kwargs):
        encoded.append(len(clips))
        return encode_clips(clips, **kwargs)

    def decoded_frames():
        for index, frame in enumerate(frames):
            if index == 11:
                assert encoded == [2]
            yield frame

    monkeypatch.setattr(model, "encode_clips", encode_batch)
    (prediction,) = model.infer(decoded_frames(), fps=1)
    assert (prediction.start_frame_idx, prediction.end_frame_idx) == (4, 9)

    package_config["sample_fps"] = 2
    (tmp_path / "inference_config.json").write_text(json.dumps(package_config))
    sampled_model = TriDetPlus.from_pretrained(
        str(tmp_path), device=torch.device("cpu")
    )
    (prediction,) = sampled_model.infer(frames * 2, fps=4)
    assert (prediction.start_frame_idx, prediction.end_frame_idx) == (8, 19)


def test_oblique_rotation_checks_expanded_canvas_before_allocating(monkeypatch):
    from types import SimpleNamespace

    from inference_models.models.common import video_clips

    monkeypatch.setattr(video_clips, "MAX_FRAME_PIXELS", 10_000)
    frame = SimpleNamespace(width=100, height=100, rotation=45)
    with pytest.raises(VideoLimitError, match="Rotated frame"):
        video_clips._display_rgb(frame)
