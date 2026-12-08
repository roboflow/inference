"""Serve scored, overlapping action instances from a complete video."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from torch import nn

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.errors import ModelInputError
from inference_models.models.base.action_recognition import (
    WHOLE_VIDEO_MODE,
    ActionRecognitionContract,
    ActionRecognitionModel,
    ActionRecognitionPrediction,
    VideoSampling,
)
from inference_models.models.common.model_packages import get_model_package_contents
from inference_models.models.common.roboflow.post_processing import ConfidenceFilter

from .detector import TemporalDetector
from .encoder import VideoMAEBase
from .postprocess import feature_times, soft_nms
from .video import (
    FRAMES,
    MAX_STEPS,
    SIDE,
    STRIDE,
    ClipWindows,
    VideoLimitError,
    open_video,
)

ARCHITECTURE = "tridetplus-videomaev2-vitb"
CONTRACT_FILES = ("class_names.txt", "inference_config.json")


def _contract(directory):
    files = get_model_package_contents(
        model_package_dir=directory, elements=list(CONTRACT_FILES)
    )
    classes = Path(files["class_names.txt"]).read_text().splitlines()
    config = json.loads(Path(files["inference_config.json"]).read_text())
    required = {
        "schema_version",
        "architecture",
        "clock",
        "resize",
        "clip_frames",
        "stride_frames",
        "normalization",
        "pooling",
        "confidence",
        "detector",
    }
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(
            "Unexpected or missing fields in the TriDet+ package configuration."
        )
    if (
        config["schema_version"] != 1
        or config["architecture"] != ARCHITECTURE
        or not 1 <= len(classes) <= 256
        or len(set(classes)) != len(classes)
        or not all(c.strip() for c in classes)
    ):
        raise ValueError(
            "Invalid TriDet+ package version, architecture or class vocabulary."
        )
    if (
        config["resize"] not in ("tensor_bilinear_noaa", "pil_bilinear")
        or config["clock"] not in ("presentation", "frame_index")
        or config["normalization"] != "imagenet"
        or config["clip_frames"] != FRAMES
        or config["stride_frames"] != STRIDE
        or config["pooling"] != "mean_then_norm"
        or not 0 <= config["confidence"] <= 1
    ):
        raise ValueError("Unsupported TriDet+ input or confidence configuration.")
    detector = config["detector"]
    limits = {
        "levels": (1, 8),
        "head_layers": (2, 5),
        "bins": (1, 16),
        "pad_to": (1, MAX_STEPS),
        "pre_nms_topk": (1, 8000),
        "max_segments": (1, 8000),
    }
    scalars = {"k", "sigma", "min_score", "pre_nms_threshold", "min_duration"}
    if not isinstance(detector, dict) or set(detector) != limits.keys() | scalars:
        raise ValueError(
            "Unexpected or missing fields in the TriDet+ detector configuration."
        )
    if any(
        type(detector[name]) is not int or not low <= detector[name] <= high
        for name, (low, high) in limits.items()
    ):
        raise ValueError("Invalid TriDet+ detector dimensions or candidate limits.")
    if (
        detector["pad_to"] % (2 ** (detector["levels"] - 1))
        or not 0.5 <= detector["k"] <= 5
        or not 0 < detector["sigma"] <= 2
        or not 0 < detector["min_score"] <= 1
        or not 0 <= detector["pre_nms_threshold"] <= 1
        or not 0 <= detector["min_duration"] <= MAX_STEPS
    ):
        raise ValueError("Invalid TriDet+ padding or postprocessing configuration.")
    sampling = VideoSampling(
        mode=WHOLE_VIDEO_MODE,
        min_frames=FRAMES,
        offline_preprocessing={"resize": config["resize"], "clock": config["clock"]},
    )
    return config, ActionRecognitionContract(
        class_names=classes, video_sampling=sampling, supports_confidence=True
    )


class TriDetPlus(ActionRecognitionModel):
    """Run VideoMAEv2 on source-frame windows and localize actions across the video."""

    contract_files = CONTRACT_FILES
    supports_confidence = True

    @classmethod
    def contract_from_package(cls, package_dir):
        """Read the class vocabulary and offline video contract from a package."""
        _, contract = _contract(package_dir)
        return contract

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path,
        *,
        device=DEFAULT_DEVICE,
        recommended_parameters=None,
        **kwargs
    ):
        """Load the architecture and both sets of weights from a local package."""
        from safetensors.torch import load_file

        config, contract = _contract(model_name_or_path)
        files = get_model_package_contents(
            model_package_dir=model_name_or_path, elements=["model.safetensors"]
        )
        network = nn.Module()
        network.encoder = VideoMAEBase()
        network.detector = TemporalDetector(
            len(contract.class_names), config["detector"]
        )
        network.load_state_dict(
            load_file(files["model.safetensors"], device="cpu"), strict=True
        )
        return cls(network.eval().to(device), contract, config, recommended_parameters)

    def __init__(self, network, contract, config, recommended_parameters):
        self.network = network
        self.contract = contract
        self.config = config
        self.recommended_parameters = recommended_parameters
        self.confidence_threshold = config["confidence"]
        self.device = next(network.parameters()).device
        self._lock = Lock()

    @property
    def class_names(self):
        return self.contract.class_names

    @property
    def video_sampling(self):
        return self.contract.video_sampling

    @torch.inference_mode()
    def encode_clips(self, clips):
        """Encode at most two prepared RGB windows and return CPU feature rows."""
        if (
            not isinstance(clips, np.ndarray)
            or clips.dtype != np.uint8
            or clips.shape[1:] != (FRAMES, SIDE, SIDE, 3)
            or not 1 <= len(clips) <= 2
        ):
            raise ModelInputError(
                "Expected one or two 16-frame RGB uint8 windows at 224 pixels."
            )
        with self._lock:
            x = (
                torch.from_numpy(clips)
                .to(self.device)
                .permute(0, 4, 1, 2, 3)
                .float()
                .div_(255)
            )
            x.sub_(x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None, None])
            x.div_(x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None, None])
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                features = self.network.encoder(x)
            return features.half().cpu().numpy()

    @torch.inference_mode()
    def localize(
        self,
        features,
        edges,
        *,
        confidence="default",
        class_names=None,
        check_cancelled=lambda: None
    ):
        """Score a complete feature sequence against its source-frame boundaries in seconds."""
        if (
            not isinstance(features, np.ndarray)
            or features.ndim != 2
            or features.shape[1] != 768
            or features.dtype not in (np.float16, np.float32)
        ):
            raise ModelInputError(
                "Expected a matrix of 768-dimensional video features."
            )
        if len(features) > MAX_STEPS or len(edges) > MAX_STEPS * STRIDE + FRAMES:
            raise VideoLimitError("Video exceeds the feature-step limit.")
        edges = np.asarray(edges, dtype=np.float64)
        if (
            edges.ndim != 1
            or len(features) != max(0, 1 + (len(edges) - 1 - FRAMES) // STRIDE)
            or not np.isfinite(features).all()
            or not np.isfinite(edges).all()
            or (len(edges) and edges[0] != 0)
            or np.any(np.diff(edges) <= 0)
        ):
            raise ModelInputError("Features and source-frame boundaries do not align.")
        if not len(features):
            return []
        check_cancelled()
        with self._lock:
            bounds, scores, labels = self.network.detector(
                torch.from_numpy(features).to(self.device, dtype=torch.float32)
            )
        seconds = feature_times(bounds, edges)
        keep, scores = soft_nms(
            seconds,
            scores,
            labels,
            self.config["detector"],
            check_cancelled=check_cancelled,
        )
        seconds = np.clip(seconds[keep], 0, edges[-1])
        thresholds = ConfidenceFilter(
            confidence=confidence,
            recommended_parameters=self.recommended_parameters,
            default_confidence=self.confidence_threshold,
        ).get_threshold(self.class_names)
        thresholds = np.broadcast_to(np.asarray(thresholds), (len(self.class_names),))
        allowed = set(self.class_names if class_names is None else class_names)
        spans = []
        for (start, end), score, label in zip(seconds, scores, labels[keep]):
            name = self.class_names[label]
            if name in allowed and score >= thresholds[label] and end > start:
                first = max(0, int(np.searchsorted(edges, start, side="right")) - 1)
                last = min(
                    len(edges) - 2, int(np.searchsorted(edges, end, side="left")) - 1
                )
                if first <= last:
                    spans.append(
                        ActionRecognitionPrediction(first, last, name, float(score))
                    )
        return sorted(spans, key=lambda s: (s.start_frame_idx, s.class_name))

    def _run(self, reader, frames, confidence, class_names, check_cancelled):
        batches = [
            self.encode_clips(clips)
            for clips in reader.batches(frames, check_cancelled=check_cancelled)
        ]
        features = (
            np.concatenate(batches) if batches else np.empty((0, 768), np.float16)
        )
        return self.localize(
            features,
            reader.edges,
            confidence=confidence,
            class_names=class_names,
            check_cancelled=check_cancelled,
        )

    def infer_video(
        self,
        path,
        *,
        confidence="default",
        class_names=None,
        duration_limit=None,
        check_cancelled=lambda: None
    ):
        """Decode one local file and return instances, source FPS and decoded frame count."""
        with open_video(
            path,
            options=self.video_sampling.offline_preprocessing,
            duration_limit=duration_limit,
        ) as (reader, frames):
            spans = self._run(reader, frames, confidence, class_names, check_cancelled)
        return spans, reader.fps, reader.frame_count

    def infer(
        self,
        frames,
        class_names=None,
        fps=None,
        confidence="default",
        check_cancelled=None,
        **kwargs
    ):
        """Detect instances in a complete sequence of source frames at a constant FPS."""
        reader = ClipWindows(
            fps or 0.0, options=self.video_sampling.offline_preprocessing
        )
        frames = ((i / reader.fps, frame) for i, frame in enumerate(frames))
        return self._run(
            reader, frames, confidence, class_names, check_cancelled or (lambda: None)
        )
