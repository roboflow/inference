"""Serve scored, overlapping action instances from a complete video."""

import json
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Callable, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import VideoMAEConfig, VideoMAEForVideoClassification
from transformers.models.videomae.modeling_videomae import get_sinusoid_encoding_table

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.entities import Confidence
from inference_models.errors import ModelInputError, VideoLimitError
from inference_models.models.base.action_recognition import (
    WHOLE_VIDEO_MODE,
    ActionRecognitionContract,
    ActionRecognitionModel,
    ActionRecognitionPrediction,
    DenseClipSampling,
    VideoFilePredictions,
    VideoSampling,
)
from inference_models.models.common.model_packages import get_model_package_contents
from inference_models.models.common.roboflow.post_processing import ConfidenceFilter
from inference_models.models.common.video_clips import (
    MAX_SOURCE_FRAMES,
    DenseClipWindows,
    TimestampedFrame,
    open_dense_clip_video,
    sample_count,
)
from inference_models.weights_providers.entities import RecommendedParameters

from .detector import TemporalDetector
from .postprocess import feature_times, soft_nms

ARCHITECTURE = "tridetplus-videomaev2-vitb"
CONTRACT_FILES = ("class_names.txt", "inference_config.json")
NATIVE_FRAMES = 16
NATIVE_SIDE = 224
TUBELET = 2
PATCH = 16
FEATURE_DIM = 768
MAX_STEPS = 4096
NATIVE_TOKENS = (NATIVE_FRAMES // TUBELET) * (NATIVE_SIDE // PATCH) ** 2
MAX_CLIP_TOKENS = 81_920


def _encoder(sampling: DenseClipSampling) -> VideoMAEForVideoClassification:
    """Build VideoMAEv2 ViT-B, which is the VideoMAE network pooled by mean then norm."""
    encoder = VideoMAEForVideoClassification(
        VideoMAEConfig(
            image_size=sampling.frame_side,
            patch_size=PATCH,
            num_frames=sampling.clip_frames,
            tubelet_size=TUBELET,
            hidden_size=FEATURE_DIM,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            layer_norm_eps=1e-6,
            use_mean_pooling=True,
            num_labels=0,
        )
    )
    # transformers builds the pooled norm with PyTorch's default epsilon, while
    # VideoMAEv2 trains every norm at 1e-6.
    encoder.fc_norm.eps = 1e-6
    if (sampling.clip_frames, sampling.frame_side) != (NATIVE_FRAMES, NATIVE_SIDE):
        # Training interpolates the native space-time grid. Generating a longer
        # one-dimensional sinusoid assigns different positions to the same patches.
        native_side = NATIVE_SIDE // PATCH
        grid = get_sinusoid_encoding_table(NATIVE_TOKENS, FEATURE_DIM).reshape(
            1, NATIVE_FRAMES // TUBELET, native_side, native_side, FEATURE_DIM
        )
        side = sampling.frame_side // PATCH
        resized = F.interpolate(
            grid.permute(0, 4, 1, 2, 3),
            size=(sampling.clip_frames // TUBELET, side, side),
            mode="trilinear",
            align_corners=False,
        )
        encoder.videomae.embeddings.position_embeddings = resized.permute(
            0, 2, 3, 4, 1
        ).reshape(1, -1, FEATURE_DIM)
    return encoder


def _contract(directory: str) -> Tuple[dict, ActionRecognitionContract]:
    """Read and validate the recorded config, and the contract it implies."""
    files = get_model_package_contents(
        model_package_dir=directory, elements=list(CONTRACT_FILES)
    )
    classes = Path(files["class_names.txt"]).read_text().splitlines()
    config = json.loads(Path(files["inference_config.json"]).read_text())
    required = {
        "schema_version",
        "architecture",
        "resize",
        "clip_frames",
        "stride_frames",
        "frame_side",
        "normalization",
        "pooling",
        "confidence",
        "detector",
    }
    if not isinstance(config, dict) or set(config) - {"sample_fps"} != required:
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
        or config["normalization"] != "imagenet"
        or config["pooling"] != "mean_then_norm"
        or not 0 <= config["confidence"] <= 1
    ):
        raise ValueError("Unsupported TriDet+ input or confidence configuration.")
    rate = config.get("sample_fps")
    if rate is not None and (type(rate) not in (int, float) or not 0 < rate <= 30):
        raise ValueError("sample_fps must be greater than zero and at most 30.")
    frames = config["clip_frames"]
    stride = config["stride_frames"]
    side = config["frame_side"]
    if type(frames) is not int or not 2 <= frames <= 256 or frames % TUBELET:
        raise ValueError("clip_frames must be an even integer between 2 and 256.")
    if type(stride) is not int or not 1 <= stride <= frames:
        raise ValueError("stride_frames must be an integer between 1 and clip_frames.")
    if type(side) is not int or not 64 <= side <= 1080 or side % PATCH:
        raise ValueError(
            "frame_side must be between 64 and 1080 pixels and divisible by 16."
        )
    tokens = (frames // TUBELET) * (side // PATCH) ** 2
    if tokens > MAX_CLIP_TOKENS:
        raise ValueError(f"TriDet+ clips must not exceed {MAX_CLIP_TOKENS} tokens.")
    detector = config["detector"]
    limits = {
        "levels": (1, 8),
        "head_layers": (2, 5),
        "bins": (1, 16),
        "pre_nms_topk": (1, 8000),
        "max_segments": (1, 8000),
    }
    scalars = {"sigma", "min_score", "pre_nms_threshold", "min_duration"}
    # Earlier packages recorded a fixed padding length. Only the pyramid determines alignment.
    if isinstance(detector, dict) and "pad_to" in detector:
        limits["pad_to"] = (1, MAX_STEPS)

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
        not 0 < detector["sigma"] <= 2
        or not 0 < detector["min_score"] <= 1
        or not 0 <= detector["pre_nms_threshold"] <= 1
        or not 0 <= detector["min_duration"] <= MAX_STEPS
    ):
        raise ValueError("Invalid TriDet+ postprocessing configuration.")
    sampling = VideoSampling(
        mode=WHOLE_VIDEO_MODE,
        min_frames=frames,
        dense_clips=DenseClipSampling(
            sample_fps=rate,
            clip_frames=frames,
            stride_frames=stride,
            frame_side=side,
            resize=config["resize"],
            max_clips=min(MAX_STEPS, (MAX_SOURCE_FRAMES + 1 - frames) // stride),
            clips_per_batch=2 if tokens <= NATIVE_TOKENS else 1,
        ),
    )
    contract = ActionRecognitionContract(
        class_names=classes,
        video_sampling=sampling,
        supports_confidence=TriDetPlus.supports_confidence,
    )

    return config, contract


class TriDetPlus(ActionRecognitionModel):
    """Run VideoMAEv2 on source-frame windows and localize actions across the video."""

    contract_files = CONTRACT_FILES
    supports_confidence = True

    @classmethod
    def contract_from_package(cls, package_dir: str) -> ActionRecognitionContract:
        """Read the validated contract that ``from_pretrained`` loads under.

        Args:
            package_dir (str): Directory holding ``inference_config.json`` and
                ``class_names.txt``.

        Returns:
            ActionRecognitionContract: Classes and the dense clip contract.

        Raises:
            CorruptedModelPackageError: A contract file is missing.
            ValueError: The package records an unsupported contract.
        """
        _, contract = _contract(package_dir)

        return contract

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        device: torch.device = DEFAULT_DEVICE,
        recommended_parameters: Optional[RecommendedParameters] = None,
        **kwargs,
    ) -> "TriDetPlus":
        """Load the architecture and both sets of weights from a local package.

        Args:
            model_name_or_path: Directory containing the exported model package.
            device: Device used for inference.
            recommended_parameters: Model-eval thresholds supplied by the loader.
            **kwargs: Additional loader parameters.

        Returns:
            The loaded action-recognition model.
        """
        from safetensors.torch import load_file

        config, contract = _contract(model_name_or_path)
        files = get_model_package_contents(
            model_package_dir=model_name_or_path, elements=["model.safetensors"]
        )
        network = nn.Module()
        network.encoder = _encoder(contract.video_sampling.dense_clips)
        network.detector = TemporalDetector(
            len(contract.class_names), config["detector"]
        )
        network.load_state_dict(
            load_file(files["model.safetensors"], device="cpu"), strict=True
        )
        loaded_model = cls(
            network.eval().to(device),
            contract,
            config,
            recommended_parameters=recommended_parameters,
        )

        return loaded_model

    def __init__(
        self,
        network: nn.Module,
        contract: ActionRecognitionContract,
        config: dict,
        *,
        recommended_parameters: Optional[RecommendedParameters] = None,
    ):
        self.network = network
        self.contract = contract
        self.config = config
        self.recommended_parameters = recommended_parameters
        self.device = next(network.parameters()).device
        # Emulated BF16 on T4 forces attention to materialize the full score matrix.
        self._encoder_dtype = torch.float32
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            self._encoder_dtype = torch.bfloat16 if major >= 8 else torch.float16
        self._lock = Lock()

    @property
    def class_names(self) -> List[str]:
        return list(self.contract.class_names)

    @property
    def confidence_threshold(self) -> float:
        return self.config["confidence"]

    @property
    def video_sampling(self) -> VideoSampling:
        return self.contract.video_sampling

    @torch.inference_mode()
    def encode_clips(
        self,
        clips: np.ndarray,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> np.ndarray:
        """Encode prepared RGB clips into one feature row each.

        Args:
            clips: RGB uint8 clips with the shape and batch limit from the contract.
            check_cancelled: Request control invoked while waiting for admission.

        Returns:
            A float16 CPU array with one 768-dimensional row per clip.

        Raises:
            ModelInputError: The clips do not match the encoder input.
        """
        sampling = self.video_sampling.dense_clips
        shape = (sampling.clip_frames, sampling.frame_side, sampling.frame_side, 3)
        if (
            not isinstance(clips, np.ndarray)
            or clips.dtype != np.uint8
            or clips.shape[1:] != shape
            or not 1 <= len(clips) <= sampling.clips_per_batch
        ):
            raise ModelInputError(
                f"Expected 1 to {sampling.clips_per_batch} uint8 clips of shape {shape}."
            )
        with self._admit(check_cancelled):
            x = (
                torch.from_numpy(clips)
                .to(self.device)
                .permute(0, 1, 4, 2, 3)
                .float()
                .div_(255)
            )
            x.sub_(x.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None])
            x.div_(x.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None])
            with torch.autocast(
                self.device.type,
                dtype=self._encoder_dtype,
                enabled=self.device.type == "cuda",
            ):
                encoder = self.network.encoder
                tokens = encoder.videomae(pixel_values=x).last_hidden_state
                features = encoder.fc_norm(tokens.float().mean(dim=1))
            return features.half().cpu().numpy()

    @torch.inference_mode()
    def localize(
        self,
        features: np.ndarray,
        edges: Union[np.ndarray, List[float]],
        *,
        confidence: Optional[Confidence] = None,
        class_names: Optional[List[str]] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> List[ActionRecognitionPrediction]:
        """Find scored instances in the feature sequence of a complete video.

        Args:
            features: One row per encoded clip, in clip order.
            edges: Frame boundary times in seconds, one more than the frame
                count, starting at zero.
            confidence: Numeric override, model-eval recommendations with "best",
                or the package default with "default" or None.
            class_names: Optional subset of the model's class vocabulary.
            check_cancelled: Request control invoked before the detector runs
                and during suppression.

        Returns:
            Instances in source-frame indices, inclusive at both ends, sorted
            by start frame and class name.

        Raises:
            ModelInputError: The features and frame boundaries do not align.
            VideoLimitError: The sequence exceeds the feature-step limit.
        """
        if (
            not isinstance(features, np.ndarray)
            or features.ndim != 2
            or features.shape[1] != FEATURE_DIM
            or features.dtype not in (np.float16, np.float32)
        ):
            raise ModelInputError(
                f"Expected a matrix of {FEATURE_DIM}-dimensional video features."
            )
        sampling = self.video_sampling.dense_clips
        frames, stride = sampling.clip_frames, sampling.stride_frames
        if len(features) > sampling.max_clips:
            raise VideoLimitError(
                f"Video produces {len(features):,} windows at stride {stride}. "
                f"Whole-video inference supports up to {sampling.max_clips:,}."
            )
        if len(edges) > MAX_SOURCE_FRAMES + 1:
            raise VideoLimitError(
                f"Video exceeds the limit of {MAX_SOURCE_FRAMES:,} source frames."
            )
        edges = np.asarray(edges, dtype=np.float64)
        if (
            edges.ndim != 1
            or not np.isfinite(features).all()
            or not np.isfinite(edges).all()
            or (len(edges) and edges[0] != 0)
            or np.any(np.diff(edges) <= 0)
        ):
            raise ModelInputError("Features and source-frame boundaries do not align.")
        sampled_edges = edges
        if sampling.sample_fps is not None and len(edges) >= 2:
            count = sample_count(edges[-1], sampling.sample_fps, sampling)
            sampled_edges = np.append(np.arange(count) / sampling.sample_fps, edges[-1])
        if len(sampled_edges) > sampling.max_frames + 1 or len(features) != max(
            0, 1 + (len(sampled_edges) - 1 - frames) // stride
        ):
            raise ModelInputError("Features and sampled frame boundaries do not align.")
        if not len(features):
            return []
        if check_cancelled is None:
            check_cancelled = _never_cancelled
        with self._admit(check_cancelled):
            bounds, scores, labels = self.network.detector(
                torch.from_numpy(features).to(self.device, dtype=torch.float32)
            )
        seconds = feature_times(
            bounds, sampled_edges, clip_frames=frames, stride_frames=stride
        )
        keep, scores = soft_nms(
            seconds,
            scores,
            labels,
            self.config["detector"],
            check_cancelled=check_cancelled,
        )
        seconds = np.clip(seconds[keep], 0, edges[-1])
        thresholds = ConfidenceFilter(
            confidence="default" if confidence is None else confidence,
            recommended_parameters=self.recommended_parameters,
            default_confidence=self.confidence_threshold,
        ).get_threshold(self.class_names)
        thresholds = np.broadcast_to(np.asarray(thresholds), (len(self.class_names),))
        allowed = set(self.class_names if class_names is None else class_names)
        spans = []
        for (start, end), score, label in zip(seconds, scores, labels[keep]):
            name = self.contract.class_names[label]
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

    def infer_video(
        self,
        path: str,
        class_names: Optional[List[str]] = None,
        confidence: Optional[Confidence] = None,
        duration_limit_seconds: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
        **kwargs,
    ) -> VideoFilePredictions:
        """Decode one local file and detect the instances in all of it.

        Args:
            path: Local video file.
            class_names: Optional subset of the model's class vocabulary.
            confidence: Numeric override, model-eval recommendations with "best",
                or the package default with "default" or None.
            duration_limit_seconds: Longest video to decode, or None for no limit.
            check_cancelled: Request control invoked per decoded frame and
                around each model call.
            **kwargs: Additional inference parameters.

        Returns:
            Instances in source-frame indices, with the decoded frame rate and
            frame count.

        Raises:
            ModelInputError: The file is not a decodable video.
            VideoLimitError: The video exceeds the duration, pixel or
                feature-step limit.
        """
        with open_dense_clip_video(
            path,
            sampling=self.video_sampling.dense_clips,
            duration_limit_seconds=duration_limit_seconds,
        ) as (windows, frames):
            predictions, clips = self._run(
                windows, frames, confidence, class_names, check_cancelled
            )
        result = VideoFilePredictions(
            predictions=predictions,
            source_fps=windows.fps,
            frame_count=windows.frame_count,
            windows_classified=int(clips > 0),
        )

        return result

    def infer(
        self,
        frames: Iterable[Union[np.ndarray, torch.Tensor]],
        class_names: Optional[List[str]] = None,
        fps: Optional[float] = None,
        confidence: Optional[Confidence] = None,
        duration_seconds: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
        **kwargs,
    ) -> List[ActionRecognitionPrediction]:
        """Detect instances in a complete sequence of source frames.

        Args:
            frames: A finite iterable that yields RGB frames in source order.
                The encoder consumes batches as frames arrive.
            class_names: Optional subset of the model's class vocabulary.
            fps: Constant frame rate of the frames. Required.
            confidence: Numeric override, model-eval recommendations with "best",
                or the package default with "default" or None.
            duration_seconds: Unused; the frames are the whole video.
            check_cancelled: Request control invoked per frame and around each
                model call.
            **kwargs: Additional inference parameters.

        Returns:
            Instances in indices of ``frames``, inclusive at both ends.

        Raises:
            ModelInputError: The frames are not RGB uint8, or ``fps`` is missing.
        """
        windows = DenseClipWindows(fps or 0.0, sampling=self.video_sampling.dense_clips)
        timestamped = ((i / windows.fps, frame) for i, frame in enumerate(frames))
        predictions, _ = self._run(
            windows, timestamped, confidence, class_names, check_cancelled
        )

        return predictions

    def _run(
        self,
        windows: DenseClipWindows,
        frames: Iterable[TimestampedFrame],
        confidence: Optional[Confidence],
        class_names: Optional[List[str]],
        check_cancelled: Optional[Callable[[], None]],
    ) -> Tuple[List[ActionRecognitionPrediction], int]:
        batches = [
            self.encode_clips(clips, check_cancelled=check_cancelled)
            for clips in windows.batches(frames, check_cancelled=check_cancelled)
        ]
        features = (
            np.concatenate(batches)
            if batches
            else np.empty((0, FEATURE_DIM), np.float16)
        )
        predictions = self.localize(
            features,
            windows.edges,
            confidence=confidence,
            class_names=class_names,
            check_cancelled=check_cancelled,
        )
        return predictions, len(features)

    @contextmanager
    def _admit(self, check_cancelled: Optional[Callable[[], None]]) -> Iterator[None]:
        if check_cancelled is None:
            with self._lock:
                yield
        else:
            check_cancelled()
            while not self._lock.acquire(timeout=0.1):
                check_cancelled()
            try:
                check_cancelled()
                yield
                check_cancelled()
            finally:
                self._lock.release()


def _never_cancelled() -> None:
    return None
