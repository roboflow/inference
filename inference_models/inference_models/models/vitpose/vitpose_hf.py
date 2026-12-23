"""Hugging Face ViTPose two-stage human pose estimation model.

ViTPose is a top-down pose estimator that predicts per-person keypoints given
person bounding boxes. ``ViTPoseHF`` pairs an ``inference_models`` object
detector (``rfdetr-large`` by default, loaded via ``AutoModel``) with
``VitPoseForPoseEstimation`` so multi-person images and video streams work out
of the box, while also accepting caller-supplied ``boxes`` overrides or
operating in detector-less single-person crop mode.
"""

import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
import torch
from filelock import FileLock
from PIL import Image
from transformers import AutoImageProcessor, VitPoseForPoseEstimation

from inference_models.configuration import DEFAULT_DEVICE
from inference_models.entities import ColorFormat, Confidence, ImageDimensions
from inference_models.errors import CorruptedModelPackageError, ModelInputError
from inference_models.models.base.keypoints_detection import (
    KeyPoints,
    KeyPointsDetectionModel,
)
from inference_models.models.base.object_detection import (
    Detections,
    ObjectDetectionModel,
)
from inference_models.models.common.roboflow.model_packages import (
    PreProcessingMetadata,
    StaticCropOffset,
)
from inference_models.models.common.torch import torch_default_dtype_lock

DEFAULT_VITPOSE_MODEL_ID = "usyd-community/vitpose-base-simple"
DEFAULT_DETECTOR_MODEL_ID = "rfdetr-large"
DEFAULT_CONFIDENCE = 0.4
DEFAULT_KEYPOINT_THRESHOLD = 0.0
DEFAULT_MAX_DETECTIONS = 300
DEFAULT_DATASET_INDEX = 0
DETECTOR_DEPENDENCY = "detector"
PERSON_CLASS_NAME = "person"

COCO_PERSON_KEYPOINT_NAMES: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

COCO_PERSON_SKELETON: List[Tuple[int, int]] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

ImagesInput = Union[
    torch.Tensor,
    List[torch.Tensor],
    np.ndarray,
    List[np.ndarray],
    Image.Image,
    List[Image.Image],
]
BoxesInput = Sequence[Union[torch.Tensor, np.ndarray, Sequence[Sequence[float]]]]
ViTPoseResult = Tuple[List[KeyPoints], List[Detections]]


def _resolve_confidence_threshold(confidence: Optional[Confidence]) -> float:
    if confidence is None or confidence == "default":
        return DEFAULT_CONFIDENCE

    return float(confidence)


def _resolve_download_lock(
    *,
    model_name_or_path: str,
    cache_dir: Optional[Union[str, Path]],
    local_files_only: bool,
) -> Any:
    if local_files_only:
        return nullcontext()

    base_cache_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    )
    lock_dir = base_cache_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(model_name_or_path).encode("utf-8")).hexdigest()[:16]
    lock_path = lock_dir / f"vitpose-{digest}.lock"
    download_lock = FileLock(str(lock_path))

    return download_lock


def _resolve_person_class_ids(
    detector_model: Optional[ObjectDetectionModel],
) -> Set[int]:
    if detector_model is None:
        return {0}

    class_names = getattr(detector_model, "class_names", None) or []
    matched = {
        index
        for index, name in enumerate(class_names)
        if str(name).strip().lower() == PERSON_CLASS_NAME
    }
    if matched:
        return matched

    # Single-class custom person detectors may use a different label name.
    if len(class_names) == 1:
        return {0}

    return set()


def _resolve_keypoint_names(pose_model: Any) -> Tuple[List[str], List[Tuple[int, int]]]:
    config = getattr(pose_model, "config", None)
    id2label = getattr(config, "id2label", None) if config is not None else None
    num_labels = getattr(config, "num_labels", None) if config is not None else None

    if num_labels == len(COCO_PERSON_KEYPOINT_NAMES) or (
        isinstance(id2label, dict) and len(id2label) == len(COCO_PERSON_KEYPOINT_NAMES)
    ):
        return list(COCO_PERSON_KEYPOINT_NAMES), list(COCO_PERSON_SKELETON)

    if isinstance(id2label, dict) and id2label:
        ordered_names = [
            str(id2label[index]).strip().lower().replace(" ", "_")
            for index in sorted(int(key) for key in id2label.keys())
            if index in id2label or str(index) in id2label
        ]
        if ordered_names:
            return ordered_names, []

    if isinstance(num_labels, int) and num_labels > 0:
        generated_names = [f"keypoint_{index}" for index in range(num_labels)]
        return generated_names, []

    return list(COCO_PERSON_KEYPOINT_NAMES), list(COCO_PERSON_SKELETON)


def _uses_moe_dataset_index(pose_model: Any) -> bool:
    config = getattr(pose_model, "config", None)
    backbone_config = (
        getattr(config, "backbone_config", None) if config is not None else None
    )
    num_experts = (
        getattr(backbone_config, "num_experts", 1) if backbone_config is not None else 1
    )

    return bool(num_experts is not None and int(num_experts) > 1)


def _to_uint8_hwc(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = array[:, :, None]

    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)

    if array.shape[2] != 3:
        raise ModelInputError(
            message=f"ViTPose expects 3-channel images, got shape {array.shape}.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )

    if array.dtype != np.uint8:
        array = array.astype(np.float32)
        if array.size and array.max() <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)

    return array


def _images_to_numpy_rgb(
    images: ImagesInput,
    *,
    input_color_format: Optional[ColorFormat] = None,
) -> List[np.ndarray]:
    if isinstance(images, Image.Image):
        image_list: Sequence[Any] = [images]
    elif isinstance(images, (np.ndarray, torch.Tensor)):
        if images.ndim == 4:
            image_list = list(images)
        elif images.ndim == 3:
            image_list = [images]
        else:
            raise ModelInputError(
                message=f"ViTPose expects images with 3 or 4 dimensions, got {images.ndim}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )
    elif isinstance(images, (list, tuple)):
        if not images:
            raise ModelInputError(
                message="ViTPose received an empty image batch.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )
        image_list = images
    else:
        raise ModelInputError(
            message=f"Unsupported image input type for ViTPose: {type(images).__name__}.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )

    rgb_images: List[np.ndarray] = []
    for image in image_list:
        if isinstance(image, Image.Image):
            rgb_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
            rgb_images.append(np.ascontiguousarray(rgb_array))
            continue

        if isinstance(image, torch.Tensor):
            color_format = input_color_format or "rgb"
            tensor_image = image.detach().cpu()
            if tensor_image.ndim != 3:
                raise ModelInputError(
                    message=f"ViTPose expects CHW torch images, got shape {tuple(tensor_image.shape)}.",
                    help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                )
            if tensor_image.shape[0] in (1, 3) and tensor_image.shape[2] not in (1, 3):
                tensor_image = tensor_image.permute(1, 2, 0)
            array = tensor_image.numpy()
        else:
            color_format = input_color_format or "bgr"
            array = np.asarray(image)

        array = _to_uint8_hwc(array)
        if color_format == "bgr":
            array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        rgb_images.append(np.ascontiguousarray(array))

    return rgb_images


def _identity_pre_processing_metadata(image: np.ndarray) -> PreProcessingMetadata:
    size = ImageDimensions(height=image.shape[0], width=image.shape[1])
    metadata = PreProcessingMetadata(
        pad_left=0,
        pad_top=0,
        pad_right=0,
        pad_bottom=0,
        original_size=size,
        size_after_pre_processing=size,
        inference_size=size,
        scale_width=1.0,
        scale_height=1.0,
        static_crop_offset=StaticCropOffset(
            offset_x=0,
            offset_y=0,
            crop_width=size.width,
            crop_height=size.height,
        ),
    )

    return metadata


def _xyxy_to_xywh(boxes_xyxy: np.ndarray) -> List[List[float]]:
    if boxes_xyxy.size == 0:
        return []

    boxes_xywh = boxes_xyxy.astype(np.float32, copy=True)
    boxes_xywh[:, 2] = np.maximum(boxes_xywh[:, 2] - boxes_xywh[:, 0], 1.0)
    boxes_xywh[:, 3] = np.maximum(boxes_xywh[:, 3] - boxes_xywh[:, 1], 1.0)
    converted = boxes_xywh.tolist()

    return converted


def _normalize_external_boxes(
    boxes: BoxesInput,
    *,
    num_images: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if len(boxes) != num_images:
        raise ModelInputError(
            message=f"Expected boxes for {num_images} images, got {len(boxes)}.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )

    normalized: List[Tuple[np.ndarray, np.ndarray]] = []
    for image_boxes in boxes:
        if isinstance(image_boxes, torch.Tensor):
            boxes_array = image_boxes.detach().cpu().numpy().astype(np.float32)
        else:
            boxes_array = np.asarray(image_boxes, dtype=np.float32)

        if boxes_array.size == 0:
            empty_boxes = np.zeros((0, 4), dtype=np.float32)
            empty_scores = np.zeros((0,), dtype=np.float32)
            normalized.append((empty_boxes, empty_scores))
            continue

        if boxes_array.ndim != 2 or boxes_array.shape[1] != 4:
            raise ModelInputError(
                message=f"Each image's boxes must have shape (N, 4) in xyxy format, got {boxes_array.shape}.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        scores_array = np.ones((boxes_array.shape[0],), dtype=np.float32)
        normalized.append((boxes_array, scores_array))

    return normalized


class ViTPoseHF(
    KeyPointsDetectionModel[
        List[np.ndarray], List[PreProcessingMetadata], ViTPoseResult
    ]
):
    """Two-stage human pose estimation model backed by Hugging Face ViTPose.

    Uses an ``inference_models`` object detector (``rfdetr-large`` by default)
    to localize people in each frame and ``VitPoseForPoseEstimation`` to
    estimate keypoints per detected person. Callers may also supply a custom
    ``detector_model``, pass ``boxes`` directly per inference call to skip
    stage-1 detection, or disable stage-1 detection (``detector_model_id=None``)
    for full-image single-person fallback.
    """

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = DEFAULT_VITPOSE_MODEL_ID,
        *,
        device: torch.device = DEFAULT_DEVICE,
        local_files_only: bool = False,
        detector_model: Optional[ObjectDetectionModel] = None,
        detector_model_id: Optional[str] = DEFAULT_DETECTOR_MODEL_ID,
        detector_kwargs: Optional[Dict[str, Any]] = None,
        model_dependencies: Optional[Dict[str, Any]] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        token: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        dataset_index: int = DEFAULT_DATASET_INDEX,
        **kwargs,
    ) -> "ViTPoseHF":
        """Load ViTPose and an optional stage-1 person detector.

        Args:
            model_name_or_path (str): Hugging Face repository ID or local directory
                for the ViTPose checkpoint.
            device (torch.device): Target torch device for pose inference.
            local_files_only (bool): If True, load ViTPose only from local
                files/cache without contacting Hugging Face Hub.
            detector_model (Optional[ObjectDetectionModel]): Pre-loaded stage-1
                object detection model. Takes precedence over ``detector_model_id``.
            detector_model_id (Optional[str]): ``inference_models`` model ID or
                local package path for the stage-1 person detector (default
                ``"rfdetr-large"``). Pass ``None`` to disable stage-1 detection.
            detector_kwargs (Optional[Dict[str, Any]]): Extra keyword arguments
                forwarded to ``AutoModel.from_pretrained`` when loading
                ``detector_model_id``.
            model_dependencies (Optional[Dict[str, Any]]): Dependency models supplied
                by ``AutoModel`` when loaded as a composite package (reads the
                ``"detector"`` dependency if present).
            cache_dir (Optional[Union[str, Path]]): Optional cache directory for
                downloaded Hugging Face files.
            token (Optional[str]): Optional Hugging Face Hub authentication token.
            dtype (Optional[torch.dtype]): Optional parameter dtype override.
            dataset_index (int): Expert dataset index for ViTPose+ MoE checkpoints
                (``0`` corresponds to COCO human pose).
            **kwargs: Unused additional keyword arguments from auto-loaders.

        Returns:
            ViTPoseHF: Initialized pose estimation model.

        Raises:
            CorruptedModelPackageError: If a supplied ``detector`` dependency is not
                an ``ObjectDetectionModel``.
        """
        resolved_detector = detector_model
        if (
            resolved_detector is None
            and model_dependencies is not None
            and DETECTOR_DEPENDENCY in model_dependencies
        ):
            dependency = model_dependencies[DETECTOR_DEPENDENCY]
            if not isinstance(dependency, ObjectDetectionModel):
                raise CorruptedModelPackageError(
                    message=f"Dependency `{DETECTOR_DEPENDENCY}` must be an object detection model, "
                    f"got {type(dependency).__name__}.",
                    help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
                )
            resolved_detector = dependency

        if resolved_detector is None and detector_model_id is not None:
            from inference_models.models.auto_loaders.core import AutoModel

            resolved_detector = AutoModel.from_pretrained(
                model_id_or_path=detector_model_id,
                device=device,
                **(detector_kwargs or {}),
            )

        resolved_cache_dir = str(Path(cache_dir)) if cache_dir is not None else None
        hf_kwargs: dict = {"local_files_only": local_files_only}
        if resolved_cache_dir is not None:
            hf_kwargs["cache_dir"] = resolved_cache_dir
        if token is not None:
            hf_kwargs["token"] = token

        download_lock = _resolve_download_lock(
            model_name_or_path=model_name_or_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        with download_lock:
            with torch_default_dtype_lock():
                pose_model = VitPoseForPoseEstimation.from_pretrained(
                    model_name_or_path,
                    **hf_kwargs,
                )
                pose_model = (
                    pose_model.to(device=device, dtype=dtype)
                    if dtype is not None
                    else pose_model.to(device)
                )
                pose_model.eval()

            pose_processor = AutoImageProcessor.from_pretrained(
                model_name_or_path,
                **hf_kwargs,
            )

        instance = cls(
            pose_model=pose_model,
            pose_processor=pose_processor,
            detector_model=resolved_detector,
            device=device,
            dtype=dtype,
            dataset_index=dataset_index,
        )

        return instance

    def __init__(
        self,
        pose_model: Any,
        pose_processor: Any,
        *,
        detector_model: Optional[ObjectDetectionModel] = None,
        device: torch.device = DEFAULT_DEVICE,
        dtype: Optional[torch.dtype] = None,
        dataset_index: int = DEFAULT_DATASET_INDEX,
    ):
        """Initialize a ViTPoseHF model instance from pre-loaded components.

        Args:
            pose_model (Any): Loaded ``VitPoseForPoseEstimation`` module.
            pose_processor (Any): Loaded ``VitPoseImageProcessor`` instance.
            detector_model (Optional[ObjectDetectionModel]): Optional stage-1
                ``inference_models`` object detector.
            device (torch.device): Device on which pose inference executes.
            dtype (Optional[torch.dtype]): Optional floating-point input dtype.
            dataset_index (int): Default MoE expert index for ViTPose+ models.
        """
        self._pose_model = pose_model
        self._pose_processor = pose_processor
        self._detector_model = detector_model
        self._person_class_ids = _resolve_person_class_ids(detector_model)
        self._device = device
        self._dtype = dtype
        self._dataset_index = int(dataset_index)
        self._uses_moe = _uses_moe_dataset_index(pose_model)
        self._lock = Lock()

        keypoint_names, skeleton = _resolve_keypoint_names(pose_model)
        self._class_names = [PERSON_CLASS_NAME]
        self._key_points_classes = [keypoint_names]
        self._skeletons = [skeleton]
        self._num_keypoints = len(keypoint_names)

    @property
    def class_names(self) -> List[str]:
        """Return object class names supported by this model.

        Returns:
            List[str]: Single-element list ``["person"]``.
        """
        return self._class_names

    @property
    def key_points_classes(self) -> List[List[str]]:
        """Return per-object-class keypoint names.

        Returns:
            List[List[str]]: Nested list containing keypoint names for ``person``.
        """
        return self._key_points_classes

    @property
    def skeletons(self) -> List[List[Tuple[int, int]]]:
        """Return per-object-class skeleton edge index pairs.

        Returns:
            List[List[Tuple[int, int]]]: Nested list of ``(start_idx, end_idx)`` edges.
        """
        return self._skeletons

    def pre_process(
        self,
        images: ImagesInput,
        input_color_format: Optional[ColorFormat] = None,
        **kwargs,
    ) -> Tuple[List[np.ndarray], List[PreProcessingMetadata]]:
        """Normalize input images to uint8 RGB arrays with identity metadata.

        Args:
            images (ImagesInput): Single image or batch as NumPy array(s), PyTorch
                tensor(s), or PIL image(s).
            input_color_format (Optional[ColorFormat]): Color channel order of input
                images (``"bgr"`` or ``"rgb"``). Defaults to ``"bgr"`` for NumPy and
                ``"rgb"`` for PyTorch tensors.
            **kwargs: Ignored extra preprocessing arguments for interface compatibility.

        Returns:
            Tuple[List[np.ndarray], List[PreProcessingMetadata]]: Contiguous RGB
            images and matching identity preprocessing metadata.
        """
        rgb_images = _images_to_numpy_rgb(
            images,
            input_color_format=input_color_format,
        )
        metadata = [_identity_pre_processing_metadata(image) for image in rgb_images]

        return rgb_images, metadata

    def forward(
        self,
        pre_processed_images: List[np.ndarray],
        confidence: Confidence = "default",
        key_points_threshold: float = DEFAULT_KEYPOINT_THRESHOLD,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
        boxes: Optional[BoxesInput] = None,
        dataset_index: Optional[int] = None,
        **kwargs,
    ) -> ViTPoseResult:
        """Run stage-1 person detection (if needed) and stage-2 ViTPose estimation.

        Args:
            pre_processed_images (List[np.ndarray]): List of ``(H, W, 3)`` RGB images.
            confidence (Confidence): Detection confidence threshold or ``"default"``.
            key_points_threshold (float): Minimum confidence for keypoints to remain
                visible; keypoints below this threshold have confidence zeroed out.
            max_detections (int): Maximum number of person detections per image.
            boxes (Optional[BoxesInput]): Optional per-image person boxes in ``xyxy``
                pixel coordinates; when provided, stage-1 detection is skipped.
            dataset_index (Optional[int]): Optional MoE expert index override for
                ViTPose+ models.
            **kwargs: Ignored extra arguments for compatibility with pipeline configs.

        Returns:
            ViTPoseResult: Tuple of ``(List[KeyPoints], List[Detections])`` aligned
            per image.
        """
        conf_threshold = _resolve_confidence_threshold(confidence)
        kp_threshold = (
            float(key_points_threshold)
            if key_points_threshold is not None
            else DEFAULT_KEYPOINT_THRESHOLD
        )
        max_det = (
            int(max_detections)
            if max_detections is not None
            else DEFAULT_MAX_DETECTIONS
        )
        effective_dataset_index = (
            self._dataset_index if dataset_index is None else int(dataset_index)
        )

        pil_images = [Image.fromarray(image) for image in pre_processed_images]

        with self._lock, torch.inference_mode():
            if boxes is not None:
                per_image_boxes = _normalize_external_boxes(
                    boxes,
                    num_images=len(pil_images),
                )
            elif self._detector_model is not None:
                per_image_boxes = self._detect_people(
                    pre_processed_images,
                    confidence_threshold=conf_threshold,
                    max_detections=max_det,
                )
            else:
                per_image_boxes = [
                    (
                        np.array(
                            [[0.0, 0.0, float(image.width), float(image.height)]],
                            dtype=np.float32,
                        ),
                        np.array([1.0], dtype=np.float32),
                    )
                    for image in pil_images
                ]

            keypoints_list, detections_list = self._estimate_poses(
                pil_images,
                per_image_boxes=per_image_boxes,
                key_points_threshold=kp_threshold,
                dataset_index=effective_dataset_index,
            )

        return keypoints_list, detections_list

    def post_process(
        self,
        model_results: ViTPoseResult,
        pre_processing_meta: List[PreProcessingMetadata],
        **kwargs,
    ) -> Tuple[List[KeyPoints], Optional[List[Detections]]]:
        """Return post-processed keypoints and person detections.

        Args:
            model_results (ViTPoseResult): Output produced by ``forward``.
            pre_processing_meta (List[PreProcessingMetadata]): Image metadata list.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Tuple[List[KeyPoints], Optional[List[Detections]]]: Keypoints and
            corresponding person bounding-box detections per image.
        """
        return model_results

    def _move_inputs(self, inputs: dict) -> dict:
        moved = {}
        for key, value in inputs.items():
            if not torch.is_tensor(value):
                moved[key] = value
                continue

            if self._dtype is not None and value.is_floating_point():
                moved[key] = value.to(device=self._device, dtype=self._dtype)
            else:
                moved[key] = value.to(device=self._device)

        return moved

    def _detect_people(
        self,
        images_rgb: List[np.ndarray],
        *,
        confidence_threshold: float,
        max_detections: int,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        detector_results: List[Detections] = self._detector_model.infer(
            images_rgb,
            input_color_format="rgb",
            confidence=confidence_threshold,
            max_detections=max_detections,
        )

        per_image_boxes: List[Tuple[np.ndarray, np.ndarray]] = []
        for detections in detector_results:
            class_ids = detections.class_id.detach().cpu().numpy().astype(np.int64)
            xyxy = detections.xyxy.detach().cpu().to(torch.float32).numpy()
            scores = detections.confidence.detach().cpu().to(torch.float32).numpy()

            person_mask = np.isin(class_ids, list(self._person_class_ids))
            xyxy = xyxy[person_mask]
            scores = scores[person_mask]

            if scores.size > max_detections:
                top_indices = np.argsort(-scores)[:max_detections]
                xyxy = xyxy[top_indices]
                scores = scores[top_indices]

            per_image_boxes.append((xyxy, scores))

        return per_image_boxes

    def _estimate_poses(
        self,
        pil_images: List[Image.Image],
        *,
        per_image_boxes: List[Tuple[np.ndarray, np.ndarray]],
        key_points_threshold: float,
        dataset_index: int,
    ) -> ViTPoseResult:
        non_empty_indices: List[int] = []
        non_empty_images: List[Image.Image] = []
        non_empty_boxes_xywh: List[List[List[float]]] = []

        for image_index, (image, (boxes_xyxy, _)) in enumerate(
            zip(pil_images, per_image_boxes)
        ):
            if boxes_xyxy.shape[0] == 0:
                continue

            non_empty_indices.append(image_index)
            non_empty_images.append(image)
            non_empty_boxes_xywh.append(_xyxy_to_xywh(boxes_xyxy))

        pose_results_by_image: dict = {}
        if non_empty_images:
            pose_inputs = self._pose_processor(
                images=non_empty_images,
                boxes=non_empty_boxes_xywh,
                return_tensors="pt",
            )
            pose_inputs = self._move_inputs(pose_inputs)

            forward_kwargs = dict(pose_inputs)
            if self._uses_moe:
                batch_instances = pose_inputs["pixel_values"].shape[0]
                forward_kwargs["dataset_index"] = torch.full(
                    (batch_instances,),
                    dataset_index,
                    dtype=torch.long,
                    device=self._device,
                )

            pose_outputs = self._pose_model(**forward_kwargs)
            decoded_poses = self._pose_processor.post_process_pose_estimation(
                pose_outputs,
                boxes=non_empty_boxes_xywh,
            )
            for image_index, image_poses in zip(non_empty_indices, decoded_poses):
                pose_results_by_image[image_index] = image_poses

        keypoints_list: List[KeyPoints] = []
        detections_list: List[Detections] = []

        for image_index, (boxes_xyxy, box_scores) in enumerate(per_image_boxes):
            num_instances = int(boxes_xyxy.shape[0])
            if num_instances == 0:
                keypoints_list.append(self._empty_keypoints())
                detections_list.append(self._empty_detections())
                continue

            image_poses = pose_results_by_image.get(image_index, [])
            xy_tensor = torch.zeros(
                (num_instances, self._num_keypoints, 2),
                dtype=torch.float32,
                device=self._device,
            )
            kp_conf_tensor = torch.zeros(
                (num_instances, self._num_keypoints),
                dtype=torch.float32,
                device=self._device,
            )

            for instance_index, person_pose in enumerate(image_poses[:num_instances]):
                raw_keypoints = torch.as_tensor(
                    person_pose["keypoints"],
                    dtype=torch.float32,
                    device=self._device,
                )
                raw_scores = torch.as_tensor(
                    person_pose["scores"],
                    dtype=torch.float32,
                    device=self._device,
                )
                raw_labels = person_pose.get("labels")

                if raw_labels is not None:
                    label_indices = torch.as_tensor(
                        raw_labels,
                        dtype=torch.long,
                        device=self._device,
                    )
                    valid_mask = (label_indices >= 0) & (
                        label_indices < self._num_keypoints
                    )
                    label_indices = label_indices[valid_mask]
                    xy_tensor[instance_index, label_indices] = raw_keypoints[valid_mask]
                    kp_conf_tensor[instance_index, label_indices] = raw_scores[
                        valid_mask
                    ]
                else:
                    count = min(raw_keypoints.shape[0], self._num_keypoints)
                    xy_tensor[instance_index, :count] = raw_keypoints[:count]
                    kp_conf_tensor[instance_index, :count] = raw_scores[:count]

            kp_conf_tensor = torch.clamp(kp_conf_tensor, min=0.0, max=1.0)

            if key_points_threshold > 0.0:
                kp_conf_tensor = torch.where(
                    kp_conf_tensor >= key_points_threshold,
                    kp_conf_tensor,
                    torch.zeros_like(kp_conf_tensor),
                )

            class_ids = torch.zeros(
                (num_instances,),
                dtype=torch.int64,
                device=self._device,
            )
            det_conf_tensor = torch.as_tensor(
                box_scores,
                dtype=torch.float32,
                device=self._device,
            )
            xyxy_tensor = torch.as_tensor(
                boxes_xyxy,
                dtype=torch.float32,
                device=self._device,
            )

            keypoints_list.append(
                KeyPoints(
                    xy=xy_tensor,
                    class_id=class_ids,
                    confidence=kp_conf_tensor,
                    detection_confidence=det_conf_tensor,
                )
            )
            detections_list.append(
                Detections(
                    xyxy=xyxy_tensor,
                    class_id=class_ids,
                    confidence=det_conf_tensor,
                )
            )

        return keypoints_list, detections_list

    def _empty_keypoints(self) -> KeyPoints:
        empty = KeyPoints(
            xy=torch.zeros(
                (0, self._num_keypoints, 2),
                dtype=torch.float32,
                device=self._device,
            ),
            class_id=torch.zeros((0,), dtype=torch.int64, device=self._device),
            confidence=torch.zeros(
                (0, self._num_keypoints),
                dtype=torch.float32,
                device=self._device,
            ),
            detection_confidence=torch.zeros(
                (0,),
                dtype=torch.float32,
                device=self._device,
            ),
        )

        return empty

    def _empty_detections(self) -> Detections:
        empty = Detections(
            xyxy=torch.zeros((0, 4), dtype=torch.float32, device=self._device),
            class_id=torch.zeros((0,), dtype=torch.int64, device=self._device),
            confidence=torch.zeros((0,), dtype=torch.float32, device=self._device),
        )

        return empty
