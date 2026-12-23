"""Roboflow Inference adapter for Hugging Face ViTPose human pose estimation.

Exposes ``ViTPose`` as a ``keypoint-detection`` model compatible with
``get_model``, ``InferencePipeline.init``, ``ModelManager``, HTTP
``/infer/keypoints_detection``, and Workflows (both standard and tensor-native).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from inference.core.entities.requests.inference import InferenceRequest
from inference.core.entities.responses.inference import (
    InferenceResponse,
    InferenceResponseImage,
    KeypointsDetectionInferenceResponse,
    KeypointsPrediction,
)
from inference.core.env import (
    ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
    ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
    API_KEY,
    DEVICE,
    DISABLED_INFERENCE_MODELS_BACKENDS,
    HUGGINGFACE_TOKEN,
    MODEL_CACHE_DIR,
    OFFLINE_MODE,
    VALID_INFERENCE_MODELS_BACKENDS,
)
from inference.core.models.auto_model import AutoModel
from inference.core.models.base import Model
from inference.core.models.inference_models_adapters import model_keypoints_to_response
from inference.core.models.roboflow import DEFAULT_COLOR_PALETTE
from inference.core.roboflow_api import get_extra_weights_provider_headers
from inference.core.utils.image_utils import load_image_bgr
from inference.core.utils.visualisation import draw_detection_predictions
from inference_models.configuration import DEFAULT_DEVICE
from inference_models.models.base.keypoints_detection import KeyPoints
from inference_models.models.base.object_detection import (
    Detections,
    ObjectDetectionModel,
)
from inference_models.models.common.roboflow.model_packages import PreProcessingMetadata
from inference_models.models.vitpose.vitpose_hf import (
    DEFAULT_DETECTOR_MODEL_ID,
    ViTPoseHF,
)

DEFAULT_VITPOSE_VARIANT = "base-simple"

VITPOSE_MODEL_VARIANTS: Dict[str, str] = {
    "base-simple": "usyd-community/vitpose-base-simple",
    "base": "usyd-community/vitpose-base",
    "plus-small": "usyd-community/vitpose-plus-small",
    "plus-base": "usyd-community/vitpose-plus-base",
    "plus-large": "usyd-community/vitpose-plus-large",
    "plus-huge": "usyd-community/vitpose-plus-huge",
}


def resolve_vitpose_checkpoint(model_id: str) -> str:
    """Resolve an inference ``model_id`` into a Hugging Face ViTPose checkpoint ID.

    Args:
        model_id (str): Model identifier such as ``"vitpose"``,
            ``"vitpose/base-simple"``, or ``"vitpose/plus-base"``.

    Returns:
        str: Hugging Face repository identifier or local checkpoint path.

    Raises:
        ValueError: If the requested ``vitpose/<variant>`` is not recognized.
    """
    if model_id == "vitpose":
        return VITPOSE_MODEL_VARIANTS[DEFAULT_VITPOSE_VARIANT]

    if model_id.startswith("vitpose/"):
        variant = model_id.split("/", 1)[1]
        if not variant:
            return VITPOSE_MODEL_VARIANTS[DEFAULT_VITPOSE_VARIANT]
        if variant in VITPOSE_MODEL_VARIANTS:
            return VITPOSE_MODEL_VARIANTS[variant]
        supported = ", ".join(sorted(VITPOSE_MODEL_VARIANTS))
        raise ValueError(
            f"Unknown ViTPose variant '{variant}' in model_id '{model_id}'. "
            f"Supported variants: {supported}."
        )

    return model_id


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is not None:
        return torch.device(device)

    if DEVICE is not None:
        return torch.device(DEVICE)

    return DEFAULT_DEVICE


def _extract_keypoint_threshold(kwargs: dict) -> Optional[float]:
    if kwargs.get("key_points_threshold") is not None:
        return float(kwargs["key_points_threshold"])

    if kwargs.get("keypoint_confidence") is not None:
        return float(kwargs["keypoint_confidence"])

    request = kwargs.get("request")
    if (
        request is not None
        and getattr(request, "keypoint_confidence", None) is not None
    ):
        return float(request.keypoint_confidence)

    return None


class ViTPose(Model):
    """Roboflow Inference model wrapper around two-stage Hugging Face ViTPose.

    Pairs an ``inference_models`` person detector (``rfdetr-large`` by default,
    loaded via ``AutoModel``) with ``VitPoseForPoseEstimation`` to return
    standard ``KeypointsDetectionInferenceResponse`` predictions compatible with
    ``InferencePipeline``, ``ModelManager``, HTTP routes, and Workflows.
    """

    task_type = "keypoint-detection"

    def __init__(
        self,
        model_id: str = f"vitpose/{DEFAULT_VITPOSE_VARIANT}",
        api_key: Optional[str] = None,
        *,
        detector_model: Optional[ObjectDetectionModel] = None,
        detector_model_id: Optional[str] = DEFAULT_DETECTOR_MODEL_ID,
        huggingface_id: Optional[str] = None,
        huggingface_token: Optional[str] = HUGGINGFACE_TOKEN,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        local_files_only: Optional[bool] = None,
        dataset_index: int = 0,
        **kwargs,
    ):
        """Initialize a ViTPose keypoint detection model.

        Args:
            model_id (str): Inference model identifier (e.g. ``"vitpose"``,
                ``"vitpose/base-simple"``, ``"vitpose/plus-base"``).
            api_key (Optional[str]): Optional Roboflow API key (not required for
                open-access ``rfdetr-large`` or Hugging Face ViTPose weights).
            detector_model (Optional[ObjectDetectionModel]): Pre-loaded stage-1
                object detector; takes precedence over ``detector_model_id``.
            detector_model_id (Optional[str]): ``inference_models`` ID or local path
                for the stage-1 person detector (default ``"rfdetr-large"``). Pass
                ``None`` to disable stage-1 detection.
            huggingface_id (Optional[str]): Explicit Hugging Face checkpoint ID or
                local directory path overriding ``model_id`` variant resolution.
            huggingface_token (Optional[str]): Optional Hugging Face Hub access token.
            device (Optional[Union[str, torch.device]]): Target torch device.
            dtype (Optional[torch.dtype]): Optional torch parameter dtype.
            local_files_only (Optional[bool]): If True, load ViTPose only from local
                cache; defaults to ``OFFLINE_MODE``.
            dataset_index (int): MoE expert dataset index for ViTPose+ checkpoints.
            **kwargs: Extra registry arguments (e.g. ``countinference``,
                ``service_secret``).
        """
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}
        self.api_key = api_key if api_key else API_KEY
        self.model_id = model_id
        self.endpoint = model_id
        self.task_type = "keypoint-detection"

        checkpoint = (
            huggingface_id
            if huggingface_id is not None
            else resolve_vitpose_checkpoint(model_id)
        )
        target_device = _resolve_device(device)
        cache_dir = Path(MODEL_CACHE_DIR) / "huggingface"
        use_local_only = (
            OFFLINE_MODE if local_files_only is None else bool(local_files_only)
        )

        resolved_detector = detector_model
        if resolved_detector is None and detector_model_id is not None:
            extra_weights_provider_headers = get_extra_weights_provider_headers(
                countinference=kwargs.get("countinference"),
                service_secret=kwargs.get("service_secret"),
            )
            backend = list(
                VALID_INFERENCE_MODELS_BACKENDS.difference(
                    DISABLED_INFERENCE_MODELS_BACKENDS
                )
            )
            resolved_detector = AutoModel.from_pretrained(
                model_id_or_path=detector_model_id,
                api_key=self.api_key,
                device=target_device,
                allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
                allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
                weights_provider_extra_headers=extra_weights_provider_headers,
                backend=backend,
            )

        self._model = ViTPoseHF.from_pretrained(
            checkpoint,
            device=target_device,
            local_files_only=use_local_only,
            detector_model=resolved_detector,
            detector_model_id=None,
            cache_dir=cache_dir,
            token=huggingface_token,
            dtype=dtype,
            dataset_index=dataset_index,
        )
        self.class_names = list(self._model.class_names)
        self.key_points_classes = list(self._model.key_points_classes)
        self.skeletons = list(self._model.skeletons)

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        """Translate Inference / HTTP / Workflow kwargs into ``ViTPoseHF`` kwargs.

        Args:
            kwargs (dict): Raw keyword arguments passed to inference methods.

        Returns:
            dict: Mapped keyword dictionary suitable for ``ViTPoseHF``.
        """
        mapped = dict(kwargs)
        mapped["input_color_format"] = "bgr"

        kp_threshold = _extract_keypoint_threshold(mapped)
        if kp_threshold is not None:
            mapped["key_points_threshold"] = kp_threshold

        return mapped

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> Tuple[List[KeyPoints], Optional[List[Detections]]]:
        """Run tensor-native inference for Workflows ``ENABLE_TENSOR_DATA_REPRESENTATION``.

        Args:
            images (Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]]):
                Input image or batch of images.
            **kwargs: Inference parameters (``confidence``, ``keypoint_confidence``,
                ``max_detections``, ``boxes``, ``input_color_format``, etc.).

        Returns:
            Tuple[List[KeyPoints], Optional[List[Detections]]]: Native tensor
            keypoints and person bounding-box detections per image.
        """
        caller_color_format = kwargs.pop("input_color_format", None)
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        mapped_kwargs["input_color_format"] = caller_color_format

        predictions = self._model(images, **mapped_kwargs)

        return predictions

    def preprocess(
        self,
        image: Any,
        **kwargs,
    ) -> Tuple[List[np.ndarray], List[PreProcessingMetadata]]:
        """Load and preprocess one or more images into RGB arrays for ViTPose.

        Args:
            image (Any): Single image or list of images (file path, URL, PIL,
                NumPy array, bytes, or ``InferenceRequestImage``).
            **kwargs: Optional preprocessing flags such as
                ``disable_preproc_auto_orient``.

        Returns:
            Tuple[List[np.ndarray], List[PreProcessingMetadata]]: Preprocessed RGB
            images and matching metadata.
        """
        images = image if isinstance(image, list) else [image]
        disable_auto_orient = kwargs.get("disable_preproc_auto_orient", False)
        np_images: List[np.ndarray] = [
            load_image_bgr(
                item,
                disable_preproc_auto_orient=disable_auto_orient,
            )
            for item in images
        ]
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        preprocessed = self._model.pre_process(np_images, **mapped_kwargs)

        return preprocessed

    def predict(
        self,
        img_in: List[np.ndarray],
        **kwargs,
    ) -> Tuple[List[KeyPoints], List[Detections]]:
        """Execute two-stage person detection and ViTPose estimation.

        Args:
            img_in (List[np.ndarray]): Preprocessed RGB image batch.
            **kwargs: Inference parameters such as ``confidence``,
                ``keypoint_confidence``, ``max_detections``, and ``boxes``.

        Returns:
            Tuple[List[KeyPoints], List[Detections]]: Raw keypoints and detections.
        """
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        predictions = self._model.forward(img_in, **mapped_kwargs)

        return predictions

    def postprocess(
        self,
        predictions: Tuple[List[KeyPoints], List[Detections]],
        preprocess_return_metadata: List[PreProcessingMetadata],
        **kwargs,
    ) -> List[KeypointsDetectionInferenceResponse]:
        """Convert ViTPose tensor outputs into standard keypoint detection responses.

        Args:
            predictions (Tuple[List[KeyPoints], List[Detections]]): Outputs from
                ``predict``.
            preprocess_return_metadata (List[PreProcessingMetadata]): Per-image
                dimensions metadata from ``preprocess``.
            **kwargs: Optional post-processing arguments such as ``class_filter``.

        Returns:
            List[KeypointsDetectionInferenceResponse]: One response object per input
            image.
        """
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        keypoints_list, detections_list = self._model.post_process(
            predictions,
            preprocess_return_metadata,
            **mapped_kwargs,
        )

        class_filter = kwargs.get("class_filter")
        key_points_classes = self._model.key_points_classes
        responses: List[KeypointsDetectionInferenceResponse] = []

        for preproc_metadata, keypoints, det in zip(
            preprocess_return_metadata,
            keypoints_list,
            detections_list,
        ):
            height = preproc_metadata.original_size.height
            width = preproc_metadata.original_size.width

            xyxy = det.xyxy.detach().cpu().numpy()
            confs = det.confidence.detach().cpu().numpy()
            class_ids = det.class_id.detach().cpu().numpy()
            keypoints_xy = keypoints.xy.detach().cpu().tolist()
            keypoints_class_id = keypoints.class_id.detach().cpu().tolist()
            keypoints_confidence = keypoints.confidence.detach().cpu().tolist()

            image_predictions: List[KeypointsPrediction] = []
            for (
                (x1, y1, x2, y2),
                conf,
                class_id,
                instance_keypoints_xy,
                instance_keypoints_class_id,
                instance_keypoints_confidence,
            ) in zip(
                xyxy,
                confs,
                class_ids,
                keypoints_xy,
                keypoints_class_id,
                keypoints_confidence,
            ):
                class_id_int = int(class_id)
                class_name = (
                    self.class_names[class_id_int]
                    if 0 <= class_id_int < len(self.class_names)
                    else str(class_id_int)
                )
                if class_filter and class_name not in class_filter:
                    continue

                cx = (float(x1) + float(x2)) / 2.0
                cy = (float(y1) + float(y2)) / 2.0
                box_width = float(x2) - float(x1)
                box_height = float(y2) - float(y1)

                image_predictions.append(
                    KeypointsPrediction(
                        x=cx,
                        y=cy,
                        width=box_width,
                        height=box_height,
                        confidence=float(conf),
                        **{"class": class_name},
                        class_id=class_id_int,
                        keypoints=model_keypoints_to_response(
                            instance_keypoints_xy=instance_keypoints_xy,
                            instance_keypoints_confidence=instance_keypoints_confidence,
                            instance_keypoints_class_id=instance_keypoints_class_id,
                            key_points_classes=key_points_classes,
                        ),
                    )
                )

            responses.append(
                KeypointsDetectionInferenceResponse(
                    predictions=image_predictions,
                    image=InferenceResponseImage(width=width, height=height),
                )
            )

        return responses

    def draw_predictions(
        self,
        inference_request: InferenceRequest,
        inference_response: InferenceResponse,
    ) -> bytes:
        """Draw bounding boxes and keypoints onto the original request image.

        Args:
            inference_request (InferenceRequest): Original inference request.
            inference_response (InferenceResponse): Predicted keypoints response.

        Returns:
            bytes: Encoded annotated image bytes.
        """
        class_id_2_color = {
            index: DEFAULT_COLOR_PALETTE[index % len(DEFAULT_COLOR_PALETTE)]
            for index, _ in enumerate(self.class_names)
        }
        annotated = draw_detection_predictions(
            inference_request=inference_request,
            inference_response=inference_response,
            colors=class_id_2_color,
        )

        return annotated

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        """Clear model cache (no-op for shared Hugging Face cache).

        Args:
            delete_from_disk (bool): Whether to remove disk artifacts (unused).
        """
        pass
