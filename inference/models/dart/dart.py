"""Roboflow Inference adapter for DART fixed-class zero-shot object detection.

Exposes ``DART`` as a standard ``object-detection`` model compatible with
``get_model``, ``InferencePipeline.init``, ``ModelManager``, HTTP object
detection routes, and Workflows (standard and tensor-native).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from inference.core.entities.requests.inference import InferenceRequest
from inference.core.entities.responses.inference import (
    InferenceResponse,
    InferenceResponseImage,
    ObjectDetectionInferenceResponse,
    ObjectDetectionPrediction,
)
from inference.core.env import (
    API_KEY,
    DEVICE,
    HUGGINGFACE_TOKEN,
    MODEL_CACHE_DIR,
    OFFLINE_MODE,
)
from inference.core.models.base import Model
from inference.core.models.roboflow import DEFAULT_COLOR_PALETTE
from inference.core.utils.image_utils import load_image_bgr
from inference.core.utils.visualisation import draw_detection_predictions
from inference_models.configuration import DEFAULT_DEVICE
from inference_models.models.base.object_detection import Detections
from inference_models.models.common.roboflow.model_packages import PreProcessingMetadata
from inference_models.models.dart.dart_hf import (
    DARTHF,
    DEFAULT_DART_GENERIC_PROMPT,
    DEFAULT_DART_IMAGE_SIZE,
    DEFAULT_DART_MODEL_ID,
    DARTForwardOutput,
)

DEFAULT_DART_VARIANT = "sam3"

DART_MODEL_VARIANTS: Dict[str, str] = {
    "sam3": DEFAULT_DART_MODEL_ID,
    "sam3-base": DEFAULT_DART_MODEL_ID,
}


def resolve_dart_checkpoint(model_id: str) -> str:
    """Resolve an inference ``model_id`` into a Hugging Face SAM3 checkpoint ID.

    Args:
        model_id (str): Model identifier such as ``"dart"``, ``"dart/sam3"``,
            or an explicit Hugging Face repository ID / local path.

    Returns:
        str: Hugging Face repository identifier or local checkpoint path.

    Raises:
        ValueError: If the requested ``dart/<variant>`` is not recognized.
    """
    if model_id == "dart":
        return DART_MODEL_VARIANTS[DEFAULT_DART_VARIANT]

    if model_id.startswith("dart/"):
        variant = model_id.split("/", 1)[1]
        if not variant:
            return DART_MODEL_VARIANTS[DEFAULT_DART_VARIANT]
        if variant in DART_MODEL_VARIANTS:
            return DART_MODEL_VARIANTS[variant]
        supported = ", ".join(sorted(DART_MODEL_VARIANTS))
        raise ValueError(
            f"Unknown DART variant '{variant}' in model_id '{model_id}'. "
            f"Supported variants: {supported}."
        )

    return model_id


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is not None:
        return torch.device(device)

    if DEVICE is not None:
        return torch.device(DEVICE)

    return DEFAULT_DEVICE


class DART(Model):
    """Roboflow Inference fixed-class zero-shot object detector backed by ``DARTHF``.

    When initialized with ``classes`` (e.g. ``get_model("dart/sam3",
    classes=["person", "car"])``), precomputes class text embeddings once,
    drops unused SAM3 modules (``text_encoder``, ``mask_decoder``,
    ``geometry_encoder``, unused FPN levels), and immediately returns a
    batched fixed-class object detector. Pass ``freeze_classes=False`` (or omit
    ``classes``) to keep the text encoder for ``set_classes`` or
    ``export_fixed_class_detector``.
    """

    task_type = "object-detection"

    def __init__(
        self,
        model_id: str = f"dart/{DEFAULT_DART_VARIANT}",
        api_key: Optional[str] = None,
        *,
        classes: Optional[Sequence[str]] = None,
        huggingface_id: Optional[str] = None,
        huggingface_token: Optional[str] = HUGGINGFACE_TOKEN,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        image_size: int = DEFAULT_DART_IMAGE_SIZE,
        use_amp: Optional[bool] = None,
        amp_dtype: Optional[torch.dtype] = None,
        shared_encoder: bool = False,
        generic_prompt: str = DEFAULT_DART_GENERIC_PROMPT,
        skip_blocks: Optional[Sequence[int]] = None,
        max_enc_dec_batch_size: Optional[int] = None,
        compile_mode: Optional[str] = None,
        freeze_classes: Optional[bool] = None,
        local_files_only: Optional[bool] = None,
        dart_model: Optional[DARTHF] = None,
        **kwargs,
    ):
        """Initialize a DART object detection model.

        Args:
            model_id (str): Inference model identifier (e.g. ``"dart"``,
                ``"dart/sam3"``).
            api_key (Optional[str]): Optional Roboflow API key.
            classes (Optional[Sequence[str]]): Initial zero-shot class names to
                precompute text embeddings for.
            huggingface_id (Optional[str]): Explicit Hugging Face repository ID
                or local directory overriding ``model_id`` resolution.
            huggingface_token (Optional[str]): Optional Hugging Face Hub token.
            device (Optional[Union[str, torch.device]]): Target torch device.
            dtype (Optional[torch.dtype]): Optional parameter dtype override.
            image_size (int): Square inference resolution (divisible by 14).
            use_amp (Optional[bool]): Enable CUDA autocast during forward pass.
            amp_dtype (Optional[torch.dtype]): Autocast dtype on CUDA.
            shared_encoder (bool): Run DETR encoder once per image with a
                generic prompt before fanning out to class decoders.
            generic_prompt (str): Generic prompt used in shared-encoder mode.
            skip_blocks (Optional[Sequence[int]]): Optional non-global ViT block
                indices to skip.
            max_enc_dec_batch_size (Optional[int]): Optional chunk size over
                ``B * N`` image-class pairs.
            compile_mode (Optional[str]): Optional ``torch.compile`` mode.
            freeze_classes (Optional[bool]): Drop the text encoder after baking
                ``classes``. Defaults to ``True`` when ``classes`` is provided
                so ``get_model("dart/sam3", classes=[...])`` returns a fixed-class
                detector directly.
            local_files_only (Optional[bool]): Load only from local cache;
                defaults to ``OFFLINE_MODE``.
            dart_model (Optional[DARTHF]): Pre-constructed ``DARTHF`` instance
                (skips checkpoint loading when supplied).
            **kwargs: Unused registry arguments.
        """
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}
        self.api_key = api_key if api_key else API_KEY
        self.model_id = model_id
        self.endpoint = model_id
        self.task_type = "object-detection"

        if dart_model is not None:
            self._model = dart_model
        else:
            checkpoint = (
                huggingface_id
                if huggingface_id is not None
                else resolve_dart_checkpoint(model_id)
            )
            target_device = _resolve_device(device)
            cache_dir = Path(MODEL_CACHE_DIR) / "huggingface"
            use_local_only = (
                OFFLINE_MODE if local_files_only is None else bool(local_files_only)
            )

            self._model = DARTHF.from_pretrained(
                checkpoint,
                classes=classes,
                device=target_device,
                dtype=dtype,
                image_size=image_size,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                shared_encoder=shared_encoder,
                generic_prompt=generic_prompt,
                skip_blocks=skip_blocks,
                max_enc_dec_batch_size=max_enc_dec_batch_size,
                compile_mode=compile_mode,
                freeze_classes=freeze_classes,
                local_files_only=use_local_only,
                cache_dir=cache_dir,
                token=huggingface_token,
            )

        self.img_size_h = self._model.image_size
        self.img_size_w = self._model.image_size
        self.class_names = list(self._model.class_names)

    @classmethod
    def from_dart_hf(
        cls,
        dart_model: DARTHF,
        *,
        model_id: str = f"dart/{DEFAULT_DART_VARIANT}",
        api_key: Optional[str] = None,
    ) -> "DART":
        """Wrap an existing ``DARTHF`` instance as an Inference ``DART`` model.

        Args:
            dart_model (DARTHF): Initialized ``DARTHF`` detector.
            model_id (str): Model identifier reported on responses.
            api_key (Optional[str]): Optional Roboflow API key.

        Returns:
            DART: Inference adapter wrapping ``dart_model``.
        """
        adapter = cls(
            model_id=model_id,
            api_key=api_key,
            dart_model=dart_model,
        )

        return adapter

    @property
    def is_fixed_class(self) -> bool:
        """Return whether this model is frozen to its exported class list.

        Returns:
            bool: ``True`` when the text encoder has been dropped.
        """
        return self._model.is_fixed_class

    def set_classes(self, classes: Sequence[str]) -> None:
        """Precompute and bind text embeddings for a new fixed list of classes.

        Args:
            classes (Sequence[str]): Non-empty sequence of target class names.
        """
        self._model.set_classes(classes)
        self.class_names = list(self._model.class_names)

    def export_fixed_class_detector(
        self,
        classes: Optional[Sequence[str]] = None,
        *,
        shared_encoder: Optional[bool] = None,
        generic_prompt: Optional[str] = None,
        skip_blocks: Optional[Sequence[int]] = None,
        max_enc_dec_batch_size: Optional[int] = None,
        compile_mode: Optional[str] = None,
        release_source_text_encoder: bool = False,
    ) -> "DART":
        """Export a stripped fixed-class ``DART`` detector in memory.

        Args:
            classes (Optional[Sequence[str]]): Class names to bake into the
                exported detector. Reuses currently bound classes when omitted.
            shared_encoder (Optional[bool]): Optional shared-encoder override.
            generic_prompt (Optional[str]): Optional generic scene prompt.
            skip_blocks (Optional[Sequence[int]]): Optional ViT blocks to skip.
            max_enc_dec_batch_size (Optional[int]): Optional enc-dec chunk size.
            compile_mode (Optional[str]): Optional ``torch.compile`` mode.
            release_source_text_encoder (bool): Also drop text encoder on
                ``self`` when True.

        Returns:
            DART: Standalone fixed-class ``DART`` detector ready for batched
            inference.
        """
        exported_hf = self._model.export_fixed_class_detector(
            classes,
            shared_encoder=shared_encoder,
            generic_prompt=generic_prompt,
            skip_blocks=skip_blocks,
            max_enc_dec_batch_size=max_enc_dec_batch_size,
            compile_mode=compile_mode,
            release_source_text_encoder=release_source_text_encoder,
        )
        exported_adapter = DART.from_dart_hf(
            exported_hf,
            model_id=self.model_id,
            api_key=self.api_key,
        )

        return exported_adapter

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        """Translate Inference / HTTP / Workflow kwargs into ``DARTHF`` kwargs.

        Args:
            kwargs (dict): Raw keyword arguments passed to inference methods.

        Returns:
            dict: Mapped keyword dictionary suitable for ``DARTHF``.
        """
        mapped = dict(kwargs)
        mapped["input_color_format"] = "bgr"

        return mapped

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[Detections]:
        """Run tensor-native inference for Workflows tensor representation mode.

        Args:
            images (Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]]):
                Single image or batch of images.
            **kwargs: Detection parameters (``confidence``, ``iou_threshold``,
                ``class_agnostic_nms``, ``max_detections``,
                ``presence_threshold``, ``input_color_format``).

        Returns:
            List[Detections]: Native tensor detections per image.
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
    ) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
        """Load and preprocess one or more images into a batched RGB tensor.

        Args:
            image (Any): Single image or list of images (file path, URL, PIL,
                NumPy array, bytes, or ``InferenceRequestImage``).
            **kwargs: Optional preprocessing flags such as
                ``disable_preproc_auto_orient``.

        Returns:
            Tuple[torch.Tensor, List[PreProcessingMetadata]]: Batched tensor and
            matching per-image metadata.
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
        img_in: torch.Tensor,
        **kwargs,
    ) -> DARTForwardOutput:
        """Execute batched multi-image, multi-class detection forward pass.

        Args:
            img_in (torch.Tensor): Preprocessed batched image tensor.
            **kwargs: Optional inference keyword arguments.

        Returns:
            DARTForwardOutput: Raw batched detection logits, boxes, and presence
            logits.
        """
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        predictions = self._model.forward(img_in, **mapped_kwargs)

        return predictions

    def postprocess(
        self,
        predictions: DARTForwardOutput,
        preprocess_return_metadata: List[PreProcessingMetadata],
        **kwargs,
    ) -> List[ObjectDetectionInferenceResponse]:
        """Convert DART tensor outputs into standard object detection responses.

        Args:
            predictions (DARTForwardOutput): Raw outputs from ``predict``.
            preprocess_return_metadata (List[PreProcessingMetadata]): Per-image
                sizing metadata from ``preprocess``.
            **kwargs: Post-processing parameters (``confidence``,
                ``iou_threshold``, ``class_agnostic_nms``, ``max_detections``,
                ``presence_threshold``, ``class_filter``).

        Returns:
            List[ObjectDetectionInferenceResponse]: One response per input image.
        """
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        detections_list = self._model.post_process(
            predictions,
            preprocess_return_metadata,
            **mapped_kwargs,
        )

        class_filter = kwargs.get("class_filter")
        responses: List[ObjectDetectionInferenceResponse] = []

        for preproc_metadata, det in zip(preprocess_return_metadata, detections_list):
            height = preproc_metadata.original_size.height
            width = preproc_metadata.original_size.width

            xyxy = det.xyxy.detach().cpu().numpy()
            confs = det.confidence.detach().cpu().numpy()
            class_ids = det.class_id.detach().cpu().numpy()

            image_predictions: List[ObjectDetectionPrediction] = []
            for (x1, y1, x2, y2), conf, class_id in zip(xyxy, confs, class_ids):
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
                    ObjectDetectionPrediction(
                        x=cx,
                        y=cy,
                        width=box_width,
                        height=box_height,
                        confidence=float(conf),
                        **{"class": class_name},
                        class_id=class_id_int,
                    )
                )

            responses.append(
                ObjectDetectionInferenceResponse(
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
        """Draw predicted bounding boxes onto the original request image.

        Args:
            inference_request (InferenceRequest): Original inference request.
            inference_response (InferenceResponse): Predicted detection response.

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
