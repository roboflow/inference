"""RF-DETR object detection with Torch and selectable execution-plan stages."""

import os.path
from copy import deepcopy
from math import isqrt
from threading import RLock
from typing import Any, List, Mapping, Optional, Tuple, Union

import numpy as np
import torch

from inference_models import Detections, ObjectDetectionModel, PreProcessingOverrides
from inference_models.configuration import (
    DEFAULT_DEVICE,
    INFERENCE_MODELS_RFDETR_DEFAULT_CONFIDENCE,
)
from inference_models.entities import ColorFormat, Confidence
from inference_models.errors import (
    CorruptedModelPackageError,
    InvalidModelInitParameterError,
    MissingModelInitParameterError,
    ModelInputError,
    ModelPackageRestrictedError,
)
from inference_models.logger import LOGGER
from inference_models.models.common.model_packages import get_model_package_contents
from inference_models.models.common.roboflow.model_packages import (
    ColorMode,
    DivisiblePadding,
    InferenceConfig,
    NetworkInputDefinition,
    PreProcessingMetadata,
    ResizeMode,
    TrainingInputSize,
    parse_class_names_file,
    parse_inference_config,
)
from inference_models.models.common.roboflow.post_processing import ConfidenceFilter
from inference_models.models.rfdetr.class_remapping import (
    ClassesReMapping,
    prepare_class_remapping,
)
from inference_models.models.rfdetr.common import parse_model_type, parse_num_queries
from inference_models.models.rfdetr.default_labels import resolve_labels
from inference_models.models.rfdetr.optimization.backend_path import (
    RFDetrBackendPath,
    RFDetrBackendPlanMixin,
)
from inference_models.models.rfdetr.optimization.execution_plan import (
    RFDetrExecutionPlan,
    _normalize_execution_plan_argument,
)
from inference_models.models.rfdetr.post_processor import PostProcess
from inference_models.models.rfdetr.rfdetr_base_pytorch import (
    LWDETR,
    ModelConfig,
    RFDETR2XLargeConfig,
    RFDETRAttoConfig,
    RFDETRBaseConfig,
    RFDETRFemtoConfig,
    RFDETRLargeConfig,
    RFDETRMediumConfig,
    RFDETRNanoConfig,
    RFDETRPECoreTConfig,
    RFDETRPicoConfig,
    RFDETRSmallConfig,
    RFDETRXLargeConfig,
    build_model,
)
from inference_models.weights_providers.entities import RecommendedParameters

try:
    torch.set_float32_matmul_precision("high")
except:
    pass

CONFIG_FOR_MODEL_TYPE = {
    "rfdetr-nano": RFDETRNanoConfig,
    "rfdetr-small": RFDETRSmallConfig,
    "rfdetr-medium": RFDETRMediumConfig,
    "rfdetr-base": RFDETRBaseConfig,
    "rfdetr-large": RFDETRLargeConfig,
    "rfdetr-xlarge": RFDETRXLargeConfig,
    "rfdetr-2xlarge": RFDETR2XLargeConfig,
    "rfdetr-atto": RFDETRAttoConfig,
    "rfdetr-femto": RFDETRFemtoConfig,
    "rfdetr-pico": RFDETRPicoConfig,
}

RESIZE_MODES_TO_REVERT_PADDING = {
    ResizeMode.LETTERBOX,
    ResizeMode.LETTERBOX_REFLECT_EDGES,
}


class RFDetrForObjectDetectionTorch(
    RFDetrBackendPlanMixin,
    (ObjectDetectionModel[torch.Tensor, PreProcessingMetadata, dict]),
):
    """Load RF-DETR Torch models with observable execution-plan stages."""

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: torch.device = DEFAULT_DEVICE,
        model_type: Optional[str] = None,
        labels: Optional[Union[str, List[str]]] = None,
        resolution: Optional[int] = None,
        rf_detr_max_input_resolution: Optional[Union[int, Tuple[int, int]]] = None,
        recommended_parameters: Optional[RecommendedParameters] = None,
        execution_plan: Optional[Union[RFDetrExecutionPlan, Mapping[str, Any]]] = None,
        **kwargs,
    ) -> "RFDetrForObjectDetectionTorch":
        """Load a model package or checkpoint and resolve its execution plan.

        Args:
            model_name_or_path (str): Local package directory or checkpoint file.
            device (torch.device): Device for model execution.
            model_type (str, optional): RF-DETR variant for a standalone checkpoint.
            labels (str | list[str], optional): Checkpoint labels or label-file path.
            resolution (int, optional): Override checkpoint network input resolution.
            rf_detr_max_input_resolution (int | tuple, optional): Input size limit.
            recommended_parameters (RecommendedParameters, optional): Package defaults.
            execution_plan (RFDetrExecutionPlan | Mapping, optional): Stage choices
                and fallback policies; None resolves environment/default choices.
            **kwargs: Extra loader options accepted for shared API compatibility.
                The deprecated rfdetr_execution_plan alias emits FutureWarning
                and is supported until October 24, 2026. Use execution_plan instead.

        Returns:
            RFDetrForObjectDetectionTorch: Initialized model with resolved stages.

        Raises:
            CorruptedModelPackageError: If the package specifies an unknown variant or
                the PE-Core-T weights contain an invalid position grid.
            MissingModelInitParameterError: If checkpoint metadata is insufficient.
            TypeError: If both a non-None execution_plan and its alias are supplied.
            ValueError: If a serialized execution plan is invalid.
        """
        execution_plan = _normalize_execution_plan_argument(
            execution_plan=execution_plan, kwargs=kwargs
        )
        execution_plan = RFDetrExecutionPlan.resolve(execution_plan=execution_plan)

        if os.path.isfile(model_name_or_path):
            loaded_model = cls.from_checkpoint_file(
                checkpoint_path=model_name_or_path,
                model_type=model_type,
                labels=labels,
                resolution=resolution,
                rf_detr_max_input_resolution=rf_detr_max_input_resolution,
                device=device,
                execution_plan=execution_plan,
            )

            return loaded_model

        model_package_content = get_model_package_contents(
            model_package_dir=model_name_or_path,
            elements=[
                "class_names.txt",
                "inference_config.json",
                "model_type.json",
                "weights.pth",
            ],
        )
        class_names = parse_class_names_file(
            class_names_path=model_package_content["class_names.txt"]
        )
        inference_config = parse_inference_config(
            config_path=model_package_content["inference_config.json"],
            allowed_resize_modes={
                ResizeMode.STRETCH_TO,
                ResizeMode.LETTERBOX,
                ResizeMode.CENTER_CROP,
                ResizeMode.LETTERBOX_REFLECT_EDGES,
            },
            implicit_resize_mode_substitutions={
                ResizeMode.FIT_LONGER_EDGE: (
                    ResizeMode.STRETCH_TO,
                    None,
                    "RFDetr Object Detection model running with Torch backend was trained with "
                    "`fit-longer-edge` input resize mode. This transform cannot be applied properly for "
                    "RFDetr models. To ensure interoperability, `stretch` "
                    "resize mode will be used instead. If model was trained on Roboflow platform, "
                    "we recommend using preprocessing method different that `fit-longer-edge`.",
                )
            },
            max_allowed_input_size=rf_detr_max_input_resolution,
        )
        classes_re_mapping = None
        if inference_config.class_names_operations:
            class_names, classes_re_mapping = prepare_class_remapping(
                class_names=class_names,
                class_names_operations=inference_config.class_names_operations,
                device=device,
            )
        weights_dict = torch.load(
            model_package_content["weights.pth"],
            map_location=device,
            weights_only=False,
        )["model"]
        model_type = parse_model_type(
            config_path=model_package_content["model_type.json"]
        )
        if model_type not in CONFIG_FOR_MODEL_TYPE:
            raise CorruptedModelPackageError(
                message=f"Model package describes model_type as '{model_type}' which is not supported. "
                f"Supported model types: {list(CONFIG_FOR_MODEL_TYPE.keys())}.",
                help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
            )
        model_config = CONFIG_FOR_MODEL_TYPE[model_type](
            device=device,
            resolution=inference_config.network_input.training_input_size.height,
        )
        num_queries = parse_num_queries(
            config_path=model_package_content["model_type.json"]
        )
        if num_queries is not None:
            # The query embeddings in the weights are sized by the trained count;
            # one prediction per query, as the ONNX and TRT packages decode.
            model_config.num_queries = num_queries
            model_config.num_select = num_queries
        model = _load_detector(model_config, weights=weights_dict)
        model = model.eval().to(device)
        post_processor = PostProcess()
        loaded_model = cls(
            model=model,
            class_names=class_names,
            classes_re_mapping=classes_re_mapping,
            device=device,
            inference_config=inference_config,
            post_processor=post_processor,
            resolution=model_config.resolution,
            recommended_parameters=recommended_parameters,
            rfdetr_execution_plan=execution_plan,
        )

        return loaded_model

    @classmethod
    def from_checkpoint_file(
        cls,
        checkpoint_path: str,
        model_type: Optional[str] = None,
        labels: Optional[Union[str, List[str]]] = None,
        resolution: Optional[int] = None,
        device: torch.device = DEFAULT_DEVICE,
        rf_detr_max_input_resolution: Optional[Union[int, Tuple[int, int]]] = None,
        execution_plan: Optional[Union[RFDetrExecutionPlan, Mapping[str, Any]]] = None,
        **kwargs,
    ):
        """Load a standalone checkpoint with explicit architecture metadata.

        Args:
            checkpoint_path (str): Path to the Torch checkpoint.
            model_type (str, optional): Required RF-DETR variant identifier.
            labels (str | list[str], optional): Label-file path or ordered labels.
            resolution (int, optional): Network input resolution override.
            device (torch.device): Device for model execution.
            rf_detr_max_input_resolution (int | tuple, optional): Input size limit.
            execution_plan (RFDetrExecutionPlan | Mapping, optional): Stage choices
                and fallback policies; None resolves environment/default choices.
            **kwargs: The deprecated rfdetr_execution_plan alias emits FutureWarning
                and is supported until October 24, 2026. Use execution_plan instead.

        Returns:
            RFDetrForObjectDetectionTorch: Initialized checkpoint model.

        Raises:
            CorruptedModelPackageError: If the PE-Core-T weights contain an invalid position grid.
            MissingModelInitParameterError: If required architecture metadata is absent.
            TypeError: If both a non-None execution_plan and its alias are supplied.
            ValueError: If a serialized execution plan is invalid.
        """
        execution_plan = _normalize_execution_plan_argument(
            execution_plan=execution_plan, kwargs=kwargs
        )
        execution_plan = RFDetrExecutionPlan.resolve(execution_plan=execution_plan)

        if model_type is None:
            raise MissingModelInitParameterError(
                message="While loading RFDetr model (using torch backend) could not determine `model_type`. "
                "If you used `RFDetrForObjectDetectionTorch` directly imported in your code, please pass "
                f"one of the value: {CONFIG_FOR_MODEL_TYPE.keys()} as the parameter. If you see this "
                f"error, while using `AutoModel.from_pretrained(...)` or thrown from managed Roboflow service, "
                f"this is a bug - raise the issue: https://github.com/roboflow/inference/issue providing "
                f"full context.",
                help_url="https://inference-models.roboflow.com/errors/model-loading/#missingmodelinitparametererror",
            )
        weights_dict = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )["model"]
        if model_type not in CONFIG_FOR_MODEL_TYPE:
            raise InvalidModelInitParameterError(
                message=f"Model package describes model_type as '{model_type}' which is not supported. "
                f"Supported model types: {list(CONFIG_FOR_MODEL_TYPE.keys())}.",
                help_url="https://inference-models.roboflow.com/errors/model-loading/#invalidmodelinitparametererror",
            )
        model_config = CONFIG_FOR_MODEL_TYPE[model_type](device=device)
        divisibility = model_config.num_windows * model_config.patch_size
        if resolution is not None:
            if resolution < 0 or resolution % divisibility != 0:
                raise InvalidModelInitParameterError(
                    message=f"Attempted to load RFDetr model (using torch backend) with `resolution` parameter which "
                    f"is invalid - the model required positive value divisible by 56. Make sure you used "
                    f"proper value, corresponding to the one used to train the model.",
                    help_url="https://inference-models.roboflow.com/errors/model-loading/#invalidmodelinitparametererror",
                )
            model_config = CONFIG_FOR_MODEL_TYPE[model_type](
                device=device,
                resolution=resolution,
            )
        if rf_detr_max_input_resolution is not None:
            if isinstance(rf_detr_max_input_resolution, int):
                rf_detr_max_input_resolution = (
                    rf_detr_max_input_resolution,
                    rf_detr_max_input_resolution,
                )
            if (
                model_config.resolution > rf_detr_max_input_resolution[0]
                or model_config.resolution > rf_detr_max_input_resolution[1]
            ):
                raise ModelPackageRestrictedError(
                    message="Configuration of runtime environment prevents packages with input size larger than "
                    f"{rf_detr_max_input_resolution} from being loaded. Package attempted to be loaded define "
                    f"input size ({model_config.resolution}, {model_config.resolution}). "
                    f"Running locally, verify configuration of your environment. If you see this error running "
                    f"on Roboflow platform - contact support.",
                    help_url="https://inference-models.roboflow.com/errors/model-loading/#modelpackagerestrictederror",
                )
        inference_config = InferenceConfig(
            network_input=NetworkInputDefinition(
                training_input_size=TrainingInputSize(
                    height=model_config.resolution,
                    width=model_config.resolution,
                ),
                dynamic_spatial_size_supported=True,
                dynamic_spatial_size_mode=DivisiblePadding(
                    type="pad-to-be-divisible",
                    value=divisibility,
                ),
                color_mode=ColorMode.BGR,
                resize_mode=ResizeMode.STRETCH_TO,
                input_channels=3,
                scaling_factor=255,
                normalization=([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            )
        )
        checkpoint_num_classes = weights_dict["class_embed.bias"].shape[0]
        if labels is None:
            class_names = [f"class_{i}" for i in range(checkpoint_num_classes)]
        elif isinstance(labels, str):
            class_names = resolve_labels(labels=labels)
        else:
            class_names = labels
        if checkpoint_num_classes != len(class_names):
            raise InvalidModelInitParameterError(
                message=f"Checkpoint pointed to load RFDetr defines {checkpoint_num_classes} output classes, but "
                f"loaded labels define {len(class_names)} classes - fix the value of `labels` parameter.",
                help_url="https://inference-models.roboflow.com/errors/model-loading/#invalidmodelinitparametererror",
            )
        model = _load_detector(model_config, weights=weights_dict)
        model = model.eval().to(device)
        post_processor = PostProcess()
        loaded_model = cls(
            model=model,
            class_names=class_names,
            classes_re_mapping=None,
            device=device,
            inference_config=inference_config,
            post_processor=post_processor,
            resolution=model_config.resolution,
            rfdetr_execution_plan=execution_plan,
        )

        return loaded_model

    def __init__(
        self,
        model: LWDETR,
        inference_config: InferenceConfig,
        class_names: List[str],
        classes_re_mapping: Optional[ClassesReMapping],
        device: torch.device,
        post_processor: PostProcess,
        resolution: int,
        recommended_parameters=None,
        rfdetr_execution_plan: Optional[RFDetrExecutionPlan] = None,
    ):
        self._model = model
        self._inference_config = inference_config
        self._class_names = class_names
        self._classes_re_mapping = classes_re_mapping
        self._post_processor = post_processor
        self._device = device
        self._resolution = resolution
        self._has_warned_about_not_being_optimized_for_inference = False
        self._inference_model: Optional[LWDETR] = None
        self._optimized_has_been_compiled = False
        self._optimized_batch_size = None
        self._optimized_dtype = None
        self._lock = RLock()
        self.recommended_parameters = recommended_parameters
        self._execution_path = RFDetrBackendPath(
            device=device,
            inference_config=inference_config,
            backend="torch",
            execution_plan=rfdetr_execution_plan,
        )

    @property
    def class_names(self) -> List[str]:
        return self._class_names

    def optimize_for_inference(
        self,
        compile: bool = True,
        batch_size: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        with self._lock:
            self.remove_optimized_model()
            self._inference_model = deepcopy(self._model)
            self._inference_model.eval()
            self._inference_model.export()
            self._inference_model = self._inference_model.to(dtype=dtype)
            self._optimized_dtype = dtype
            if compile:
                self._inference_model = torch.jit.trace(
                    self._inference_model,
                    torch.randn(
                        batch_size,
                        3,
                        self._resolution,
                        self._resolution,
                        device=self._device,
                        dtype=dtype,
                    ),
                )
                self._optimized_has_been_compiled = True
                self._optimized_batch_size = batch_size

    def remove_optimized_model(self) -> None:
        with self._lock:
            self._has_warned_about_not_being_optimized_for_inference = False
            self._inference_model = None
            self._optimized_has_been_compiled = False
            self._optimized_batch_size = None

    def pre_process(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        input_color_format: Optional[ColorFormat] = None,
        image_size: Optional[Tuple[int, int]] = None,
        pre_processing_overrides: Optional[PreProcessingOverrides] = None,
        independent_stage_execution: bool = True,
        **kwargs,
    ) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
        """Prepare images with the selected compatible preprocessor.

        Args:
            images (np.ndarray | torch.Tensor | list): Input image or batch.
            input_color_format (ColorFormat, optional): Source channel order.
            image_size (tuple[int, int], optional): Requested network width/height.
            pre_processing_overrides (PreProcessingOverrides, optional): Per-call
                overrides of package preprocessing settings.
            independent_stage_execution (bool): Synchronize standalone preprocessing.
            **kwargs: Other shared inference options, ignored by this stage.

        Returns:
            tuple: Backend input tensor and per-image preprocessing metadata.
        """
        result = self._execution_path.preprocess(
            images,
            input_color_format=input_color_format,
            image_size=image_size,
            pre_processing_overrides=pre_processing_overrides,
            independent_stage_execution=independent_stage_execution,
        )

        return result

    def forward(self, pre_processed_images: torch.Tensor, **kwargs) -> dict:
        """Run Torch forward after waiting for this input tensor's readiness.

        Args:
            pre_processed_images (torch.Tensor): Normalized NCHW image batch.
            **kwargs: Shared inference options passed to the backend adapter.

        Returns:
            dict: Raw class logits and bounding-box predictions.

        Raises:
            ModelInputError: If the batch shape conflicts with model optimization.
        """
        stream = (
            torch.cuda.current_stream(self._device)
            if self._device.type == "cuda"
            else None
        )
        result = self._execution_path.forward(
            pre_processed_images,
            stream=stream,
            operation=lambda: self._forward(pre_processed_images, **kwargs),
        )

        return result

    def _forward(self, pre_processed_images: torch.Tensor, **kwargs) -> dict:
        if (
            self._inference_model is None
            and not self._has_warned_about_not_being_optimized_for_inference
        ):
            LOGGER.warning(
                "Model is not optimized for inference. "
                "Latency may be higher than expected. "
                "You can optimize the model for inference by calling model.optimize_for_inference()."
            )
            self._has_warned_about_not_being_optimized_for_inference = True
        if self._inference_model is not None:
            if (self._resolution, self._resolution) != tuple(
                pre_processed_images.shape[2:]
            ):
                raise ModelInputError(
                    message=f"Resolution mismatch. Model was optimized for resolution {self._resolution}, "
                    f"but got {tuple(pre_processed_images.shape[2:])}. "
                    "You can explicitly remove the optimized model by calling model.remove_optimized_model().",
                    help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                )
            if self._optimized_has_been_compiled:
                if self._optimized_batch_size != pre_processed_images.shape[0]:
                    raise ModelInputError(
                        message="Batch size mismatch. Optimized model was compiled for batch size "
                        f"{self._optimized_batch_size}, but got {pre_processed_images.shape[0]}. "
                        "You can explicitly remove the optimized model by calling model.remove_optimized_model(). "
                        "Alternatively, you can recompile the optimized model for a different batch size "
                        "by calling model.optimize_for_inference(batch_size=<new_batch_size>).",
                        help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
                    )
        with self._lock, torch.inference_mode():
            if self._inference_model:
                predictions = self._inference_model(
                    pre_processed_images.to(dtype=self._optimized_dtype)
                )
            else:
                predictions = self._model(pre_processed_images)
            if isinstance(predictions, tuple):
                predictions = {
                    "pred_logits": predictions[1],
                    "pred_boxes": predictions[0],
                }
            return predictions

    def post_process(
        self,
        model_results: dict,
        pre_processing_meta: List[PreProcessingMetadata],
        confidence: Confidence = "default",
        **kwargs,
    ) -> List[Detections]:
        """Convert backend predictions using the selected postprocessing stage.

        Args:
            model_results (dict): Backend bounding boxes and class logits.
            pre_processing_meta (list[PreProcessingMetadata]): Per-image transforms.
            confidence (Confidence): Detection threshold or model-default selector.
            **kwargs: Other shared inference options passed to postprocessing.

        Returns:
            list[Detections]: Filtered detections in original-image coordinates.
        """
        detections = self._execution_path.postprocess(
            lambda: self._post_process(
                model_results,
                pre_processing_meta=pre_processing_meta,
                confidence=confidence,
                **kwargs,
            )
        )

        return detections

    def _post_process(
        self, model_results, pre_processing_meta, confidence="default", **kwargs
    ):
        confidence_filter = ConfidenceFilter(
            confidence=confidence,
            recommended_parameters=self.recommended_parameters,
            default_confidence=INFERENCE_MODELS_RFDETR_DEFAULT_CONFIDENCE,
        )
        threshold = confidence_filter.get_threshold(self.class_names)
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(device=self._device)
        if (
            self._inference_config.network_input.resize_mode
            in RESIZE_MODES_TO_REVERT_PADDING
        ):
            un_padding_results = []
            for out_box_tensor, image_metadata in zip(
                model_results["pred_boxes"], pre_processing_meta
            ):
                unpad_ref = (
                    image_metadata.nonsquare_intermediate_size
                    or image_metadata.inference_size
                )
                box_center_offsets = torch.as_tensor(  # bboxes in format cxcywh now, so only cx, cy to be pushed
                    [
                        image_metadata.pad_left / unpad_ref.width,
                        image_metadata.pad_top / unpad_ref.height,
                        0.0,
                        0.0,
                    ],
                    dtype=out_box_tensor.dtype,
                    device=out_box_tensor.device,
                )
                ox_padding = (
                    image_metadata.pad_left + image_metadata.pad_right
                ) / unpad_ref.width
                oy_padding = (
                    image_metadata.pad_top + image_metadata.pad_bottom
                ) / unpad_ref.height
                box_wh_offsets = torch.as_tensor(  # bboxes in format cxcywh now, so only cx, cy to be pushed
                    [
                        1.0 - ox_padding,
                        1.0 - oy_padding,
                        1.0 - ox_padding,
                        1.0 - oy_padding,
                    ],
                    dtype=out_box_tensor.dtype,
                    device=out_box_tensor.device,
                )
                out_box_tensor = (out_box_tensor - box_center_offsets) / box_wh_offsets
                un_padding_results.append(out_box_tensor)
            model_results["pred_boxes"] = torch.stack(un_padding_results, dim=0)
        if self._inference_config.network_input.resize_mode is ResizeMode.CENTER_CROP:
            orig_sizes = [
                (
                    round(e.inference_size.height / e.scale_height),
                    round(e.inference_size.width / e.scale_width),
                )
                for e in pre_processing_meta
            ]
        else:
            orig_sizes = [
                (e.size_after_pre_processing.height, e.size_after_pre_processing.width)
                for e in pre_processing_meta
            ]
        target_sizes = torch.tensor(orig_sizes, device=self._device)
        results = self._post_processor(model_results, target_sizes=target_sizes)
        detections_list = []
        for image_result, image_metadata in zip(results, pre_processing_meta):
            scores = image_result["scores"]
            labels = image_result["labels"]
            boxes = image_result["boxes"]
            if self._classes_re_mapping is not None:
                remapping_mask = torch.isin(
                    labels, self._classes_re_mapping.remaining_class_ids
                )
                scores = scores[remapping_mask]
                labels = self._classes_re_mapping.class_mapping[labels[remapping_mask]]
                boxes = boxes[remapping_mask]
            score_thresholds = (
                threshold.to(dtype=scores.dtype)
                if isinstance(threshold, torch.Tensor)
                else threshold
            )
            if self._classes_re_mapping is None:
                # drop DETR no-object rows
                named = labels < len(self.class_names)
                scores = scores[named]
                labels = labels[named]
                boxes = boxes[named]
            keep = scores > (
                score_thresholds[labels.long()]
                if isinstance(score_thresholds, torch.Tensor)
                else score_thresholds
            )
            scores = scores[keep]
            labels = labels[keep]
            boxes = boxes[keep]
            if (
                self._inference_config.network_input.resize_mode
                is ResizeMode.CENTER_CROP
            ):
                offsets = torch.as_tensor(
                    [
                        image_metadata.pad_left,
                        image_metadata.pad_top,
                        image_metadata.pad_left,
                        image_metadata.pad_top,
                    ],
                    dtype=boxes.dtype,
                    device=boxes.device,
                )
                boxes[:, :4].sub_(offsets)
            if (
                image_metadata.static_crop_offset.offset_x != 0
                or image_metadata.static_crop_offset.offset_y != 0
            ):
                static_crop_offsets = torch.as_tensor(
                    [
                        image_metadata.static_crop_offset.offset_x,
                        image_metadata.static_crop_offset.offset_y,
                        image_metadata.static_crop_offset.offset_x,
                        image_metadata.static_crop_offset.offset_y,
                    ],
                    dtype=boxes.dtype,
                    device=boxes.device,
                )
                boxes[:, :4].add_(static_crop_offsets)
            detections_list.append(
                Detections(
                    xyxy=boxes.round().int(),
                    confidence=scores,
                    class_id=labels.int(),
                )
            )
        return detections_list


def _load_detector(
    config: ModelConfig, *, weights: Mapping[str, torch.Tensor]
) -> LWDETR:
    config.num_classes = weights["class_embed.bias"].shape[0] - 1
    if isinstance(config, RFDETRPECoreTConfig):
        config.positional_encoding_size = _stored_position_grid_size(weights)

    model = build_model(config=config)
    model.load_state_dict(weights)

    return model


def _stored_position_grid_size(weights: Mapping[str, torch.Tensor]) -> int:
    key = "backbone.0.encoder.model.pos_embed"
    embedding = weights.get(key)
    if (
        isinstance(embedding, torch.Tensor)
        and embedding.ndim == 3
        and embedding.shape[1] > 1
    ):
        # The first row is the class token. The remaining rows form the learned grid.
        patch_count = embedding.shape[1] - 1
        side = isqrt(patch_count)
        if side * side == patch_count:
            return side

    raise CorruptedModelPackageError(
        message=f"Expected {key} to contain a class token followed by a square position grid. "
        f"Got shape {getattr(embedding, 'shape', None)}.",
        help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
    )
